import os
import time
from datetime import datetime
import pytz
import yfinance as yf
import pandas as pd
import numpy as np
from chart_generator import save_stage_chart, save_master_dashboard


def fetch_with_retry(ticker: str, period: str = "2y", retries: int = 3) -> pd.DataFrame:
    """Downloads daily OHLCV data with retry resilience and MultiIndex flattening."""
    for attempt in range(retries):
        try:
            df = yf.download(ticker, period=period, interval="1d", progress=False)
            if not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                return df
        except Exception:
            pass
        time.sleep(1.5 * (attempt + 1))
    return pd.DataFrame()


def resample_complete_weeks(df: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
    """
    Resamples daily OHLCV data to Friday weekly candles and drops the current week
    if Friday 3:30 PM IST has not passed yet.
    """
    weekly = df.resample("W-FRI").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum"
    }).dropna()

    ist = pytz.timezone("Asia/Kolkata")
    now_ist = datetime.now(ist)
    last_bar_date = weekly.index[-1].date()

    is_incomplete = (last_bar_date > now_ist.date()) or (
        last_bar_date == now_ist.date() and (now_ist.hour < 15 or (now_ist.hour == 15 and now_ist.minute < 30))
    )

    if is_incomplete and len(weekly) > 35:
        return weekly.iloc[:-1], False
    return weekly, True


def calculate_weekly_atr(weekly: pd.DataFrame, period: int = 14) -> pd.Series:
    """Computes 14-week Average True Range (ATR)."""
    high_low = weekly["High"] - weekly["Low"]
    high_close = (weekly["High"] - weekly["Close"].shift(1)).abs()
    low_close = (weekly["Low"] - weekly["Close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return true_range.rolling(window=period).mean()


def prepare_indicators(weekly: pd.DataFrame, bench_weekly: pd.DataFrame) -> pd.DataFrame:
    """Adds all Weinstein indicators, 20W resistance, ATR stops, and Mansfield RS."""
    w = weekly.copy()
    w["SMA_10W"] = w["Close"].rolling(window=10).mean()
    w["SMA_30W"] = w["Close"].rolling(window=30).mean()
    w["Vol_Avg_10W"] = w["Volume"].rolling(window=10).mean()
    w["ATR_14W"] = calculate_weekly_atr(w, period=14)
    w["Prior_20W_High"] = w["High"].shift(1).rolling(window=20).max()
    w["Swing_Low_8W"] = w["Low"].rolling(window=8).min()

    atr_stop = w["SMA_30W"] - (1.0 * w["ATR_14W"])
    w["Exit_Line"] = np.minimum(atr_stop, w["Swing_Low_8W"])

    rs_raw = (w["Close"] / bench_weekly["Close"]) * 100
    w["Mansfield_RS"] = ((rs_raw / rs_raw.rolling(52).mean()) - 1) * 100
    return w


def evaluate_row_snapshot(
    ticker: str,
    weekly_slice: pd.DataFrame,
    benchmark: str = "^NSEI",
    market_in_stage4: bool = False,
    asset_type: str = "ETF"
) -> dict:
    """Evaluates Weinstein Stage metrics on the final row of a given weekly DataFrame slice."""
    latest = weekly_slice.iloc[-1]
    prev_4w_sma = weekly_slice["SMA_30W"].iloc[-5]

    price = float(latest["Close"])
    sma10 = float(latest["SMA_10W"])
    sma30 = float(latest["SMA_30W"])
    exit_price = float(latest["Exit_Line"])
    res_20w = float(latest["Prior_20W_High"])
    atr_14w = float(latest["ATR_14W"])
    atr_pct = (atr_14w / price) * 100

    sma_slope_pct = ((sma30 - prev_4w_sma) / prev_4w_sma) * 100
    pct_from_sma30 = ((price - sma30) / sma30) * 100
    vol_ratio = float(latest["Volume"] / latest["Vol_Avg_10W"]) if latest["Vol_Avg_10W"] > 0 else 0.0
    rs_val = float(latest["Mansfield_RS"]) if not np.isnan(latest["Mansfield_RS"]) else 0.0
    confirmed_date = weekly_slice.index[-1].strftime("%d-%m-%Y")

    cleared_resistance = price >= (res_20w * 0.98)
    slope_threshold = 0.35
    max_buy_extension = 10.0 if asset_type == "STOCK" else 6.0

    if price > sma30 and sma_slope_pct > slope_threshold:
        if asset_type == "STOCK" and rs_val < 0:
            stage = "Stage 2 (Weak RS Laggard)"
            deploy_pct = 0
            human_summary = (
                f"[{asset_type}] Above rising 30W SMA, but Mansfield RS ({rs_val:.2f}) is negative "
                f"(underperforming {benchmark}). Deploy 0%—allocate capital only to market leaders."
            )
        elif not cleared_resistance:
            stage = "Stage 1B / Early Breakout"
            deploy_pct = 15 if asset_type == "ETF" else 0
            human_summary = (
                f"[{asset_type}] Price ({price:.2f}) is above rising 30W SMA, but hasn't cleared its "
                f"20-week resistance ({res_20w:.2f}). Deploy {deploy_pct}%—wait for a decisive weekly close above {res_20w:.2f}."
            )
        elif pct_from_sma30 <= max_buy_extension:
            stage = "Stage 2A (Buy Zone)"
            if asset_type == "STOCK" and vol_ratio < 1.3:
                deploy_pct = 25
                human_summary = (
                    f"[{asset_type}] Cleared 20W resistance ({res_20w:.2f}) in Stage 2A, but volume ({vol_ratio:.2f}x avg) "
                    f"is light. Deploy a 25% starter tranche; add 25% on a >1.5x volume surge or 10W SMA ({sma10:.2f}) test. ATR Exit < {exit_price:.2f}."
                )
            else:
                deploy_pct = 50 if rs_val >= 0 else 40
                human_summary = (
                    f"[{asset_type}] Prime Stage 2A breakout above {res_20w:.2f} (+{pct_from_sma30:.1f}% above 30W SMA, "
                    f"RS {rs_val:+.2f}). Deploy {deploy_pct}% now; reserve remaining cash for a dip to 10W SMA ({sma10:.2f}). ATR Exit < {exit_price:.2f}."
                )
        else:
            stage = "Stage 2B (Extended)"
            deploy_pct = 15 if asset_type == "STOCK" else 25
            human_summary = (
                f"[{asset_type}] Strong Stage 2 trend, but extended (+{pct_from_sma30:.1f}% above 30W SMA). Deploy a "
                f"{deploy_pct}% starter tranche now and hold {100 - deploy_pct}% in cash for a dip to 10W SMA ({sma10:.2f}). ATR Exit < {exit_price:.2f}."
            )
    elif price < sma30 and sma_slope_pct < -slope_threshold:
        stage = "Stage 4 (Declining)"
        deploy_pct = 0
        human_summary = (
            f"[{asset_type}] Confirmed downtrend ({pct_from_sma30:.1f}% below falling 30W SMA). Deploy 0%—keep capital "
            f"in liquid funds until price reclaims {sma30:.2f} and forms a flat Stage 1 base."
        )
    elif abs(sma_slope_pct) <= slope_threshold and price >= sma30 * 0.97:
        sma_20w_ago = weekly_slice["SMA_30W"].iloc[-21]
        if sma30 > sma_20w_ago:
            stage = "Stage 3 (Topping)"
            deploy_pct = 0
            human_summary = (
                f"[{asset_type}] Momentum stalling near highs as 30W SMA ({sma30:.2f}) flattens. Deploy 0% new capital. "
                f"Exit existing holdings if a Friday close breaks below the ATR Exit floor ({exit_price:.2f})."
            )
        else:
            stage = "Stage 1 (Basing)"
            deploy_pct = 0
            human_summary = (
                f"[{asset_type}] Sideways accumulation base around flat 30W SMA ({sma30:.2f}). Deploy 0% now—watch for "
                f"a high-volume weekly breakout above 20W resistance ({res_20w:.2f})."
            )
    else:
        stage = "Transition / Chop"
        deploy_pct = 0
        human_summary = (
            f"[{asset_type}] Choppy transition around flattening 30W SMA ({sma30:.2f}). Deploy 0% and wait for "
            f"a clear Friday close above 20W resistance ({res_20w:.2f})."
        )

    if deploy_pct > 0 and atr_pct > 4.5:
        deploy_pct = max(10, int(round(deploy_pct * 0.7 / 5) * 5))
        human_summary = f"[HIGH VOLATILITY CAP: Weekly ATR {atr_pct:.1f}% — tranche scaled down] " + human_summary

    if market_in_stage4 and ticker != benchmark and deploy_pct > 0:
        deploy_pct = deploy_pct // 2
        human_summary = f"[BEAR MARKET OVERRIDE: {benchmark} in Stage 4 — tranche cut 50%] " + human_summary

    return {
        "Ticker": ticker,
        "Type": asset_type,
        "Confirmed_Week": confirmed_date,
        "Last_Close": round(price, 2),
        "10W_SMA": round(sma10, 2),
        "30W_SMA": round(sma30, 2),
        "20W_Resistance": round(res_20w, 2),
        "Exit_Alert": round(exit_price, 2),
        "ATR_14W_%": round(atr_pct, 2),
        "Vol_Ratio": round(vol_ratio, 2),
        "Mansfield_RS": round(rs_val, 2),
        "Stage": stage,
        "Deploy_%": deploy_pct,
        "Stage_Streak_Weeks": 1,
        "Transition": "",
        "Human_Summary": human_summary
    }


def analyze_with_backfill(
    ticker: str,
    bench_weekly: pd.DataFrame,
    benchmark: str = "^NSEI",
    asset_type: str = "ETF",
    backfill_weeks: int = 12
) -> tuple[list[dict], pd.DataFrame | None]:
    """
    Downloads 2y history for a ticker, computes indicators, evaluates the last
    `backfill_weeks` Fridays (so stage_history.csv has immediate historical depth),
    and returns the historical snapshots + full weekly DataFrame.
    """
    asset_type = asset_type.upper()
    df = fetch_with_retry(ticker, period="2y")
    if df.empty or len(df) < 160:
        return [{"Ticker": ticker, "Error": "Insufficient historical data."}], None

    weekly, _ = resample_complete_weeks(df)
    common_idx = weekly.index.intersection(bench_weekly.index)
    weekly = weekly.loc[common_idx].copy()
    bench_aligned = bench_weekly.loc[common_idx].copy()

    if len(weekly) < 60:
        return [{"Ticker": ticker, "Error": "Insufficient overlapping weeks."}], None

    weekly_ind = prepare_indicators(weekly, bench_aligned)

    snapshots = []
    start_offset = min(backfill_weeks, len(weekly_ind) - 53)
    for offset in range(start_offset - 1, -1, -1):
        end_idx = len(weekly_ind) - offset
        w_slice = weekly_ind.iloc[:end_idx]
        b_slice = bench_aligned.iloc[:end_idx]

        # Check if benchmark was in Stage 4 during that historical week
        b_close = float(b_slice["Close"].iloc[-1])
        b_sma30 = float(b_slice["SMA_30W"].iloc[-1])
        b_prev4 = float(b_slice["SMA_30W"].iloc[-5])
        b_slope = ((b_sma30 - b_prev4) / b_prev4) * 100
        mkt_stage4 = (b_close < b_sma30) and (b_slope < -0.35)

        snap = evaluate_row_snapshot(
            ticker=ticker,
            weekly_slice=w_slice,
            benchmark=benchmark,
            market_in_stage4=mkt_stage4,
            asset_type=asset_type
        )
        snapshots.append(snap)

    return snapshots, weekly_ind


def sync_history_and_enrich(all_snapshots: list[dict], output_dir: str = "output") -> tuple[pd.DataFrame, list[dict]]:
    """
    Merges newly computed snapshots into output/stage_history.csv, computes
    consecutive week streaks in the current stage, and tags NEW FLIP transitions.
    """
    os.makedirs(output_dir, exist_ok=True)
    history_path = os.path.join(output_dir, "stage_history.csv")
    new_df = pd.DataFrame(all_snapshots)
    new_csv_cols = new_df.drop(columns=["Human_Summary", "Stage_Streak_Weeks", "Transition"], errors="ignore")

    if os.path.exists(history_path):
        old_df = pd.read_csv(history_path)
        combined = pd.concat([old_df, new_csv_cols], ignore_index=True)
    else:
        combined = new_csv_cols

    combined["Date_DT"] = pd.to_datetime(combined["Confirmed_Week"], format="%d-%m-%Y", errors="coerce")
    combined = combined.dropna(subset=["Date_DT"]).sort_values(["Ticker", "Date_DT"])
    combined.drop_duplicates(subset=["Ticker", "Confirmed_Week"], keep="last", inplace=True)
    combined.drop(columns=["Date_DT"]).to_csv(history_path, index=False)

    # Enrich only the latest week's snapshots with Stage Streak & Transition Flip alerts
    latest_snapshots = []
    latest_week_str = new_df["Confirmed_Week"].iloc[-1]
    latest_batch = [s for s in all_snapshots if s["Confirmed_Week"] == latest_week_str]

    for row in latest_batch:
        t = row["Ticker"]
        t_hist = combined[combined["Ticker"] == t].copy()
        t_hist["Date_DT"] = pd.to_datetime(t_hist["Confirmed_Week"], format="%d-%m-%Y")
        t_hist = t_hist.sort_values("Date_DT")

        # Count consecutive weeks in current stage
        stages = t_hist["Stage"].tolist()
        curr_stage = stages[-1]
        streak = 0
        for s in reversed(stages):
            if s == curr_stage:
                streak += 1
            else:
                break
        row["Stage_Streak_Weeks"] = streak

        # Detect week-over-week flip
        if len(stages) >= 2 and stages[-2] != curr_stage:
            row["Transition"] = f"NEW FLIP: {stages[-2]} -> {curr_stage}"
            row["Human_Summary"] = f"[{row['Transition']}] " + row["Human_Summary"]
        latest_snapshots.append(row)

    return combined, latest_snapshots


if __name__ == "__main__":
    benchmark_symbol = "^NSEI"

    # Customize your 8-10 ETFs + 20-30 Liquid Stocks watchlist here
    watchlist = [
        # --- ETFs (8-10 Core & Sector Funds) ---
        {"ticker": "NIFTYBEES.NS",   "type": "ETF"},
        {"ticker": "JUNIORBEES.NS",  "type": "ETF"},
        {"ticker": "MID150BEES.NS",  "type": "ETF"},
        {"ticker": "BANKBEES.NS",    "type": "ETF"},
        {"ticker": "ITBEES.NS",      "type": "ETF"},
        {"ticker": "PHARMABEES.NS",  "type": "ETF"},
        {"ticker": "MON100.NS",      "type": "ETF"},
        {"ticker": "GOLDBEES.NS",    "type": "ETF"},
        # --- High-Liquidity Stocks (20-30 Nifty 50 / Next 50 Leaders) ---
        {"ticker": "RELIANCE.NS",    "type": "STOCK"},
        {"ticker": "TCS.NS",         "type": "STOCK"},
        {"ticker": "HDFCBANK.NS",    "type": "STOCK"},
        {"ticker": "ICICIBANK.NS",   "type": "STOCK"},
        {"ticker": "INFY.NS",        "type": "STOCK"},
        {"ticker": "BHARTIARTL.NS",  "type": "STOCK"},
        {"ticker": "SBIN.NS",        "type": "STOCK"},
        {"ticker": "LT.NS",          "type": "STOCK"},
        {"ticker": "ITC.NS",         "type": "STOCK"},
        {"ticker": "HINDUNILVR.NS",  "type": "STOCK"},
        {"ticker": "AXISBANK.NS",    "type": "STOCK"},
        {"ticker": "KOTAKBANK.NS",   "type": "STOCK"},
        {"ticker": "BAJFINANCE.NS",  "type": "STOCK"},
        {"ticker": "MARUTI.NS",      "type": "STOCK"},
        {"ticker": "M&M.NS",         "type": "STOCK"},
        {"ticker": "SUNPHARMA.NS",   "type": "STOCK"},
        {"ticker": "TITAN.NS",       "type": "STOCK"},
        {"ticker": "NTPC.NS",        "type": "STOCK"},
        {"ticker": "TATAMOTORS.NS",  "type": "STOCK"},
        {"ticker": "TRENT.NS",       "type": "STOCK"},
    ]

    # Step 1: Download & prepare benchmark data once
    bench_raw = fetch_with_retry(benchmark_symbol, period="2y")
    bench_weekly, _ = resample_complete_weeks(bench_raw)
    bench_weekly["SMA_30W"] = bench_weekly["Close"].rolling(window=30).mean()
    bench_snap = evaluate_row_snapshot(
        ticker=benchmark_symbol,
        weekly_slice=prepare_indicators(bench_weekly, bench_weekly),
        benchmark=benchmark_symbol,
        asset_type="ETF"
    )
    bench_status = bench_snap["Stage"]
    print(f"Broad Market ({benchmark_symbol}) Status: {bench_status}\n")

    # Step 2: Scan all tickers + backfill last 12 weeks
    all_snapshots = []
    weekly_cache = {}
    for item in watchlist:
        symbol = item["ticker"]
        print(f"Scanning {symbol} ({item['type']})...")
        snaps, weekly_ind = analyze_with_backfill(
            ticker=symbol,
            bench_weekly=bench_weekly,
            benchmark=benchmark_symbol,
            asset_type=item["type"],
            backfill_weeks=12
        )
        if weekly_ind is not None:
            all_snapshots.extend(snaps)
            weekly_cache[symbol] = weekly_ind

    # Step 3: Sync stage_history.csv & enrich latest week with Stage Streaks & Flips
    full_history_df, latest_results = sync_history_and_enrich(all_snapshots, output_dir="output")

    # Step 4: Generate Master Weekly Dashboard Image (Heatmap + Top Picks)
    dashboard_path = save_master_dashboard(
        history_df=full_history_df,
        current_results=latest_results,
        benchmark_status=bench_status,
        output_dir="output",
        lookback_weeks=12
    )
    print(f"\nSaved Master Weekly Dashboard -> {dashboard_path}")

    # Step 5: Generate Individual Charts (Set to True to generate only for actionable/Stage 2 tickers)
    ONLY_PLOT_ACTIONABLE = False
    for analysis_data in latest_results:
        symbol = analysis_data["Ticker"]
        if ONLY_PLOT_ACTIONABLE and analysis_data["Deploy_%"] == 0 and "Stage 2" not in analysis_data["Stage"]:
            continue
        if symbol in weekly_cache:
            t_hist = full_history_df[full_history_df["Ticker"] == symbol]
            saved_path = save_stage_chart(
                ticker=symbol,
                weekly_df=weekly_cache[symbol],
                analysis=analysis_data,
                ticker_history=t_hist,
                forecast_weeks=8,
                output_dir="output"
            )
            print(f"Saved chart -> {saved_path}")

    print("\n--- Weekly Top Deployment Signals ---")
    summary_df = pd.DataFrame(latest_results)
    actionable_df = summary_df[summary_df["Deploy_%"] > 0].sort_values(
        ["Deploy_%", "Mansfield_RS"], ascending=[False, False]
    )
    display_cols = [
        "Ticker", "Type", "Last_Close", "30W_SMA", "Exit_Alert",
        "Mansfield_RS", "Stage", "Stage_Streak_Weeks", "Deploy_%"
    ]
    if actionable_df.empty:
        print("No tickers meet Stage 2 deployment criteria this week.")
    else:
        print(actionable_df[display_cols].to_string(index=False))

    print(f"\nFull history synced -> output/stage_history.csv ({len(full_history_df)} rows)")