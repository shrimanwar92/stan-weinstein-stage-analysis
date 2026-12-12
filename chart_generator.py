from datetime import datetime
from enum import Enum
import os
import textwrap
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from pathlib import Path
import fitz  # PyMuPDF
from datetime import date, datetime, timedelta
import pytz

IST = pytz.timezone("Asia/Kolkata")

class ChartColor(str, Enum):
    # Stage Primary Colors (Badges, Heatmap Cells, Legends)
    STAGE_2A = "#16a34a"        # Emerald Green (Buy Zone)
    STAGE_2B = "#0284c7"        # Sky Blue (Extended)
    STAGE_1B_WEAK = "#6ee7b7"   # Mint Green (Early Breakout / Weak RS)
    STAGE_1_3_CHOP = "#f59e0b"  # Amber (Base / Top / Chop)
    STAGE_4 = "#dc2626"         # Red (Avoid / Exit)
    MISSING_DATA = "#e5e7eb"    # Light Gray

    # Stage Card Soft Backgrounds
    BG_STAGE_2A = "#ecfdf5"
    BG_STAGE_2B = "#f0f9ff"
    BG_STAGE_4 = "#fef2f2"
    BG_NEUTRAL = "#fffbeb"

    # Chart Indicators & UI
    PRICE_CLOSE = "#111827"     # Dark Slate / Near Black
    SMA_10W = "#10b981"         # Teal Green
    SMA_30W = "#2563eb"         # Royal Blue
    RESISTANCE_20W = "#7c3aed"  # Violet
    VOLUME_AVG = "#374151"      # Charcoal
    CARD_BG = "#f8fafc"         # Off-White
    CARD_BORDER = "#cbd5e1"     # Cool Gray


def get_anchor_friday_ist(now_ist: datetime | None = None) -> date:
    """
    Returns Friday's date if today is Friday (at/after 15:30 IST),
    otherwise returns the most recent completed Friday in IST.
    """
    now = now_ist.astimezone(IST) if now_ist else datetime.now(IST)
    today = now.date()

    # weekday(): Monday=0 ... Friday=4, Saturday=5, Sunday=6
    days_since_friday = (today.weekday() - 4) % 7
    last_friday = today - timedelta(days=days_since_friday)

    if today.weekday() == 4:
        market_close = now.replace(hour=15, minute=30, second=0, microsecond=0)
        if now < market_close:
            return today - timedelta(days=7)
        return today

    return last_friday

def build_stage_report_pdf(
    master_image_path: str | Path,
    child_dir: str | Path = "output/child",
    master_dir: str | Path = "output/master",
    report_date_str: str | None = None,
) -> Path:
    """
    Creates a single PDF report in `master_dir` named `STAGE_REPORT_<dd-mm-yyyy>.pdf`
    containing the Master Dashboard first, followed by all individual ticker PNGs
    at full native resolution without quality loss.
    """
    master_img = Path(master_image_path)
    if not master_img.exists():
        raise FileNotFoundError(f"Master dashboard not found: {master_img}")

    if report_date_str is None:
        report_date_str = get_anchor_friday_ist().strftime("%d-%m-%Y")

    out_master_dir = Path(master_dir)
    out_master_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_master_dir / f"STAGE_REPORT_{report_date_str}.pdf"

    child_path = Path(child_dir)
    child_images = (
        sorted(child_path.glob("*.png"), key=lambda p: p.name.lower())
        if child_path.exists()
        else []
    )

    ordered_images = [master_img] + [
        p for p in child_images if p.resolve() != master_img.resolve()
    ]

    doc = fitz.open()
    try:
        for img_file in ordered_images:
            with fitz.open(str(img_file)) as img_doc:
                rect = img_doc[0].rect
                page = doc.new_page(width=rect.width, height=rect.height)
                page.insert_image(rect, filename=str(img_file))

        doc.save(str(pdf_path), deflate=True)
    finally:
        doc.close()

    return pdf_path


def _get_stage_theme(stage: str) -> tuple[str, str]:
    """Returns (primary_color, soft_background_color) for a given stage string."""
    if "Stage 2A" in stage:
        return ChartColor.STAGE_2A, ChartColor.BG_STAGE_2A
    if "Stage 2B" in stage:
        return ChartColor.STAGE_2B, ChartColor.BG_STAGE_2B
    if "Stage 4" in stage:
        return ChartColor.STAGE_4, ChartColor.BG_STAGE_4
    return ChartColor.STAGE_1_3_CHOP, ChartColor.BG_NEUTRAL


def save_stage_chart(
    ticker: str,
    weekly_df: pd.DataFrame,
    analysis: dict,
    ticker_history: pd.DataFrame | None = None,
    forecast_weeks: int = 8,
    output_dir: str = "output",
) -> str:
    """
    Generates an individual ticker chart combining:
    - Human-readable Action Card + Stage Streak counter
    - Historical Stage 2A (Buy) & Stage 4 (Exit) markers from stage_history.csv
    - 10W SMA, 30W SMA, 20W Resistance, ATR Exit Floor, and 8-week trend cone
    """
    child_dir = os.path.join(output_dir, "child")
    os.makedirs(child_dir, exist_ok=True)
    clean_ticker = ticker.replace(".", "_").replace("^", "")
    file_path = os.path.join(child_dir, f"{clean_ticker}.png")

    plot_df = weekly_df.tail(52).copy()

    latest_close = analysis["Last_Close"]
    latest_sma30 = analysis["30W_SMA"]
    latest_sma10 = analysis["10W_SMA"]
    latest_exit = analysis["Exit_Alert"]
    resistance_20w = analysis["20W_Resistance"]
    stage = analysis["Stage"]
    candle_date = analysis["Confirmed_Week"]
    deploy_pct = analysis["Deploy_%"]
    streak_weeks = analysis.get("Stage_Streak_Weeks", 1)
    transition_flag = analysis.get("Transition", "")
    human_summary = analysis["Human_Summary"]

    badge_color, banner_bg = _get_stage_theme(stage)

    # Weekly step for 30W SMA projection
    prev_4w_sma = float(plot_df["SMA_30W"].iloc[-5])
    weekly_sma_step = (latest_sma30 - prev_4w_sma) / 4.0

    # Future dates & projected lines
    last_date = plot_df.index[-1]
    future_dates = pd.date_range(
        start=last_date, periods=forecast_weeks + 1, freq="W-FRI"
    )

    future_sma = [
        latest_sma30 + (weekly_sma_step * i) for i in range(forecast_weeks + 1)
    ]
    atr_offset = max(latest_sma30 - latest_exit, latest_sma30 * 0.02)
    future_exit = [val - atr_offset for val in future_sma]
    avg_spread = (plot_df["Close"].tail(12) - plot_df["SMA_30W"].tail(12)).mean()
    future_upper = [val + max(avg_spread, 0) for val in future_sma]

    # Build figure
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax_banner, ax1, ax2) = plt.subplots(
        3,
        1,
        figsize=(12.5, 9.2),
        gridspec_kw={"height_ratios": [0.95, 3.3, 1.0]},
    )

    # --- Top Human-Readable Action Card ---
    ax_banner.set_axis_off()
    wrapped_text = textwrap.fill(human_summary, width=112)
    flip_tag = f"   |   {transition_flag}" if transition_flag else ""
    card_title = (
        f"DEPLOY {deploy_pct}% NOW   |   {stage.upper()} (WEEK"
        f" {streak_weeks}){flip_tag}"
    )

    ax_banner.text(
        0.01,
        0.50,
        f"{card_title}\n{wrapped_text}",
        transform=ax_banner.transAxes,
        fontsize=9.8,
        verticalalignment="center",
        color=ChartColor.PRICE_CLOSE,
        linespacing=1.45,
        bbox=dict(
            boxstyle="round,pad=0.6",
            facecolor=banner_bg,
            edgecolor=badge_color,
            linewidth=2,
        ),
    )

    # --- Main Price, Historical Signals & Trend Chart ---
    ax1.plot(
        plot_df.index,
        plot_df["Close"],
        label="Weekly Close",
        color=ChartColor.PRICE_CLOSE,
        linewidth=2,
    )
    ax1.plot(
        plot_df.index,
        plot_df["SMA_10W"],
        label="10-Week SMA (Pullback Guide)",
        color=ChartColor.SMA_10W,
        linestyle="-.",
        linewidth=1.4,
    )
    ax1.plot(
        plot_df.index,
        plot_df["SMA_30W"],
        label="30-Week SMA (Core Trend)",
        color=ChartColor.SMA_30W,
        linewidth=2.3,
    )
    ax1.plot(
        plot_df.index,
        plot_df["Exit_Line"],
        label="ATR Trailing Exit Floor",
        color=ChartColor.STAGE_4,
        linestyle=":",
        linewidth=1.6,
    )

    # Horizontal 20-Week Resistance Ceiling
    ax1.axhline(
        y=resistance_20w,
        color=ChartColor.RESISTANCE_20W,
        linestyle="--",
        linewidth=1.2,
        alpha=0.75,
        label=f"20W Resistance ({resistance_20w:.2f})",
    )

    # Overlay Historical Stage Transition Triggers from stage_history.csv
    if ticker_history is not None and not ticker_history.empty:
        hist = ticker_history.copy()
        hist["Date_DT"] = pd.to_datetime(
            hist["Confirmed_Week"], format="%d-%m-%Y", errors="coerce"
        )
        hist = hist.dropna(subset=["Date_DT"]).sort_values("Date_DT")
        hist["Prev_Stage"] = hist["Stage"].shift(1)

        min_plot_date = plot_df.index.min()
        for _, hrow in hist.iterrows():
            dt = hrow["Date_DT"]
            if dt < min_plot_date:
                continue
            curr_s = str(hrow["Stage"])
            prev_s = str(hrow["Prev_Stage"])
            if "Stage 2A" in curr_s and "Stage 2A" not in prev_s:
                ax1.axvline(
                    dt,
                    color=ChartColor.STAGE_2A,
                    linestyle="--",
                    alpha=0.55,
                    linewidth=1.1,
                )
                ax1.text(
                    dt,
                    plot_df["High"].max(),
                    " 2A Buy",
                    color=ChartColor.STAGE_2A,
                    fontsize=7.5,
                    fontweight="bold",
                    va="top",
                )
            elif "Stage 4" in curr_s and "Stage 4" not in prev_s:
                ax1.axvline(
                    dt,
                    color=ChartColor.STAGE_4,
                    linestyle="--",
                    alpha=0.55,
                    linewidth=1.1,
                )
                ax1.text(
                    dt,
                    plot_df["High"].max(),
                    " S4 Exit",
                    color=ChartColor.STAGE_4,
                    fontsize=7.5,
                    fontweight="bold",
                    va="top",
                )

    # Future Projected Trendlines & Cone
    ax1.plot(
        future_dates,
        future_sma,
        label=f"Projected 30W SMA ({forecast_weeks}W)",
        color=ChartColor.SMA_30W,
        linestyle="--",
        alpha=0.85,
    )
    ax1.plot(
        future_dates,
        future_exit,
        label="Projected ATR Exit",
        color=ChartColor.STAGE_4,
        linestyle="--",
        alpha=0.85,
    )
    ax1.fill_between(
        future_dates,
        future_exit,
        future_upper,
        color=badge_color,
        alpha=0.10,
        label="Projected Trend Zone",
    )

    # Annotate Current Close, 10W Pullback Target, and ATR Exit Level
    ax1.scatter([last_date], [latest_close], color=ChartColor.PRICE_CLOSE, zorder=5)
    ax1.annotate(
        (
            f"Close: {latest_close:.2f}\n10W Buy Zone: ~{latest_sma10:.2f}\nATR"
            f" Exit: < {latest_exit:.2f}"
        ),
        xy=(last_date, latest_close),
        xytext=(12, 8),
        textcoords="offset points",
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(
            boxstyle="round,pad=0.35",
            facecolor="white",
            edgecolor=badge_color,
            lw=1.5,
        ),
    )

    ax1.set_title(
        f"{ticker}  |  Confirmed Friday Close: {candle_date}",
        fontsize=12,
        fontweight="bold",
        loc="left",
    )
    ax1.set_ylabel("Price")
    ax1.legend(loc="upper left", fontsize=8, ncol=2)
    ax1.tick_params(labelbottom=False)

    # --- Volume Subplot ---
    vol_colors = [
        ChartColor.STAGE_2A if c >= o else ChartColor.STAGE_4
        for c, o in zip(plot_df["Close"], plot_df["Open"])
    ]
    ax2.bar(
        plot_df.index, plot_df["Volume"], color=vol_colors, width=4, alpha=0.75
    )
    ax2.plot(
        plot_df.index,
        plot_df["Volume"].rolling(10).mean(),
        color=ChartColor.VOLUME_AVG,
        linewidth=1.2,
        label="10W Avg Vol",
    )
    ax2.set_ylabel("Volume")
    ax2.legend(loc="upper left", fontsize=8)

    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    plt.tight_layout()
    plt.savefig(file_path, dpi=150)
    plt.close(fig)

    return file_path


def save_master_dashboard(
    history_df: pd.DataFrame,
    current_results: list[dict],
    benchmark_status: str,
    output_dir: str = "output",
    lookback_weeks: int = 12,
) -> str:
    """
    Generates a single Master Weekly Portfolio Dashboard (MASTER_DASHBOARD_dd-mm-yyyy.png)
    combining:
    1) Left Panel: 12-Week Historical Stage Heatmap across all ETFs & Stocks
    2) Right Panel: Top Actionable Picks ranked by Deploy % and Mansfield RS
    """
    master_dir = os.path.join(output_dir, "master")
    os.makedirs(master_dir, exist_ok=True)
    anchor_friday = get_anchor_friday_ist()
    date_str = anchor_friday.strftime("%d-%m-%Y")
    file_path = os.path.join(master_dir, f"MASTER_DASHBOARD_{date_str}.png")

    df = history_df.copy()
    df["Date_DT"] = pd.to_datetime(
        df["Confirmed_Week"], format="%d-%m-%Y", errors="coerce"
    )
    df = df.dropna(subset=["Date_DT"]).sort_values("Date_DT")

    recent_dates = sorted(df["Date_DT"].unique())[-lookback_weeks:]
    df_recent = df[df["Date_DT"].isin(recent_dates)].copy()

    def stage_to_code(s: str) -> int:
        s = str(s)
        if "Stage 2A" in s:
            return 4
        if "Stage 2B" in s:
            return 3
        if "Stage 1B" in s or "Stage 2 (Weak" in s:
            return 2
        if "Stage 1" in s or "Stage 3" in s or "Transition" in s:
            return 1
        return 0

    df_recent["Stage_Code"] = df_recent["Stage"].apply(stage_to_code)
    pivot_codes = df_recent.pivot(
        index="Ticker", columns="Date_DT", values="Stage_Code"
    )

    curr_df = pd.DataFrame(current_results)
    curr_df["Sort_Rank"] = curr_df["Deploy_%"] * 100 + curr_df["Mansfield_RS"]
    ordered_tickers = curr_df.sort_values(
        ["Type", "Sort_Rank"], ascending=[True, False]
    )["Ticker"].tolist()
    ordered_tickers = [t for t in ordered_tickers if t in pivot_codes.index]
    pivot_codes = pivot_codes.loc[ordered_tickers]

    # Single source of truth for both heatmap cells and legend patches
    stage_palette = {
        4: (ChartColor.STAGE_2A, "Stage 2A (Buy Zone)"),
        3: (ChartColor.STAGE_2B, "Stage 2B (Extended)"),
        2: (ChartColor.STAGE_1B_WEAK, "Early 1B / Weak RS"),
        1: (ChartColor.STAGE_1_3_CHOP, "Stage 1 Base / Stage 3 Top"),
        0: (ChartColor.STAGE_4, "Stage 4 (Avoid / Exit)"),
    }

    n_tickers = len(pivot_codes)
    fig_height = max(9.5, n_tickers * 0.34 + 2.5)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax_heat, ax_picks) = plt.subplots(
        1, 2, figsize=(17, fig_height), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # --- Left Panel: 12-Week Stage Transition Heatmap ---
    n_cols = len(pivot_codes.columns)
    for r_idx, ticker in enumerate(pivot_codes.index):
        for c_idx, dt in enumerate(pivot_codes.columns):
            val = pivot_codes.loc[ticker, dt]
            if pd.isna(val):
                color = ChartColor.MISSING_DATA
            else:
                color = stage_palette.get(int(val), (ChartColor.MISSING_DATA, ""))[0]
            rect = plt.Rectangle(
                (c_idx, r_idx),
                1,
                1,
                facecolor=color,
                edgecolor="white",
                linewidth=1.2,
            )
            ax_heat.add_patch(rect)

    ax_heat.set_xlim(0, n_cols)
    ax_heat.set_ylim(0, n_tickers)
    ax_heat.invert_yaxis()
    ax_heat.set_xticks(np.arange(n_cols) + 0.5)
    ax_heat.set_xticklabels(
        [d.strftime("%d %b") for d in pivot_codes.columns],
        rotation=45,
        ha="right",
        fontsize=8.5,
    )
    ax_heat.set_yticks(np.arange(n_tickers) + 0.5)
    ax_heat.set_yticklabels(pivot_codes.index, fontsize=9, fontweight="bold")
    ax_heat.set_title(
        f"12-Week Stage Evolution Heatmap  |  Market: {benchmark_status}",
        fontsize=12,
        fontweight="bold",
        loc="left",
        pad=12,
    )

    legend_patches = [
        Patch(facecolor=color, label=label)
        for color, label in stage_palette.values()
    ]
    ax_heat.legend(
        handles=legend_patches,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.07),
        ncol=3,
        fontsize=8.5,
    )

    # --- Right Panel: Top Actionable Picks Table ---
    ax_picks.set_axis_off()
    actionable = curr_df[curr_df["Deploy_%"] > 0].sort_values(
        ["Deploy_%", "Mansfield_RS"], ascending=[False, False]
    )
    header_text = f"WEEKLY ACTIONABLE DEPLOYMENT PICKS ({date_str})\n"
    header_text += (
        f"Total Watchlist: {len(curr_df)}  |  Actionable Signals:"
        f" {len(actionable)}\n"
    )
    header_text += "=" * 68 + "\n"

    if actionable.empty:
        body_text = (
            "\nNO FAVORABLE DEPLOYMENT SIGNALS THIS WEEK.\n"
            "Keep new lump-sum cash parked in LIQUIDBEES / overnight funds\n"
            "until tickers break above 20W resistance into Stage 2A."
        )
    else:
        lines = [
            (
                f"{'TICKER':<15} {'TYPE':<6} {'STAGE':<14} {'DEPLOY':<7} {'RS':<7}"
                f" {'EXIT <':<8}"
            ),
            "-" * 68,
        ]
        for _, r in actionable.iterrows():
            short_stage = str(r["Stage"]).split("(")[0].strip()
            flip_star = " *" if r.get("Transition") else ""
            lines.append(
                f"{r['Ticker']:<15} {r['Type']:<6} {short_stage:<14}"
                f" {str(r['Deploy_%']) + '%':<7} {r['Mansfield_RS']:>+6.1f} "
                f" {r['Exit_Alert']:>7.2f}{flip_star}"
            )
        lines.append("-" * 68)
        lines.append("* Indicates a NEW stage transition flip this week.")
        lines.append("\nEXECUTION REMINDER:")
        lines.append(
            "1. Deploy Tranche 1 on Monday (9:30-10:30 AM IST) for Stage 2A."
        )
        lines.append(
            "2. For Stage 2B, deploy starter % and hold rest for 10W SMA dip."
        )
        lines.append(
            "3. Set GTT exit alerts at the 'EXIT <' price (30W SMA - 1x ATR)."
        )
        body_text = "\n".join(lines)

    ax_picks.text(
        0.02,
        0.98,
        header_text + body_text,
        transform=ax_picks.transAxes,
        fontsize=9.5,
        family="monospace",
        verticalalignment="top",
        color=ChartColor.PRICE_CLOSE,
        bbox=dict(
            boxstyle="round,pad=0.8",
            facecolor=ChartColor.CARD_BG,
            edgecolor=ChartColor.CARD_BORDER,
            linewidth=1.5,
        ),
    )

    plt.tight_layout()
    plt.savefig(file_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return file_path