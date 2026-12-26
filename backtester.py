#!/usr/bin/env python3
"""
STARK Strategy Backtester — sentiment-momentum backtest with visual forensics.

Daily sentiment is derived on the fly from the same headline dataset the
analyzer queries (no separate CSV needed). Prices come from yfinance.

Timing (corrected December 2026): the decision for a day is made after that
day's close, from every headline dated before the next session, and is filled
at the next session's OPEN. The first published version filled at the close of
the decision day while using headlines stamped later that same day, including
those released after the close. That version is kept as timing="same_close" so
its numbers can be reproduced; it is not a tradable rule.

The equity curve accounts for transaction costs and volatility-targeted
position sizing.
"""

import os

import numpy as np
import pandas as pd
import duckdb
import yfinance as yf
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from headline_analyzer import INDEX_PATH, PARQUET_PATH, score_headline_live

# --- CONFIGURATION ---
INITIAL_CAPITAL = 1_000_000
TARGET_VOLATILITY = 0.40      # annualized vol target for position sizing
MAX_LEVERAGE = 1.0            # single-ticker backtest: cap at fully invested
TRANSACTION_COST = 0.0015     # 15 bps per side, applied on position changes
# Default 0.0 (positive smoothed sentiment + trend filter). Note: the
# validation study (validate_threshold.py) shows the sentiment gate adds
# no risk-adjusted edge here, and buy-and-hold beats every variant. This
# threshold is a reasonable demonstrator, not a money-maker;
# see the "Validation" section of the README.
SENTIMENT_THRESHOLD = 0.0
SENTIMENT_FFILL_DAYS = 5      # carry sentiment forward over quiet news days

# When a headline counts and when the trade is filled.
#   "next_open"   A headline dated D counts for the first session open after
#                 the end of D. Whatever timezone the stamp is really in, this
#                 can only delay a headline, never use it early. Default.
#   "pre_open"    A headline counts for the first open after its timestamp,
#                 read as UTC; date-only stamps are handled as in "next_open".
#                 A sensitivity check: the earliest a headline could be used.
#   "same_close"  As first published: filled at the close of the headline's
#                 own date, so headlines released after that close are used
#                 before they exist. Kept to reproduce the old numbers.
TIMINGS = ("next_open", "pre_open", "same_close")
DEFAULT_TIMING = "next_open"
NEW_YORK = "America/New_York"
OPEN_MINUTE = 9 * 60 + 30     # 09:30 New York
EARLIEST_VALID_DATE = "1990-01-01"   # older stamps in the index are parse failures


# ── Data loading ──────────────────────────────────────────────────────────

def _headline_source() -> str:
    src = INDEX_PATH if os.path.exists(INDEX_PATH) else PARQUET_PATH
    if not os.path.exists(src):
        raise FileNotFoundError(
            f"No headline data found. Expected {INDEX_PATH} or {PARQUET_PATH}."
        )
    return src


def load_headline_scores(ticker: str) -> pd.DataFrame:
    """Every scored headline for one ticker: its timestamp and its score."""
    con = duckdb.connect()
    try:
        df = con.execute(
            """
            SELECT date, sentiment_score
            FROM read_parquet($1)
            WHERE ticker = $2 AND date >= CAST($3 AS TIMESTAMP)
            ORDER BY date
            """,
            [_headline_source(), ticker.upper(), EARLIEST_VALID_DATE],
        ).fetchdf()
    finally:
        con.close()
    return df


def load_daily_sentiment(ticker: str) -> pd.DataFrame:
    """Per-headline sentiment averaged by the calendar date of the stamp."""
    scores = load_headline_scores(ticker)
    if scores.empty:
        return pd.DataFrame(columns=["date", "daily_score", "articles"])
    day = pd.to_datetime(scores["date"]).dt.normalize()
    grouped = scores.groupby(day)["sentiment_score"]
    return pd.DataFrame({"daily_score": grouped.mean(), "articles": grouped.size()}) \
        .rename_axis("date").reset_index()


def information_day(stamps: pd.Series, sessions: pd.DatetimeIndex, timing: str) -> pd.Series:
    """The session on whose row a headline belongs.

    Row t of a frame holds what is known when the decision for the open of
    session t+1 is made. See TIMINGS for the three rules. Headlines that fall
    before the first session (or, for "same_close", on a non-trading day) get
    NaT and are left out.
    """
    if timing not in TIMINGS:
        raise ValueError(f"timing must be one of {TIMINGS}")
    # one time resolution throughout, whatever the inputs arrived in
    sessions = pd.DatetimeIndex(sessions).as_unit("ns")
    stamps = pd.to_datetime(stamps).dt.as_unit("ns")
    day = stamps.dt.normalize()

    if timing == "same_close":
        return day.where(day.isin(sessions))

    key = day                                    # "next_open": the stamp's own date
    if timing == "pre_open":
        local = stamps.dt.tz_localize("UTC").dt.tz_convert(NEW_YORK)
        local_day = local.dt.tz_localize(None).dt.normalize()
        minute = local.dt.hour * 60 + local.dt.minute
        # known before that day's open -> it belongs with the previous day
        timed = local_day - pd.to_timedelta((minute < OPEN_MINUTE).astype(int), unit="D")
        # A stamp at exactly midnight, in UTC or in New York, is a date with no
        # time: only the day is known, so it waits for the next open.
        key = timed.where(minute > 1, local_day).where(stamps != day, day)

    position = sessions.searchsorted(key.to_numpy(), side="right") - 1
    out = pd.Series(pd.NaT, index=stamps.index, dtype="datetime64[ns]")
    known = position >= 0
    out[known] = sessions[position[known]]
    return out


def daily_sentiment(headlines: pd.DataFrame, sessions: pd.DatetimeIndex, timing: str) -> pd.DataFrame:
    """Mean score and article count per session row, under the given timing."""
    day = information_day(headlines["date"], sessions, timing)
    grouped = headlines.assign(_day=day).dropna(subset=["_day"]).groupby("_day")["sentiment_score"]
    out = pd.DataFrame({"daily_score": grouped.mean(), "articles": grouped.size()})
    return out.reindex(sessions)


def download_prices(ticker: str, start: str, end: str | None = None) -> pd.DataFrame | None:
    """Adjusted daily open and close from yfinance, indexed by session date."""
    prices = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if prices is None or prices.empty:
        return None
    if isinstance(prices.columns, pd.MultiIndex):
        prices = prices.xs(ticker.upper(), axis=1, level=1)
    prices.index = prices.index.tz_localize(None).normalize()
    return prices[["Open", "Close"]].rename(columns={"Open": "open", "Close": "close"})


def build_frame(ticker: str, timing: str = DEFAULT_TIMING, trim: bool = True,
                prices: pd.DataFrame | None = None,
                headlines: pd.DataFrame | None = None,
                end: str | None = None) -> pd.DataFrame | None:
    """Join daily sentiment with prices and compute strategy indicators.

    trim=True keeps only the sessions from the first row that holds a headline
    to the last one, so the strategy and buy-and-hold are compared over the
    same period. A stray headline dated years before the stock was listed does
    not stretch that period: it has no session row and is left out.
    `prices` (open, close by session) and `headlines` (date, sentiment_score)
    can be passed in directly; otherwise they are loaded.
    """
    if timing not in TIMINGS:
        raise ValueError(f"timing must be one of {TIMINGS}")
    if headlines is None:
        headlines = load_headline_scores(ticker)
    if headlines is None or headlines.empty:
        return None
    headlines = headlines.copy()
    headlines["date"] = pd.to_datetime(headlines["date"])
    first_day = headlines["date"].min().normalize()

    if prices is None:
        price_start = (first_day - pd.Timedelta(days=100)).strftime("%Y-%m-%d")
        prices = download_prices(ticker, price_start, end)
    if prices is None or prices.empty:
        return None

    df = prices[["open", "close"]].copy()
    df.index = pd.DatetimeIndex(df.index).as_unit("ns")
    df = df.join(daily_sentiment(headlines, df.index, timing))
    df["daily_score"] = df["daily_score"].ffill(limit=SENTIMENT_FFILL_DAYS)

    df["returns"] = df["close"].pct_change()
    df["overnight"] = df["open"] / df["close"].shift(1) - 1     # previous close -> open
    df["intraday"] = df["close"] / df["open"] - 1               # open -> close
    df["volatility_20d"] = df["returns"].rolling(20).std() * np.sqrt(252)
    df["smooth_sentiment"] = df["daily_score"].rolling(3, min_periods=1).mean()
    df["SMA_50"] = df["close"].rolling(50).mean()

    if trim:
        held = df["articles"].notna().to_numpy()      # rows that hold at least one headline
        if not held.any():
            return None
        rows = np.flatnonzero(held)
        df = df.iloc[rows[0]:rows[-1] + 1]

    df.attrs["timing"] = timing
    return apply_signal(df, SENTIMENT_THRESHOLD)


def apply_signal(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Set the long/cash signal: 1 when smoothed sentiment clears the threshold
    and price is above trend (decided on row t, in place for day t+1)."""
    timing = df.attrs.get("timing", DEFAULT_TIMING)
    df = df.copy()
    df["signal"] = np.where(
        (df["smooth_sentiment"] > threshold) & (df["close"] > df["SMA_50"]),
        1, 0,
    )
    df.attrs["timing"] = timing
    return df


# ── Backtest engine ───────────────────────────────────────────────────────

def run_backtest(df: pd.DataFrame, timing: str | None = None) -> pd.DataFrame:
    """Compute positions, costs, and equity curves.

    The position chosen on row t is in place for day t+1. With the default
    timing it is traded at the open of day t+1: the day's return is the
    previous position's overnight move, then the new position's open-to-close
    move. With timing="same_close" (as first published) the new position
    earns the whole close-to-close move of day t+1.
    """
    timing = timing or df.attrs.get("timing", DEFAULT_TIMING)
    if timing not in TIMINGS:
        raise ValueError(f"timing must be one of {TIMINGS}")
    df = df.copy()

    vol_weight = (TARGET_VOLATILITY / df["volatility_20d"]) \
        .replace([np.inf, -np.inf], 0).fillna(0).clip(upper=MAX_LEVERAGE)

    df["position"] = (df["signal"] * vol_weight).shift(1).fillna(0)
    df["turnover"] = df["position"].diff().abs().fillna(df["position"].abs())

    if timing == "same_close":
        gross = df["position"] * df["returns"]
    else:
        if "overnight" not in df.columns:
            df["overnight"] = df["open"] / df["close"].shift(1) - 1
            df["intraday"] = df["close"] / df["open"] - 1
        before = df["position"].shift(1).fillna(0)
        gross = (1 + before * df["overnight"].fillna(0)) \
            * (1 + df["position"] * df["intraday"].fillna(0)) - 1

    df["strategy_returns_gross"] = gross
    df["strategy_returns"] = gross - df["turnover"] * TRANSACTION_COST

    df["equity"] = INITIAL_CAPITAL * (1 + df["strategy_returns"].fillna(0)).cumprod()
    df["equity_gross"] = INITIAL_CAPITAL * (1 + df["strategy_returns_gross"].fillna(0)).cumprod()
    df["buyhold_equity"] = INITIAL_CAPITAL * (1 + df["returns"].fillna(0)).cumprod()
    df.attrs["timing"] = timing
    return df


def _curve_stats(returns: pd.Series, equity: pd.Series) -> dict:
    returns = returns.dropna()
    n_days = len(returns)
    if n_days == 0:
        return {}
    total = equity.iloc[-1] / INITIAL_CAPITAL - 1
    years = n_days / 252
    cagr = (1 + total) ** (1 / years) - 1 if years > 0 and total > -1 else float("nan")
    vol = returns.std() * np.sqrt(252)
    sharpe = (returns.mean() / returns.std() * np.sqrt(252)) if returns.std() > 0 else float("nan")
    drawdown = equity / equity.cummax() - 1
    return {
        "total_return": total,
        "cagr": cagr,
        "volatility": vol,
        "sharpe": sharpe,
        "max_drawdown": drawdown.min(),
    }


def compute_metrics(df: pd.DataFrame) -> dict:
    strat = _curve_stats(df["strategy_returns"], df["equity"])
    gross = _curve_stats(df["strategy_returns_gross"], df["equity_gross"])
    bench = _curve_stats(df["returns"], df["buyhold_equity"])

    entries = ((df["signal"] == 1) & (df["signal"].shift(1) == 0)).sum()
    exposure = (df["position"] > 0).mean()
    active = df.loc[df["position"] > 0, "strategy_returns"].dropna()
    win_rate = (active > 0).mean() if len(active) else float("nan")

    return {
        "strategy": strat,
        "strategy_gross": gross,      # before transaction costs
        "buyhold": bench,
        "n_trades": int(entries),
        "exposure": exposure,
        "daily_win_rate": win_rate,
    }


def print_metrics(ticker: str, m: dict):
    def pct(x):
        return f"{x * 100:+.2f}%" if x == x else "—"  # NaN-safe

    s, b = m["strategy"], m["buyhold"]
    print(f"\n  ── BACKTEST RESULTS: {ticker} ──")
    print(f"  {'':22}{'STRATEGY':>12}{'BUY & HOLD':>14}")
    print(f"  {'Total Return':22}{pct(s.get('total_return', float('nan'))):>12}{pct(b.get('total_return', float('nan'))):>14}")
    print(f"  {'CAGR':22}{pct(s.get('cagr', float('nan'))):>12}{pct(b.get('cagr', float('nan'))):>14}")
    print(f"  {'Annualized Vol':22}{pct(s.get('volatility', float('nan'))):>12}{pct(b.get('volatility', float('nan'))):>14}")
    print(f"  {'Sharpe':22}{s.get('sharpe', float('nan')):>12.2f}{b.get('sharpe', float('nan')):>14.2f}")
    g = m.get("strategy_gross", {})
    if g:
        print(f"  {'Sharpe before costs':22}{g.get('sharpe', float('nan')):>12.2f}")
    print(f"  {'Max Drawdown':22}{pct(s.get('max_drawdown', float('nan'))):>12}{pct(b.get('max_drawdown', float('nan'))):>14}")
    print(f"  {'Trades':22}{m['n_trades']:>12}")
    print(f"  {'Time in Market':22}{pct(m['exposure'])[1:]:>12}")
    if m["daily_win_rate"] == m["daily_win_rate"]:
        print(f"  {'Daily Win Rate':22}{pct(m['daily_win_rate'])[1:]:>12}")
    print()


# ── FinBERT Headline Overlay ──────────────────────────────────────────────

def analyze_headline_overlay(ticker, ticker_df, headline):
    """Score headline with FinBERT and find signal zones where sentiment aligns.

    Forward returns are measured from zone ENTRY days only, so overlapping
    days inside a zone don't inflate the sample, and from the open of the
    session after the entry day, the first price a trade could get.
    Returns (finbert_score, signal_zones_df, summary_dict) or (None, None, None).
    """
    finbert_score = score_headline_live(headline)
    if finbert_score is None:
        print("  FinBERT scoring failed.")
        return None, None, None

    subset = ticker_df.copy()
    subset["headline_signal"] = np.where(
        (subset["smooth_sentiment"] >= finbert_score) & (subset["close"] > subset["SMA_50"]),
        1, 0,
    )
    signal_zones = subset[subset["headline_signal"] == 1]

    # Zone entries: first day of each contiguous signal run
    entries = subset[
        (subset["headline_signal"] == 1)
        & (subset["headline_signal"].shift(1, fill_value=0) == 0)
    ]

    fwd_returns = []
    for idx in entries.index:
        loc = subset.index.get_loc(idx) + 1          # the session after the entry day
        for offset in [1, 5, 10]:
            target = loc + offset - 1                # close of the offset-th session held
            if target < len(subset):
                base = subset["open"].iloc[loc]
                ret = (subset["close"].iloc[target] - base) / base * 100
                fwd_returns.append({"offset": offset, "return": ret})

    summary = {
        "finbert_score": finbert_score,
        "num_signals": len(entries),
        "avg_1d": None,
        "avg_5d": None,
        "avg_10d": None,
    }
    for offset, label in [(1, "avg_1d"), (5, "avg_5d"), (10, "avg_10d")]:
        vals = [r["return"] for r in fwd_returns if r["offset"] == offset]
        if vals:
            summary[label] = sum(vals) / len(vals)

    return finbert_score, signal_zones, summary


def print_signal_summary(summary):
    print(f"\n  ── FINBERT HEADLINE OVERLAY ──")
    print(f"  FinBERT Score:    {summary['finbert_score']:+.4f}")
    print(f"  Signal Entries:  {summary['num_signals']}")

    for label, key in [("Avg 1D Return", "avg_1d"), ("Avg 5D Return", "avg_5d"), ("Avg 10D Return", "avg_10d")]:
        val = summary[key]
        if val is not None:
            print(f"  {label}:  {val:+.2f}%")
        else:
            print(f"  {label}:  —")
    print()


# ── Plotting ──────────────────────────────────────────────────────────────

def plot_ticker_forensics(ticker, df, headline_overlay=None, threshold=SENTIMENT_THRESHOLD):
    subset = df.copy()

    finbert_score, signal_zones, summary = None, None, None
    if headline_overlay:
        finbert_score, signal_zones, summary = analyze_headline_overlay(
            ticker, subset, headline_overlay
        )
        if summary:
            print_signal_summary(summary)

    # Trades at execution day: position moves off/onto zero
    pos_active = (subset["position"] > 0).astype(int)
    trade_action = pos_active.diff().fillna(pos_active.iloc[0] if len(pos_active) else 0)
    buys = subset[trade_action == 1]
    sells = subset[trade_action == -1]
    # filled at the open, unless this frame reproduces the published close fills
    fill = "close" if subset.attrs.get("timing") == "same_close" else "open"

    fig, (ax1, ax_eq, ax2) = plt.subplots(
        3, 1, figsize=(14, 12),
        gridspec_kw={"height_ratios": [3, 2, 1]}, sharex=True,
    )

    # --- TOP PANEL: PRICE & TRADES ---
    ax1.plot(subset.index, subset["close"], label="Price", color="black", alpha=0.6, linewidth=1)
    ax1.plot(subset.index, subset["SMA_50"], label="50-Day Trend", color="blue", linestyle="--", alpha=0.4)

    # Shade signal zones from headline overlay
    if signal_zones is not None and not signal_zones.empty:
        in_zone = False
        zone_start = None
        first_zone = True
        for ts, row in subset.iterrows():
            if ts in signal_zones.index:
                if not in_zone:
                    zone_start = ts
                    in_zone = True
            else:
                if in_zone:
                    ax1.axvspan(zone_start, ts, alpha=0.15, color="#00E5FF",
                                label="FinBERT Signal Zone" if first_zone else "_")
                    first_zone = False
                    in_zone = False
        if in_zone:
            ax1.axvspan(zone_start, subset.index[-1], alpha=0.15, color="#00E5FF",
                        label="FinBERT Signal Zone" if first_zone else "_")

    cmap = plt.cm.RdYlGn
    norm = Normalize(vmin=-1, vmax=1)

    if not buys.empty:
        ax1.scatter(
            buys.index, buys[fill],
            c=buys["smooth_sentiment"].fillna(0), cmap=cmap, norm=norm,
            marker="^", s=150, edgecolors="black", zorder=5, label=f"Buy (next-day {fill})",
        )
    if not sells.empty:
        ax1.scatter(
            sells.index, sells[fill],
            c=sells["smooth_sentiment"].fillna(0), cmap=cmap, norm=norm,
            marker="v", s=150, edgecolors="black", zorder=5, label="Sell/Exit",
        )

    ax1.set_title(f"{ticker}: Trade Execution vs. Sentiment Score", fontsize=14, fontweight="bold")
    ax1.set_ylabel("Stock Price ($)")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    cbar_ax = fig.add_axes([0.92, 0.55, 0.02, 0.3])
    cb = plt.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cbar_ax)
    cb.set_label("Sentiment Score (-1 to +1)")

    # --- MIDDLE PANEL: EQUITY CURVE ---
    ax_eq.plot(subset.index, subset["equity"], label="Strategy", color="#008855", linewidth=1.5)
    ax_eq.plot(subset.index, subset["buyhold_equity"], label="Buy & Hold", color="gray", alpha=0.7, linewidth=1)
    ax_eq.axhline(y=INITIAL_CAPITAL, color="gray", linewidth=0.5, linestyle=":")
    ax_eq.set_yscale("log")
    ax_eq.set_ylabel("Equity ($, log)")
    ax_eq.legend(loc="upper left")
    ax_eq.grid(True, alpha=0.3)

    # --- BOTTOM PANEL: SENTIMENT INDICATOR ---
    ax2.plot(subset.index, subset["smooth_sentiment"], color="purple", label="3-Day Sentiment", linewidth=1.5)
    ax2.axhline(y=threshold, color="green", linestyle=":", label=f"Buy Threshold ({threshold:+.3f})")
    ax2.axhline(y=0, color="gray", linewidth=0.5)

    if finbert_score is not None:
        ax2.axhline(y=finbert_score, color="#00E5FF", linewidth=2, linestyle="--",
                    label=f"FinBERT Score ({finbert_score:+.3f})")

    smooth = subset["smooth_sentiment"].fillna(0)
    ax2.fill_between(subset.index, smooth, 0, where=(smooth > 0), color="green", alpha=0.1)
    ax2.fill_between(subset.index, smooth, 0, where=(smooth < 0), color="red", alpha=0.1)

    ax2.set_ylabel("Sentiment")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    plt.show()


# ── Main loop ─────────────────────────────────────────────────────────────

def backtest_ticker(ticker: str, headline_overlay=None, show_plot=True):
    """Full pipeline for one ticker. Returns (df, metrics) or (None, None)."""
    print(f"Loading sentiment + prices for {ticker}...")
    df = build_frame(ticker)
    if df is None or df["daily_score"].notna().sum() == 0:
        print(f"No data found for {ticker}")
        return None, None

    df = run_backtest(df)
    metrics = compute_metrics(df)
    print_metrics(ticker, metrics)

    if show_plot:
        plot_ticker_forensics(ticker, df, headline_overlay=headline_overlay)
    return df, metrics


def main():
    print("--- STARK SENTIMENT-MOMENTUM BACKTESTER ---")
    print("Decided after the close, filled at the next open; costs and vol-targeted sizing included.")
    print("Type a ticker to backtest it (e.g., 'NVDA', 'TSLA', 'AAPL').")
    print("Type 'exit' to quit.")

    while True:
        user_input = input("\nEnter Ticker: ").upper().strip()
        if user_input in ["EXIT", "QUIT", ""]:
            break
        try:
            df, metrics = backtest_ticker(user_input)
            if df is None:
                continue

            headline = input("Headline overlay (or enter to skip): ").strip()
            if headline:
                plot_ticker_forensics(user_input, df, headline_overlay=headline)
        except Exception as e:
            print(f"Error backtesting {user_input}: {e}")


if __name__ == "__main__":
    main()
