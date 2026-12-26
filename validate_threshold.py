#!/usr/bin/env python3
"""
Validation of the sentiment-momentum rule over 25 large-cap names.

The question: does gating a long position on news sentiment add anything?
The rule is "long when the 3-day sentiment is above a threshold AND price is
above its 50-day average". It is compared with buy-and-hold, with the trend
filter alone, and with two placebo gates that are open whenever there IS
recent news, whatever its tone. The placebos matter because a stretch with no
headlines puts the rule in cash (one headline keeps the gate usable for seven
further sessions): without them, "sentiment adds nothing" and "missing news
costs return" cannot be told apart.

Five set-ups are run (see backtester.TIMINGS):

  as_published         fills at the decision day's close, and the comparison
                       runs past the end of the headline data. The first
                       published table; kept so it can be reproduced.
  same_close_trimmed   the same fills, but every variant is compared only over
                       the sessions the headline data covers for that ticker.
  next_open_all_dates  a headline counts for the first open after its date,
                       and trades fill at that open.
  pre_open_all_dates   sensitivity: a headline counts for the first open after
                       its timestamp, read as UTC.
  next_open            the result to quote: next-open fills, and only
                       headlines dated before April 2023. Later headlines
                       were scored by a different model (see
                       headline_analyzer.SCORER_CHANGE_DATE), so before that
                       date every score comes from the one this project uses.

Two checks on the threshold: it is picked on half the tickers and scored on
the other half (same dates, different names), and it is picked on the earlier
half of the sample and scored on the later half (same names, later dates).

One check on the tone itself: each ticker's tone (positive or not) is slid in
time by a random number of places among the sessions where the gate could be
open at all (those with recent news; for the full rule, those with recent news
and price above trend). A slid copy is in the market exactly as often as the
real gate but no longer lines up with the returns. If the real gate does no
better than the slid copies, the tone of the news carries no timing
information.

    python validate_threshold.py            # uses cached prices when present
    python validate_threshold.py --refresh  # download prices again

Writes results/validation_by_ticker.csv and results/validation_summary.json.
Sharpe is the yardstick, not total return: total return alone rewards being
fully invested through a bull market.
"""

import argparse
import json
import os
import warnings

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import backtester as bt
from headline_analyzer import SCORER_CHANGE_DATE

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PRICE_CACHE = os.path.join(SCRIPT_DIR, "stock_data_cache")    # git-ignored
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")

# Large-cap single names with substantial headline history (>=16k headlines),
# ETFs/commodity trackers removed. Sorted; split deterministically below.
# These are today's large caps, chosen with hindsight: buy-and-hold is
# flattered, and nothing here says how the rule does on names that failed.
UNIVERSE = [
    "AAPL", "AMD", "AMZN", "BA", "BABA", "C", "CVX", "DIS", "GE", "GS",
    "INTC", "JPM", "KO", "META", "MRK", "MSFT", "NVDA", "ORCL", "PFE",
    "T", "TSLA", "V", "WFC", "WMT", "XOM",
]

THRESHOLDS = [-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]

# The first published table was made on the morning of 31 July 2026 in Taipei,
# before that day's New York session: the last prices it can have used are
# those of 30 July.
PUBLISHED_LAST_SESSION = "2026-07-30"

SETUPS = {
    "as_published":        {"timing": "same_close", "trim": False, "price_end": PUBLISHED_LAST_SESSION},
    "same_close_trimmed":  {"timing": "same_close", "trim": True},
    "next_open_all_dates": {"timing": "next_open", "trim": True},
    "pre_open_all_dates":  {"timing": "pre_open", "trim": True},
    "next_open":           {"timing": "next_open", "trim": True, "headlines_before": SCORER_CHANGE_DATE},
}
HEADLINE_SETUP = "next_open"

# The two example headlines' FinBERT scores, for showing what the unified flow's
# old stage 2 did when it used a headline's score as the threshold.
OLD_STAGE_TWO_THRESHOLDS = {"clearly_positive_headline": 0.66, "clearly_negative_headline": -0.80}

VARIANTS = ["buy_and_hold", "trend", "news", "sentiment", "news_and_trend", "sentiment_and_trend"]


# ── Inputs ────────────────────────────────────────────────────────────────

def load_prices(ticker: str, first_headline: pd.Timestamp, refresh: bool = False) -> pd.DataFrame | None:
    """Adjusted open/close, cached on disk so reruns use the same prices."""
    os.makedirs(PRICE_CACHE, exist_ok=True)
    path = os.path.join(PRICE_CACHE, f"{ticker}.parquet")
    if os.path.exists(path) and not refresh:
        return pd.read_parquet(path)
    start = (first_headline.normalize() - pd.Timedelta(days=100)).strftime("%Y-%m-%d")
    prices = bt.download_prices(ticker, start)
    if prices is not None:
        prices.to_parquet(path)
    return prices


def build_frames(tickers, refresh: bool = False) -> tuple[dict, dict]:
    """One frame per ticker and set-up (the slow, I/O part), plus what the
    data covers for each ticker."""
    frames = {name: {} for name in SETUPS}
    coverage = {}
    for t in tickers:
        try:
            headlines = bt.load_headline_scores(t)
            if headlines.empty:
                print(f"  {t}: no headlines — skipped")
                continue
            prices = load_prices(t, pd.to_datetime(headlines["date"]).min(), refresh)
            if prices is None:
                print(f"  {t}: no prices — skipped")
                continue
            stamps = pd.to_datetime(headlines["date"])
            coverage[t] = {"headlines": int(len(headlines)),
                           "first_headline": str(stamps.min().date()),
                           "last_headline": str(stamps.max().date()),
                           "first_price": str(prices.index[0].date()),
                           "headlines_before_first_price": int((stamps < prices.index[0]).sum()),
                           "headlines_from_scorer_change": int((stamps >= SCORER_CHANGE_DATE).sum())}
            for name, cfg in SETUPS.items():
                p = prices.loc[:cfg["price_end"]] if "price_end" in cfg else prices
                h = headlines[stamps < cfg["headlines_before"]] if "headlines_before" in cfg else headlines
                f = bt.build_frame(t, timing=cfg["timing"], trim=cfg["trim"], prices=p, headlines=h)
                if f is not None and f["daily_score"].notna().sum() > 250:
                    frames[name][t] = f
            f = frames[HEADLINE_SETUP].get(t)
            if f is None:
                print(f"  {t}: insufficient data — skipped")
            else:
                print(f"  {t}: {len(f)} sessions {f.index[0].date()} -> {f.index[-1].date()}, "
                      f"{int(f['daily_score'].notna().sum())} with sentiment")
        except Exception as e:
            print(f"  {t}: error ({e}) — skipped")
    return frames, coverage


def ticker_tag_example() -> dict:
    """One measured example of how loosely headlines are tagged to tickers:
    `META` rows dated before Facebook took that ticker (9 June 2022), and how
    many of them mention Facebook at all."""
    took_ticker = "2022-06-09"
    con = duckdb.connect()
    try:
        total, facebook = con.execute(
            """
            SELECT COUNT(*), SUM(CASE WHEN lower(headline) LIKE '%facebook%' THEN 1 ELSE 0 END)
            FROM read_parquet($1)
            WHERE ticker = 'META' AND date >= CAST($2 AS TIMESTAMP) AND date < CAST($3 AS TIMESTAMP)
            """, [bt._headline_source(), bt.EARLIEST_VALID_DATE, took_ticker]).fetchone()
    finally:
        con.close()
    return {"ticker": "META", "before": took_ticker, "headlines": int(total), "mention_facebook": int(facebook or 0)}


# ── Variants ──────────────────────────────────────────────────────────────

def variant_signal(frame: pd.DataFrame, variant: str, threshold: float = bt.SENTIMENT_THRESHOLD) -> np.ndarray:
    """1/0 signal for one variant. "news" is the placebo: there is recent
    news (so the rule is not forced into cash), whatever its tone."""
    trend = frame["close"] > frame["SMA_50"]
    has_news = frame["smooth_sentiment"].notna()
    positive = frame["smooth_sentiment"] > threshold
    return {
        "trend": trend,
        "news": has_news,
        "sentiment": positive,
        "news_and_trend": has_news & trend,
        "sentiment_and_trend": positive & trend,
    }[variant].astype(int).to_numpy()


def run_signal(frame: pd.DataFrame, signal: np.ndarray) -> pd.DataFrame:
    """Backtest an arbitrary 1/0 signal on a frame."""
    df = frame.copy()
    df.attrs["timing"] = frame.attrs.get("timing", bt.DEFAULT_TIMING)
    df["signal"] = np.asarray(signal).astype(int)
    return bt.run_backtest(df)


def run_variant(frame: pd.DataFrame, variant: str, threshold: float = bt.SENTIMENT_THRESHOLD) -> pd.DataFrame:
    return run_signal(frame, variant_signal(frame, variant, threshold))


def sharpe(returns: pd.Series) -> float:
    r = returns.dropna()
    if len(r) < 2 or r.std() == 0:
        return float("nan")
    return float(r.mean() / r.std() * np.sqrt(252))


def variant_rows(setup: str, ticker: str, frame: pd.DataFrame) -> list[dict]:
    """Per-ticker statistics for every variant under one set-up."""
    rows = []
    base = {"setup": setup, "ticker": ticker, "start": str(frame.index[0].date()),
            "end": str(frame.index[-1].date()), "sessions": len(frame)}
    for variant in VARIANTS:
        if variant == "buy_and_hold":
            r = frame["returns"]
            rows.append({**base, "variant": variant, "sharpe_net": sharpe(r), "sharpe_gross": sharpe(r),
                         "total_return": float((1 + r.fillna(0)).prod() - 1), "time_in_market": 1.0})
            continue
        df = run_variant(frame, variant)
        rows.append({**base, "variant": variant,
                     "sharpe_net": sharpe(df["strategy_returns"]),
                     "sharpe_gross": sharpe(df["strategy_returns_gross"]),
                     "total_return": float(df["equity"].iloc[-1] / bt.INITIAL_CAPITAL - 1),
                     "time_in_market": float((df["position"] > 0).mean())})
    return rows


def mean_or_nan(values) -> float:
    values = [v for v in values if v == v]
    return float(np.mean(values)) if values else float("nan")


# ── Threshold checks ──────────────────────────────────────────────────────

def threshold_returns(frames: dict) -> dict:
    """{threshold: {ticker: daily net returns of the rule}} for one set-up."""
    return {th: {t: run_variant(f, "sentiment_and_trend", th)["strategy_returns"]
                 for t, f in frames.items()} for th in THRESHOLDS}


def sweep(returns_by_threshold: dict, tickers, start=None, end=None) -> dict:
    """Mean Sharpe by threshold over the given tickers and date range."""
    return {th: mean_or_nan(sharpe(by_ticker[t].loc[start:end]) for t in tickers)
            for th, by_ticker in returns_by_threshold.items()}


def pick(scores: dict) -> float:
    return max(scores, key=lambda th: scores[th] if scores[th] == scores[th] else -1e9)


def split_date(frames: dict) -> pd.Timestamp:
    """The date with half of all ticker-days on each side."""
    days = np.sort(np.concatenate([f.index.values for f in frames.values()]))
    return pd.Timestamp(days[len(days) // 2])


# ── Does the tone line up with returns? ───────────────────────────────────

def slide_within(values: np.ndarray, eligible: np.ndarray, shift: int) -> np.ndarray:
    """Roll `values` by `shift` places among the eligible sessions only; the
    other sessions keep what they had."""
    out = np.asarray(values).copy()
    where = np.flatnonzero(eligible)
    out[where] = np.roll(out[where], shift)
    return out


def shifted_gate_test(frames: dict, draws: int = 500, seed: int = 0, min_shift: int = 250) -> dict:
    """Compare the real sentiment gate with copies of itself slid in time.

    For each draw, every ticker's tone (sentiment above the threshold or not)
    is rolled by its own random number of places among the sessions where the
    gate could be open: those with recent news for the gate alone, those with
    recent news and price above trend for the full rule. A slid copy therefore
    has its gate open on exactly as many sessions as the real one. Returned, for
    the gate alone and for the full rule: the real mean Sharpe (net and gross),
    the mean and the 5th and 95th percentiles of the slid copies, the share of
    copies that do at least as well as the real gate, and the mean time in the
    market of the real gate and of the copies.
    """
    rng = np.random.default_rng(seed)
    parts = {}
    for t, f in frames.items():
        news, trend = variant_signal(f, "news").astype(bool), variant_signal(f, "trend").astype(bool)
        parts[t] = {"positive": variant_signal(f, "sentiment").astype(bool), "trend": trend,
                    "eligible": {"sentiment": news, "sentiment_and_trend": news & trend}}

    def gate(ticker, kind, shift):
        p = parts[ticker]
        slid = slide_within(p["positive"], p["eligible"][kind], shift) if shift else p["positive"]
        return slid if kind == "sentiment" else slid & p["trend"]

    def random_shift(ticker, kind):
        n = int(parts[ticker]["eligible"][kind].sum())
        low = min(min_shift, n // 4)
        return int(rng.integers(low, n - low)) if n - low > low else 1

    def mean_stats(kind, shifts):
        net, gross, in_market, turnover = [], [], [], []
        for t, f in frames.items():
            df = run_signal(f, gate(t, kind, shifts[t]))
            net.append(sharpe(df["strategy_returns"]))
            gross.append(sharpe(df["strategy_returns_gross"]))
            in_market.append(float(df["signal"].mean()))                       # sessions with the gate open
            turnover.append(float(df["turnover"].sum() / (len(df) / 252)))     # per year
        return mean_or_nan(net), mean_or_nan(gross), mean_or_nan(in_market), mean_or_nan(turnover)

    out = {"draws": draws, "min_shift_sessions": min_shift}
    zero = {t: 0 for t in frames}
    for kind in ("sentiment", "sentiment_and_trend"):
        real = mean_stats(kind, zero)
        slid = np.array([mean_stats(kind, {t: random_shift(t, kind) for t in frames}) for _ in range(draws)])
        out[kind] = {"time_in_market": {"real": real[2], "slid_mean": float(slid[:, 2].mean())},
                     "turnover_per_year": {"real": real[3], "slid_mean": float(slid[:, 3].mean())}}
        for i, label in enumerate(("net", "gross")):
            out[kind][label] = {
                "real": real[i],
                "slid_mean": float(slid[:, i].mean()),
                "slid_p05": float(np.percentile(slid[:, i], 5)),
                "slid_p95": float(np.percentile(slid[:, i], 95)),
                "share_of_slid_at_least_as_good": float((slid[:, i] >= real[i]).mean()),
            }
    return out


def old_stage_two(frames: dict) -> dict:
    """What the unified flow's first stage 2 amounted to: the rule with a
    headline's own score as its threshold. Mean share of sessions in the market."""
    def in_market(threshold):
        return mean_or_nan(float((run_variant(f, "sentiment_and_trend", threshold)["position"] > 0).mean())
                           for f in frames.values())
    out = {name: {"threshold": th, "time_in_market": in_market(th)}
           for name, th in OLD_STAGE_TWO_THRESHOLDS.items()}
    out["trend_filter_alone"] = {"time_in_market": mean_or_nan(
        float((run_variant(f, "trend")["position"] > 0).mean()) for f in frames.values())}
    out["default_threshold"] = {"threshold": bt.SENTIMENT_THRESHOLD, "time_in_market": in_market(bt.SENTIMENT_THRESHOLD)}
    return out


# ── Report ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Validate the sentiment-momentum rule")
    parser.add_argument("--refresh", action="store_true", help="download prices again")
    args = parser.parse_args()

    universe = sorted(UNIVERSE)
    print("Building frames (prices + headline scores)...")
    frames, coverage = build_frames(universe, refresh=args.refresh)

    rows = []
    for setup, by_ticker in frames.items():
        for t, f in by_ticker.items():
            rows.extend(variant_rows(setup, t, f))
    table = pd.DataFrame(rows)

    summary = {"universe": universe, "thresholds": THRESHOLDS,
               "scorer_change_date": str(SCORER_CHANGE_DATE.date()),
               "published_last_session": PUBLISHED_LAST_SESSION,
               "coverage": coverage, "ticker_tag_example": ticker_tag_example(), "setups": {}}
    for setup in SETUPS:
        part = table[table["setup"] == setup]
        net = part.pivot(index="ticker", columns="variant", values="sharpe_net")
        gross = part.pivot(index="ticker", columns="variant", values="sharpe_gross")
        summary["setups"][setup] = {
            "tickers": int(net.shape[0]),
            "mean_sharpe_net": {v: mean_or_nan(net[v]) for v in VARIANTS},
            "mean_sharpe_gross": {v: mean_or_nan(gross[v]) for v in VARIANTS},
            # in how many names does the sentiment gate beat the gate that only asks for news?
            "sentiment_beats_news": int((net["sentiment"] > net["news"]).sum()),
            "sentiment_and_trend_beats_news_and_trend":
                int((net["sentiment_and_trend"] > net["news_and_trend"]).sum()),
            "beats_buy_and_hold": {v: int((net[v] > net["buy_and_hold"]).sum())
                                   for v in VARIANTS if v != "buy_and_hold"},
            "mean_time_in_market": {v: mean_or_nan(part[part["variant"] == v]["time_in_market"])
                                    for v in VARIANTS},
        }

    print("\n── MEAN SHARPE BY SET-UP (net of costs) ──")
    print(f"  {'':22}" + "".join(f"{v:>22}" for v in VARIANTS))
    for setup in SETUPS:
        m = summary["setups"][setup]["mean_sharpe_net"]
        print(f"  {setup:22}" + "".join(f"{m[v]:>+22.3f}" for v in VARIANTS))

    # Threshold picked on half the tickers, scored on the other half
    head = frames[HEADLINE_SETUP]
    names = sorted(head)
    train, test = names[0::2], names[1::2]
    by_threshold = threshold_returns(head)
    train_scores, test_scores = sweep(by_threshold, train), sweep(by_threshold, test)
    train_pick, test_pick = pick(train_scores), pick(test_scores)
    summary["ticker_split"] = {
        "train": train, "test": test,
        "train_scores": {str(k): v for k, v in train_scores.items()},
        "test_scores": {str(k): v for k, v in test_scores.items()},
        "train_pick": train_pick, "test_pick": test_pick,
        "test_sharpe_at_train_pick": test_scores[train_pick],
    }
    print(f"\n── THRESHOLD: picked on {len(train)} tickers, scored on the other {len(test)} ({HEADLINE_SETUP}) ──")
    for th in THRESHOLDS:
        tag = "  <- picked on train" if th == train_pick else ""
        print(f"  thresh {th:+.1f}: train {train_scores[th]:+.3f}   test {test_scores[th]:+.3f}{tag}")

    # Threshold picked on the earlier half of the sample, scored on the later half
    cut = split_date(head)
    early = sweep(by_threshold, names, end=cut - pd.Timedelta(days=1))
    late = sweep(by_threshold, names, start=cut)
    early_pick = pick(early)
    late_buy_hold = mean_or_nan(sharpe(f["returns"].loc[cut:]) for f in head.values())
    late_trend = mean_or_nan(sharpe(run_variant(f, "trend")["strategy_returns"].loc[cut:]) for f in head.values())
    summary["time_split"] = {
        "split_date": str(cut.date()),
        "early_scores": {str(k): v for k, v in early.items()},
        "late_scores": {str(k): v for k, v in late.items()},
        "early_pick": early_pick,
        "late_sharpe_at_early_pick": late[early_pick],
        "late_buy_and_hold": late_buy_hold,
        "late_trend": late_trend,
    }
    print(f"\n── THRESHOLD: picked before {cut.date()}, scored from that date on ({HEADLINE_SETUP}) ──")
    for th in THRESHOLDS:
        tag = "  <- picked on the earlier half" if th == early_pick else ""
        print(f"  thresh {th:+.1f}: earlier {early[th]:+.3f}   later {late[th]:+.3f}{tag}")
    print(f"  later half, for comparison: buy & hold {late_buy_hold:+.3f}, trend only {late_trend:+.3f}")

    # Does the tone line up with returns at all?
    print(f"\n── SLID-IN-TIME COPIES OF THE SENTIMENT GATE ({HEADLINE_SETUP}) ──")
    shifted = shifted_gate_test(head)
    summary["shifted_gate"] = shifted
    for kind, label in (("sentiment", "sentiment gate alone"), ("sentiment_and_trend", "sentiment AND trend")):
        tim, turn = shifted[kind]["time_in_market"], shifted[kind]["turnover_per_year"]
        print(f"  {label}: in the market {tim['real'] * 100:.1f}% of sessions (slid copies {tim['slid_mean'] * 100:.1f}%), "
              f"turnover {turn['real']:.1f}x a year (slid copies {turn['slid_mean']:.1f}x)")
        for cost in ("gross", "net"):
            r = shifted[kind][cost]
            print(f"    {cost:5}: real {r['real']:+.3f}   slid copies {r['slid_mean']:+.3f} "
                  f"(5%..95%: {r['slid_p05']:+.3f}..{r['slid_p95']:+.3f})   "
                  f"{r['share_of_slid_at_least_as_good'] * 100:.0f}% of copies do at least as well")

    summary["old_stage_two"] = old_stage_two(head)

    s = summary["setups"][HEADLINE_SETUP]
    m, g = s["mean_sharpe_net"], s["mean_sharpe_gross"]
    print("\n── VERDICT ──")
    print(f"  The rule (sentiment AND trend): {m['sentiment_and_trend']:+.2f} net, {g['sentiment_and_trend']:+.2f} before costs.")
    print(f"  Trend alone {m['trend']:+.2f}, buy & hold {m['buy_and_hold']:+.2f}. The rule beats buy & hold in "
          f"{s['beats_buy_and_hold']['sentiment_and_trend']} of {s['tickers']} names.")
    print(f"  A gate that only asks for recent news scores {m['news']:+.2f}, so the shortfall is")
    print("  not caused by stretches without headlines.")
    shares = [shifted[kind][cost]["share_of_slid_at_least_as_good"]
              for kind in ("sentiment", "sentiment_and_trend") for cost in ("gross", "net")]
    print(f"  Against copies of itself slid in time, the real gate is matched or beaten by "
          f"{min(shares) * 100:.0f}% to {max(shares) * 100:.0f}% of them,")
    if min(shares) > 0.05:
        print("  depending on the variant: the tone of the news shows no timing information here.")
    else:
        print("  depending on the variant: at most a weak sign that the tone lines up with returns,")
        print("  and nowhere near enough to pay for the gate's trading costs.")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    table.to_csv(os.path.join(RESULTS_DIR, "validation_by_ticker.csv"), index=False, float_format="%.6f")
    with open(os.path.join(RESULTS_DIR, "validation_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nWrote {RESULTS_DIR}/validation_by_ticker.csv and validation_summary.json")


if __name__ == "__main__":
    main()
