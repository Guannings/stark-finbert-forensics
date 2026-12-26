#!/usr/bin/env python3
"""
Headline Sentiment Analyzer — Dataset-Powered
Type a news headline + ticker → see how FinBERT scores it, which past headlines
for that ticker resemble it, and what the stock did after them.
"""

import sys
import os
import re
import argparse
from datetime import datetime, timedelta

import numpy as np
import duckdb
import pandas as pd
import yfinance as yf
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich import box

# ── Styling ──────────────────────────────────────────────────────────────────
NEON_GREEN = "#00FF87"
NEON_RED = "#FF4455"
NEON_CYAN = "#00E5FF"
NEON_YELLOW = "#FFD700"
DIM_TEXT = "#666666"
TEXT_COLOR = "#E0E0E0"

console = Console()

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_data_dir() -> str:
    """Data directory priority: $STARK_DATA_DIR > .stark_data_dir file > repo dir.

    The parquet files are multi-GB and live outside the repo; point to them with
    either the STARK_DATA_DIR environment variable or a .stark_data_dir file
    (gitignored) containing the path.
    """
    env = os.environ.get("STARK_DATA_DIR")
    if env:
        path = os.path.expanduser(env)
        if os.path.isdir(path):
            return path
    marker = os.path.join(SCRIPT_DIR, ".stark_data_dir")
    if os.path.exists(marker):
        with open(marker) as f:
            path = os.path.expanduser(f.read().strip())
        if os.path.isdir(path):
            return path
    return SCRIPT_DIR


DATA_DIR = _resolve_data_dir()
PARQUET_PATH = os.path.join(DATA_DIR, "STARK_SCORED_FIXED.parquet")
INDEX_PATH = os.path.join(DATA_DIR, "headline_index.parquet")

# The stored scores come from two models. One batch of the scored file, the
# rows whose source_file is OTHER_MODEL_SOURCE, was scored with
# yiyanghkust/finbert-tone, which calls most news headlines neutral (a score
# near zero) and is far more extreme on the rest. Every other row was scored
# with ProsusAI/finbert, the model used for live scoring here. The two are not
# on the same scale. That batch's own headlines start in April 2023, so from
# SCORER_CHANGE_DATE on most stored scores come from the other model. It also
# holds copies of some 2009 to 2020 headlines, and the index averages the
# copies of a headline, so a few earlier scores are a mix of the two. See
# "Known weaknesses" in the README; model_probe.py --stored measures all of it.
OTHER_MODEL_SOURCE = "sentiment_scores_2026.csv"
SCORER_CHANGE_DATE = pd.Timestamp("2023-04-01")

# ── FinBERT lazy singleton ───────────────────────────────────────────────────
_finbert_cache = {}


def get_finbert():
    """Lazy-load FinBERT model (singleton). Imports torch/transformers on first call."""
    if "model" not in _finbert_cache:
        import torch
        from transformers import BertTokenizer, BertForSequenceClassification

        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")

        tokenizer = BertTokenizer.from_pretrained("ProsusAI/finbert")
        model = BertForSequenceClassification.from_pretrained("ProsusAI/finbert")
        model.to(device)
        model.eval()
        _finbert_cache["tokenizer"] = tokenizer
        _finbert_cache["model"] = model
        _finbert_cache["device"] = device

    return _finbert_cache["tokenizer"], _finbert_cache["model"], _finbert_cache["device"]


def score_headline_live(headline: str) -> float | None:
    """Score a single headline with FinBERT. Returns float in [-1, 1] or None on error."""
    try:
        import torch

        tokenizer, model, device = get_finbert()
        inputs = tokenizer(
            [headline], return_tensors="pt", padding=True, truncation=True, max_length=64
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            score = (probs[0, 0] - probs[0, 1]).item()
        return score
    except Exception:
        return None


STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "shall", "can", "need", "must",
    "it", "its", "this", "that", "these", "those", "i", "we", "you", "he",
    "she", "they", "me", "him", "her", "us", "them", "my", "your", "his",
    "our", "their", "what", "which", "who", "whom", "where", "when", "how",
    "not", "no", "nor", "as", "if", "then", "than", "too", "very", "just",
    "about", "above", "after", "again", "all", "also", "am", "any", "because",
    "before", "between", "both", "each", "few", "more", "most", "other",
    "over", "own", "same", "so", "some", "such", "up", "down", "out", "off",
    "into", "through", "during", "here", "there", "only", "once", "s", "t",
    "says", "said", "new", "vs", "per", "via",
}


def extract_keywords(headline: str) -> list[str]:
    """Lowercase, strip non-alpha, remove stopwords, dedupe preserving order."""
    tokens = re.findall(r"[a-z0-9]+", headline.lower())
    seen = set()
    keywords = []
    for t in tokens:
        if t not in STOPWORDS and t not in seen and len(t) > 1:
            seen.add(t)
            keywords.append(t)
    return keywords


_data_end_cache = {}


def data_end_date(ticker: str | None = None) -> datetime | None:
    """Date of the newest headline for a ticker, or in the whole dataset when
    no ticker is given (None if there is no data)."""
    key = ticker.upper() if ticker else None
    if key not in _data_end_cache:
        value = None
        src = INDEX_PATH if os.path.exists(INDEX_PATH) else PARQUET_PATH
        if os.path.exists(src):
            con = duckdb.connect()
            try:
                if key:
                    value = con.execute("SELECT MAX(date) FROM read_parquet($1) WHERE ticker = $2",
                                        [src, key]).fetchone()[0]
                else:
                    value = con.execute("SELECT MAX(date) FROM read_parquet($1)", [src]).fetchone()[0]
            except Exception:
                value = None
            finally:
                con.close()
        _data_end_cache[key] = pd.Timestamp(value).to_pydatetime() if value is not None else None
    return _data_end_cache[key]


def parse_time_window(window: str | None, since: str | None, until: str | None,
                      now: datetime | None = None,
                      ticker: str | None = None) -> tuple[datetime | None, datetime | None]:
    """Convert --window / --since / --until into (date_from, date_to) datetimes.

    A window such as "1y" is counted back from the newest headline for the
    ticker (or in the dataset, if no ticker is given), not from today. The data
    stops at a fixed date, and for many tickers well before that, so a window
    measured from today would come back empty.
    """
    date_from, date_to = None, None

    if since:
        date_from = datetime.strptime(since, "%Y-%m-%d")
    if until:
        date_to = datetime.strptime(until, "%Y-%m-%d")

    if window:
        now = now or data_end_date(ticker) or data_end_date() or datetime.now()
        mapping = {"1w": 7, "1m": 30, "3m": 90, "6m": 180, "1y": 365}
        days = mapping.get(window.lower())
        if days:
            date_from = now - timedelta(days=days)
            if date_to is None:
                date_to = now

    return date_from, date_to


def _query_indexed(ticker: str, keywords: list[str], top_n: int,
                   date_from: datetime | None = None, date_to: datetime | None = None) -> pd.DataFrame:
    """Query deduped parquet index (sorted by ticker for fast row-group pruning)."""
    con = duckdb.connect()

    date_clauses = ""
    params = [INDEX_PATH, ticker.upper(), keywords]
    if date_from is not None:
        params.append(date_from.strftime("%Y-%m-%d"))
        date_clauses += f" AND date >= ${len(params)}"
    if date_to is not None:
        params.append(date_to.strftime("%Y-%m-%d"))
        date_clauses += f" AND date <= ${len(params)}"
    params.append(top_n)

    query = f"""
    WITH ticker_rows AS (
        SELECT
            headline,
            date,
            sentiment_score,
            regexp_split_to_array(lower(headline), '[^a-z0-9]+') AS words
        FROM read_parquet($1)
        WHERE ticker = $2{date_clauses}
    ),
    scored AS (
        SELECT
            headline,
            date,
            sentiment_score,
            len(list_intersect(words, $3)) AS shared_count,
            CASE
                WHEN len(list_distinct(list_concat(words, $3))) = 0 THEN 0
                ELSE len(list_intersect(words, $3))::DOUBLE
                     / len(list_distinct(list_concat(words, $3)))::DOUBLE
            END AS jaccard
        FROM ticker_rows
        WHERE len(list_intersect(words, $3)) >= 2
    )
    SELECT headline, date, sentiment_score, shared_count, jaccard
    FROM scored
    ORDER BY shared_count DESC, jaccard DESC
    LIMIT ${len(params)}
    """

    try:
        df = con.execute(query, params).fetchdf()
    except Exception as e:
        console.print(f"[{NEON_RED}]DuckDB error: {e}[/]")
        return pd.DataFrame()
    finally:
        con.close()

    return df


def _query_parquet(ticker: str, keywords: list[str], top_n: int,
                   date_from: datetime | None = None, date_to: datetime | None = None) -> pd.DataFrame:
    """Fallback: query raw parquet (slow, high memory)."""
    con = duckdb.connect()
    con.execute("SET memory_limit='12GB'")
    con.execute("SET preserve_insertion_order=false")
    con.execute("SET threads=4")

    date_clauses = ""
    params = [PARQUET_PATH, ticker.upper(), keywords]
    if date_from is not None:
        params.append(date_from.strftime("%Y-%m-%d"))
        date_clauses += f" AND date >= ${len(params)}"
    if date_to is not None:
        params.append(date_to.strftime("%Y-%m-%d"))
        date_clauses += f" AND date <= ${len(params)}"
    params.append(top_n)

    query = f"""
    WITH input_words AS (
        SELECT $3 AS kw
    ),
    ticker_headlines AS (
        SELECT
            date,
            headline,
            sentiment_score,
            regexp_split_to_array(lower(headline), '[^a-z0-9]+') AS words
        FROM read_parquet($1)
        WHERE ticker = $2{date_clauses}
    ),
    deduped AS (
        SELECT
            headline,
            MIN(date) AS first_date,
            AVG(sentiment_score) AS avg_score,
            words
        FROM ticker_headlines
        GROUP BY headline, words
    ),
    scored AS (
        SELECT
            d.headline,
            d.first_date AS date,
            d.avg_score AS sentiment_score,
            len(list_intersect(d.words, i.kw)) AS shared_count,
            CASE
                WHEN len(list_distinct(list_concat(d.words, i.kw))) = 0 THEN 0
                ELSE len(list_intersect(d.words, i.kw))::DOUBLE
                     / len(list_distinct(list_concat(d.words, i.kw)))::DOUBLE
            END AS jaccard
        FROM deduped d, input_words i
        WHERE len(list_intersect(d.words, i.kw)) >= 2
    )
    SELECT headline, date, sentiment_score, shared_count, jaccard
    FROM scored
    ORDER BY shared_count DESC, jaccard DESC
    LIMIT ${len(params)}
    """

    try:
        df = con.execute(query, params).fetchdf()
    except Exception as e:
        console.print(f"[{NEON_RED}]DuckDB error: {e}[/]")
        return pd.DataFrame()
    finally:
        con.close()

    return df


def find_similar_headlines(ticker: str, keywords: list[str], top_n: int = 20,
                           date_from: datetime | None = None, date_to: datetime | None = None,
                           headline: str | None = None, method: str = "auto") -> pd.DataFrame:
    """Find historical headlines similar to the input.

    method="auto" uses embedding-based semantic search when a raw headline is
    provided (falling back to lexical on any failure); "lexical" forces the
    DuckDB word-overlap query with jaccard tiebreaker; "semantic" requires
    embeddings and raises if unavailable.
    """
    if method != "lexical" and headline:
        try:
            import semantic_search
            return semantic_search.semantic_search(
                ticker, headline, top_n=top_n, date_from=date_from, date_to=date_to
            )
        except Exception as e:
            if method == "semantic":
                raise
            console.print(f"[{NEON_YELLOW}]Semantic search unavailable ({e}) — using keyword search.[/]")

    if not keywords:
        return pd.DataFrame()

    if os.path.exists(INDEX_PATH):
        df = _query_indexed(ticker, keywords, top_n, date_from, date_to)
    else:
        console.print(f"[{NEON_YELLOW}]Index not found — falling back to raw parquet (slow). "
                       f"Run 'python build_index.py' to build it.[/]")
        df = _query_parquet(ticker, keywords, top_n, date_from, date_to)

    if not df.empty:
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()

    return df


HORIZONS = (("1d", 1), ("5d", 5), ("10d", 10))
BASELINE_SESSIONS = 250      # "usual move": the stock's average over the year before a headline
MAX_ENTRY_GAP_DAYS = 7       # a headline with no session within a week has no price to go with it


def forward_returns_from_prices(prices: pd.DataFrame, dates: pd.Series) -> dict:
    """Forward returns, in percent, for each headline date from open/close prices.

    A headline dated D is taken to be tradable at the open of the first session
    after D, the same rule the backtester uses, so nothing here is earned
    before the headline existed. The k-session return runs from that open to
    the close k sessions on. A headline with no session in the week after it
    (dated before the stock was listed, say) is left out.

    Each row also carries "<horizon>_base": the stock's average return over the
    same horizon for entries in the 250 sessions before this one. A stock that
    rises most weeks shows positive returns after almost any headline; the
    baseline is what makes the follow-through comparable.
    """
    open_, close = prices["Open"].sort_index(), prices["Close"].sort_index()
    forward, usual = {}, {}
    for label, k in HORIZONS:
        forward[label] = (close.shift(-(k - 1)) / open_ - 1) * 100
        # windows that had finished before the entry session
        usual[label] = forward[label].shift(k).rolling(BASELINE_SESSIONS, min_periods=60).mean()

    returns = {}
    for d in dates:
        d_norm = pd.Timestamp(d).normalize()
        later = close.index[close.index > d_norm]          # first session after the headline's date
        if len(later) == 0:
            continue
        entry = later[0]
        if (entry - d_norm).days > MAX_ENTRY_GAP_DAYS:
            continue
        row = {}
        for label, _ in HORIZONS:
            value, base = forward[label].loc[entry], usual[label].loc[entry]
            row[label] = float(value) if pd.notna(value) else None
            row[label + "_base"] = float(base) if pd.notna(base) else None
        returns[d_norm] = row
    return returns


def compute_forward_returns(ticker: str, dates: pd.Series) -> dict:
    """Single yfinance bulk download, then forward returns per headline date
    (see forward_returns_from_prices)."""
    if dates.empty:
        return {}

    min_date = dates.min() - timedelta(days=400)     # a year of history for the baseline
    max_date = dates.max() + timedelta(days=25)
    today = datetime.now()
    if max_date > today:
        max_date = today

    try:
        prices = yf.download(
            ticker.upper(),
            start=min_date.strftime("%Y-%m-%d"),
            end=max_date.strftime("%Y-%m-%d"),
            progress=False,
            auto_adjust=True,
        )
    except Exception:
        return {}

    if prices is None or prices.empty:
        return {}

    if isinstance(prices.columns, pd.MultiIndex):
        prices = prices.xs(ticker.upper(), axis=1, level=1)

    prices.index = prices.index.tz_localize(None).normalize()
    return forward_returns_from_prices(prices, dates)


def compute_verdict(matches: pd.DataFrame, returns: dict,
                    recency_half_life_days: int = 180) -> dict:
    """Sentiment distribution + price outcomes → verdict dict.

    The price leg uses the follow-through after the matched headlines MINUS
    the stock's usual move over the same horizon (excess_*), so a stock that
    simply trends up does not read as bullish after every headline. avg_* are
    the raw averages. "confidence" is the size of the composite score,
    discounted for thin samples; it is a strength reading, not a probability.
    """
    result = {
        "verdict": "NEUTRAL",
        "confidence": 0,
        "avg_sentiment": 0.0,
        "pct_bullish": 0.0,
        "pct_bearish": 0.0,
        "avg_1d": None,
        "avg_5d": None,
        "avg_10d": None,
        "excess_1d": None,
        "excess_5d": None,
        "excess_10d": None,
        "effective_matches": 0.0,
        "distinct_dates": 0,
        "recency_weighted": False,
    }

    if matches.empty:
        return result

    scores = matches["sentiment_score"]

    # Recency weighting via exponential decay
    weight_by_date = {}
    weights = np.ones(len(matches))
    if "date" in matches.columns and matches["date"].notna().any():
        now = pd.Timestamp.now().normalize()
        match_dates = pd.to_datetime(matches["date"])
        days_ago = (now - match_dates).dt.total_seconds() / 86400
        days_ago = days_ago.clip(lower=0).values
        decay = np.log(2) / recency_half_life_days
        weights = np.exp(-decay * days_ago)
        result["avg_sentiment"] = float(np.average(scores.values, weights=weights))
        result["recency_weighted"] = True
        for d, w in zip(match_dates.dt.normalize(), weights):
            weight_by_date[d] = max(weight_by_date.get(d, 0.0), w)
    else:
        result["avg_sentiment"] = scores.mean()
    result["pct_bullish"] = (scores > 0.1).mean() * 100
    result["pct_bearish"] = (scores < -0.1).mean() * 100
    # How many separate events the weighted averages really rest on. Several
    # matches are often the same story on the same day, and with a 180-day
    # half-life events spread over years can count for two or three.
    per_event = np.array(list(weight_by_date.values())) if weight_by_date else weights
    result["distinct_dates"] = len(per_event)
    result["effective_matches"] = float(per_event.sum() ** 2 / (per_event ** 2).sum())

    # Sentiment signal: scale from -1..+1 to -100..+100
    sent_signal = max(-1, min(1, result["avg_sentiment"])) * 100

    # Price signal from forward returns (same recency weights as sentiment),
    # measured against the stock's usual move where that is available.
    price_signal = 0.0
    price_count = 0
    for period in ["1d", "5d", "10d"]:
        vals, ws, excess, excess_ws = [], [], [], []
        for d, r in returns.items():
            if r.get(period) is not None:
                w = weight_by_date.get(d, 1.0)
                vals.append(r[period])
                ws.append(w)
                if r.get(period + "_base") is not None:
                    excess.append(r[period] - r[period + "_base"])
                    excess_ws.append(w)
        if vals:
            avg = float(np.average(vals, weights=ws))
            result[f"avg_{period}"] = avg
            # Use the excess only when the dates that have a baseline carry at
            # least half of the weight; a few old dates must not stand in for
            # recent ones that have none.
            if excess and sum(excess_ws) >= 0.5 * sum(ws):
                result[f"excess_{period}"] = float(np.average(excess, weights=excess_ws))
            used = result[f"excess_{period}"]
            price_signal += used if used is not None else avg
            price_count += 1

    if price_count > 0:
        price_signal = max(-100, min(100, (price_signal / price_count) * 20))

    # Weighted composite: 40% sentiment, 60% price action
    if price_count > 0:
        composite = 0.4 * sent_signal + 0.6 * price_signal
    else:
        composite = sent_signal

    # Strength: signal magnitude, discounted when the sample is thin. The
    # sample is the effective number of matches after recency weighting, so a
    # verdict that leans on two recent headlines reads low.
    sample_factor = min(1.0, result["effective_matches"] / 20)
    result["confidence"] = int(round(min(95.0, abs(composite)) * sample_factor))

    if composite > 10:
        result["verdict"] = "BULLISH"
    elif composite < -10:
        result["verdict"] = "BEARISH"
    else:
        result["verdict"] = "NEUTRAL"

    return result


def render_output(ticker: str, headline: str, keywords: list[str],
                  matches: pd.DataFrame, returns: dict, verdict: dict,
                  live_score: float | None = None):
    """Rich panels + tables with neon styling."""
    console.print()

    # ── Verdict banner ────────────────────────────────────────────────────
    v = verdict["verdict"]
    conf = verdict["confidence"]
    if v == "BULLISH":
        color = NEON_GREEN
        icon = "▲"
    elif v == "BEARISH":
        color = NEON_RED
        icon = "▼"
    else:
        color = NEON_YELLOW
        icon = "●"

    recency_tag = "  [recency-weighted]" if verdict.get("recency_weighted") else ""

    verdict_text = Text()
    verdict_text.append(f"  {icon} HISTORICALLY {v}", style=f"bold {color}")
    verdict_text.append(f"   Strength: {conf}/100", style=TEXT_COLOR)
    verdict_text.append(f"   ({verdict.get('effective_matches', 0):.1f} effective events)", style=DIM_TEXT)
    if recency_tag:
        verdict_text.append(recency_tag, style=DIM_TEXT)

    console.print(Panel(
        verdict_text,
        title=f"[bold {NEON_CYAN}]{ticker.upper()}[/] VERDICT",
        border_style=color,
        padding=(0, 2),
    ))

    # ── Match mode ────────────────────────────────────────────────────────
    if "similarity" in matches.columns:
        console.print(f"  [{DIM_TEXT}]Match mode: semantic (embedding cosine similarity)[/]")
    else:
        kw_str = ", ".join(keywords) if keywords else "(none)"
        console.print(f"  [{DIM_TEXT}]Keywords: {kw_str}[/]")
    console.print(f"  [{DIM_TEXT}]Matches found: {len(matches)} on {verdict.get('distinct_dates', 0)} distinct dates[/]")
    if not matches.empty and "date" in matches.columns:
        late = int((pd.to_datetime(matches["date"]) >= SCORER_CHANGE_DATE).sum())
        if late:
            console.print(f"  [{NEON_YELLOW}]{late} of them are dated from April 2023 on, where most stored scores come "
                          f"from a different model and are not on the live score's scale (README, Known weaknesses).[/]")
    console.print()

    # ── FinBERT live score panel ───────────────────────────────────────────
    if live_score is not None:
        hist_avg = verdict["avg_sentiment"]
        delta = live_score - hist_avg

        ls_color = NEON_GREEN if live_score > 0.05 else NEON_RED if live_score < -0.05 else TEXT_COLOR
        ha_color = NEON_GREEN if hist_avg > 0.05 else NEON_RED if hist_avg < -0.05 else TEXT_COLOR
        d_color = NEON_GREEN if delta > 0 else NEON_RED if delta < 0 else TEXT_COLOR

        fb_table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style=f"bold {NEON_CYAN}")
        fb_table.add_column("Input Score", justify="center")
        fb_table.add_column("Historical Avg", justify="center")
        fb_table.add_column("Delta", justify="center")
        fb_table.add_row(
            f"[{ls_color}]{live_score:+.4f}[/]",
            f"[{ha_color}]{hist_avg:+.4f}[/]",
            f"[{d_color}]{delta:+.4f}[/]",
        )

        console.print(Panel(fb_table, title=f"[bold {NEON_CYAN}]FINBERT LIVE SCORE[/]",
                            border_style=NEON_CYAN, padding=(0, 1)))

    # ── Metrics table ─────────────────────────────────────────────────────
    metrics = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style=f"bold {NEON_CYAN}")
    metrics.add_column("Avg Sentiment", justify="center")
    metrics.add_column("% Bullish", justify="center")
    metrics.add_column("% Bearish", justify="center")
    metrics.add_column("Avg 1D", justify="center")
    metrics.add_column("Avg 5D", justify="center")
    metrics.add_column("Avg 10D", justify="center")

    def fmt_score(val):
        if val is None:
            return f"[{DIM_TEXT}]—[/]"
        color = NEON_GREEN if val > 0 else NEON_RED if val < 0 else TEXT_COLOR
        return f"[{color}]{val:+.3f}[/]"

    def fmt_pct(val):
        if val is None:
            return f"[{DIM_TEXT}]—[/]"
        color = NEON_GREEN if val > 0 else NEON_RED if val < 0 else TEXT_COLOR
        return f"[{color}]{val:+.2f}%[/]"

    metrics.add_row(
        fmt_score(verdict["avg_sentiment"]),
        f"[{NEON_GREEN}]{verdict['pct_bullish']:.0f}%[/]",
        f"[{NEON_RED}]{verdict['pct_bearish']:.0f}%[/]",
        fmt_pct(verdict["avg_1d"]),
        fmt_pct(verdict["avg_5d"]),
        fmt_pct(verdict["avg_10d"]),
    )
    metrics.add_row(
        f"[{DIM_TEXT}]minus the stock's[/]", f"[{DIM_TEXT}]usual move[/]", f"[{DIM_TEXT}]→[/]",
        fmt_pct(verdict.get("excess_1d")),
        fmt_pct(verdict.get("excess_5d")),
        fmt_pct(verdict.get("excess_10d")),
    )

    console.print(Panel(metrics, title=f"[bold {NEON_CYAN}]METRICS[/]", border_style=DIM_TEXT, padding=(0, 1)))

    # ── Top matches table ─────────────────────────────────────────────────
    if matches.empty:
        console.print(f"  [{NEON_YELLOW}]No similar headlines found for {ticker.upper()}.[/]")
        return

    has_sim = "similarity" in matches.columns

    # Compute available width for headline: total - fixed cols - panel borders
    term_width = console.width or 80
    # Fixed cols: # (3) + Date (10) + Sent (6) + 1D (7) + 5D (7) + 10D (7) + separators (~12) + panel padding (~6)
    hl_width = max(20, term_width - 62 - (6 if has_sim else 0))

    tbl = Table(box=box.SIMPLE, show_header=True, header_style=f"bold {NEON_CYAN}",
                row_styles=[TEXT_COLOR, DIM_TEXT], expand=False)
    tbl.add_column("#", justify="right", width=3, no_wrap=True)
    tbl.add_column("Date", justify="center", width=10, no_wrap=True)
    tbl.add_column("Headline", width=hl_width, no_wrap=True, overflow="ellipsis")
    if has_sim:
        tbl.add_column("Sim", justify="center", width=5, no_wrap=True)
    tbl.add_column("Sent", justify="center", width=6, no_wrap=True)
    tbl.add_column("1D", justify="right", width=7, no_wrap=True)
    tbl.add_column("5D", justify="right", width=7, no_wrap=True)
    tbl.add_column("10D", justify="right", width=7, no_wrap=True)

    def fmt_ret(val):
        if val is None:
            return f"[{DIM_TEXT}]—[/]"
        c = NEON_GREEN if val > 0 else NEON_RED if val < 0 else TEXT_COLOR
        return f"[{c}]{val:+.2f}%[/]"

    for i, row in matches.iterrows():
        date_val = row["date"]
        date_str = pd.Timestamp(date_val).strftime("%Y-%m-%d") if pd.notna(date_val) else "—"

        hl = str(row["headline"]).replace("\n", " ").replace("\r", " ").strip()

        sent = row["sentiment_score"]
        sent_color = NEON_GREEN if sent > 0.1 else NEON_RED if sent < -0.1 else TEXT_COLOR
        sent_str = f"[{sent_color}]{sent:+.2f}[/]"

        d_norm = pd.Timestamp(date_val).normalize()
        ret = returns.get(d_norm, {})

        cells = [str(i + 1), date_str, hl]
        if has_sim:
            cells.append(f"[{NEON_CYAN}]{row['similarity']:.2f}[/]")
        cells += [
            sent_str,
            fmt_ret(ret.get("1d")),
            fmt_ret(ret.get("5d")),
            fmt_ret(ret.get("10d")),
        ]
        tbl.add_row(*cells)

    console.print(Panel(tbl, title=f"[bold {NEON_CYAN}]TOP SIMILAR HEADLINES[/]",
                        border_style=DIM_TEXT, padding=(0, 0)))
    console.print()


def analyze(ticker: str, headline: str, top_n: int = 20,
            date_from: datetime | None = None, date_to: datetime | None = None,
            method: str = "auto"):
    """Run full analysis pipeline for a ticker + headline."""
    ticker = ticker.strip().upper()
    headline = headline.strip()

    if len(headline) < 5:
        console.print(f"[{NEON_RED}]Headline too short. Please enter a meaningful headline.[/]")
        return

    if not os.path.exists(INDEX_PATH) and not os.path.exists(PARQUET_PATH):
        console.print(f"[{NEON_RED}]No data source found. Need either headline_index.parquet or {PARQUET_PATH}[/]")
        return

    keywords = extract_keywords(headline)
    if method == "lexical" and len(keywords) < 2:
        console.print(f"[{NEON_YELLOW}]Only {len(keywords)} keyword(s) extracted — need at least 2 for matching.[/]")
        console.print(f"[{DIM_TEXT}]Try a longer or more specific headline.[/]")
        return

    # FinBERT live scoring
    console.print(f"  [{NEON_CYAN}]FinBERT scoring...[/]", end="")
    live_score = score_headline_live(headline)
    if live_score is not None:
        sc = NEON_GREEN if live_score > 0.05 else NEON_RED if live_score < -0.05 else TEXT_COLOR
        console.print(f" [{sc}]{live_score:+.4f}[/]")
    else:
        console.print(f" [{NEON_YELLOW}]unavailable[/]")

    window_label = ""
    if date_from:
        window_label += f" from {date_from.strftime('%Y-%m-%d')}"
    if date_to:
        window_label += f" to {date_to.strftime('%Y-%m-%d')}"

    console.print(f"  [{NEON_CYAN}]Searching {ticker} headlines{window_label}...[/]", end="")
    matches = find_similar_headlines(ticker, keywords, top_n=top_n,
                                     date_from=date_from, date_to=date_to,
                                     headline=headline, method=method)
    console.print(f" [{NEON_GREEN}]{len(matches)} matches[/]")

    if matches.empty:
        verdict = compute_verdict(matches, {})
        render_output(ticker, headline, keywords, matches, {}, verdict, live_score)
        return {"matches": matches, "returns": {}, "verdict": verdict, "live_score": live_score}

    console.print(f"  [{NEON_CYAN}]Fetching price data...[/]", end="")
    returns = compute_forward_returns(ticker, matches["date"])
    console.print(f" [{NEON_GREEN}]done[/]")

    verdict = compute_verdict(matches, returns)
    render_output(ticker, headline, keywords, matches, returns, verdict, live_score)
    return {"matches": matches, "returns": returns, "verdict": verdict, "live_score": live_score}


def analyze_multi(tickers: list[str], headline: str, top_n: int = 20,
                  date_from: datetime | None = None, date_to: datetime | None = None,
                  method: str = "auto", window: str | None = None):
    """Run analysis across multiple tickers and render a comparison table.

    `window` ("1w" .. "1y") is counted back from each ticker's own newest
    headline, so a ticker whose data stops early still gets its last year."""
    headline = headline.strip()
    if len(headline) < 5:
        console.print(f"[{NEON_RED}]Headline too short. Please enter a meaningful headline.[/]")
        return

    keywords = extract_keywords(headline)
    if method == "lexical" and len(keywords) < 2:
        console.print(f"[{NEON_YELLOW}]Only {len(keywords)} keyword(s) extracted — need at least 2 for matching.[/]")
        return

    # Score headline once (ticker-agnostic)
    console.print(f"  [{NEON_CYAN}]FinBERT scoring...[/]", end="")
    live_score = score_headline_live(headline)
    if live_score is not None:
        sc = NEON_GREEN if live_score > 0.05 else NEON_RED if live_score < -0.05 else TEXT_COLOR
        console.print(f" [{sc}]{live_score:+.4f}[/]")
    else:
        console.print(f" [{NEON_YELLOW}]unavailable[/]")

    results = []
    for t in tickers:
        t = t.strip().upper()
        console.print(f"  [{NEON_CYAN}]Analyzing {t}...[/]", end="")
        t_from, t_to = date_from, date_to
        if window:
            t_from, window_end = parse_time_window(window, None, None, ticker=t)
            t_to = date_to or window_end
        matches = find_similar_headlines(t, keywords, top_n=top_n,
                                         date_from=t_from, date_to=t_to,
                                         headline=headline, method=method)
        if matches.empty:
            verdict = compute_verdict(matches, {})
            results.append({"ticker": t, "matches": matches, "returns": {}, "verdict": verdict})
            console.print(f" [{NEON_YELLOW}]0 matches[/]")
            continue

        returns = compute_forward_returns(t, matches["date"])
        verdict = compute_verdict(matches, returns)
        results.append({"ticker": t, "matches": matches, "returns": returns, "verdict": verdict})
        console.print(f" [{NEON_GREEN}]{len(matches)} matches[/]")

    # Render individual results
    for r in results:
        render_output(r["ticker"], headline, keywords, r["matches"], r["returns"], r["verdict"], live_score)

    # Render comparison summary
    render_comparison(results, live_score)


def render_comparison(results: list[dict], live_score: float | None):
    """Render a side-by-side comparison table across tickers."""
    console.print()
    tbl = Table(
        title=f"[bold {NEON_CYAN}]MULTI-TICKER COMPARISON[/]",
        box=box.HEAVY_HEAD,
        show_header=True,
        header_style=f"bold {NEON_CYAN}",
    )
    tbl.add_column("Ticker", justify="center", style=f"bold {NEON_CYAN}")
    tbl.add_column("Verdict", justify="center")
    tbl.add_column("Strength", justify="center")
    tbl.add_column("Avg Sent", justify="center")
    tbl.add_column("Matches", justify="center")
    tbl.add_column("Avg 1D", justify="right")
    tbl.add_column("Avg 5D", justify="right")
    tbl.add_column("Avg 10D", justify="right")

    def fmt_ret(val):
        if val is None:
            return f"[{DIM_TEXT}]—[/]"
        c = NEON_GREEN if val > 0 else NEON_RED if val < 0 else TEXT_COLOR
        return f"[{c}]{val:+.2f}%[/]"

    for r in results:
        v = r["verdict"]
        vc = NEON_GREEN if v["verdict"] == "BULLISH" else NEON_RED if v["verdict"] == "BEARISH" else NEON_YELLOW
        sc = NEON_GREEN if v["avg_sentiment"] > 0.05 else NEON_RED if v["avg_sentiment"] < -0.05 else TEXT_COLOR

        tbl.add_row(
            r["ticker"],
            f"[bold {vc}]{v['verdict']}[/]",
            f"{v['confidence']}/100",
            f"[{sc}]{v['avg_sentiment']:+.4f}[/]",
            str(len(r["matches"])),
            fmt_ret(v["avg_1d"]),
            fmt_ret(v["avg_5d"]),
            fmt_ret(v["avg_10d"]),
        )

    if live_score is not None:
        lsc = NEON_GREEN if live_score > 0.05 else NEON_RED if live_score < -0.05 else TEXT_COLOR
        console.print(f"  [{DIM_TEXT}]FinBERT live score:[/] [{lsc}]{live_score:+.4f}[/]")

    console.print(tbl)
    console.print()


def repl():
    """Interactive REPL mode."""
    console.print(Panel(
        f"[bold {NEON_CYAN}]HEADLINE SENTIMENT ANALYZER[/]\n"
        f"[{TEXT_COLOR}]34M indexed headlines, 9.1M tagged to a ticker (1990–2026)[/]\n"
        f"[{DIM_TEXT}]Type 'quit' to exit  |  Comma-separate tickers for comparison[/]",
        border_style=NEON_CYAN,
        padding=(1, 2),
    ))

    while True:
        console.print()
        try:
            ticker_raw = console.input(f"[bold {NEON_CYAN}]Ticker(s):[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if ticker_raw.lower() in ("quit", "exit", "q"):
            break
        if not ticker_raw:
            continue

        try:
            headline = console.input(f"[bold {NEON_CYAN}]Headline:[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if headline.lower() in ("quit", "exit", "q"):
            break
        if not headline:
            continue

        # Optional time window
        try:
            window_raw = console.input(f"[{DIM_TEXT}]Window (1w/1m/3m/6m/1y or enter to skip):[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        tickers = [t.strip().upper() for t in ticker_raw.split(",") if t.strip()]

        if len(tickers) > 1:
            analyze_multi(tickers, headline, top_n=20, window=window_raw or None)
        else:
            date_from, date_to = parse_time_window(window_raw or None, None, None, ticker=tickers[0])
            analyze(tickers[0], headline, top_n=20, date_from=date_from, date_to=date_to)


def main():
    parser = argparse.ArgumentParser(
        description="Headline Sentiment Analyzer — Dataset-Powered",
        usage="%(prog)s [TICKER] [HEADLINE]",
    )
    parser.add_argument("ticker", nargs="?", help="Stock ticker(s), comma-separated (e.g. AAPL,TSLA)")
    parser.add_argument("headline", nargs="?", help="News headline to analyze")
    parser.add_argument("-n", "--top-n", type=int, default=20, help="Number of matches (default: 20)")
    parser.add_argument("--window", type=str, default=None, help="Time window: 1w, 1m, 3m, 6m, 1y")
    parser.add_argument("--since", type=str, default=None, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--until", type=str, default=None, help="End date (YYYY-MM-DD)")
    parser.add_argument("--lexical", action="store_true",
                        help="Force keyword/jaccard matching instead of semantic search")

    args = parser.parse_args()
    method = "lexical" if args.lexical else "auto"

    if args.ticker and args.headline:
        tickers = [t.strip().upper() for t in args.ticker.split(",") if t.strip()]
        if len(tickers) > 1:
            date_from, date_to = parse_time_window(None, args.since, getattr(args, "until"))
            analyze_multi(tickers, args.headline, top_n=args.top_n,
                          date_from=date_from, date_to=date_to, method=method, window=args.window)
        else:
            date_from, date_to = parse_time_window(args.window, args.since, getattr(args, "until"),
                                                   ticker=tickers[0])
            analyze(tickers[0], args.headline, top_n=args.top_n,
                    date_from=date_from, date_to=date_to, method=method)
    else:
        repl()


if __name__ == "__main__":
    main()
