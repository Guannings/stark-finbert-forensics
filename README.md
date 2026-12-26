# STARK Sentiment Analysis Suite

## Introduction

STARK is a quantitative sentiment analysis platform built to answer one question: **when a news headline drops, what historically happens to the stock price?**

The system combines **34 million sentiment-scored headlines** (1990 to February 2026; [Data sources and terms](#data-sources-and-terms) says what that number does and does not include) with **FinBERT**, a BERT-based NLP model fine-tuned specifically for financial text. For a headline you type, it finds historically similar headlines for the same ticker via **local embedding-based semantic search** (BAAI/bge-base-en-v1.5 — "Apple tops forecasts" matches "iPhone sales help Apple beat estimates" though the two share only the company's name), looks up what the stock did over the 1, 5, and 10 trading sessions that followed, compares that with the stock's usual move, and combines the sentiment of those headlines with that follow-through into a verdict.

**What it is not:** a trading signal. The project's own validation ([Does the sentiment signal actually work?](#does-the-sentiment-signal-actually-work-validation)) finds that timing a stock on its daily news sentiment does not beat buy-and-hold on average, and does so in only 2 of the 25 large caps tested. It is a research tool for exploring news sentiment, with its limits measured and written down.

The flagship entry point is the **Unified Flow** (`stark.py`), which answers the whole question in one command: `python stark.py AAPL "Apple tops quarterly estimates"` runs the headline analysis (FinBERT score, semantically similar historical headlines, forward returns, verdict), then backtests the standing sentiment rule on that ticker — long while its smoothed news sentiment is positive and price is above trend, decided after the close and filled at the next open, with costs — and shows the equity curve against buy-and-hold.

The individual tools remain standalone entry points sharing the same analysis backend:

- **Headline Analyzer** — a command-line tool for fast, scriptable headline analysis. Supports single tickers, multi-ticker comparison, time-windowed filtering, and an interactive REPL mode.
- **Strategy Backtester** — a full sentiment-momentum backtest over the same headline dataset: equity curve vs. buy-and-hold, Sharpe, max drawdown, transaction costs, and volatility-targeted sizing, with decisions made after the close and filled at the next open. Includes the visual forensics chart (buy/sell markers, sentiment oscillator) and FinBERT headline overlays.
- **Terminal Dashboard** — a full PyQt6 GUI with live price charts, a sentiment oscillator, summary metric cards, and an integrated headline analysis panel that shows the verdict, the matching historical headlines, and the sentiment rule's equity curve (strategy vs. buy-and-hold) for that ticker.

All three tools import their core logic from `headline_analyzer.py`, which handles FinBERT model loading, headline search (semantic embeddings via `semantic_search.py`, with a keyword/DuckDB fallback), forward return computation via yfinance, and verdict generation with exponential recency weighting. This means there is zero duplicated NLP or search logic across the codebase.

**If you are unsure where to start**, run `python main.py` — it launches an interactive menu that lets you pick a tool.

## Corrections (December 2026)

A re-check of this repository found the following, all now fixed or stated. The conclusion of the validation did not change; several claims around it did.

| What the README or the code said | What was actually the case | Now |
|---|---|---|
| Lead example: "Apple crushes quarterly estimates" | FinBERT scores that headline −0.80: it reads "crushes" as bad news. | Example replaced; the failure is measured in [Known weaknesses](#known-weaknesses). |
| Unified flow, stage 2: "long whenever sentiment reaches this headline's level" | With a clearly positive headline (+0.66) that rule was in the market on 2.5% of days; with a clearly negative one (−0.80) it was the trend filter in all but name (55% of days in the market, against 58% for the trend filter alone). | Stage 2 backtests the standing rule (3-day sentiment above 0, plus trend). The headline's score is marked on the chart. |
| "Next-day fills", "never trades on information it wouldn't have had yet" | Trades were filled at the close of the headline's own date, so headlines released after that close (earnings, typically) were used before they existed. | A headline counts for the first open after its date, and trades fill at that open. |
| Validation table | The strategy and buy-and-hold were compared over different periods: prices ran to the day of the run, but for 18 of the 25 stocks the headlines stop in April 2024, so the rule sat in cash for more than two years while buy-and-hold kept running. Nothing told "sentiment adds nothing" apart from "no news means no position". | Every variant is compared over the sessions the headlines cover; placebo gates and a slid-in-time test added. |
| "FinBERT-scored" headlines | One batch of the scored file was scored with a different model, `yiyanghkust/finbert-tone`, whose scores are not on the same scale. It reaches 11.4% of the index: 69.0% of the rows dated from April 2023 on and 4.4% of the earlier ones. | Stated in [Known weaknesses](#known-weaknesses); the validation's main table stops at March 2023 and is repeated with that batch left out; the analyzer warns when matches come from the later period. |
| Analyzer: returns "in the 1, 5, and 10 trading days that followed" | Measured from the close of the headline's own date, as raw returns: a stock that rises most weeks looked bullish after almost any headline. | Measured from the first open after the headline's date, and against the stock's usual move over the same horizon. |
| "Confidence" | Counted 20 matches as 20 observations, though several are often the same story on one day and recency weighting leaves only a few. It read like a probability. | Renamed strength; discounted by the effective number of distinct event dates. |
| "85 million+ headlines … 2009 to 2026" | 85.8 million scored rows, 34.0 million after removing duplicates, of which 9.1 million are tagged to a ticker. Dates run from 1990. | Stated in [Data sources and terms](#data-sources-and-terms). |
| `--window 1y` | Counted back from today; the data stops in February 2026, and for most tickers in April 2024, so windows returned nothing. | Counted back from the newest headline for that ticker. |

The first published validation table can still be reproduced (`as_published` in `validate_threshold.py`; see the validation section for how closely). Tests in `tests/` check the timing rules on synthetic data, including that a headline released after the close cannot earn the next morning's gap. The re-check and the corrections were done with Claude Code, and the corrections were then reviewed independently, which is how the second scoring model was found.

---

## Getting Started

### Installation

```bash
git clone https://github.com/Guannings/stark-finbert-forensics.git
cd stark-finbert-forensics
pip install -r requirements.txt
```

### Data Setup

The system requires a pre-scored headline dataset in parquet format. Due to its size (13.5 GB, plus a 9.4 GB index once built), it is not included in this repository.

The data files can live anywhere on disk. The tools look for them in this order:

1. The directory in the `STARK_DATA_DIR` environment variable
2. The directory named in a `.stark_data_dir` file in the project root (one line, gitignored)
3. The project root itself

Point one of those at the folder containing `STARK_SCORED_FIXED.parquet`, then build the fast search index:

```bash
python build_index.py
```

This deduplicates the raw headlines, sorts them by ticker for fast row-group pruning, and writes a compressed parquet index. It only needs to be run once. All tools — including the backtester, which derives its daily sentiment series from this same dataset — share this single data source.

### Data sources and terms

The scored headline file (`STARK_SCORED_FIXED.parquet`) is not distributed with this repository. It holds 85.8 million rows, one per headline and ticker, and 34.0 million after `build_index.py` removes duplicates. Of those 34.0 million, 9.1 million are tagged to one of about 38,000 tickers; the other 24.9 million carry no ticker and sit in a general `MARKET` bucket. Dates run from 1990 to 10 February 2026, with 86% of the rows from 2009 on. The "headline" field is not always a headline: about 40% of the ticker-tagged rows are longer than 200 characters, a title followed by article text. Timestamps are kept as the sources give them and are treated as UTC. Scores come from `ProsusAI/finbert`, except for one batch of 3.9 million rows scored with a different model, `yiyanghkust/finbert-tone` (see [Known weaknesses](#known-weaknesses)). It was built from:

| Source | Scored rows | Terms |
|:---|:---:|:---|
| [`Brianferrell787/financial-news-multisource`](https://huggingface.co/datasets/Brianferrell787/financial-news-multisource) on Hugging Face (Ferrell, 2025). A gated corpus that unifies FNSPID, Bloomberg/Reuters, New York Times and other public news sets. | 78.6 million | Non-commercial research and education only. No redistribution of article text. Cite the corpus and the original sources listed in its card. |
| ["Daily Financial News for 6000+ Stocks"](https://www.kaggle.com/datasets/miguelaenlle/massive-stock-news-analysis-db-for-nlpbacktests) on Kaggle (Benzinga headlines, 2009 to 2020). | 4.6 million | See the dataset page. |
| Additional headlines for April 2023 to February 2026 added by the author, including Google News RSS results. | 2.5 million | Headlines only. |

To rebuild the file you need your own access to these sources under their terms. Because most of the data comes from the first corpus, anything built on it here is for non-commercial research and education only.

Citation for the main corpus, as given in its card:

```bibtex
@misc{brian_ferrell_2025,
	author       = { Brian Ferrell },
	title        = { financial-news-multisource (Revision b509ef6) },
	year         = 2025,
	url          = { https://huggingface.co/datasets/Brianferrell787/financial-news-multisource },
	doi          = { 10.57967/hf/6432 },
	publisher    = { Hugging Face }
}
```

### Quick Start

```bash
# The unified flow: headline -> verdict -> equity curve
python stark.py AAPL "earnings beat expectations"

# Launch the interactive tool selector
python main.py

# Or run any tool directly:
python headline_analyzer.py AAPL "earnings beat expectations"
python backtester.py
python stark_terminal.py
```

---

## Computational Requirements

| Resource | Minimum | Recommended |
|---|---|---|
| **Python** | 3.10+ | 3.11+ |
| **RAM** | 8 GB | 16 GB |
| **Disk** | ~11 GB (headline index + models) | ~25 GB (scored file + index + models) |
| **GPU** | Not required | MPS (Apple Silicon) or CUDA for faster FinBERT inference |

**Notes:**
- The FinBERT model (`ProsusAI/finbert`) is approximately 440 MB and is downloaded automatically on first run via Hugging Face Transformers.
- The embedding model (`BAAI/bge-base-en-v1.5`, ~440 MB) is downloaded automatically on the first semantic search. Per-ticker embedding caches use roughly 1.5 MB of disk per 1,000 headlines.
- DuckDB headline queries on the raw parquet (before building the index) can consume up to 12 GB of RAM. Building the index with `build_index.py` reduces query memory usage significantly.
- The PyQt6 terminal dashboard (`stark_terminal.py`) requires a graphical display environment and will not work in headless/SSH sessions without X-forwarding.
- On Apple Silicon Macs, FinBERT automatically uses the MPS backend for GPU-accelerated inference. On systems with NVIDIA GPUs, CUDA is used. CPU inference is the fallback and works on all platforms.
- The backtester aggregates daily sentiment per ticker directly from the headline index via DuckDB, so it needs no additional dataset.

---

## Usage

### 1. Headline Analyzer (`headline_analyzer.py`)

Command-line tool for scoring headlines against historical data.

```bash
# Single ticker analysis
python headline_analyzer.py AAPL "earnings beat expectations"

# Multi-ticker comparison (comma-separated)
python headline_analyzer.py AAPL,TSLA,GOOGL "tech earnings beat expectations"

# Time-windowed search (only match headlines from the last year)
python headline_analyzer.py AAPL "revenue guidance raised" --window 1y

# Date range filter
python headline_analyzer.py TSLA "recall" --since 2023-01-01 --until 2024-01-01

# Adjust number of matches returned
python headline_analyzer.py NVDA "AI demand surge" --top-n 50

# Interactive REPL mode (no arguments)
python headline_analyzer.py
```

| Flag | Description |
|---|---|
| `-n`, `--top-n` | Number of similar headlines to return (default: 20) |
| `--window` | Time window filter: `1w`, `1m`, `3m`, `6m`, `1y`, counted back from the ticker's newest headline |
| `--since` | Start date for headline search (`YYYY-MM-DD`) |
| `--until` | End date for headline search (`YYYY-MM-DD`) |
| `--lexical` | Force keyword/Jaccard matching instead of semantic search |

In multi-ticker mode, FinBERT scores the headline once (since the score is ticker-agnostic), then runs the historical search and forward return analysis independently for each ticker, and finally renders a side-by-side comparison table.

### 2. Strategy Backtester (`backtester.py`)

Sentiment-momentum backtest with performance metrics and matplotlib charts.

```bash
python backtester.py
```

1. Enter a ticker symbol (e.g., `NVDA`, `TSLA`, `AAPL`)
2. The system derives the ticker's daily sentiment from the headline index, joins it with yfinance prices, runs the backtest, and prints a results table: total return, CAGR, annualized volatility, Sharpe, max drawdown, trade count, time in market, and daily win rate — side by side with buy-and-hold
3. A three-panel chart displays: price action with buy/sell trade markers (top), strategy vs. buy-and-hold equity curve on a log scale (middle), and the sentiment oscillator with the buy threshold (bottom)
4. After the chart closes, you are prompted to optionally enter a headline
5. If a headline is entered, the chart re-renders with a FinBERT overlay: a horizontal reference line on the sentiment panel at the headline's FinBERT score, and shaded signal zones on the price panel where the historical sentiment met or exceeded that score while price was above the 50-day SMA. A summary prints the average 1/5/10-day forward returns measured from the open of the session after each zone's entry day (entry days only, so overlapping days don't inflate the sample). A single headline's score sits on a wider scale than a 3-day average of many headlines, so a strongly worded headline may have few zones or none

### 3. Terminal Dashboard (`stark_terminal.py`)

Full graphical dashboard built with PyQt6 and pyqtgraph.

```bash
python stark_terminal.py
```

- Enter a ticker in the top bar and click **EXECUTE** (or press Enter) to load price and sentiment data
- Use the time window dropdown to filter the chart view (All Time, 1 Year, 6 Months, 3 Months, 1 Month)
- Enter a headline in the analysis bar below the header and click **ANALYZE** to run a full headline analysis
- Results appear in a panel below the charts: verdict with its strength, FinBERT live score, and a table of matching historical headlines with sentiment scores and forward returns

### 4. Build Index (`build_index.py`)

One-time setup utility.

```bash
python build_index.py
```

Reads the raw `STARK_SCORED_FIXED.parquet`, deduplicates headlines per ticker, sorts by ticker for DuckDB row-group predicate pushdown, and writes a compressed (ZSTD) parquet index. This makes all subsequent headline queries significantly faster and less memory-intensive.

---

## Architecture

```
main.py                  <- launcher menu (pick a tool)
stark.py                 <- unified flow: analyzer + backtester in one command
headline_analyzer.py     <- core analysis engine
      |            |            \
      v            v             v
backtester.py   stark_terminal.py   semantic_search.py
(matplotlib)    (PyQt6 + pyqtgraph) (embeddings + per-ticker cache)

build_index.py           <- one-time index builder
validate_threshold.py    <- validation study of the sentiment rule (writes results/)
model_probe.py           <- measures three known weaknesses of the models and scores (writes results/)
tests/                   <- timing and arithmetic checks on synthetic data (no dataset needed)
```

**`headline_analyzer.py`** is the shared backend. It exposes the following functions that the other tools import:

- `score_headline_live(headline)` — scores a headline with FinBERT, returns a float in [-1, +1]
- `extract_keywords(headline)` — tokenizes and filters a headline into search keywords
- `find_similar_headlines(ticker, keywords, ..., headline=, method=)` — semantic embedding search (via `semantic_search.py`) when a raw headline is provided, with automatic fallback to DuckDB keyword-overlap search ranked by Jaccard similarity
- `compute_forward_returns(ticker, dates)` — bulk yfinance download + 1/5/10-session forward returns from the first open after each headline's date, each with the stock's usual move for comparison
- `compute_verdict(matches, returns)` — synthesizes sentiment distribution and price outcomes into a BULLISH/BEARISH/NEUTRAL verdict with a strength score and exponential recency weighting

**`backtester.py`** imports `score_headline_live` plus the shared data paths — its daily sentiment series is aggregated from the same headline index the analyzer searches, and it layers its own strategy logic (volatility sizing, SMA crossover, sentiment threshold signals, next-open execution, transaction costs) on top.

**`stark_terminal.py`** imports five functions from the analyzer and uses them to power the headline analysis panel in the GUI.

---

## How It Works

### Headline Search

**Semantic mode (default):** the input headline and every historical headline for the ticker are embedded with `BAAI/bge-base-en-v1.5` (running locally on MPS/CUDA/CPU via sentence-transformers), and matches are ranked by cosine similarity with a noise floor of 0.55. This captures paraphrase — "tops forecasts" matches "beats estimates" — which keyword overlap cannot. The first search for a ticker embeds its full deduped headline history (roughly a minute per 100k headlines on Apple Silicon) and caches the embeddings under `embed_cache/` in the data directory; subsequent searches load the cache instantly. Caches invalidate automatically when the headline index is rebuilt. Oversized groups (e.g. the `MARKET` bucket) are capped at the most recent 200k headlines. Similarity is about topic, not direction; see [Known weaknesses](#known-weaknesses).

**Lexical mode (fallback / `--lexical`):** the system extracts keywords (lowercased, stopwords removed, deduplicated) and queries the headline index using DuckDB. The query computes word overlap between your keywords and every headline for the target ticker, filters to matches with at least 2 shared words, and ranks by shared word count with Jaccard similarity as a tiebreaker. DuckDB's predicate pushdown on the ticker-sorted parquet means only the relevant row groups are read from disk. This mode runs automatically if sentence-transformers is not installed.

### FinBERT Scoring

The system uses `ProsusAI/finbert`, a BERT model fine-tuned on financial text. It outputs three probabilities (positive, neutral, negative) and the score is computed as `P(positive) - P(negative)`, yielding a value in [-1, +1]. The model is lazy-loaded as a singleton — the first call takes a few seconds to load weights, subsequent calls are near-instant.

### Known weaknesses

All three are measured by `model_probe.py`; the figures below are in [`results/model_probe.json`](results/model_probe.json).

**FinBERT reads strong verbs literally.** Good news told with a violent verb scores as bad news:

| Headline | FinBERT score |
|---|---|
| Apple tops quarterly estimates | +0.66 |
| Apple exceeds quarterly estimates | +0.70 |
| Apple beats quarterly earnings estimates | +0.41 |
| Apple reports record quarterly revenue | +0.69 |
| Apple crushes quarterly estimates | −0.80 |
| Apple smashes quarterly estimates | −0.87 |
| Apple destroys quarterly estimates | −0.85 |
| Apple blows past quarterly estimates | −0.43 |
| Apple shares skyrocket after earnings | −0.66 |
| Nvidia crushes expectations as AI demand surges | −0.91 |
| Apple raises full-year guidance | −0.02 |
| Apple shares soar after earnings | +0.05 |
| Apple misses quarterly estimates | −0.75 |
| Apple falls short of quarterly estimates | −0.93 |
| Apple cuts full-year guidance | −0.89 |

These are short, clean headlines typed for the test. How often the same thing happens in the stored data has not been measured.

**The search matches topic, not direction.** Cosine similarity to "Apple tops forecasts":

| Headline | Similarity |
|---|---|
| Apple beats estimates | 0.78 |
| iPhone sales help Apple beat estimates | 0.70 |
| Apple falls short of forecasts | 0.80 |
| Apple misses forecasts | 0.80 |

A miss ranks above a paraphrase of the beat. Each match is shown with its own sentiment score so this can be seen, but the verdict averages over whatever the search returns.

**Two models scored the stored headlines.** One batch of the scored file, `sentiment_scores_2026.csv` (3,856,085 rows), holds the headlines added for April 2023 to February 2026 and copies of 1.3 million of the Kaggle headlines from 2009 to 2020. Rescoring a sample of stored headlines shows that this batch was scored with a different model from everything else:

| Part of the scored file | Rows | Reproduced by `ProsusAI/finbert` | Reproduced by `yiyanghkust/finbert-tone` |
|---|---|---|---|
| `sentiment_scores_2026.csv`, dated before April 2023 | 1,333,303 | 13.3% | 100.0% |
| `sentiment_scores_2026.csv`, dated from April 2023 | 2,522,782 | 8.3% | 100.0% |
| All other sources, dated before April 2023 | 76,872,619 | 100.0% | 16.3% |
| All other sources, dated from April 2023 | 5,023,889 | 100.0% | 10.7% |

(300 short headlines sampled from each part; a score counts as reproduced if it is within 0.02.) `ProsusAI/finbert` is the model this project scores live headlines with. `yiyanghkust/finbert-tone` calls most news headlines neutral: 88.3% and 67.5% of the batch's scores are within 0.01 of zero in the two periods, against 7.9% and 3.3% for the other sources. The index keeps one row per headline and averages the scores of its copies, so the batch reaches 3,856,082 of its rows (11.4%):

- 69.0% of the rows dated from April 2023 on carry that model's score.
- 4.4% of the earlier rows do, most of them (1,253,343 of 1,333,970) as an average with `ProsusAI/finbert` scores of the same headline. The averaging moves the stored score by 0.07 on average and changes its sign in 0.3% of cases.

The two sets of scores are not on the same scale, with three consequences:

- The live score of a typed headline cannot be compared with the stored scores of most matches dated from April 2023 on. The analyzer prints a warning when a result contains any match from that period.
- The verdict's recency weighting leans on those matches.
- A backtest that runs past March 2023 mixes two scales. The validation's main table stops there for that reason, and is repeated with the batch left out altogether.

### Verdict Generation

The verdict combines two signals:

- **Sentiment signal (40% weight):** the recency-weighted average sentiment of matched historical headlines, scaled to [-100, +100]
- **Price signal (60% weight):** the average forward returns (1, 5 and 10 sessions) after those historical headlines, **minus the stock's usual move** over the same horizon, scaled and clamped to [-100, +100]

A headline dated *D* is treated as tradable at the open of the first session after *D*, the same rule the backtester uses, so the forward returns run from that open to the close 1, 5 or 10 sessions on. A headline with no session in the week after it (dated before the stock was listed, for instance) is left out. The "usual move" is the stock's average return over the same horizon across the 250 sessions before that open. Without it, a stock that rises most weeks would read as bullish after almost any headline; the output shows both the raw averages and the difference. If the dates that have a usual move carry less than half of the weight, the raw average is used instead.

Recency weighting applies an exponential decay with a half-life of 180 days, so recent headlines carry more influence than older ones — the same weights are applied to both the sentiment average and the forward-return averages. The composite score determines the verdict: above +10 is BULLISH, below -10 is BEARISH, and in between is NEUTRAL. **Strength** (0 to 95) is the size of the composite score, discounted when the sample is thin. The sample is counted as the effective number of distinct event dates: ten matched headlines about one earnings day are one event, and with a 180-day half-life, events spread over years can count for two or three. Strength is not a probability, and the verdict has not been tested as a forecast.

### Backtester Strategy

The backtester implements a sentiment-momentum strategy: go long when the 3-day smoothed sentiment clears a threshold (default 0.0, configurable) AND the closing price is above the 50-day SMA.

**Timing.** The decision for a session is made after its close, using every headline dated before the next session (so weekend headlines count for Monday), and is filled at the next session's **open**. On the day a position is opened it earns open-to-close; on the day it is closed it earns the previous close to the open. A headline is counted by the calendar date of its timestamp, and only for the first open after that date. The timestamps come from several sources and are treated as UTC; under this rule a wrong timezone can only delay a headline, never use it early. `timing="pre_open"` uses a headline for the first open after its timestamp instead (the earliest it could be used if the stamps are UTC), and `timing="same_close"` reproduces the first published version, which filled at the close of the headline's own date and so used headlines released after that close.

Position sizing is volatility-targeted (40% annualized target, capped at fully invested), and 15 bps of transaction cost is charged on every position change. Each ticker is evaluated from the first session that has a headline to the last one. Most stored scores dated from April 2023 on come from a different model (see [Known weaknesses](#known-weaknesses)), so a single-ticker backtest that runs past March 2023 mixes two scales. The equity curve compounds daily strategy returns from an initial $1,000,000 and is compared against buy-and-hold over the same period. Trade markers on the chart are color-coded by the sentiment score at the time of entry/exit using a red-yellow-green colormap.

### Does the sentiment signal actually work? (Validation)

`validate_threshold.py` tests the rule over 25 large-cap names, and the answer is worth stating plainly: **as a long/cash market-timing signal, daily headline sentiment adds no risk-adjusted edge.** The rule beats buy-and-hold in 2 of the 25.

Mean Sharpe across the 25 tickers with next-open fills, each ticker from its first headline to March 2023, before the headlines scored by a second model begin (see [Known weaknesses](#known-weaknesses)):

| Signal | Net of costs | Before costs | Time in market |
|---|---|---|---|
| Buy & hold | **+0.47** | +0.47 | 100% |
| Price > 50-day SMA only (no sentiment) | +0.25 | +0.38 | 58% |
| Any recent news (placebo, no sentiment) | +0.44 | +0.46 | 96% |
| Sentiment > 0 only (no trend) | +0.05 | +0.38 | 52% |
| Any recent news AND trend (placebo) | +0.24 | +0.38 | 56% |
| **Sentiment > 0 AND trend (the rule)** | **−0.01** | +0.33 | 34% |

Three things explain the bottom row.

- **It is not missing news.** With no headline for more than a week the rule is in cash, so the two placebo rows use a gate that is open whenever there is recent news, whatever its tone. They score +0.44 and +0.24, close to buy-and-hold and to the trend filter alone. The shortfall comes from the tone gate itself: it does worse than its placebo in 24 of 25 names on its own, and in 22 of 25 when combined with the trend filter.
- **Before costs the tone gate is close to what its time in the market would give anyway.** To test whether the tone lines up with returns at all, each ticker's tone was slid in time by a random number of places among the sessions where the gate could be open, 500 times. A slid copy is in the market exactly as often as the real gate but no longer matches the returns. The real gate scores +0.38 before costs against +0.34 for the average copy (7% of copies do at least as well); the full rule scores +0.33 against +0.29 (8%). That is a weak sign that tone and next-day returns line up: short of the usual 5% bar, and small.
- **Costs take the rest.** The gate turns its position over about 44 times a year (33 for the full rule), and at 15 bps a side that turns +0.38 into +0.05 and +0.33 into −0.01. (After costs the full rule beats all but 1% of its slid copies, but the copies trade more, 36 times a year, so that comparison flatters it.)

The threshold does not rescue it. Picked on 13 tickers and scored on the other 12, the best threshold is the lowest one tested (−0.2), with a test Sharpe of +0.03; picked on the first half of the sample (before 9 June 2011) and scored on the second half, it is again −0.2, scoring +0.12 against +0.58 for buy-and-hold and +0.30 for the trend filter over the same later period. A lower threshold does better only because it switches the gate off more often.

How the numbers moved with each correction (mean Sharpe, net of costs):

| Set-up | Buy & hold | Trend only | Sentiment only | The rule |
|---|---|---|---|---|
| As first published: close fills, compared past the end of the headline data | +0.51 | +0.27 | +0.06 | −0.01 |
| Close fills, every variant over the same sessions | +0.48 | +0.25 | +0.07 | −0.01 |
| Next-open fills | +0.48 | +0.25 | +0.07 | −0.01 |
| Sensitivity: a headline used at the first open after its timestamp | +0.48 | +0.25 | +0.07 | −0.02 |
| **Next-open fills, dates to March 2023 (the table above)** | +0.47 | +0.25 | +0.05 | −0.01 |
| The same, leaving out the batch scored by the second model | +0.47 | +0.25 | +0.04 | −0.01 |
| Next-open fills, all dates, leaving out that batch | +0.47 | +0.25 | +0.05 | −0.01 |

The first row reproduces the published table on prices up to 30 July 2026, the last session before it was made: +0.515, +0.269, +0.059 and −0.012 against the published +0.52, +0.27, +0.06 and −0.01 (the old script printed three decimals and the first was rounded up). The corrections change the claims more than the numbers: a 3-day average crossing zero is a slow signal, so filling at the next open instead of the same close costs it little.

What this does not show:

- The 25 names are today's large caps, chosen with hindsight. Buy-and-hold is flattered, and nothing here says how the rule does on companies that failed.
- Ticker tags in the corpus are noisy. Of the 4,059 `META` headlines dated before the company took that ticker in June 2022, 1,015 mention Facebook; `V` has 972 headlines dated before the stock was listed (those have no session to belong to and are left out). Some of what is averaged into a ticker's sentiment is about something else.
- The period from April 2023 is left out of the main table because most of its scores come from a different model. Including it gives the "Next-open fills" row above. Before April 2023, 4.3% of these stocks' index rows (23,050 of 539,979) also carry a score from that model's batch; leaving the batch out altogether gives the last two rows, where every score comes from `ProsusAI/finbert`. The picture is the same in each: with the batch left out the rule still beats buy-and-hold in 2 of the 25 on either set of dates, and to three decimals the only net figure in the main table that moves is sentiment alone, from +0.049 to +0.045.
- It is a long/cash rule on single stocks. A cross-sectional long/short test, or an intraday one, could come out differently and is not done here.
- Whether the analyzer's "what happened after similar headlines" figures carry any information is a separate question that this repository does not test.

This isn't a failure of the project — it's the project working as intended: a system honest enough to falsify its own strategy, and then to correct the test that did it. Per-ticker results are in [`results/validation_by_ticker.csv`](results/validation_by_ticker.csv) and the summary in [`results/validation_summary.json`](results/validation_summary.json); `python validate_threshold.py` regenerates both.

---

## Disclaimer and Terms of Use

### 1. Educational Purpose Only

This software is provided strictly for educational and research purposes. It was built as a personal project by **PARVAUX**, a student at **National Chengchi University (NCCU)**. It is not intended to serve as a source of financial advice, and the author is not a registered financial advisor, broker, or analyst. The algorithms, models, and analytical techniques implemented herein — including FinBERT-based natural language processing, embedding-based semantic headline search (with a DuckDB/Jaccard fallback), exponential recency weighting, sentiment-momentum backtesting, and its validation — are demonstrations of theoretical and applied concepts in quantitative finance and natural language processing. They should not be construed as a recommendation to buy, sell, or hold any specific security, asset class, or financial instrument.

### 2. No Financial Advice

Nothing in this repository constitutes professional financial, legal, or tax advice. The verdicts, sentiment scores, strength scores, and forward return statistics generated by this software are the output of statistical models applied to historical data and should be treated as informational only. Investment decisions should be made based on your own independent research and consultation with a qualified financial professional. The strategies and signals modeled in this software may not be suitable for your specific financial situation, risk tolerance, or investment objectives.

### 3. Risk of Loss

All investments involve risk, including the possible loss of principal.

**a. Past Performance:** Historical sentiment scores, forward returns (1-day, 5-day, 10-day), and backtested strategy performance presented by this software are derived from historical data and are not indicative of future results. Markets are inherently unpredictable, and historical patterns may not repeat.

**b. Model Limitations:** The headline similarity search uses embedding cosine similarity (with a keyword-overlap fallback), which captures paraphrase but can still surface topically related headlines describing materially different events, and does not reliably capture sarcasm or context-dependent meaning. FinBERT, while fine-tuned on financial text, is a probabilistic model that can produce incorrect or misleading sentiment scores, particularly on ambiguous, novel, or domain-specific headlines.

**c. Signal Limitations:** The sentiment-momentum strategy implemented in the backtester uses fixed thresholds (sentiment > 0.0, price > 50-day SMA) chosen from an in-sample sweep over only three tickers and not optimized for any specific market regime. These thresholds may fail in unprecedented macroeconomic environments, during liquidity crises, or in markets with structural changes.

**d. Data Accuracy:** Market data fetched from third-party APIs (Yahoo Finance via yfinance) may be delayed, adjusted, inaccurate, or incomplete. Headline sentiment scores in the dataset were computed via batch processing and may contain errors. The author makes no guarantee regarding the accuracy, completeness, or timeliness of any data used by this software.

**e. Recency Weighting:** The exponential recency weighting applied to verdict computation (half-life of 180 days) is an arbitrary parameterization. Different half-life values would produce different verdicts, and there is no theoretical guarantee that recent headlines are more predictive than older ones.

### 4. Hardware and Computation Liability

The author assumes no responsibility for hardware failure, system instability, excessive memory consumption, or data loss resulting from the execution of this software. DuckDB queries on large parquet files (85.8M rows) can consume significant system memory (up to 12 GB before index building). FinBERT model loading requires approximately 440 MB of disk space and GPU memory allocation. The PyQt6 terminal dashboard requires a graphical display environment. Execution of this software should only be performed on hardware meeting the minimum computational requirements specified in this document.

### 5. "AS-IS" Software Warranty

**THIS SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND NON-INFRINGEMENT. IN NO EVENT SHALL THE AUTHOR OR COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES, OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT, OR OTHERWISE, ARISING FROM, OUT OF, OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.**

**BY USING THIS SOFTWARE, YOU AGREE TO ASSUME ALL RISKS ASSOCIATED WITH YOUR INVESTMENT DECISIONS AND HARDWARE USAGE, RELEASING THE AUTHOR (PARVAUX) FROM ANY LIABILITY REGARDING YOUR FINANCIAL OUTCOMES OR SYSTEM INTEGRITY.**

---

## Development Methodology

The core idea, system architecture, and analytical approach were conceptualized and designed by the author: combining large-scale historical headline data with real-time FinBERT scoring to produce data-backed, event-study verdicts — from embedding-based semantic headline matching, to the recency-weighted verdict formula, to the sentiment-momentum backtest and its validation. That validation is deliberately included even though it falsifies the trading strategy (see the "Validation" section): the goal is a system honest enough to test its own claims, not one that flatters them.

This project was built using an **AI-Accelerated Workflow**. The author is not a software developer by training — the domain expertise lies in quantitative finance and data analysis. Large Language Models (Gemini, Claude Opus 4.6) were utilized extensively to accelerate code implementation, generate syntax, scaffold boilerplate, and debug technical issues. This allowed development to remain focused on what matters: the quantitative logic, parameter design, signal validation, and risk management — rather than getting blocked on language-specific implementation details.

In short: the *what* and *why* came from the author; the *how* was accelerated by AI tooling.

---

## Contributors

1. **PARVAUX** — Project author. Strategy design, system architecture, quantitative logic, parameter tuning, and risk management.
2. **Claude Opus 4.6** (Anthropic) — AI-assisted code implementation, syntax generation, and debugging.
3. **Gemini** (Google) — AI-assisted code implementation and scaffolding.

---

## License

The code in this repository is released under the [MIT License](LICENSE). The licence covers the code only. The news data is not part of this repository and stays under the terms of its sources (see [Data sources and terms](#data-sources-and-terms)).
