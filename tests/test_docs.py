"""The figures in the README must be the ones in the committed result files,
and the result files must agree with each other. Where the dataset and the
models are present (not in CI) the result files are also checked against a
fresh run."""
import json
import os
from pathlib import Path

import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
MINUS = "−"


def readme() -> str:
    return (REPO / "README.md").read_text(encoding="utf-8").replace("\r\n", "\n")


def load(name: str) -> dict:
    return json.loads((REPO / "results" / name).read_text())


def sg(x: float, nd: int = 2) -> str:
    return (MINUS if round(x, nd) < 0 else "+") + f"{abs(x):.{nd}f}"


def pct(x: float, nd: int = 0) -> str:
    return f"{x * 100:.{nd}f}%"


def count_of(k: int, total: int) -> str:
    return "none" if k == 0 else ("all " + str(total) if k == total else str(k))


# ------------------------------------------------------------- validation

def test_readme_validation_table_matches_the_summary():
    s = load("validation_summary.json")["setups"]["next_open"]
    net, gross, tim = s["mean_sharpe_net"], s["mean_sharpe_gross"], s["mean_time_in_market"]
    n = s["tickers"]
    text = readme().replace("**", "")
    labels = {
        "trend": "Price > 50-day SMA only (no sentiment)",
        "news": "Any recent news (placebo, no sentiment)",
        "sentiment": "Sentiment > 0 only (no trend)",
        "news_and_trend": "Any recent news AND trend (placebo)",
        "sentiment_and_trend": "Sentiment > 0 AND trend (the rule)",
    }
    assert f"| Buy & hold | {sg(net['buy_and_hold'])} | {sg(gross['buy_and_hold'])} | 100% |" in text
    for key, label in labels.items():
        row = f"| {label} | {sg(net[key])} | {sg(gross[key])} | {pct(tim[key])} |"
        assert row in text, row
    for sentence in (
        f"tests the rule over {n} large-cap names",
        f"The rule beats buy-and-hold in {count_of(s['beats_buy_and_hold']['sentiment_and_trend'], n)} of the {n}.",
        f"does so in only {s['beats_buy_and_hold']['sentiment_and_trend']} of the {n} large caps tested",
        f"They score {sg(net['news'])} and {sg(net['news_and_trend'])}, close to buy-and-hold",
        f"it does worse than its placebo in {n - s['sentiment_beats_news']} of {n} names on its own, "
        f"and in {n - s['sentiment_and_trend_beats_news_and_trend']} of {n} when combined with the trend filter",
        f"turns {sg(gross['sentiment'])} into {sg(net['sentiment'])} and "
        f"{sg(gross['sentiment_and_trend'])} into {sg(net['sentiment_and_trend'])}",
    ):
        assert sentence in text, sentence
    # the claim the section opens with: every variant's mean is below buy-and-hold
    assert all(net[k] < net["buy_and_hold"] for k in labels)


def test_readme_setup_comparison_matches_the_summary():
    v = load("validation_summary.json")
    setups = v["setups"]
    text = readme().replace("**", "")
    labels = {
        "as_published": "As first published: close fills, compared past the end of the headline data",
        "same_close_trimmed": "Close fills, every variant over the same sessions",
        "next_open_all_dates": "Next-open fills",
        "pre_open_all_dates": "Sensitivity: a headline used at the first open after its timestamp",
        "next_open": "Next-open fills, dates scored by `ProsusAI/finbert` only (the table above)",
    }
    assert set(labels) == set(setups)
    for key, label in labels.items():
        m = setups[key]["mean_sharpe_net"]
        row = (f"| {label} | {sg(m['buy_and_hold'])} | {sg(m['trend'])} | {sg(m['sentiment'])} "
               f"| {sg(m['sentiment_and_trend'])} |")
        assert row in text, row
    pub = setups["as_published"]["mean_sharpe_net"]
    assert (f"{sg(pub['buy_and_hold'], 3)}, {sg(pub['trend'], 3)}, {sg(pub['sentiment'], 3)} and "
            f"{sg(pub['sentiment_and_trend'], 3)} against the published +0.52, +0.27, +0.06 and {MINUS}0.01") in text
    assert v["published_last_session"] == "2026-07-30" and "prices up to 30 July 2026" in text
    # reproduced to within the rounding of the published table
    for key, published in (("buy_and_hold", 0.52), ("trend", 0.27), ("sentiment", 0.06), ("sentiment_and_trend", -0.01)):
        assert abs(pub[key] - published) < 0.006, key


def test_readme_threshold_and_placebo_sentences_match_the_summary():
    v = load("validation_summary.json")
    text = readme()
    ts, tt, sh = v["ticker_split"], v["time_split"], v["shifted_gate"]
    cut = pd.Timestamp(tt["split_date"])
    gate, rule = sh["sentiment"], sh["sentiment_and_trend"]
    for sentence in (
        f"Picked on {len(ts['train'])} tickers and scored on the other {len(ts['test'])}",
        f"({sg(ts['train_pick'], 1)}), with a test Sharpe of {sg(ts['test_sharpe_at_train_pick'])}",
        f"(before {cut.day} {cut:%B %Y})",
        f"it is again {sg(tt['early_pick'], 1)}, scoring {sg(tt['late_sharpe_at_early_pick'])} against "
        f"{sg(tt['late_buy_and_hold'])} for buy-and-hold and {sg(tt['late_trend'])} for the trend filter",
        f"{sh['draws']} times",
        f"The real gate scores {sg(gate['gross']['real'])} before costs against {sg(gate['gross']['slid_mean'])} "
        f"for the average copy ({pct(gate['gross']['share_of_slid_at_least_as_good'])} of copies do at least as well)",
        f"the full rule scores {sg(rule['gross']['real'])} against {sg(rule['gross']['slid_mean'])} "
        f"({pct(rule['gross']['share_of_slid_at_least_as_good'])})",
        f"about {gate['turnover_per_year']['real']:.0f} times a year ({rule['turnover_per_year']['real']:.0f} for the full rule)",
        f"all but {pct(rule['net']['share_of_slid_at_least_as_good'])} of its slid copies, but the copies trade more, "
        f"{rule['turnover_per_year']['slid_mean']:.0f} times a year",
    ):
        assert sentence in text, sentence
    # "exactly as often": the copies' gates are open on the same number of sessions
    for kind in (gate, rule):
        assert kind["time_in_market"]["slid_mean"] == pytest.approx(kind["time_in_market"]["real"], abs=1e-9)
    # "short of the usual 5% bar" must be true of both figures it is said about
    assert gate["gross"]["share_of_slid_at_least_as_good"] > 0.05
    assert rule["gross"]["share_of_slid_at_least_as_good"] > 0.05
    assert rule["turnover_per_year"]["slid_mean"] > rule["turnover_per_year"]["real"]
    assert ts["train_pick"] == min(v["thresholds"]) == tt["early_pick"]


def test_readme_coverage_and_corrections_figures_match_the_summary():
    v = load("validation_summary.json")
    text = readme()
    coverage, n = v["coverage"], len(v["coverage"])
    stopped = [t for t, c in coverage.items() if c["last_headline"] < "2025"]
    assert {coverage[t]["last_headline"][:7] for t in stopped} == {"2024-04"}
    assert f"for {len(stopped)} of the {n} stocks the headlines stop in April 2024" in text

    tag = v["ticker_tag_example"]
    assert (f"Of the {tag['headlines']:,} `{tag['ticker']}` headlines dated before the company took that ticker "
            f"in June 2022, {tag['mention_facebook']:,} mention Facebook") in text
    most = max(coverage.items(), key=lambda kv: kv[1]["headlines_before_first_price"])
    assert f"`{most[0]}` has {most[1]['headlines_before_first_price']:,} headlines dated before the stock was listed" in text

    old = v["old_stage_two"]
    pos, neg, trend = old["clearly_positive_headline"], old["clearly_negative_headline"], old["trend_filter_alone"]
    assert (f"With a clearly positive headline ({sg(pos['threshold'])}) that rule was in the market on "
            f"{pct(pos['time_in_market'], 1)} of days") in text
    assert (f"({sg(neg['threshold'])}) it was the trend filter in all but name ({pct(neg['time_in_market'])} of days "
            f"in the market, against {pct(trend['time_in_market'])} for the trend filter alone)") in text
    assert v["scorer_change_date"] == "2023-04-01"
    table = pd.read_csv(REPO / "results" / "validation_by_ticker.csv")
    assert (table[table["setup"] == "next_open"]["end"] < v["scorer_change_date"]).all()


def test_summary_agrees_with_the_per_ticker_table():
    summary = load("validation_summary.json")["setups"]
    table = pd.read_csv(REPO / "results" / "validation_by_ticker.csv")
    assert set(table["setup"]) == set(summary)
    for setup, s in summary.items():
        part = table[table["setup"] == setup]
        assert part["ticker"].nunique() == s["tickers"]
        net = part.pivot(index="ticker", columns="variant", values="sharpe_net")
        for variant, mean in s["mean_sharpe_net"].items():
            assert net[variant].mean() == pytest.approx(mean, abs=1e-5)
        for variant, count in s["beats_buy_and_hold"].items():
            assert int((net[variant] > net["buy_and_hold"]).sum()) == count
        assert int((net["sentiment"] > net["news"]).sum()) == s["sentiment_beats_news"]
        assert (part[part["variant"] != "buy_and_hold"]["sharpe_gross"] >=
                part[part["variant"] != "buy_and_hold"]["sharpe_net"] - 1e-9).all()


# ------------------------------------------------------------ model probe

def test_readme_model_tables_match_the_probe_file():
    p = load("model_probe.json")
    text = readme()
    for row in p["headlines"]:
        assert f"| {row['headline']} | {sg(row['score'])} |" in text, row
    for row in p["similarity"]["rows"]:
        assert f"| {row['headline']} | {row['similarity']:.2f} |" in text, row
    # what the two tables are there to show
    scores = {r["headline"]: r["score"] for r in p["headlines"]}
    assert scores["Apple tops quarterly estimates"] > 0.3 and scores["Apple crushes quarterly estimates"] < -0.3
    sims = {}
    for r in p["similarity"]["rows"]:
        sims.setdefault(r["group"], []).append(r["similarity"])
    assert max(sims["opposite meaning"]) > max(sims["same meaning"])
    assert "corpus" not in p                               # the withdrawn count must not come back


def test_readme_two_model_figures_match_the_probe_file():
    st = load("model_probe.json")["stored_scores"]
    text = readme()
    before, after = st["before"], st["after"]
    for row in (
        f"| before April 2023 | {pct(before['this_model_reproduces'], 1)} | {pct(before['other_model_reproduces'], 1)} |",
        f"| from April 2023 | {pct(after['this_model_reproduces'], 1)} | {pct(after['other_model_reproduces'], 1)} |",
        f"| Stored scores dated | Reproduced by `{st['this_model']}` | Reproduced by `{st['other_model']}` |",
    ):
        assert row in text, row
    rows, zero = st["index_rows_from_change_date"], st["share_of_ticker_tagged_scores_within_0.01_of_zero"]
    for sentence in (
        f"({before['headlines']} short headlines sampled on each side, from {len(st['sample']['tickers'])} tickers",
        f"{rows['all']:,} of them or {pct(rows['share_of_index'], 1)} of the index",
        f"{pct(zero['after'], 1)} of those ticker-tagged scores are within 0.01 of zero, against {pct(zero['before'], 1)} before",
        f"({pct(rows['share_of_index'], 1)} of the index) were scored with a different model, `{st['other_model']}`",
    ):
        assert sentence in text, sentence
    assert before["headlines"] == after["headlines"]
    assert rows["all"] == rows["ticker_tagged"] + rows["market_bucket"]
    # the finding itself
    assert before["this_model_reproduces"] > 0.9 > 0.2 > before["other_model_reproduces"]
    assert after["other_model_reproduces"] > 0.9 > 0.2 > after["this_model_reproduces"]
    import headline_analyzer as ha
    assert str(ha.SCORER_CHANGE_DATE.date()) == st["change_date"]


def test_the_lead_example_is_one_the_model_reads_correctly():
    scores = {r["headline"]: r["score"] for r in load("model_probe.json")["headlines"]}
    example = "Apple tops quarterly estimates"
    assert f'python stark.py AAPL "{example}"' in readme()
    assert f'python stark.py AAPL "{example}"' in (REPO / "stark.py").read_text(encoding="utf-8")
    assert scores[example] > 0.3


# ------------------------------------- checks that need the data or the models

def test_probe_scores_reproduce_with_the_local_model():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import headline_analyzer as ha
    if ha.score_headline_live("Apple tops quarterly estimates") is None:
        pytest.skip("FinBERT is not installed or not cached here")
    for row in load("model_probe.json")["headlines"]:
        assert ha.score_headline_live(row["headline"]) == pytest.approx(row["score"], abs=0.02), row["headline"]


def test_committed_validation_matches_a_fresh_run():
    import backtester as bt
    import validate_threshold as vt
    cached = all(os.path.exists(os.path.join(vt.PRICE_CACHE, f"{t}.parquet")) for t in vt.UNIVERSE)
    if not (os.path.exists(bt.INDEX_PATH) and cached):
        pytest.skip("needs the headline index and the cached prices")
    frames, coverage = vt.build_frames(sorted(vt.UNIVERSE))
    committed = load("validation_summary.json")
    assert coverage == committed["coverage"]
    for setup, by_ticker in frames.items():
        rows = pd.DataFrame([r for t, f in by_ticker.items() for r in vt.variant_rows(setup, t, f)])
        for variant, mean in committed["setups"][setup]["mean_sharpe_net"].items():
            fresh = rows[rows["variant"] == variant]["sharpe_net"].mean()
            assert fresh == pytest.approx(mean, abs=1e-6), (setup, variant)
    head = frames[vt.HEADLINE_SETUP]
    assert str(vt.split_date(head).date()) == committed["time_split"]["split_date"]
    fresh = vt.shifted_gate_test(head, draws=committed["shifted_gate"]["draws"])
    for kind in ("sentiment", "sentiment_and_trend"):
        for cost in ("net", "gross"):
            for key, value in committed["shifted_gate"][kind][cost].items():
                assert fresh[kind][cost][key] == pytest.approx(value, abs=1e-9), (kind, cost, key)
