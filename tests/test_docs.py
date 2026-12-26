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
        "next_open": "Next-open fills, dates to March 2023 (the table above)",
        "next_open_one_model": "The same, leaving out the batch scored by the second model",
        "next_open_one_model_all_dates": "Next-open fills, all dates, leaving out that batch",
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
    for setup in ("next_open", "next_open_one_model"):
        assert (table[table["setup"] == setup]["end"] < v["scorer_change_date"]).all()
    assert (table[table["setup"] == "next_open_one_model_all_dates"]["end"] > v["scorer_change_date"]).any()

    # how far the batch scored by the other model reaches into these tickers, and what leaving it out changes
    setups = v["setups"]
    reach = v["other_model_batch"]["reach_in_these_tickers"]["before_change_date"]
    main, one, one_all = setups["next_open"], setups["next_open_one_model"], setups["next_open_one_model_all_dates"]
    beats = one["beats_buy_and_hold"]["sentiment_and_trend"]
    assert beats == one_all["beats_buy_and_hold"]["sentiment_and_trend"] and one["tickers"] == one_all["tickers"] == n
    for sentence in (
        f"Before April 2023, {pct(reach['with_other_model_score'] / reach['index_rows'], 1)} of these stocks' index "
        f"rows ({reach['with_other_model_score']:,} of {reach['index_rows']:,}) also carry a score from that model's batch",
        f"with the batch left out the rule still beats buy-and-hold in {beats} of the {n} on either set of dates",
        f"the only net figure in the main table that moves is sentiment alone, from "
        f"{sg(main['mean_sharpe_net']['sentiment'], 3)} to {sg(one['mean_sharpe_net']['sentiment'], 3)}",
    ):
        assert sentence in text, sentence
    for variant, value in main["mean_sharpe_net"].items():
        same = round(value, 3) == round(one["mean_sharpe_net"][variant], 3)
        assert same == (variant != "sentiment"), variant
    assert reach["of_which_averaged_with_this_model"] <= reach["with_other_model_score"] <= reach["index_rows"]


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
    batch = st["other_model_source_file"]
    assert (f"| Part of the scored file | Rows | Reproduced by `{st['this_model']}` "
            f"| Reproduced by `{st['other_model']}` |") in text
    dated = {"before": "dated before April 2023", "from": "dated from April 2023"}
    for g in st["groups"]:
        name = f"`{batch}`" if g["source"] == batch else "All other sources"
        row = (f"| {name}, {dated[g['dated']]} | {g['rows']:,} | {pct(g['this_model_reproduces'], 1)} "
               f"| {pct(g['other_model_reproduces'], 1)} |")
        assert row in text, row
    by = {(g["source"] == batch, g["dated"]): g for g in st["groups"]}
    assert len(by) == len(st["groups"]) == 4
    zero = {k: pct(g["share_within_0.01_of_zero"], 1) for k, g in by.items()}
    ix = st["index"]
    before, late = ix["by_date"]["before"], ix["by_date"]["from"]
    for sentence in (
        f"`{batch}` ({st['other_model_rows']:,} rows)",
        f"copies of {by[(True, 'before')]['rows'] / 1e6:.1f} million of the Kaggle headlines",
        f"({st['sample']['headlines_per_group']} short headlines sampled from each part; a score counts as "
        f"reproduced if it is within {st['sample']['tolerance']}.)",
        f"{zero[(True, 'before')]} and {zero[(True, 'from')]} of the batch's scores are within 0.01 of zero in the "
        f"two periods, against {zero[(False, 'before')]} and {zero[(False, 'from')]} for the other sources",
        f"so the batch reaches {ix['with_other_model_score']:,} of its rows ({pct(ix['share_with_other_model_score'], 1)})",
        f"- {pct(late['share_with_other_model_score'], 1)} of the rows dated from April 2023 on carry that model's score.",
        f"- {pct(before['share_with_other_model_score'], 1)} of the earlier rows do, most of them "
        f"({before['averaged_with_this_model']:,} of {before['other_model_only'] + before['averaged_with_this_model']:,}) "
        f"as an average",
        f"moves the stored score by {before['mean_shift_where_averaged']:.2f} on average and changes its sign in "
        f"{pct(before['share_changing_sign_where_averaged'], 1)} of cases",
        # the corrections table and the data section say the same thing
        f"It reaches {pct(ix['share_with_other_model_score'], 1)} of the index: "
        f"{pct(late['share_with_other_model_score'], 1)} of the rows dated from April 2023 on and "
        f"{pct(before['share_with_other_model_score'], 1)} of the earlier ones.",
        f"except for one batch of {st['other_model_rows'] / 1e6:.1f} million rows scored with a different model, "
        f"`{st['other_model']}`",
    ):
        assert sentence in text, sentence
    # the finding itself: that batch reproduces with the other model only, every other source with this one only,
    # on both sides of the date
    for g in st["groups"]:
        assert g["headlines"] == st["sample"]["headlines_per_group"]
        ours, theirs = g["this_model_reproduces"], g["other_model_reproduces"]
        if g["source"] == batch:
            assert theirs > 0.95 and ours < 0.3, g
        else:
            assert ours > 0.95 and theirs < 0.3, g
    assert st["other_model_rows"] == sum(g["rows"] for g in st["groups"] if g["source"] == batch)
    assert ix["rows"] == before["rows"] + late["rows"]
    assert ix["with_other_model_score"] == sum(d["other_model_only"] + d["averaged_with_this_model"]
                                                for d in (before, late))
    # "most" in both places it is used
    assert late["share_with_other_model_score"] > 0.5
    assert before["averaged_with_this_model"] > before["other_model_only"]
    # the claim this replaced ("everything from April 2023") must not come back
    assert "of the index) were scored with a different model" not in text
    assert "every stored score comes from" not in text
    import headline_analyzer as ha
    assert str(ha.SCORER_CHANGE_DATE.date()) == st["change_date"]
    assert ha.OTHER_MODEL_SOURCE == batch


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
    if not (os.path.exists(bt.INDEX_PATH) and os.path.exists(bt.PARQUET_PATH) and cached):
        pytest.skip("needs the headline index, the scored file and the cached prices")
    one_model, reach = vt.single_model_headlines(vt.UNIVERSE)
    frames, coverage = vt.build_frames(sorted(vt.UNIVERSE), one_model=one_model)
    committed = load("validation_summary.json")
    assert coverage == committed["coverage"]
    assert reach == committed["other_model_batch"]["reach_in_these_tickers"]
    assert set(frames) == set(committed["setups"]) and all(frames.values())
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
