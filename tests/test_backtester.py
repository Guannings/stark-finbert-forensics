"""Timing rules of the backtester, on synthetic data.

The point of these tests is the claim in the README: a decision never uses a
headline, or a price, that did not exist when the trade was filled. They need
no headline data and no network.
"""
import numpy as np
import pandas as pd
import pytest

import backtester as bt
import validate_threshold as vt


# ----------------------------------------------------------------- helpers

def make_prices(n=160, seed=1, start="2024-01-02"):
    """A gently rising, noisy price path with separate open and close."""
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range(start, periods=n)
    close = 100 * np.exp(np.cumsum(0.002 + 0.01 * rng.standard_normal(n)))
    open_ = np.r_[100.0, close[:-1]] * np.exp(0.004 * rng.standard_normal(n))
    return pd.DataFrame({"open": open_, "close": close}, index=sessions)


def make_headlines(prices, seed=2, per_day=3):
    """Headlines at mixed times with scores around zero, on about half of the
    calendar days and with two quiet stretches longer than the 5-day forward
    fill, so the fill and its limit are exercised."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(prices.index[0], prices.index[-1], freq="D")
    keep = rng.random(len(days)) < 0.55
    keep[40:58] = False
    keep[150:172] = False
    stamps = [d + pd.Timedelta(minutes=int(m)) for d in days[keep]
              for m in rng.integers(0, 24 * 60, per_day)]
    return pd.DataFrame({"date": stamps, "sentiment_score": rng.uniform(-0.6, 0.8, len(stamps))})


def open_in_utc(session):
    """09:30 New York on a session date, as a naive UTC timestamp."""
    return (session + pd.Timedelta(hours=9, minutes=30)).tz_localize(bt.NEW_YORK).tz_convert("UTC").tz_localize(None)


def run(prices, headlines, timing, trim=True):
    return bt.run_backtest(bt.build_frame("TEST", timing=timing, prices=prices, headlines=headlines, trim=trim))


# ---------------------------------------------- which row a headline joins

SESSIONS = pd.bdate_range("2024-01-08", "2024-01-19")        # two full weeks, New York on UTC-5


@pytest.mark.parametrize("stamp, next_open, pre_open, same_close", [
    # after the open on a session day: its own row under every rule
    ("2024-01-09 15:00", "2024-01-09", "2024-01-09", "2024-01-09"),
    # 08:00 in New York: known before Tuesday's open, so "pre_open" files it with Monday
    ("2024-01-09 13:00", "2024-01-09", "2024-01-08", "2024-01-09"),
    # 17:00 in New York, after the close: still Tuesday's row, traded Wednesday's open
    ("2024-01-09 22:00", "2024-01-09", "2024-01-09", "2024-01-09"),
    # 21:00 Tuesday in New York but already Wednesday in UTC
    ("2024-01-10 02:00", "2024-01-10", "2024-01-09", "2024-01-10"),
    # a date-only stamp is never treated as early in the day
    ("2024-01-10 00:00", "2024-01-10", "2024-01-10", "2024-01-10"),
    # midnight in New York (05:00 UTC) is a date-only stamp too
    ("2024-01-10 05:00", "2024-01-10", "2024-01-10", "2024-01-10"),
    ("2024-01-10 05:01", "2024-01-10", "2024-01-10", "2024-01-10"),
    # 00:30 in New York is a real time: known before Wednesday's open
    ("2024-01-10 05:30", "2024-01-10", "2024-01-09", "2024-01-10"),
    # weekend: joins Friday's row, traded Monday's open; the published rule dropped it
    ("2024-01-13 12:00", "2024-01-12", "2024-01-12", None),
    # before the first session: left out
    ("2024-01-07 12:00", None, None, None),
])
def test_information_day(stamp, next_open, pre_open, same_close):
    stamps = pd.Series([pd.Timestamp(stamp)])
    for timing, expected in (("next_open", next_open), ("pre_open", pre_open), ("same_close", same_close)):
        got = bt.information_day(stamps, SESSIONS, timing).iloc[0]
        assert (pd.isna(got) and expected is None) or got == pd.Timestamp(expected), (timing, got)


def test_pre_open_follows_daylight_saving_time():
    sessions = pd.bdate_range("2024-07-08", "2024-07-12")        # New York on UTC-4
    stamps = pd.Series(pd.to_datetime(["2024-07-09 13:15", "2024-07-09 13:45"]))   # 09:15 and 09:45 local
    got = bt.information_day(stamps, sessions, "pre_open")
    assert list(got) == [pd.Timestamp("2024-07-08"), pd.Timestamp("2024-07-09")]


def test_a_headline_is_never_filed_before_it_exists():
    """Under the two tradable rules a headline's row is always a session whose
    NEXT open comes after the headline's stamp."""
    prices = make_prices()
    headlines = make_headlines(prices)
    sessions = prices.index
    for timing in ("next_open", "pre_open"):
        row = bt.information_day(headlines["date"], sessions, timing)
        known = row.notna()
        position = sessions.searchsorted(row[known].to_numpy())
        has_next = position + 1 < len(sessions)
        next_session = sessions[position[has_next] + 1]
        next_open_utc = (next_session + pd.Timedelta(hours=9, minutes=30)) \
            .tz_localize(bt.NEW_YORK).tz_convert("UTC").tz_localize(None)
        assert (next_open_utc.to_numpy() > headlines["date"][known].to_numpy()[has_next]).all(), timing


# ------------------------------------------------------- return accounting

def manual_frame():
    idx = pd.bdate_range("2024-03-04", periods=6)
    df = pd.DataFrame({
        "open":  [100.0, 102.0, 101.0, 105.0, 104.0, 108.0],
        "close": [101.0, 100.0, 104.0, 105.0, 107.0, 106.0],
        "signal": [1, 1, 0, 1, 0, 0],
    }, index=idx)
    df["returns"] = df["close"].pct_change()
    df["volatility_20d"] = bt.TARGET_VOLATILITY          # weight exactly 1
    return df


def test_next_open_fills_are_priced_at_the_open():
    out = bt.run_backtest(manual_frame(), timing="next_open")
    cost = bt.TRANSACTION_COST
    assert list(out["position"]) == [0, 1, 1, 0, 1, 0]    # yesterday's signal
    o, c = out["open"].to_numpy(), out["close"].to_numpy()
    expected = [
        0.0,                                               # nothing held
        c[1] / o[1] - 1 - cost,                            # bought at the open: open -> close
        c[2] / c[1] - 1,                                   # held: close -> close
        o[3] / c[2] - 1 - cost,                            # sold at the open: previous close -> open
        c[4] / o[4] - 1 - cost,                            # bought again at the open
        o[5] / c[4] - 1 - cost,                            # sold at the open
    ]
    np.testing.assert_allclose(out["strategy_returns"].to_numpy(), expected, atol=1e-12)
    np.testing.assert_allclose(out["strategy_returns_gross"].to_numpy(),
                               np.array(expected) + cost * out["turnover"].to_numpy(), atol=1e-12)


def test_same_close_is_the_published_formula():
    df = manual_frame()
    out = bt.run_backtest(df, timing="same_close")
    position = df["signal"].shift(1).fillna(0)
    turnover = position.diff().abs().fillna(position.abs())
    expected = position * df["returns"] - turnover * bt.TRANSACTION_COST
    pd.testing.assert_series_equal(out["strategy_returns"], expected, check_names=False)


def test_an_after_close_headline_cannot_earn_the_overnight_gap():
    """Good news lands after Tuesday's close and the stock opens 10% higher on
    Wednesday. Filled at Wednesday's open the rule gets none of the gap; the
    published rule, filled at Tuesday's close, pocketed it."""
    prices = make_prices(n=120, seed=3)
    day = prices.index[100]                               # the news day
    nxt = prices.index[101]
    prices.loc[nxt, "open"] = prices.loc[day, "close"] * 1.10
    prices.loc[nxt, "close"] = prices.loc[nxt, "open"]    # flat after the gap
    prices.loc[prices.index[102]:, ["open", "close"]] *= 1.10

    quiet = pd.DataFrame({"date": prices.index[60:100] + pd.Timedelta(hours=15), "sentiment_score": -0.3})
    news = pd.DataFrame({"date": [day + pd.Timedelta(hours=21, minutes=30)], "sentiment_score": [0.95]})
    headlines = pd.concat([quiet, news], ignore_index=True)

    late = run(prices, headlines, "next_open", trim=False)
    early = run(prices, headlines, "same_close", trim=False)
    assert late.loc[day, "signal"] == 1 and late.loc[day, "position"] == 0     # turns on that evening
    assert late.loc[nxt, "position"] > 0
    assert late.loc[nxt, "strategy_returns"] <= 0                               # no gap, only the cost
    assert early.loc[nxt, "strategy_returns"] > 0.05                            # the gap, earned by foresight


# ------------------------------------------------------------ no look-ahead

@pytest.mark.parametrize("timing", ["next_open", "pre_open"])
def test_results_up_to_a_date_do_not_depend_on_anything_later(timing):
    """Cut the prices after a session and the headlines at the moment that
    session's position was decided; nothing up to and including that session
    may change. A signal that read the next row's headlines, or a backward
    fill of sentiment, fails this."""
    prices = make_prices()
    headlines = make_headlines(prices)
    for cut in (prices.index[35], prices.index[62], prices.index[110], prices.index[124]):
        known_until = cut if timing == "next_open" else open_in_utc(cut)     # what the open of `cut` may use
        full = run(prices, headlines, timing, trim=False)
        short = run(prices.loc[:cut], headlines[headlines["date"] < known_until], timing, trim=False)
        assert short.index[-1] == cut
        for column in ("signal", "position", "strategy_returns", "strategy_returns_gross"):
            earlier = full.loc[:cut, column] if column != "signal" else full.loc[:cut, column].iloc[:-1]
            later = short[column] if column != "signal" else short[column].iloc[:-1]
            pd.testing.assert_series_equal(earlier, later, check_freq=False)


def scenario(news_score=-0.3, falling=False):
    """120 sessions with a headline every session at 15:00 UTC and a steady
    price path, so the state before the test day is known exactly."""
    sessions = pd.bdate_range("2024-01-02", periods=120)
    step = -0.002 if falling else 0.002
    wiggle = 0.001 * np.sin(np.arange(120))                 # keeps volatility above zero
    close = 100 * np.exp(np.cumsum(step + wiggle))
    prices = pd.DataFrame({"open": np.r_[100.0, close[:-1]], "close": close}, index=sessions)
    headlines = pd.DataFrame({"date": sessions + pd.Timedelta(hours=15), "sentiment_score": news_score})
    return prices, headlines


@pytest.mark.parametrize("timing", ["next_open", "pre_open"])
def test_good_news_during_a_session_moves_the_next_days_position_not_that_days(timing):
    prices, headlines = scenario(news_score=-0.3)           # trend up, tone negative: flat
    day, nxt = prices.index[100], prices.index[101]
    base = run(prices, headlines, timing, trim=False)
    assert base.loc[day, "position"] == 0 and base.loc[nxt, "position"] == 0

    burst = pd.DataFrame({"date": [day + pd.Timedelta(hours=15)] * 40, "sentiment_score": 0.95})
    changed = run(prices, pd.concat([headlines, burst], ignore_index=True), timing, trim=False)
    assert changed.loc[day, "signal"] == 1
    assert changed.loc[day, "position"] == 0                # not that day
    assert changed.loc[nxt, "position"] > 0                 # the next one
    pd.testing.assert_series_equal(changed.loc[:day, "strategy_returns"], base.loc[:day, "strategy_returns"])


@pytest.mark.parametrize("timing", ["next_open", "pre_open"])
def test_a_close_above_trend_moves_the_next_days_position_not_that_days(timing):
    prices, headlines = scenario(news_score=0.4, falling=True)   # tone positive, price below trend: flat
    day, nxt = prices.index[100], prices.index[101]
    base = run(prices, headlines, timing, trim=False)
    assert base.loc[day, "position"] == 0 and base.loc[nxt, "position"] == 0

    jumped = prices.copy()
    jumped.loc[day, "close"] *= 1.5
    changed = run(jumped, headlines, timing, trim=False)
    assert changed.loc[day, "signal"] == 1
    assert changed.loc[day, "position"] == 0
    assert changed.loc[nxt, "position"] > 0
    pd.testing.assert_series_equal(changed.loc[:day, "strategy_returns"].iloc[:-1],
                                   base.loc[:day, "strategy_returns"].iloc[:-1])
    # the jump itself is not earned: nothing was held through that close
    assert changed.loc[day, "strategy_returns"] == 0


def test_sentiment_is_carried_forward_five_sessions_and_never_backward():
    prices = make_prices(n=80)
    only = prices.index[40]
    headlines = pd.DataFrame({"date": [only + pd.Timedelta(hours=15)], "sentiment_score": [0.5]})
    frame = bt.build_frame("TEST", prices=prices, headlines=headlines, trim=False)
    assert frame["daily_score"].iloc[:40].isna().all()                       # nothing before the headline
    assert frame["daily_score"].iloc[40:46].notna().all() and frame["daily_score"].iloc[46:].isna().all()
    # the 3-day mean keeps the gate usable for two sessions more: seven after the headline's own
    assert frame["smooth_sentiment"].iloc[40:48].notna().all() and frame["smooth_sentiment"].iloc[48:].isna().all()


# ------------------------------------------------------- frame and variants

def test_trim_keeps_only_the_dates_the_headlines_cover():
    prices = make_prices()
    headlines = make_headlines(prices)
    headlines = headlines[(headlines["date"] >= prices.index[70]) & (headlines["date"] < prices.index[130])]
    trimmed = bt.build_frame("TEST", prices=prices, headlines=headlines)
    untrimmed = bt.build_frame("TEST", prices=prices, headlines=headlines, trim=False)
    assert trimmed.index[0] >= headlines["date"].min().normalize()
    assert trimmed.index[-1] <= headlines["date"].max().normalize()
    assert len(untrimmed) == len(prices)
    # the first and last kept rows each hold a headline
    assert trimmed["articles"].iloc[0] > 0 and trimmed["articles"].iloc[-1] > 0
    # indicators are computed before trimming, so the first kept row already has its history
    assert trimmed["SMA_50"].notna().all() and trimmed["overnight"].notna().all()


def test_a_stray_headline_from_before_the_price_history_does_not_stretch_the_frame():
    """One headline dated years before the stock was listed must not make the
    comparison start at the first price, with the rule in cash until real
    coverage begins."""
    prices = make_prices()
    headlines = make_headlines(prices)
    headlines = headlines[headlines["date"] >= prices.index[90]]
    stray = pd.DataFrame({"date": [prices.index[0] - pd.Timedelta(days=3000)], "sentiment_score": [0.2]})
    frame = bt.build_frame("TEST", prices=prices, headlines=pd.concat([stray, headlines], ignore_index=True))
    assert frame.index[0] >= prices.index[89]
    assert frame["articles"].iloc[0] > 0


def test_weekend_headlines_count_for_monday_under_the_corrected_rule():
    prices = make_prices(n=80)
    saturday = prices.index[59] + pd.offsets.Week(weekday=5)
    friday = prices.index[prices.index < saturday][-1]
    headlines = pd.DataFrame({"date": [prices.index[55] + pd.Timedelta(hours=15), saturday + pd.Timedelta(hours=12)],
                              "sentiment_score": [0.1, 0.9]})
    corrected = bt.build_frame("TEST", timing="next_open", prices=prices, headlines=headlines, trim=False)
    published = bt.build_frame("TEST", timing="same_close", prices=prices, headlines=headlines, trim=False)
    assert corrected.loc[friday, "articles"] == 1
    assert published["articles"].sum() == 1               # the weekend headline was dropped


def test_placebo_gate_is_open_exactly_when_there_is_recent_news():
    prices = make_prices()
    headlines = make_headlines(prices)
    headlines = headlines[headlines["date"] > prices.index[80]]
    frame = bt.build_frame("TEST", prices=prices, headlines=headlines, trim=False)
    news = vt.variant_signal(frame, "news")
    positive = vt.variant_signal(frame, "sentiment")
    assert news[:80].sum() == 0 and news.sum() > 0
    assert (news == frame["smooth_sentiment"].notna().to_numpy()).all()
    assert (positive <= news).all()                       # the tone gate is never open without news
    assert (vt.variant_signal(frame, "sentiment_and_trend") <= vt.variant_signal(frame, "news_and_trend")).all()


def test_slide_within_moves_values_only_among_eligible_sessions():
    values = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=bool)
    eligible = np.array([1, 1, 0, 1, 1, 0, 1, 1], dtype=bool)
    slid = vt.slide_within(values, eligible, 1)
    assert (slid[~eligible] == values[~eligible]).all()                  # the others keep what they had
    assert slid[eligible].sum() == values[eligible].sum()                # same number of open sessions
    assert list(slid[eligible]) == list(np.roll(values[eligible], 1))
    assert (vt.slide_within(values, eligible, 0) == values).all()
    assert not (slid == values).all()


def frame_with_gate(aligned: bool, seed=7):
    """A frame whose sentiment is positive exactly on the eve of an up day
    (aligned), or at random with the same frequency."""
    prices = make_prices(n=600, seed=seed)
    frame = bt.build_frame("TEST", prices=prices, headlines=make_headlines(prices, per_day=1), trim=False)
    up_tomorrow = (frame["intraday"].shift(-1) > 0).to_numpy()
    rng = np.random.default_rng(seed)
    tone = up_tomorrow if aligned else rng.permutation(up_tomorrow)
    frame["smooth_sentiment"] = np.where(tone, 0.5, -0.5)
    frame["SMA_50"] = frame["close"] * np.where(rng.random(len(frame)) < 0.6, 0.9, 1.1)   # trend on ~60% of days
    return frame


def test_slid_copies_spend_exactly_as_long_in_the_market_as_the_real_gate():
    out = vt.shifted_gate_test({"A": frame_with_gate(True), "B": frame_with_gate(False, seed=8)}, draws=25)
    for kind in ("sentiment", "sentiment_and_trend"):
        t = out[kind]["time_in_market"]
        assert t["slid_mean"] == pytest.approx(t["real"], abs=1e-12)


def test_slid_gate_test_tells_an_informative_gate_from_an_uninformative_one():
    informative = vt.shifted_gate_test({"A": frame_with_gate(True)}, draws=60)
    assert informative["sentiment"]["gross"]["real"] > informative["sentiment"]["gross"]["slid_p95"]
    assert informative["sentiment"]["gross"]["share_of_slid_at_least_as_good"] == 0
    assert informative["sentiment_and_trend"]["gross"]["share_of_slid_at_least_as_good"] == 0

    noise = vt.shifted_gate_test({"A": frame_with_gate(False)}, draws=60)
    assert noise["sentiment"]["gross"]["share_of_slid_at_least_as_good"] > 0.05      # nothing special about it


def test_threshold_sweep_respects_its_tickers_and_dates():
    days = pd.bdate_range("2020-01-01", periods=400)
    rising = pd.Series(0.001 + 0.0005 * np.sin(np.arange(400)), index=days)
    by_threshold = {0.0: {"A": rising, "B": -rising},
                    0.1: {"A": pd.concat([rising.iloc[:200], -rising.iloc[200:]]), "B": -rising}}
    assert vt.sweep(by_threshold, ["A"])[0.0] > 0 > vt.sweep(by_threshold, ["B"])[0.0]
    early = vt.sweep(by_threshold, ["A"], end=days[199])
    late = vt.sweep(by_threshold, ["A"], start=days[200])
    assert early[0.1] > 0 > late[0.1]                      # the dates are honoured
    assert early[0.0] > 0 and late[0.0] > 0
    assert vt.pick({-0.2: 0.1, 0.0: 0.3, 0.2: float("nan")}) == 0.0
    assert vt.pick({-0.2: float("nan"), 0.0: -0.5}) == 0.0


def test_split_date_halves_the_pooled_sessions():
    a = pd.DataFrame(index=pd.bdate_range("2010-01-01", periods=300))
    b = pd.DataFrame(index=pd.bdate_range("2012-01-01", periods=100))
    cut = vt.split_date({"A": a, "B": b})
    before = (a.index < cut).sum() + (b.index < cut).sum()
    assert abs(before - 200) <= 1


def test_variant_rows_keep_net_and_gross_apart():
    prices = make_prices(n=400, seed=11)
    frame = bt.build_frame("TEST", prices=prices, headlines=make_headlines(prices), trim=False)
    rows = {r["variant"]: r for r in vt.variant_rows("x", "TEST", frame)}
    assert set(rows) == set(vt.VARIANTS)
    hold = rows["buy_and_hold"]
    assert hold["time_in_market"] == 1.0
    assert hold["total_return"] == pytest.approx(prices["close"].iloc[-1] / prices["close"].iloc[0] - 1)
    for name in ("trend", "sentiment", "sentiment_and_trend"):
        df = vt.run_variant(frame, name)
        assert df["turnover"].sum() > 0
        assert rows[name]["sharpe_gross"] > rows[name]["sharpe_net"]         # costs only ever subtract
        assert rows[name]["sharpe_net"] == pytest.approx(vt.sharpe(df["strategy_returns"]))
        assert rows[name]["total_return"] == pytest.approx((1 + df["strategy_returns"].fillna(0)).prod() - 1)
    assert rows["news"]["time_in_market"] >= rows["sentiment"]["time_in_market"]


def test_overlay_forward_returns_run_from_the_open_after_the_entry_day(monkeypatch):
    prices = make_prices(n=120, seed=13)
    frame = bt.run_backtest(bt.build_frame("TEST", prices=prices, headlines=make_headlines(prices), trim=False))
    frame["smooth_sentiment"] = -1.0
    entry = 80
    frame.iloc[entry:entry + 3, frame.columns.get_loc("smooth_sentiment")] = 0.9      # one three-day zone
    frame["SMA_50"] = frame["close"] * 0.5
    monkeypatch.setattr(bt, "score_headline_live", lambda headline: 0.8)
    score, zones, summary = bt.analyze_headline_overlay("TEST", frame, "any headline")
    assert score == 0.8 and len(zones) == 3 and summary["num_signals"] == 1
    o, c = frame["open"].to_numpy(), frame["close"].to_numpy()
    assert summary["avg_1d"] == pytest.approx((c[entry + 1] / o[entry + 1] - 1) * 100)
    assert summary["avg_5d"] == pytest.approx((c[entry + 5] / o[entry + 1] - 1) * 100)
    assert summary["avg_10d"] == pytest.approx((c[entry + 10] / o[entry + 1] - 1) * 100)


def test_unknown_timing_is_refused():
    with pytest.raises(ValueError):
        bt.build_frame("TEST", timing="yesterday", prices=make_prices(), headlines=make_headlines(make_prices()))


# ------------------------------------------- leaving out the other model's batch

def scored_file(tmp_path):
    """A tiny stand-in for the scored file: every row says which source it came from."""
    batch = vt.OTHER_MODEL_SOURCE
    rows = pd.DataFrame([
        # one headline, three copies: two from the corpus and one from the batch,
        # which has the earliest stamp and the other model's score
        ("AAA", "Alpha beats estimates", "2015-03-02 00:00:00", "corpus.parquet", 0.60),
        ("AAA", "Alpha beats estimates", "2015-03-03 00:00:00", "corpus.parquet", 0.80),
        ("AAA", "Alpha beats estimates", "2015-03-01 12:00:00", batch, 0.00),
        # found only in the batch, one on each side of the change date
        ("AAA", "Alpha names new chief", "2016-01-05 00:00:00", batch, 0.01),
        ("AAA", "Alpha opens plant", "2024-02-01 00:00:00", batch, 1.00),
        # found only in the corpus, after the change date
        ("AAA", "Alpha cuts guidance", "2023-06-01 00:00:00", "corpus.parquet", -0.90),
        ("BBB", "Beta misses estimates", "2012-05-01 00:00:00", "corpus.parquet", -0.70),
        # a parse-failure date, which the loaders drop
        ("BBB", "Beta undated", "1969-12-31 00:00:00", "corpus.parquet", 0.30),
        # a ticker nobody asks for
        ("CCC", "Gamma wins contract", "2012-05-01 00:00:00", "corpus.parquet", 0.50),
    ], columns=["ticker", "headline", "date", "source_file", "sentiment_score"])
    rows["date"] = pd.to_datetime(rows["date"])
    path = tmp_path / "scored.parquet"
    rows.to_parquet(path)
    return str(path)


def test_single_model_headlines_leave_out_the_other_models_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(bt, "PARQUET_PATH", scored_file(tmp_path))
    headlines, reach = vt.single_model_headlines(["aaa", "BBB"])
    assert set(headlines) == {"AAA", "BBB"}
    a = headlines["AAA"]
    # the batch's copy is gone before the copies are averaged and dated; a headline found only there is gone
    assert list(pd.to_datetime(a["date"])) == [pd.Timestamp("2015-03-02"), pd.Timestamp("2023-06-01")]
    assert list(a["sentiment_score"]) == pytest.approx([0.70, -0.90])
    b = headlines["BBB"]
    assert list(pd.to_datetime(b["date"])) == [pd.Timestamp("2012-05-01")]
    # what the index holds for these two tickers, and how much of it that batch touches
    assert reach == {
        "before_change_date": {"index_rows": 3, "with_other_model_score": 2, "of_which_averaged_with_this_model": 1},
        "from_change_date": {"index_rows": 2, "with_other_model_score": 1, "of_which_averaged_with_this_model": 0},
    }


def test_single_model_headlines_need_the_scored_file(tmp_path, monkeypatch):
    monkeypatch.setattr(bt, "PARQUET_PATH", str(tmp_path / "not_here.parquet"))
    assert vt.single_model_headlines(["AAA"]) == ({}, {})


def test_set_ups_that_leave_the_batch_out_use_only_the_single_model_headlines(monkeypatch):
    prices = make_prices(n=700, start="2021-01-04")
    stored = make_headlines(prices)
    monkeypatch.setattr(bt, "load_headline_scores", lambda ticker: stored)
    monkeypatch.setattr(vt, "load_prices", lambda ticker, first, refresh=False: prices)
    needs = [name for name, cfg in vt.SETUPS.items() if cfg.get("one_model")]
    assert needs and vt.HEADLINE_SETUP not in needs

    frames, _ = vt.build_frames(["TEST"])
    assert all(not frames[name] for name in needs)                 # nothing to build them from
    assert frames[vt.HEADLINE_SETUP]

    # hand over single-model headlines that differ from the stored ones: opposite sign
    flipped = stored.assign(sentiment_score=-stored["sentiment_score"])
    frames, _ = vt.build_frames(["TEST"], one_model={"TEST": flipped})
    for name in needs:
        frame, cfg = frames[name]["TEST"], vt.SETUPS[name]
        twin = bt.build_frame("TEST", timing=cfg["timing"], trim=cfg["trim"], prices=prices,
                              headlines=flipped[pd.to_datetime(flipped["date"]) < cfg["headlines_before"]]
                              if "headlines_before" in cfg else flipped)
        pd.testing.assert_series_equal(frame["daily_score"], twin["daily_score"])
        if "headlines_before" in cfg:
            assert frame.index[-1] < cfg["headlines_before"]
    # and the set-ups that read the index are untouched by them
    again, _ = vt.build_frames(["TEST"])
    pd.testing.assert_frame_equal(frames[vt.HEADLINE_SETUP]["TEST"], again[vt.HEADLINE_SETUP]["TEST"])
