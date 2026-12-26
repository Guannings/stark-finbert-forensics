"""The analyzer's arithmetic, on synthetic data: forward returns, the usual-move
baseline, the verdict, and the time window. No headline data, model or network."""
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

import headline_analyzer as ha


def make_prices(n=400, seed=5, drift=0.001):
    rng = np.random.default_rng(seed)
    sessions = pd.bdate_range("2022-01-03", periods=n)
    close = 50 * np.exp(np.cumsum(drift + 0.01 * rng.standard_normal(n)))
    open_ = np.r_[50.0, close[:-1]] * np.exp(0.003 * rng.standard_normal(n))
    return pd.DataFrame({"Open": open_, "Close": close}, index=sessions)


def test_forward_returns_start_at_the_first_open_after_the_headline_date():
    prices = make_prices()
    sessions = prices.index
    friday = sessions[sessions.dayofweek == 4][60]
    saturday = friday + pd.Timedelta(days=1)
    monday = sessions[sessions > saturday][0]
    out = ha.forward_returns_from_prices(prices, pd.Series([friday, saturday]))
    i = sessions.get_loc(monday)
    for day in (friday, saturday):                     # both are tradable at Monday's open
        row = out[pd.Timestamp(day)]
        assert row["1d"] == pytest.approx((prices["Close"].iloc[i] / prices["Open"].iloc[i] - 1) * 100)
        assert row["5d"] == pytest.approx((prices["Close"].iloc[i + 4] / prices["Open"].iloc[i] - 1) * 100)
        assert row["10d"] == pytest.approx((prices["Close"].iloc[i + 9] / prices["Open"].iloc[i] - 1) * 100)


def test_the_usual_move_uses_only_windows_that_had_already_finished():
    prices = make_prices()
    day = prices.index[300]
    entry = prices.index[301]
    base = ha.forward_returns_from_prices(prices, pd.Series([day]))[day]
    changed = prices.copy()
    changed.loc[entry:, ["Open", "Close"]] *= 1.5      # everything from the entry session on
    after = ha.forward_returns_from_prices(changed, pd.Series([day]))[day]
    for horizon in ("1d", "5d", "10d"):
        assert after[horizon + "_base"] == pytest.approx(base[horizon + "_base"])
        assert base[horizon + "_base"] is not None


def test_the_usual_move_is_missing_rather_than_guessed_without_history():
    prices = make_prices()
    early = ha.forward_returns_from_prices(prices, pd.Series([prices.index[10]]))[prices.index[10]]
    assert early["5d"] is not None and early["5d_base"] is None


def test_headlines_after_the_last_session_are_left_out():
    prices = make_prices()
    assert ha.forward_returns_from_prices(prices, pd.Series([prices.index[-1]])) == {}


def matches_on(dates, score=0.5):
    return pd.DataFrame({"headline": [f"h{i}" for i in range(len(dates))],
                         "date": pd.to_datetime(dates), "sentiment_score": score})


def test_verdict_price_leg_is_measured_against_the_usual_move():
    """A stock that gains 2% after these headlines, when it usually gains 2%
    over the same horizon, has shown nothing."""
    dates = pd.to_datetime(["2024-01-10", "2024-02-10", "2024-03-10"])
    row = {"1d": 2.0, "5d": 2.0, "10d": 2.0, "1d_base": 2.0, "5d_base": 2.0, "10d_base": 2.0}
    verdict = ha.compute_verdict(matches_on(dates, score=0.0), {d: dict(row) for d in dates})
    assert verdict["avg_5d"] == pytest.approx(2.0)
    assert verdict["excess_5d"] == pytest.approx(0.0)
    assert verdict["verdict"] == "NEUTRAL"

    # the same raw returns with no baseline available fall back to the raw figure
    raw = {d: {"1d": 2.0, "5d": 2.0, "10d": 2.0} for d in dates}
    assert ha.compute_verdict(matches_on(dates, score=0.0), raw)["verdict"] == "BULLISH"


def test_verdict_counts_events_not_headlines():
    """Ten headlines about one day are one event."""
    same_day = ha.compute_verdict(matches_on(["2024-05-03"] * 10), {})
    assert same_day["distinct_dates"] == 1
    assert same_day["effective_matches"] == pytest.approx(1.0)

    spread = ha.compute_verdict(matches_on(pd.date_range("2024-05-01", periods=10, freq="D")), {})
    assert spread["distinct_dates"] == 10
    assert 9 < spread["effective_matches"] <= 10       # ten days apart: almost equal weights

    years_apart = ha.compute_verdict(matches_on(pd.date_range("2015-01-01", periods=10, freq="365D")), {})
    assert years_apart["effective_matches"] < 2        # a 180-day half-life leaves about one


def test_strength_is_discounted_by_the_effective_number_of_events():
    one_day = ha.compute_verdict(matches_on(["2024-05-03"] * 20, score=0.9), {})
    many_days = ha.compute_verdict(matches_on(pd.date_range("2024-05-01", periods=20, freq="D"), score=0.9), {})
    assert one_day["verdict"] == many_days["verdict"] == "BULLISH"
    assert one_day["confidence"] < many_days["confidence"]


def test_a_time_window_is_counted_back_from_the_given_date():
    anchor = datetime(2026, 2, 10)
    start, end = ha.parse_time_window("1y", None, None, now=anchor)
    assert end == anchor and (anchor - start).days == 365
    start, end = ha.parse_time_window(None, "2023-01-01", "2024-01-01")
    assert (start, end) == (datetime(2023, 1, 1), datetime(2024, 1, 1))
    assert ha.parse_time_window(None, None, None) == (None, None)


def test_a_time_window_ends_at_the_tickers_own_newest_headline(monkeypatch):
    """Not at today's date, and not at the newest headline of some other ticker."""
    ends = {"BA": datetime(2024, 4, 6), None: datetime(2026, 2, 10)}
    monkeypatch.setattr(ha, "data_end_date", lambda ticker=None: ends.get(ticker))
    start, end = ha.parse_time_window("1y", None, None, ticker="BA")
    assert end == datetime(2024, 4, 6) and (end - start).days == 365
    start, end = ha.parse_time_window("1m", None, None)                  # no ticker: the dataset's newest
    assert end == datetime(2026, 2, 10)
    start, end = ha.parse_time_window("1m", None, None, ticker="ZZZZ")   # unknown ticker: the dataset's newest
    assert end == datetime(2026, 2, 10)


def test_a_headline_from_before_the_price_history_gets_no_returns():
    """It used to be given the returns of the first session there was, years later."""
    prices = make_prices()
    long_before = prices.index[0] - pd.Timedelta(days=900)
    just_before = prices.index[0] - pd.Timedelta(days=2)
    out = ha.forward_returns_from_prices(prices, pd.Series([long_before, just_before]))
    assert pd.Timestamp(long_before) not in out
    assert pd.Timestamp(just_before) in out


def test_a_few_old_dates_with_a_baseline_do_not_stand_in_for_recent_ones_without():
    recent = pd.date_range("2024-05-01", periods=9, freq="D")
    old = pd.Timestamp("2020-03-01")
    returns = {d: {"1d": 3.0, "5d": 3.0, "10d": 3.0} for d in recent}
    returns[old] = {"1d": -4.0, "5d": -4.0, "10d": -4.0, "1d_base": 0.0, "5d_base": 0.0, "10d_base": 0.0}
    verdict = ha.compute_verdict(matches_on(list(recent) + [old], score=0.0), returns)
    assert verdict["excess_5d"] is None                    # the baseline covers almost none of the weight
    assert verdict["avg_5d"] == pytest.approx(3.0, abs=0.01)
    assert verdict["verdict"] == "BULLISH"

    # when the dates with a baseline carry most of the weight, it is used
    for d in recent[:8]:
        returns[d].update({"1d_base": 3.0, "5d_base": 3.0, "10d_base": 3.0})
    verdict = ha.compute_verdict(matches_on(list(recent) + [old], score=0.0), returns)
    assert verdict["excess_5d"] == pytest.approx(0.0, abs=0.01)
    assert verdict["verdict"] == "NEUTRAL"


def test_keywords_drop_stopwords_and_duplicates():
    assert ha.extract_keywords("Apple tops the estimates, and Apple TOPS forecasts") == \
        ["apple", "tops", "estimates", "forecasts"]
