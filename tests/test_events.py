"""Event classification of Section 2.3 on hand-built quotes and trades."""

import numpy as np
import pytest

from src import config, events

SECOND = 1_000_000_000


def day_data(quotes: list[tuple], trades: list[tuple]) -> dict[str, np.ndarray]:
    """``quotes`` are (seconds, bid, ask, bid size, ask size); ``trades`` (seconds, price)."""
    q = np.array(quotes, dtype=float)
    t = np.array(trades, dtype=float).reshape(-1, 2)
    return {
        "q_sip_timestamp": (q[:, 0] * SECOND).astype(np.int64),
        "q_bid_price": q[:, 1], "q_ask_price": q[:, 2],
        "q_bid_size": q[:, 3], "q_ask_size": q[:, 4],
        "t_sip_timestamp": (t[:, 0] * SECOND).astype(np.int64),
        "t_price": t[:, 1],
        "t_size": np.ones(len(t)),
        "t_exchange": np.full(len(t), 11),
    }


def classify(quotes: list[tuple], trades: list[tuple] = ()) -> tuple[list[str], events.DayEvents]:
    result = events.classify_day(day_data(quotes, list(trades)), "2020-10-01", 0)
    return [events.EVENT_TYPES[e] for e in result.etype], result


START = (1.0, 4.00, 4.01, 10, 10)


@pytest.mark.parametrize(
    "quote, trade, expected",
    [
        ((2.0, 4.00, 4.01, 7, 10), [(2.0, 4.00)], "NMS"),
        ((2.0, 4.00, 4.01, 10, 7), [(2.0, 4.01)], "NMB"),
        ((2.0, 4.00, 4.01, 12, 10), [], "NLB"),
        ((2.0, 4.00, 4.01, 10, 12), [], "NLS"),
        ((2.0, 4.00, 4.01, 7, 10), [], "NCB"),
        ((2.0, 4.00, 4.01, 10, 7), [], "NCS"),
        ((2.0, 3.99, 4.01, 5, 10), [(2.0, 4.00)], "AMS"),
        ((2.0, 4.00, 4.02, 10, 5), [(2.0, 4.01)], "AMB"),
        ((2.0, 3.99, 4.01, 5, 10), [], "ACB"),
        ((2.0, 4.00, 4.02, 10, 5), [], "ACS"),
    ],
)
def test_single_update_types(quote, trade, expected):
    names, day = classify([START, quote], trade)
    assert names == [expected]
    widened = expected in ("AMS", "AMB", "ACS", "ACB")
    assert day.state.tolist() == [int(widened)]
    assert day.prev_state.tolist() == [0]


def test_price_improvement_narrows_the_spread_and_moves_the_mid():
    wide = (1.0, 4.00, 4.02, 10, 10)
    names, day = classify([wide, (2.0, 4.01, 4.02, 5, 10)])
    assert names == ["ALB"]
    assert day.prev_state.tolist() == [1] and day.state.tolist() == [0]
    assert day.dmid[0] == pytest.approx(0.005)


@pytest.mark.parametrize(
    "quotes, trades",
    [
        ([START, (2.0, 3.99, 4.00, 5, 3)], [(2.0, 4.00)]),
        ([START, (2.0, 3.99, 4.01, 5, 10), (2.001, 3.99, 4.00, 5, 3)], [(2.0, 4.00)]),
    ],
)
def test_marketable_limit_sell_in_one_or_two_updates(quotes, trades):
    names, day = classify(quotes, trades)
    assert names == ["MLS"]
    assert day.state.tolist() == [0]
    assert day.dmid[0] == pytest.approx(-0.01)


def test_trade_without_quote_change_is_a_non_aggressive_market_order():
    names, day = classify([START, (5.0, 4.00, 4.01, 10, 12)], [(3.0, 4.00)])
    assert names == ["NMS", "NLS"]
    assert day.dmid.tolist() == [0.0, 0.0]


def test_off_exchange_prints_are_ignored():
    data = day_data([START, (5.0, 4.00, 4.01, 10, 12)], [(3.0, 4.00)])
    data["t_exchange"][:] = config.OFF_EXCHANGE_ID
    result = events.classify_day(data, "2020-10-01", 0)
    assert [events.EVENT_TYPES[e] for e in result.etype] == ["NLS"]


def test_crossed_and_one_sided_quotes_are_dropped():
    data = day_data([START, (2.0, 4.02, 4.01, 5, 5), (3.0, 0.0, 4.01, 0, 5), START], [])
    quotes = events.clean_quotes(data, 0)
    assert len(quotes["time"]) == 1


def test_strictly_increasing_times_keep_the_minimum_spacing():
    out = events.strictly_increasing([1.0, 1.0, 1.0, 2.0], config.TIME_RESOLUTION_S)
    assert np.all(np.diff(out) >= config.TIME_RESOLUTION_S * 0.999)
    assert out[-1] == 2.0


def test_trading_days_skip_exchange_holidays():
    days = events.trading_days()
    assert len(days) == 64
    assert not set(config.EXCHANGE_HOLIDAYS) & set(days)


def test_stack_sessions_offsets(random_sample):
    assert random_sample.offsets.tolist() == [0, 300, 550]
    assert random_sample.n_days == 2


def test_stack_sessions_rejects_empty_input():
    with pytest.raises(ValueError):
        events.stack_sessions([])


@pytest.mark.market_data
def test_market_slice_obeys_book_geometry(market_sessions):
    sample = events.stack_sessions(market_sessions)
    names = np.array(events.EVENT_TYPES)[sample.etype]
    improving = np.isin(names, ["ALS", "ALB"])
    assert improving.any() and np.all(sample.prev_state[improving] == 1)
    removing = np.isin(names, ["AMS", "AMB", "ACS", "ACB"])
    assert np.all(sample.state[removing] == 1)
    for session in market_sessions:
        assert np.all(np.diff(session.time) > 0)
        assert session.time[0] >= 0
        assert session.time[-1] < events.ANALYSIS_BOUNDS[1] + 1.0
