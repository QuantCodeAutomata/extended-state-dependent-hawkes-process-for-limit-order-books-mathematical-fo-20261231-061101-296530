"""The 14-type order-book event stream and the two-regime LOB state (Section 2.3).

Events are reconstructed from best bid/offer updates and trades. ``S`` types are sell
orders, ``B`` types buy orders. The state is 0 for a one-tick spread (x = 1) and 1 for
a spread of two or more ticks (x = 2+).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from data.data_loader import DayData, load_day, session_bounds_ns
from src import config

EVENT_TYPES = (
    "NMS", "NMB", "NLS", "NLB", "NCS", "NCB", "AMS", "AMB",
    "ALS", "ALB", "ACS", "ACB", "MLS", "MLB",
)
N_TYPES = len(EVENT_TYPES)
N_STATES = 2
STATE_LABELS = ("x=1", "x=2+")
TYPE_INDEX = {name: index for index, name in enumerate(EVENT_TYPES)}


@dataclass(frozen=True)
class DayEvents:
    """One session; times are seconds since the start of the pre-sampling window.

    ``state`` is the state after each event and ``prev_state`` the state before it.
    ``dmid`` is the mid-price change of the event in price units. ``quote_time`` and
    ``quote_mid`` hold the two-sided book used for the empirical signature plot.
    """

    day: str
    time: np.ndarray
    etype: np.ndarray
    state: np.ndarray
    prev_state: np.ndarray
    dmid: np.ndarray
    quote_time: np.ndarray
    quote_mid: np.ndarray


def seconds_after_open(clock: str) -> float:
    """Seconds between the start of the pre-sampling window and ``clock`` (HH:MM)."""
    start = pd.Timestamp(f"2000-01-03 {config.BURN_IN_START}")
    return (pd.Timestamp(f"2000-01-03 {clock}") - start).total_seconds()


ANALYSIS_BOUNDS = (
    seconds_after_open(config.ANALYSIS_START),
    seconds_after_open(config.ANALYSIS_END),
)


def trading_days(start: str = config.SAMPLE_START, end: str = config.SAMPLE_END) -> list[str]:
    """Exchange trading days from ``start`` to ``end`` inclusive."""
    days = pd.bdate_range(start, end).strftime("%Y-%m-%d")
    return [day for day in days if day not in config.EXCHANGE_HOLIDAYS]


def clean_quotes(data: DayData, origin_ns: int) -> dict[str, np.ndarray]:
    """Two-sided, uncrossed quotes with consecutive duplicates removed.

    Prices are returned in ticks and times in seconds since ``origin_ns``.
    """
    bid = np.rint(data["q_bid_price"] / config.TICK_SIZE).astype(np.int64)
    ask = np.rint(data["q_ask_price"] / config.TICK_SIZE).astype(np.int64)
    bid_size, ask_size = data["q_bid_size"], data["q_ask_size"]
    valid = (bid > 0) & (ask > bid) & (bid_size > 0) & (ask_size > 0)
    book = np.column_stack([bid, ask, bid_size, ask_size])[valid]
    time = (data["q_sip_timestamp"][valid] - origin_ns) * 1e-9
    changed = np.ones(len(book), dtype=bool)
    changed[1:] = np.any(book[1:] != book[:-1], axis=1)
    book, time = book[changed], time[changed]
    return {
        "time": time,
        "bid": book[:, 0].astype(np.int64),
        "ask": book[:, 1].astype(np.int64),
        "bid_size": book[:, 2],
        "ask_size": book[:, 3],
    }


def lit_trades(data: DayData, origin_ns: int) -> dict[str, np.ndarray]:
    """Exchange-executed trades (off-exchange prints consume no displayed liquidity)."""
    keep = (data["t_exchange"] != config.OFF_EXCHANGE_ID) & (data["t_size"] > 0)
    return {
        "time": (data["t_sip_timestamp"][keep] - origin_ns) * 1e-9,
        "price": data["t_price"][keep] / config.TICK_SIZE,
    }


def _spread_state(bid: int, ask: int) -> int:
    return 0 if ask - bid <= 1 else 1


def _update_events(
    prev: tuple[int, int, float, float],
    new: tuple[int, int, float, float],
    sold: bool,
    bought: bool,
) -> list[tuple[str, int, int]]:
    """Events of one quote update as ``(type, bid, ask)`` of the book after each event.

    Removals of liquidity precede additions, so that a price improvement always
    happens inside an already widened or wide spread. ``sold``/``bought`` tell
    whether a trade is attributed to the reduction of the bid/ask side.
    """
    bid, ask, bid_size, ask_size = prev
    new_bid, new_ask, new_bid_size, new_ask_size = new
    removals: list[str] = []
    additions: list[str] = []
    if new_bid < bid:
        removals.append("AMS" if sold else "ACB")
    elif new_bid == bid and new_bid_size < bid_size:
        removals.append("NMS" if sold else "NCB")
    if new_ask > ask:
        removals.append("AMB" if bought else "ACS")
    elif new_ask == ask and new_ask_size < ask_size:
        removals.append("NMB" if bought else "NCS")
    if new_bid > bid:
        additions.append("ALB")
    elif new_bid == bid and new_bid_size > bid_size:
        additions.append("NLB")
    if new_ask < ask:
        additions.append("ALS")
    elif new_ask == ask and new_ask_size > ask_size:
        additions.append("NLS")

    events: list[tuple[str, int, int]] = []
    # A marketable limit order consumes the best quote and posts its remainder there.
    if "AMS" in removals and "ALS" in additions and new_ask <= bid:
        removals.remove("AMS")
        additions.remove("ALS")
        bid, ask = new_bid, new_ask
        events.append(("MLS", bid, ask))
    if "AMB" in removals and "ALB" in additions and new_bid >= ask:
        removals.remove("AMB")
        additions.remove("ALB")
        bid, ask = new_bid, new_ask
        events.append(("MLB", bid, ask))
    for name in removals + additions:
        if name in ("AMS", "ACB", "ALB"):
            bid = new_bid
        if name in ("AMB", "ACS", "ALS"):
            ask = new_ask
        events.append((name, bid, ask))
    return events


def _quote_events(quotes: dict, trades: dict) -> tuple[list[list], np.ndarray]:
    """Events caused by quote updates, and the mask of trades attributed to them."""
    time, price = trades["time"], trades["price"]
    used = np.zeros(len(time), dtype=bool)
    book = list(zip(quotes["bid"].tolist(), quotes["ask"].tolist(),
                    quotes["bid_size"].tolist(), quotes["ask_size"].tolist()))
    low = np.searchsorted(time, quotes["time"] - config.MATCH_WINDOW_S, side="left")
    high = np.searchsorted(time, quotes["time"] + config.MATCH_WINDOW_S, side="right")
    # Each record: [time, type, bid after, ask after, bid before].
    events: list[list] = []
    for i in range(1, len(book)):
        prev, new = book[i - 1], book[i]
        sells: list[int] = []
        buys: list[int] = []
        bid_reduced = new[0] < prev[0] or (new[0] == prev[0] and new[2] < prev[2])
        ask_reduced = new[1] > prev[1] or (new[1] == prev[1] and new[3] < prev[3])
        for k in range(low[i], high[i]):
            if used[k]:
                continue
            if bid_reduced and price[k] <= prev[0] + 1e-6:
                sells.append(k)
            elif ask_reduced and price[k] >= prev[1] - 1e-6:
                buys.append(k)
        used[sells] = True
        used[buys] = True
        # A sweep shows up as several quote updates, so the update that exhausts a
        # level may follow the one to which its trades were first attributed.
        window_price = price[low[i]:high[i]]
        sold = bool(sells) or (new[0] < prev[0] and np.any(window_price <= prev[0] + 1e-6))
        bought = bool(buys) or (new[1] > prev[1] and np.any(window_price >= prev[1] - 1e-6))
        bid_before = prev[0]
        for name, bid, ask in _update_events(prev, new, sold, bought):
            events.append([quotes["time"][i], name, bid, ask, bid_before])
    return events, used


def _merge_split_marketable_orders(events: list[list]) -> list[list]:
    """Join an aggressive market order and the limit remainder reported in a later update."""
    merged: list[list] = []
    for event in events:
        if merged and event[0] - merged[-1][0] <= config.MATCH_WINDOW_S:
            last = merged[-1]
            sell = last[1] == "AMS" and event[1] == "ALS" and event[3] <= last[4]
            # For buys the consumed ask was at least one tick above the earlier bid.
            buy = last[1] == "AMB" and event[1] == "ALB" and event[2] >= last[5]
            if sell or buy:
                last[1] = "MLS" if sell else "MLB"
                last[2], last[3] = event[2], event[3]
                continue
        # Keep the ask before the event for the buy-side test above.
        previous_ask = merged[-1][3] if merged else event[3]
        merged.append([*event[:5], previous_ask])
    return merged


def _unmatched_trade_events(quotes: dict, trades: dict, used: np.ndarray) -> list[list]:
    """Market orders that left the displayed best quote unchanged (NMS/NMB)."""
    events: list[list] = []
    last_time = {"NMS": -np.inf, "NMB": -np.inf}
    index = np.searchsorted(quotes["time"], trades["time"], side="right") - 1
    for k in np.flatnonzero(~used & (index >= 0)):
        bid, ask = int(quotes["bid"][index[k]]), int(quotes["ask"][index[k]])
        price, time = trades["price"][k], trades["time"][k]
        if price <= bid + 1e-6:
            name = "NMS"
        elif price >= ask - 1e-6:
            name = "NMB"
        else:
            continue
        # Fills reported within the time resolution belong to one order.
        if time - last_time[name] > config.TIME_RESOLUTION_S:
            events.append([time, name, bid, ask])
        last_time[name] = time
    return events


def strictly_increasing(time: np.ndarray, spacing: float) -> np.ndarray:
    """Shift ties forward so that consecutive times differ by at least ``spacing``."""
    out = np.array(time, dtype=float)
    for i in range(1, len(out)):
        if out[i] < out[i - 1] + spacing:
            out[i] = out[i - 1] + spacing
    return out


def classify_day(data: DayData, day: str, origin_ns: int) -> DayEvents:
    """Reconstruct the event stream of one session from raw quotes and trades."""
    quotes = clean_quotes(data, origin_ns)
    if len(quotes["time"]) < 2:
        raise ValueError(f"{day}: fewer than two valid quotes")
    trades = lit_trades(data, origin_ns)
    quote_events, used = _quote_events(quotes, trades)
    records = _merge_split_marketable_orders(quote_events)
    records += _unmatched_trade_events(quotes, trades, used)
    records.sort(key=lambda event: event[0])

    n_events = len(records)
    etype = np.empty(n_events, dtype=np.int64)
    state = np.empty(n_events, dtype=np.int64)
    dmid = np.zeros(n_events)
    bid, ask = int(quotes["bid"][0]), int(quotes["ask"][0])
    first_state = _spread_state(bid, ask)
    mid = 0.5 * (bid + ask)
    for n, record in enumerate(records):
        name = record[1]
        etype[n] = TYPE_INDEX[name]
        # Trades that leave the quote unchanged keep the prevailing book.
        if name in ("NMS", "NMB") and len(record) == 4:
            state[n] = state[n - 1] if n else first_state
            continue
        bid, ask = record[2], record[3]
        state[n] = _spread_state(bid, ask)
        new_mid = 0.5 * (bid + ask)
        dmid[n] = (new_mid - mid) * config.TICK_SIZE
        mid = new_mid
    prev_state = np.concatenate([[first_state], state[:-1]]).astype(np.int64)
    time = strictly_increasing([record[0] for record in records], config.TIME_RESOLUTION_S)
    return DayEvents(
        day=day,
        time=time,
        etype=etype,
        state=state,
        prev_state=prev_state,
        dmid=dmid,
        quote_time=quotes["time"],
        quote_mid=0.5 * (quotes["bid"] + quotes["ask"]) * config.TICK_SIZE,
    )


def load_sessions(ticker: str, days: list[str]) -> list[DayEvents]:
    """Event streams of ``ticker`` for every day, from the pre-sampling start on."""
    sessions = []
    for day in days:
        data = load_day(ticker, day, config.BURN_IN_START, config.ANALYSIS_END)
        origin_ns, _ = session_bounds_ns(day, config.BURN_IN_START, config.ANALYSIS_END)
        sessions.append(classify_day(data, day, origin_ns))
    return sessions


@dataclass(frozen=True)
class EventSample:
    """All sessions concatenated; day ``d`` spans ``offsets[d]:offsets[d + 1]``."""

    time: np.ndarray
    etype: np.ndarray
    state: np.ndarray
    prev_state: np.ndarray
    dmid: np.ndarray
    offsets: np.ndarray

    @property
    def n_days(self) -> int:
        return len(self.offsets) - 1

    def in_window(self) -> np.ndarray:
        """Mask of the events inside the estimation window."""
        start, end = ANALYSIS_BOUNDS
        return (self.time >= start) & (self.time < end)


def stack_sessions(sessions: list[DayEvents]) -> EventSample:
    """Concatenate sessions into one sample with day offsets."""
    if not sessions:
        raise ValueError("no sessions")
    lengths = [len(session.time) for session in sessions]
    fields = ("time", "etype", "state", "prev_state", "dmid")
    arrays = {name: np.concatenate([getattr(s, name) for s in sessions]) for name in fields}
    return EventSample(offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64), **arrays)
