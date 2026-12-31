"""State transitions, physical gates, state occupancy and price impacts.

Arrays are indexed ``[event type e, previous state x, next state x']``.
"""

import numpy as np

from src.events import ANALYSIS_BOUNDS, N_STATES, N_TYPES, EventSample


def transition_counts(sample: EventSample) -> np.ndarray:
    """N_e(x, x'): events of type e inside the window that moved state x to x'."""
    keep = sample.in_window()
    counts = np.zeros((N_TYPES, N_STATES, N_STATES), dtype=np.int64)
    np.add.at(counts, (sample.etype[keep], sample.prev_state[keep], sample.state[keep]), 1)
    return counts


def kkt_transition(counts: np.ndarray) -> np.ndarray:
    """Theorem 3.2: zero for parents never observed, else empirical frequencies."""
    totals = counts.sum(axis=2, keepdims=True)
    phi = np.divide(counts, totals, out=np.zeros(counts.shape), where=totals > 0)
    assert np.all(np.isin(np.round(phi.sum(axis=2), 9), (0.0, 1.0)))
    return phi


def unconstrained_transition(counts: np.ndarray, pseudo_count: float) -> np.ndarray:
    """Standard state-dependent Hawkes: every row sums to one with all cells positive."""
    if pseudo_count <= 0:
        raise ValueError("pseudo_count must be positive")
    smoothed = counts + pseudo_count
    return smoothed / smoothed.sum(axis=2, keepdims=True)


def gates(phi: np.ndarray) -> np.ndarray:
    """Phi_{e,x} = sum over x' of phi_e(x, x'), one of {0, 1}, shape (types, states)."""
    total = phi.sum(axis=2)
    assert np.all(np.isclose(total, 0.0) | np.isclose(total, 1.0))
    return (total > 0.5).astype(np.int64)


def state_occupancy(sample: EventSample) -> np.ndarray:
    """Share of the estimation window spent in each state (time-weighted Pi(x))."""
    start, end = ANALYSIS_BOUNDS
    occupancy = np.zeros(N_STATES)
    for day in range(sample.n_days):
        lo, hi = sample.offsets[day], sample.offsets[day + 1]
        if hi == lo:
            continue
        edges = np.clip(np.concatenate([[0.0], sample.time[lo:hi], [end]]), start, end)
        states = np.concatenate([[sample.prev_state[lo]], sample.state[lo:hi]])
        np.add.at(occupancy, states, np.diff(edges))
    return occupancy / occupancy.sum()


def event_occupancy(sample: EventSample) -> np.ndarray:
    """Share of events inside the window that leave the book in each state."""
    states = sample.state[sample.in_window()]
    return np.bincount(states, minlength=N_STATES) / len(states)


def price_impact(sample: EventSample) -> tuple[np.ndarray, np.ndarray]:
    """Mean mid-price change Delta M(e, x) of eq. (12) and its state-free version.

    Returns arrays of shape (types, states) and (types,). A (type, state) pair that
    never occurs takes the state-free mean of its type.
    """
    keep = sample.in_window()
    total = np.zeros((N_TYPES, N_STATES))
    count = np.zeros((N_TYPES, N_STATES))
    index = (sample.etype[keep], sample.prev_state[keep])
    np.add.at(total, index, sample.dmid[keep])
    np.add.at(count, index, 1)
    pooled = total.sum(axis=1) / np.maximum(count.sum(axis=1), 1)
    by_state = np.where(count > 0, total / np.maximum(count, 1), pooled[:, None])
    return by_state, pooled
