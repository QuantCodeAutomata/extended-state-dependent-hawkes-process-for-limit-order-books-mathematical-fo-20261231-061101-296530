"""Volatility signature plots (Sections 4.2 and 4.5).

The realized volatility at sampling interval tau is the sum of squared mid-price
returns over previous-tick samples, per second of the estimation window. Returns are
mid-price changes relative to the mid-price at the start of the window.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config
from src.events import ANALYSIS_BOUNDS, DayEvents
from src.models import Model
from src.simulate import simulate_path


@dataclass(frozen=True)
class Ensemble:
    """Simulated replications of the sample.

    ``curves`` (paths, taus) holds each path's signature averaged over its sessions,
    ``events_per_session`` has shape (paths, sessions), ``diverged`` (paths,) marks
    paths with at least one session that was cut and ``moves`` (3,) sums the
    ``move_statistics`` of all simulated sessions.
    """

    curves: np.ndarray
    events_per_session: np.ndarray
    diverged: np.ndarray
    moves: np.ndarray


def move_statistics(time: np.ndarray, change: np.ndarray, start: float,
                    end: float) -> np.ndarray:
    """Mid-price moves inside ``[start, end)``.

    Returns the sum of sign products of consecutive moves (negative for reversals), the
    number of consecutive pairs and the number of moves.
    """
    signs = np.sign(change[(time >= start) & (time < end) & (change != 0)])
    return np.array([np.sum(signs[1:] * signs[:-1]), max(len(signs) - 1, 0), len(signs)])


def move_table(sessions: list[DayEvents], ensembles: dict[str, "Ensemble"]) -> pd.DataFrame:
    """Mean sign product of consecutive mid moves and moves per session by source."""
    observed = sum(
        move_statistics(s.quote_time[1:], np.diff(s.quote_mid), *ANALYSIS_BOUNDS)
        for s in sessions
    )
    totals = {"Real data": (observed, len(sessions))}
    totals.update({name: (e.moves, e.events_per_session.size) for name, e in ensembles.items()})
    rows = [(name, total[0] / total[1] if total[1] else np.nan, total[2] / count)
            for name, (total, count) in totals.items()]
    return pd.DataFrame(rows, columns=["source", "mean_sign_product", "mid_moves_per_session"])


def realized_volatility(time: np.ndarray, change: np.ndarray, open_mid: float,
                        taus: np.ndarray, start: float, end: float) -> np.ndarray:
    """Realized volatility of a piecewise constant mid-price for every ``tau``.

    ``change[n]`` is the mid-price change at ``time[n]`` (sorted). Only the sampled
    increments inside ``[start, end)`` enter, so tau needs no explicit grid.
    """
    if end <= start or open_mid <= 0 or np.any(taus <= 0):
        raise ValueError("need end > start, a positive mid-price and positive taus")
    keep = (time >= start) & (time < end) & (change != 0)
    offset, moves = time[keep] - start, change[keep] / open_mid
    out = np.zeros(len(taus))
    if len(moves) == 0:
        return out
    for i, tau in enumerate(taus):
        bins = np.floor(offset / tau).astype(np.int64)
        first = np.flatnonzero(np.concatenate([[True], bins[1:] != bins[:-1]]))
        out[i] = np.sum(np.add.reduceat(moves, first) ** 2)
    return out / (end - start)


def opening_mids(sessions: list[DayEvents]) -> np.ndarray:
    """Mid-price prevailing at the start of the estimation window of each session."""
    start = ANALYSIS_BOUNDS[0]
    index = [max(np.searchsorted(s.quote_time, start, side="right") - 1, 0) for s in sessions]
    return np.array([s.quote_mid[i] for s, i in zip(sessions, index)])


def initial_states(sessions: list[DayEvents]) -> np.ndarray:
    """Book state at the start of each session."""
    return np.array([session.prev_state[0] for session in sessions])


def empirical_signature(sessions: list[DayEvents],
                        taus: np.ndarray = np.array(config.TAU_GRID)) -> np.ndarray:
    """Signature curve of every observed session, shape (days, taus)."""
    start, end = ANALYSIS_BOUNDS
    curves = [
        realized_volatility(s.quote_time[1:], np.diff(s.quote_mid), mid, taus, start, end)
        for s, mid in zip(sessions, opening_mids(sessions))
    ]
    return np.array(curves)


def simulated_signature(
    model: Model,
    sessions: list[DayEvents],
    n_paths: int,
    seed: int = config.SEED,
    taus: np.ndarray = np.array(config.TAU_GRID),
) -> Ensemble:
    """Ensemble of paths, each simulating one session per observed session.

    Session ``d`` of every path starts from the book state and mid-price of observed
    session ``d``. A diverged session is evaluated up to the time at which it was cut.
    """
    if n_paths <= 0:
        raise ValueError("n_paths must be positive")
    start, end = ANALYSIS_BOUNDS
    mids, states = opening_mids(sessions), initial_states(sessions)
    mean_events = np.mean([len(session.time) for session in sessions])
    max_events = int(config.MAX_EVENTS_MULTIPLE * mean_events)
    curves = np.full((n_paths, len(taus)), np.nan)
    events_per_session = np.zeros((n_paths, len(sessions)), dtype=np.int64)
    diverged = np.zeros(n_paths, dtype=bool)
    moves = np.zeros(3)
    for i in range(n_paths):
        by_session = np.full((len(sessions), len(taus)), np.nan)
        for d in range(len(sessions)):
            path = simulate_path(model, int(states[d]), end, max_events,
                                 seed + i * len(sessions) + d)
            events_per_session[i, d] = len(path.time)
            diverged[i] |= path.diverged
            stop = min(end, path.end_time)
            if stop > start:
                by_session[d] = realized_volatility(path.time, path.dmid, mids[d], taus,
                                                    start, stop)
                moves += move_statistics(path.time, path.dmid, start, stop)
        curves[i] = np.nanmean(by_session, axis=0)
    return Ensemble(curves, events_per_session, diverged, moves)


def signature_table(empirical: np.ndarray, ensembles: dict[str, Ensemble],
                    taus: np.ndarray = np.array(config.TAU_GRID)) -> pd.DataFrame:
    """Mean and SD of the realized volatility per sampling interval and source.

    ``empirical`` has shape (days, taus); the SD is across days for the market data
    and across ensemble paths (sample averages) for a model.
    """
    table = pd.DataFrame({"tau_s": taus})
    curves = {"Real data": empirical}
    curves.update({name: ensemble.curves for name, ensemble in ensembles.items()})
    for name, values in curves.items():
        table[f"{name} mean"] = np.nanmean(values, axis=0)
        table[f"{name} sd"] = np.nanstd(values, axis=0, ddof=1) if len(values) > 1 else 0.0
    return table


def stability_table(ensembles: dict[str, Ensemble], sessions: list[DayEvents]) -> pd.DataFrame:
    """Divergent paths and simulated event counts per session of every ensemble."""
    empirical = float(np.mean([len(session.time) for session in sessions]))
    rows = [
        (name, len(e.curves), e.events_per_session.shape[1], int(e.diverged.sum()),
         float(np.mean(e.events_per_session)), int(np.max(e.events_per_session)), empirical)
        for name, e in ensembles.items()
    ]
    return pd.DataFrame(rows, columns=["model", "paths", "sessions_per_path",
                                       "diverged_paths", "mean_events", "max_events",
                                       "empirical_mean_events"])


def value_at(table: pd.DataFrame, column: str, tau: float) -> float:
    """Entry of ``column`` at the sampling interval ``tau``."""
    match = table.loc[np.isclose(table["tau_s"], tau, rtol=1e-9, atol=0.0), column]
    if len(match) != 1:
        raise KeyError(f"tau={tau} is not on the sampling grid")
    return float(match.iloc[0])
