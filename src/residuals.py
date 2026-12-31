"""Time-change residuals and their diagnostics (Sections 3.7 and 4.4).

Compensators accumulate over the estimation windows of all sessions laid end to end,
so that a residual may span two sessions; rare channels would otherwise be lost.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox

from src import config
from src import hawkes
from src.events import ANALYSIS_BOUNDS, N_TYPES, EventSample
from src.models import Model


@dataclass(frozen=True)
class Residuals:
    """Residual streams of one model.

    ``by_type[e]`` holds the event-wise residuals of type e and ``by_channel[e][x]``
    the total residuals of events of type e that resulted in state x. ``exposure``
    (types, states) is the integral of lambda_e over the time spent in each state.
    """

    by_type: list[np.ndarray]
    by_channel: list[list[np.ndarray]]
    exposure: np.ndarray


@njit(cache=True)
def _residuals(nu, alpha, beta, column, phi, gate, time, etype, state, prev_state,
               parent_state, offsets, start, end):
    n_types = nu.shape[0]
    n_states = gate.shape[1]
    decayed = np.zeros(alpha.shape)
    total_type = np.zeros(n_types)
    total_channel = np.zeros((n_types, n_states))
    seen_type = np.zeros(n_types)
    seen_channel = np.zeros((n_types, n_states))
    exposure = np.zeros((n_types, n_states))
    by_type = np.full(time.shape[0], np.nan)
    by_channel = np.full(time.shape[0], np.nan)
    for day in range(offsets.shape[0] - 1):
        lo, hi = offsets[day], offsets[day + 1]
        if hi == lo:
            continue
        decayed[:] = 0.0
        last = 0.0
        for n in range(lo, hi + 1):
            now = time[n] if n < hi else end
            x = prev_state[n] if n < hi else state[hi - 1]
            stop = min(now, end)
            # The sojourn is split at the window start: only the part inside counts.
            for upper in (min(stop, start), stop):
                dt = upper - last
                if dt <= 0.0:
                    continue
                inside = last >= start
                for e in range(n_types):
                    integral = nu[e] * dt
                    for k in range(alpha.shape[0]):
                        rate = beta[k, e]
                        integral -= alpha[k, e] * decayed[k, e] * np.expm1(-rate * dt) / rate
                        decayed[k, e] *= np.exp(-rate * dt)
                    if inside:
                        exposure[e, x] += integral
                        total_type[e] += gate[e, x] * integral
                        for y in range(n_states):
                            total_channel[e, y] += phi[e, x, y] * integral
                last = upper
            if n == hi:
                break
            e = etype[n]
            y = state[n]
            if start <= now < end:
                by_type[n] = total_type[e] - seen_type[e]
                seen_type[e] = total_type[e]
                by_channel[n] = total_channel[e, y] - seen_channel[e, y]
                seen_channel[e, y] = total_channel[e, y]
            k = column[e * n_states + parent_state[n]]
            if k >= 0:
                decayed[k] += 1.0
    return by_type, by_channel, exposure


def compute_residuals(model: Model, sample: EventSample) -> Residuals:
    """Event-wise and regime-specific total residuals of ``model`` on ``sample``."""
    n_states = model.n_states
    alpha = model.alpha.reshape(N_TYPES * n_states, N_TYPES)
    beta = model.beta.reshape(N_TYPES * n_states, N_TYPES)
    active = np.flatnonzero(np.any(alpha > 0, axis=1))
    column = np.full(N_TYPES * n_states, -1, dtype=np.int64)
    column[active] = np.arange(len(active))
    state = sample.state if n_states > 1 else np.zeros_like(sample.state)
    prev_state = sample.prev_state if n_states > 1 else np.zeros_like(sample.prev_state)
    by_type, by_channel, exposure = _residuals(
        model.nu, np.ascontiguousarray(alpha[active]), np.ascontiguousarray(beta[active]),
        column, model.phi, model.gate, sample.time, sample.etype, state, prev_state,
        hawkes.parent_states(sample, n_states, model.by_arrival),
        sample.offsets, *ANALYSIS_BOUNDS,
    )
    window = sample.in_window()
    type_streams = [by_type[window & (sample.etype == e)] for e in range(N_TYPES)]
    channel_streams = [
        [by_channel[window & (sample.etype == e) & (state == x)] for x in range(n_states)]
        for e in range(N_TYPES)
    ]
    return Residuals(type_streams, channel_streams, exposure)


def phantom_mass(model: Model, residuals: Residuals, counts: np.ndarray) -> np.ndarray:
    """Compensator assigned to transitions never observed, shape (types, next states).

    ``counts`` is N_e(x, x'). It is zero under the KKT gates by construction.
    """
    unobserved = np.where(counts == 0, model.phi, 0.0)
    return np.einsum("exy,ex->ey", unobserved, residuals.exposure)


def qq_points(residuals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Theoretical Exp(1) quantiles and ordered residuals."""
    ordered = np.sort(residuals)
    probability = (np.arange(1, len(ordered) + 1) - 0.5) / len(ordered)
    return stats.expon.ppf(probability), ordered


def empirical_quantiles(residuals: np.ndarray, theoretical: tuple[float, ...]) -> np.ndarray:
    """Residual quantiles at the probabilities of the given Exp(1) quantiles."""
    if len(residuals) == 0:
        return np.full(len(theoretical), np.nan)
    return np.quantile(residuals, stats.expon.cdf(theoretical))


def goodness_of_fit(residuals: np.ndarray, lags: int = config.LJUNG_BOX_LAGS) -> dict:
    """Count, mean, Kolmogorov-Smirnov test against Exp(1) and Ljung-Box test."""
    result = {"n": len(residuals), "mean": np.nan, "ks": np.nan, "ks_pvalue": np.nan,
              "ljung_box_pvalue": np.nan}
    if len(residuals) == 0:
        return result
    test = stats.kstest(residuals, "expon")
    result.update(mean=float(np.mean(residuals)), ks=float(test.statistic),
                  ks_pvalue=float(test.pvalue))
    if len(residuals) > 2 * lags and np.std(residuals) > 0:
        box = acorr_ljungbox(residuals, lags=[lags])
        result["ljung_box_pvalue"] = float(box["lb_pvalue"].iloc[0])
    return result


def cross_correlogram(streams: list[np.ndarray], max_lag: int = config.MAX_LAG,
                      min_pairs: int = config.MIN_CORRELATION_PAIRS) -> np.ndarray:
    """Pearson correlation of residual i at index n with residual j at index n + lag.

    Returns shape (streams, streams, max_lag + 1). An empty stream (gated channel)
    has zero correlation by definition; a pair with fewer than ``min_pairs`` common
    indices is NaN.
    """
    size = len(streams)
    out = np.zeros((size, size, max_lag + 1))
    for i, first in enumerate(streams):
        for j, second in enumerate(streams):
            if len(first) == 0 or len(second) == 0:
                continue
            for lag in range(max_lag + 1):
                m = min(len(first), len(second) - lag)
                if m < min_pairs:
                    out[i, j, lag] = np.nan
                    continue
                a, b = first[:m], second[lag:lag + m]
                a, b = a - a.mean(), b - b.mean()
                scale = np.sqrt(np.dot(a, a) * np.dot(b, b))
                out[i, j, lag] = np.dot(a, b) / scale if scale > 0 else np.nan
    return out


def independent_exceedances(sizes: list[int], threshold: float = config.FLAT_CORRELATION,
                            draws: int = config.INDEPENDENT_DRAWS,
                            seed: int = config.SEED) -> float:
    """Mean number of stream pairs that look correlated although they are independent.

    Draws independent Exp(1) streams of the given lengths and counts the ordered
    off-diagonal pairs whose largest absolute correlation over the positive lags
    exceeds ``threshold``.
    """
    rng = np.random.default_rng(seed)
    off_diagonal = ~np.eye(len(sizes), dtype=bool)
    counts = []
    for _ in range(draws):
        network = cross_correlogram([rng.exponential(size=n) for n in sizes])
        largest = np.fmax.reduce(np.abs(network[:, :, 1:]), axis=2)
        counts.append(int(((largest > threshold) & off_diagonal).sum()))
    return float(np.mean(counts))
