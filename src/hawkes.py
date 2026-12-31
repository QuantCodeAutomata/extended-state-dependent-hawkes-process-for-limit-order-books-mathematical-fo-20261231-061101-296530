"""Gated state-dependent exponential Hawkes likelihood and its maximization.

For every excited type e the Hawkes sub-likelihood ln L_H separates into its own
(nu_e, alpha_{.. e}, beta_{.. e}). A parent channel is the pair (type e', state x of
the book marking the parent event, see ``config.KERNEL_BY_ARRIVAL_STATE``). Intensities follow the O(N) recursion of eq. (9),
restart at every session and accumulate from the pre-sampling start, while the
likelihood is evaluated on the estimation window only.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import minimize

from src import config
from src.events import ANALYSIS_BOUNDS, N_TYPES, EventSample


@njit(cache=True, nogil=True)
def _advance(dt, integrate, alpha, beta, decayed, deriv, comp_alpha, comp_beta):
    """Decay the recursion over ``dt`` and add the compensator of the sojourn.

    ``decayed[k]`` is sum exp(-beta_k (t - T_m)) over past parents of channel k and
    ``deriv[k]`` its derivative in beta_k. Returns the excitation part of the integral.
    """
    total = 0.0
    for k in range(alpha.shape[0]):
        rate = beta[k]
        factor = np.exp(-rate * dt)
        if integrate:
            weight = -np.expm1(-rate * dt) / rate
            total += alpha[k] * decayed[k] * weight
            comp_alpha[k] += decayed[k] * weight
            comp_beta[k] += alpha[k] * (
                deriv[k] * weight + decayed[k] * (dt * factor - weight) / rate
            )
        deriv[k] = (deriv[k] - dt * decayed[k]) * factor
        decayed[k] *= factor
    return total


@njit(cache=True, nogil=True)
def _loglik(nu, alpha, beta, excited, gate, time, etype, parent, prev_state, last_state,
            offsets, start, end):
    """ln L_H of one excited type and its gradient in (nu, alpha, beta).

    ``gate[x]`` is Phi_{e,x}; ``parent[n]`` is the kernel column of event n, or -1;
    ``last_state[d]`` is the state after the last event of session d.
    """
    n_kernels = alpha.shape[0]
    decayed = np.zeros(n_kernels)
    deriv = np.zeros(n_kernels)
    comp_alpha = np.zeros(n_kernels)
    comp_beta = np.zeros(n_kernels)
    log_alpha = np.zeros(n_kernels)
    log_beta = np.zeros(n_kernels)
    exposure = 0.0
    excitation = 0.0
    log_sum = 0.0
    log_nu = 0.0
    for day in range(offsets.shape[0] - 1):
        lo, hi = offsets[day], offsets[day + 1]
        if hi == lo:
            continue
        decayed[:] = 0.0
        deriv[:] = 0.0
        last = 0.0
        for n in range(lo, hi + 1):
            now = time[n] if n < hi else end
            state = prev_state[n] if n < hi else last_state[day]
            if last < start < now:
                _advance(start - last, False, alpha, beta, decayed, deriv,
                         comp_alpha, comp_beta)
                last = start
            stop = min(now, end)
            if stop > last:
                integrate = last >= start and gate[state] == 1
                excitation += _advance(stop - last, integrate, alpha, beta, decayed,
                                       deriv, comp_alpha, comp_beta)
                if integrate:
                    exposure += stop - last
                last = stop
            if n == hi:
                break
            if etype[n] == excited and start <= now < end:
                intensity = nu
                for k in range(n_kernels):
                    intensity += alpha[k] * decayed[k]
                log_sum += np.log(intensity)
                log_nu += 1.0 / intensity
                for k in range(n_kernels):
                    log_alpha[k] += decayed[k] / intensity
                    log_beta[k] += alpha[k] * deriv[k] / intensity
            if parent[n] >= 0:
                decayed[parent[n]] += 1.0
    value = log_sum - nu * exposure - excitation
    return value, log_nu - exposure, log_alpha - comp_alpha, log_beta - comp_beta


@dataclass(frozen=True)
class HawkesFit:
    """Fitted state-dependent exponential Hawkes process.

    ``nu`` (types,), ``alpha`` and ``beta`` (parent type, parent state, excited type)
    in events per second and 1/s, ``loglik`` (types,) the maximized ln L_H per type.
    """

    nu: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    loglik: np.ndarray
    converged: np.ndarray


@dataclass(frozen=True)
class _Design:
    """Arrays shared by the fits of all excited types."""

    sample: EventSample
    parent: np.ndarray
    active: np.ndarray
    last_state: np.ndarray
    prev_state: np.ndarray


def parent_states(sample: EventSample, n_states: int, by_arrival: bool) -> np.ndarray:
    """State x marking every event as a parent; zeros for single-state models."""
    states = sample.prev_state if by_arrival else sample.state
    return states if n_states > 1 else np.zeros_like(states)


def _design(sample: EventSample, n_states: int, min_parent_events: int,
            by_arrival: bool) -> _Design:
    """Map events to parent channels; with one state the book state is ignored."""
    state = sample.state if n_states > 1 else np.zeros_like(sample.state)
    prev_state = sample.prev_state if n_states > 1 else np.zeros_like(sample.prev_state)
    channel = sample.etype * n_states + parent_states(sample, n_states, by_arrival)
    counts = np.bincount(channel, minlength=N_TYPES * n_states)
    active = np.flatnonzero(counts >= min_parent_events)
    column = np.full(N_TYPES * n_states, -1, dtype=np.int64)
    column[active] = np.arange(len(active))
    last = np.maximum(sample.offsets[1:] - 1, 0)
    return _Design(sample, column[channel], active, state[last], prev_state)


def _evaluate(design: _Design, excited: int, gate: np.ndarray, nu: float,
              alpha: np.ndarray, beta: np.ndarray) -> tuple:
    start, end = ANALYSIS_BOUNDS
    sample = design.sample
    return _loglik(nu, alpha, beta, excited, gate, sample.time, sample.etype,
                   design.parent, design.prev_state, design.last_state, sample.offsets,
                   start, end)


def log_likelihood(sample: EventSample, excited: int, gate: np.ndarray, nu: float,
                   alpha: np.ndarray, beta: np.ndarray) -> tuple:
    """ln L_H of one type for full kernels of shape (parent types, states).

    Returns the value and the gradients in nu, alpha and beta.
    """
    n_states = alpha.shape[1]
    design = _design(sample, n_states, 0, config.KERNEL_BY_ARRIVAL_STATE)
    value, d_nu, d_alpha, d_beta = _evaluate(
        design, excited, np.asarray(gate, dtype=np.int64), float(nu),
        np.ascontiguousarray(alpha, dtype=float).ravel(),
        np.ascontiguousarray(beta, dtype=float).ravel(),
    )
    return value, d_nu, d_alpha.reshape(alpha.shape), d_beta.reshape(beta.shape)


def _fit_type(design: _Design, excited: int, gate: np.ndarray,
              min_excited_events: int, max_branching: float) -> tuple:
    """Maximize ln L_H of one excited type with L-BFGS-B.

    The search variables are (ln nu, branching ratio alpha/beta, ln beta). A type with
    fewer than ``min_excited_events`` events has a constant intensity (alpha = 0).
    """
    sample = design.sample
    start, end = ANALYSIS_BOUNDS
    keep = sample.in_window() & (sample.etype == excited)
    n_events = int(keep.sum())
    n_kernels = len(design.active)
    no_kernel = (np.zeros(n_kernels), np.full(n_kernels, config.INIT_DECAY))
    if n_events == 0:
        return (0.0, *no_kernel, 0.0, True)
    if n_events < min_excited_events:
        # Constant intensity: the MLE is the event count over the admissible time.
        exposure = n_events - _evaluate(design, excited, gate, 1.0, *no_kernel)[1]
        nu = n_events / exposure
        return (nu, *no_kernel, n_events * np.log(nu) - n_events, True)

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        nu = np.exp(theta[0])
        branching = theta[1:n_kernels + 1]
        beta = np.exp(theta[n_kernels + 1:])
        value, d_nu, d_alpha, d_beta = _evaluate(
            design, excited, gate, nu, branching * beta, beta
        )
        gradient = np.concatenate(
            [[d_nu * nu], d_alpha * beta, (d_beta + d_alpha * branching) * beta]
        )
        return -value / n_events, -gradient / n_events

    rate = n_events / (sample.n_days * (end - start))
    initial = np.concatenate([
        [np.log(config.INIT_BASELINE_SHARE * rate)],
        np.full(n_kernels, config.INIT_BRANCHING),
        np.full(n_kernels, np.log(config.INIT_DECAY)),
    ])
    bounds = (
        [(np.log(config.BASELINE_FLOOR), None)]
        + [(0.0, max_branching)] * n_kernels
        + [tuple(np.log(config.DECAY_BOUNDS))] * n_kernels
    )
    result = minimize(
        objective, initial, jac=True, method="L-BFGS-B", bounds=bounds,
        options={"maxiter": config.MAX_ITERATIONS, "ftol": config.FIT_TOLERANCE,
                 "gtol": 1e-7, "maxcor": 30},
    )
    if not np.isfinite(result.fun):
        raise FloatingPointError(f"type {excited}: non-finite likelihood")
    nu = float(np.exp(result.x[0]))
    beta = np.exp(result.x[n_kernels + 1:])
    alpha = result.x[1:n_kernels + 1] * beta
    return nu, alpha, beta, -float(result.fun) * n_events, bool(result.success)


def fit_hawkes(
    sample: EventSample,
    gate: np.ndarray,
    min_parent_events: int = config.MIN_PARENT_EVENTS,
    min_excited_events: int = config.MIN_EXCITED_EVENTS,
    workers: int = config.FIT_WORKERS,
    by_arrival: bool = config.KERNEL_BY_ARRIVAL_STATE,
    max_branching: float = config.MAX_BRANCHING,
) -> HawkesFit:
    """Fit (nu, alpha, beta) of every type under the gates Phi of shape (types, states).

    A gate matrix with one column gives the state-independent (constant) Hawkes model.
    A kernel is estimated only if its parent channel has ``min_parent_events`` events
    and its excited type ``min_excited_events`` events; otherwise alpha = 0.
    ``max_branching`` bounds every ratio alpha/beta from above.
    """
    gate = np.ascontiguousarray(gate, dtype=np.int64)
    n_states = gate.shape[1]
    design = _design(sample, n_states, min_parent_events, by_arrival)
    nu = np.zeros(N_TYPES)
    alpha = np.zeros((N_TYPES * n_states, N_TYPES))
    beta = np.full((N_TYPES * n_states, N_TYPES), config.INIT_DECAY)
    loglik = np.zeros(N_TYPES)
    converged = np.zeros(N_TYPES, dtype=bool)
    with ThreadPoolExecutor(workers) as pool:
        results = pool.map(
            lambda e: _fit_type(design, e, gate[e].copy(), min_excited_events,
                                max_branching),
            range(N_TYPES),
        )
        for e, (nu_e, alpha_e, beta_e, value, success) in enumerate(results):
            nu[e], loglik[e], converged[e] = nu_e, value, success
            alpha[design.active, e] = alpha_e
            beta[design.active, e] = beta_e
    shape = (N_TYPES, n_states, N_TYPES)
    return HawkesFit(nu, alpha.reshape(shape), beta.reshape(shape), loglik, converged)


def poisson_rates(sample: EventSample) -> np.ndarray:
    """Empirical arrival rate of every type inside the estimation window, per second."""
    start, end = ANALYSIS_BOUNDS
    counts = np.bincount(sample.etype[sample.in_window()], minlength=N_TYPES)
    return counts / (sample.n_days * (end - start))
