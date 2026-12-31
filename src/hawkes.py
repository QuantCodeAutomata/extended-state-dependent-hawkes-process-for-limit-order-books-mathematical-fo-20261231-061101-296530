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
            offsets, start, end, n_decays):
    """ln L_H of one excited type and its gradient in (nu, alpha, beta).

    ``gate[x]`` is Phi_{e,x}; ``parent[n]`` is the parent channel of event n, or -1,
    which excites the ``n_decays`` consecutive kernels of that channel;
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
                first = parent[n] * n_decays
                for k in range(first, first + n_decays):
                    decayed[k] += 1.0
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
    scale: np.ndarray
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
    counts = np.bincount(channel[sample.in_window()], minlength=N_TYPES * n_states)
    active = np.flatnonzero(counts >= min_parent_events)
    column = np.full(N_TYPES * n_states, -1, dtype=np.int64)
    column[active] = np.arange(len(active))
    last = np.maximum(sample.offsets[1:] - 1, 0)
    # The curvature of ln L_H in one kernel grows with its parent count.
    scale = np.sqrt(np.maximum(counts[active], 1) / max(counts.max(), 1))
    return _Design(sample, column[channel], active, scale, state[last], prev_state)


def _evaluate(design: _Design, excited: int, gate: np.ndarray, nu: float,
              alpha: np.ndarray, beta: np.ndarray, n_decays: int = 1) -> tuple:
    start, end = ANALYSIS_BOUNDS
    sample = design.sample
    return _loglik(nu, alpha, beta, excited, gate, sample.time, sample.etype,
                   design.parent, design.prev_state, design.last_state, sample.offsets,
                   start, end, n_decays)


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


def _scaled_search(objective, x0: np.ndarray, bounds: list, max_iterations: int):
    """L-BFGS-B minimization of a function returning (value, gradient)."""
    result = minimize(
        objective, x0, jac=True, method="L-BFGS-B", bounds=bounds,
        options={"maxiter": max_iterations, "maxfun": 2 * max_iterations,
                 "ftol": config.FIT_TOLERANCE, "gtol": 1e-9, "maxcor": 100},
    )
    if not np.isfinite(result.fun):
        raise FloatingPointError("non-finite likelihood")
    return result


def _maximize(design: _Design, excited: int, gate: np.ndarray, n_events: int,
              start: tuple, max_nu: float, max_branching: float):
    """Local maximum of ln L_H from ``start`` = (nu, branching ratios, decays).

    The search variables are ln nu and, per parent channel, branching ratio alpha/beta
    and ln beta, both multiplied by the square root of the relative parent count so that
    rare and frequent parents are equally well conditioned.
    Returns (nu, branching, beta, ln L_H, success).
    """
    scale = design.scale
    n_kernels = len(scale)

    def unpack(theta: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        branching = theta[1:n_kernels + 1] / scale
        beta = np.exp(theta[n_kernels + 1:] / scale)
        return np.exp(theta[0]), branching, beta

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        nu, branching, beta = unpack(theta)
        value, d_nu, d_alpha, d_beta = _evaluate(
            design, excited, gate, nu, branching * beta, beta
        )
        gradient = np.concatenate([
            [d_nu * nu],
            d_alpha * beta / scale,
            (d_beta + d_alpha * branching) * beta / scale,
        ])
        return -value / n_events, -gradient / n_events

    nu, branching, beta = start
    x0 = np.concatenate([
        [np.log(np.clip(nu, config.BASELINE_FLOOR, max_nu))],
        np.clip(branching, 0.0, max_branching) * scale,
        np.log(np.clip(beta, *config.DECAY_BOUNDS)) * scale,
    ])
    low, high = np.log(config.DECAY_BOUNDS)
    bounds = (
        [(np.log(config.BASELINE_FLOOR), np.log(max_nu))]
        + [(0.0, max_branching * s) for s in scale]
        + [(low * s, high * s) for s in scale]
    )
    result = _scaled_search(objective, x0, bounds, config.MAX_ITERATIONS)
    nu, branching, beta = unpack(result.x)
    return float(nu), branching, beta, -float(result.fun) * n_events, bool(result.success)


def _convex_start(design: _Design, excited: int, gate: np.ndarray, n_events: int,
                  max_nu: float, max_branching: float) -> tuple:
    """Starting point from a sum of exponentials with fixed decays per parent channel.

    With the decays held on ``config.START_DECAY_GRID`` the likelihood is concave in
    (nu, alpha). Each channel then starts at its total branching ratio and at the decay
    carrying the largest share of it.
    """
    grid = np.asarray(config.START_DECAY_GRID)
    n_kernels, n_decays = len(design.scale), len(grid)
    beta = np.tile(grid, n_kernels)
    scale = np.repeat(design.scale, n_decays)

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        nu, branching = np.exp(theta[0]), theta[1:] / scale
        value, d_nu, d_alpha, _ = _evaluate(
            design, excited, gate, nu, branching * beta, beta, n_decays
        )
        gradient = np.concatenate([[d_nu * nu], d_alpha * beta / scale])
        return -value / n_events, -gradient / n_events

    x0 = np.concatenate([
        [np.log(max(config.INIT_BASELINE_SHARE * max_nu, config.BASELINE_FLOOR))],
        config.INIT_BRANCHING / n_decays * scale,
    ])
    bounds = [(np.log(config.BASELINE_FLOOR), np.log(max_nu))]
    bounds += [(0.0, max_branching * s) for s in scale]
    result = _scaled_search(objective, x0, bounds, config.START_ITERATIONS)
    branching = (result.x[1:] / scale).reshape(n_kernels, n_decays)
    total = branching.sum(axis=1)
    decay = np.where(total > 0, grid[branching.argmax(axis=1)], config.INIT_DECAY)
    return np.exp(result.x[0]), total, decay


def _fit_type(design: _Design, excited: int, gate: np.ndarray,
              min_excited_events: int, max_branching: float) -> tuple:
    """Maximize ln L_H of one excited type; returns (nu, alpha, beta, ln L_H, success).

    The likelihood is not concave in the decays, so L-BFGS-B is started from each of
    ``config.INIT_DECAYS`` and from ``_convex_start``, and the best solution is
    restarted once. A type with fewer than ``min_excited_events`` events has a constant
    intensity (alpha = 0).
    """
    sample = design.sample
    keep = sample.in_window() & (sample.etype == excited)
    n_events = int(keep.sum())
    n_kernels = len(design.active)
    no_kernel = (np.zeros(n_kernels), np.full(n_kernels, config.INIT_DECAY))
    if n_events == 0:
        return (0.0, *no_kernel, 0.0, True)
    # Event count minus the compensator of a unit intensity: the admissible time.
    exposure = n_events - _evaluate(design, excited, gate, 1.0, *no_kernel)[1]
    if n_events < min_excited_events:
        nu = n_events / exposure
        return (nu, *no_kernel, n_events * np.log(nu) - n_events, True)

    # At the optimum nu cannot exceed the event count over the admissible time.
    max_nu = max(n_events / exposure, config.BASELINE_FLOOR)
    arguments = (design, excited, gate, n_events)
    starts = [
        (config.INIT_BASELINE_SHARE * max_nu,
         np.full(n_kernels, config.INIT_BRANCHING), np.full(n_kernels, decay))
        for decay in config.INIT_DECAYS
    ]
    starts.append(_convex_start(*arguments, max_nu, max_branching))
    solutions = [_maximize(*arguments, x, max_nu, max_branching) for x in starts]
    best = max(solutions, key=lambda solution: solution[3])
    restart = _maximize(*arguments, best[:3], max_nu, max_branching)
    nu, branching, beta, value, success = max(best, restart, key=lambda x: x[3])
    return (nu, branching * beta, beta, value, success)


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


def realized_offspring(sample: EventSample, alpha: np.ndarray, beta: np.ndarray,
                       gate: np.ndarray, by_arrival: bool = config.KERNEL_BY_ARRIVAL_STATE
                       ) -> np.ndarray:
    """Offspring per parent event that the kernels produce inside admissible time.

    The entry [x, e', e] is alpha/beta of eq. (10) with the kernel integral replaced by
    its integral over the observed periods with Phi_{e,X(t)} = 1, divided by the number
    of parents of channel (e', x). The result has the layout of the branching matrices.
    """
    n_states = gate.shape[1]
    design = _design(sample, n_states, 1, by_arrival)
    keep = sample.in_window()
    parents = np.bincount(design.parent[keep & (design.parent >= 0)],
                          minlength=len(design.active))
    flat_alpha = alpha.reshape(N_TYPES * n_states, N_TYPES)
    flat_beta = beta.reshape(N_TYPES * n_states, N_TYPES)
    offspring = np.zeros((N_TYPES * n_states, N_TYPES))
    for excited in range(N_TYPES):
        kernel = flat_alpha[design.active, excited]
        # With no event of type -1 the alpha gradient is minus the unit compensator.
        _, _, gradient, _ = _evaluate(
            design, -1, np.ascontiguousarray(gate[excited], dtype=np.int64), 1.0,
            kernel, np.ascontiguousarray(flat_beta[design.active, excited]),
        )
        offspring[design.active, excited] = -kernel * gradient / parents
    return np.moveaxis(offspring.reshape(N_TYPES, n_states, N_TYPES), 1, 0)


def poisson_rates(sample: EventSample) -> np.ndarray:
    """Empirical arrival rate of every type inside the estimation window, per second."""
    start, end = ANALYSIS_BOUNDS
    counts = np.bincount(sample.etype[sample.in_window()], minlength=N_TYPES)
    return counts / (sample.n_days * (end - start))
