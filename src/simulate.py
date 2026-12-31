"""Ogata thinning of the state-gated Hawkes process (Sections 3.4.3 and 3.6).

The state is constant between events and every kernel decays, so the gated total
intensity at the current time bounds the intensity until the next event.
"""

from dataclasses import dataclass

import numpy as np
from numba import njit

# Custom implementation (paper Sections 3.4.3, 3.6): the tick library has no
# mark-dependent states or binary gates.
from src.events import N_TYPES
from src.models import Model


@dataclass(frozen=True)
class Path:
    """One simulated session; times are seconds since the session start."""

    time: np.ndarray
    etype: np.ndarray
    state: np.ndarray
    dmid: np.ndarray
    diverged: bool
    end_time: float


@njit(cache=True)
def _intensities(nu, alpha, decayed, out):
    for e in range(nu.shape[0]):
        value = nu[e]
        for k in range(alpha.shape[0]):
            value += alpha[k, e] * decayed[k, e]
        out[e] = value


@njit(cache=True)
def _thin(nu, alpha, beta, column, phi, gate, impact, initial_state, horizon,
          max_events, seed, time, etype, state, dmid, by_arrival):
    np.random.seed(seed)
    n_types = nu.shape[0]
    n_states = gate.shape[1]
    decayed = np.zeros(alpha.shape)
    intensity = np.zeros(n_types)
    x = initial_state
    t = 0.0
    n = 0
    _intensities(nu, alpha, decayed, intensity)
    bound = 0.0
    for e in range(n_types):
        bound += gate[e, x] * intensity[e]
    while bound > 0.0:
        dt = np.random.exponential(1.0 / bound)
        if t + dt >= horizon:
            break
        t += dt
        for k in range(alpha.shape[0]):
            for e in range(n_types):
                decayed[k, e] *= np.exp(-beta[k, e] * dt)
        _intensities(nu, alpha, decayed, intensity)
        total = 0.0
        for e in range(n_types):
            total += gate[e, x] * intensity[e]
        draw = np.random.random() * bound
        if draw >= total:
            bound = total
            continue
        chosen = 0
        cumulative = gate[0, x] * intensity[0]
        while cumulative <= draw:
            chosen += 1
            cumulative += gate[chosen, x] * intensity[chosen]
        u = np.random.random()
        next_state = 0
        mass = phi[chosen, x, 0]
        while mass <= u and next_state < n_states - 1:
            next_state += 1
            mass += phi[chosen, x, next_state]
        time[n] = t
        etype[n] = chosen
        state[n] = next_state
        dmid[n] = impact[chosen, x]
        n += 1
        if n == max_events:
            return n, t, True
        marking = x if by_arrival else next_state
        k = column[chosen * n_states + marking]
        x = next_state
        if k >= 0:
            decayed[k] += 1.0
            _intensities(nu, alpha, decayed, intensity)
        bound = 0.0
        for e in range(n_types):
            bound += gate[e, x] * intensity[e]
    return n, horizon, False


def simulate_path(model: Model, initial_state: int, horizon: float, max_events: int,
                  seed: int) -> Path:
    """Simulate one session of ``model`` on ``[0, horizon)``.

    The path is cut and flagged as diverged when it reaches ``max_events`` events.
    ``initial_state`` is ignored by state-independent models.
    """
    if horizon <= 0 or max_events <= 0:
        raise ValueError("horizon and max_events must be positive")
    n_states = model.n_states
    alpha = model.alpha.reshape(N_TYPES * n_states, N_TYPES)
    beta = model.beta.reshape(N_TYPES * n_states, N_TYPES)
    active = np.flatnonzero(np.any(alpha > 0, axis=1))
    column = np.full(N_TYPES * n_states, -1, dtype=np.int64)
    column[active] = np.arange(len(active))
    time = np.empty(max_events)
    etype = np.empty(max_events, dtype=np.int64)
    state = np.empty(max_events, dtype=np.int64)
    dmid = np.empty(max_events)
    n, end_time, diverged = _thin(
        model.nu, np.ascontiguousarray(alpha[active]), np.ascontiguousarray(beta[active]),
        column, model.phi, model.gate, model.impact,
        min(initial_state, n_states - 1), float(horizon), max_events, seed,
        time, etype, state, dmid, model.by_arrival,
    )
    return Path(time[:n].copy(), etype[:n].copy(), state[:n].copy(), dmid[:n].copy(),
                bool(diverged), float(end_time))
