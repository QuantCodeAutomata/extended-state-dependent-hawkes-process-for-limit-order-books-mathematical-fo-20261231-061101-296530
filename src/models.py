"""The four competing order-flow models of Sections 4.2 to 4.4.

A model is the tuple of kernel parameters, transition probabilities and price impacts
needed both for simulation and for residual analysis. State-independent models have a
single state.
"""

from dataclasses import dataclass

import numpy as np

from src import config, hawkes, transition
from src.events import N_TYPES, EventSample

EXSD = "ExsdHawkes"
SD = "SD-Hawkes"
CONSTANT = "Constant Hawkes"
POISSON = "Poisson"
MODEL_NAMES = (EXSD, SD, CONSTANT, POISSON)


@dataclass(frozen=True)
class Model:
    """A fitted model.

    ``nu`` (types,); ``alpha`` and ``beta`` (parent type, parent state, excited type);
    ``phi`` (types, states, states); ``impact`` (types, states) is Delta M(e, x) of
    eq. (12) in price units; ``converged`` (types,) flags of the optimizer.
    """

    name: str
    nu: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    phi: np.ndarray
    impact: np.ndarray
    converged: np.ndarray
    by_arrival: bool = config.KERNEL_BY_ARRIVAL_STATE

    @property
    def n_states(self) -> int:
        return self.phi.shape[1]

    @property
    def gate(self) -> np.ndarray:
        """Phi_{e,x} of shape (types, states)."""
        return transition.gates(self.phi)


def fit_model(
    name: str,
    sample: EventSample,
    min_parent_events: int = config.MIN_PARENT_EVENTS,
    min_excited_events: int = config.MIN_EXCITED_EVENTS,
    by_arrival: bool = config.KERNEL_BY_ARRIVAL_STATE,
    max_branching: float = config.MAX_BRANCHING,
) -> Model:
    """Estimate one of ``MODEL_NAMES`` on ``sample``."""
    impact_by_state, impact_pooled = transition.price_impact(sample)
    free_phi = np.ones((N_TYPES, 1, 1))
    if name == POISSON:
        zeros = np.zeros((N_TYPES, 1, N_TYPES))
        return Model(name, hawkes.poisson_rates(sample), zeros, zeros + config.INIT_DECAY,
                     free_phi, impact_pooled[:, None], np.ones(N_TYPES, dtype=bool))
    counts = transition.transition_counts(sample)
    if name == EXSD:
        phi = transition.kkt_transition(counts)
        impact = impact_by_state
    elif name == SD:
        phi = transition.unconstrained_transition(counts, config.SD_PSEUDO_COUNT)
        impact = impact_by_state
    elif name == CONSTANT:
        phi = free_phi
        impact = impact_pooled[:, None]
    else:
        raise ValueError(f"unknown model {name!r}")
    fit = hawkes.fit_hawkes(sample, transition.gates(phi), min_parent_events,
                            min_excited_events, by_arrival=by_arrival,
                            max_branching=max_branching)
    return Model(name, fit.nu, fit.alpha, fit.beta, phi, impact, fit.converged, by_arrival)
