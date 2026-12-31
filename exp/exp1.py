"""KKT-separable estimation of ExsdHawkes and state-dependent spectral radii (MUFG).

Reproduces Table 1 (8306 row), Figure 3 (branching matrices) and Figure 4 (transition
probabilities) of the paper.  Run: ``python -m exp.exp1``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src import config, events, hawkes, models, reporting, spectral, transition
from src.events import EVENT_TYPES, N_STATES, N_TYPES, STATE_LABELS, EventSample
from src.models import Model

RADIUS_LABELS = ("rho(1)", "rho(2+)", "rho_global")
PRICE_IMPROVING = ("ALS", "ALB")


def sample_summary(sample: EventSample, ticker: str, days: list[str]) -> pd.DataFrame:
    """Realized dimensions of the estimation sample."""
    window = sample.in_window()
    counts = np.bincount(sample.etype[window], minlength=N_TYPES)
    time_share = transition.state_occupancy(sample)
    event_share = transition.event_occupancy(sample)
    rows = [("ticker", ticker), ("first day", days[0]), ("last day", days[-1]),
            ("sessions", sample.n_days), ("events incl. pre-sampling", len(sample.time)),
            ("events in estimation window", int(window.sum()))]
    rows += [(f"time share {STATE_LABELS[x]}", f"{time_share[x]:.6f}") for x in range(N_STATES)]
    rows += [(f"event share {STATE_LABELS[x]}", f"{event_share[x]:.6f}")
             for x in range(N_STATES)]
    rows += [(f"events {name}", int(count)) for name, count in zip(EVENT_TYPES, counts)]
    return pd.DataFrame(rows, columns=["item", "value"])


def transition_table(sample: EventSample, model: Model) -> pd.DataFrame:
    """Counts N_e(x, x') and estimated phi_e(x, x') of every cell."""
    counts = transition.transition_counts(sample)
    rows = [
        (name, STATE_LABELS[x], STATE_LABELS[y], int(counts[e, x, y]), model.phi[e, x, y])
        for e, name in enumerate(EVENT_TYPES)
        for x in range(N_STATES)
        for y in range(N_STATES)
    ]
    return pd.DataFrame(rows, columns=["event", "state", "next_state", "count", "phi"])


def transition_comparison(model: Model) -> pd.DataFrame:
    """Probability of moving to x=1 next to Figure 4, in percent."""
    paper = (config.PAPER_PHI_X1_TO_1, config.PAPER_PHI_X2_TO_1)
    rows = []
    for x in range(N_STATES):
        for e, name in enumerate(EVENT_TYPES):
            value = 100 * model.phi[e, x, 0]
            reported = paper[x][e]
            observed = bool(model.gate[e, x])
            # A reported zero matches within the rounding of a whole percentage.
            grade = reporting.verdict(value, reported, rounding=0.5)
            if not observed and reported > 0:
                grade = "not reproduced"
            rows.append((name, STATE_LABELS[x], observed, value, reported, grade))
    return pd.DataFrame(rows, columns=["event", "from_state", "observed", "to_x1_pct",
                                       "paper_to_x1_pct", "verdict"])


def boundary_checks(sample: EventSample, model: Model) -> pd.DataFrame:
    """The physical boundary properties of Sections 3.3 and 4.3."""
    counts = transition.transition_counts(sample)
    index = events.TYPE_INDEX
    rows = []
    for name in ("ALS", "ALB"):
        e = index[name]
        rows.append((f"{name} gate at x=1 (price-improving order)", int(counts[e, 0].sum()),
                     float(model.gate[e, 0]), 0.0))
    for name in ("AMS", "AMB", "ACS", "ACB"):
        e = index[name]
        rows.append((f"P({name}: x=1 -> x=2+)", int(counts[e, 0].sum()),
                     float(model.phi[e, 0, 1]), 1.0))
    for name in ("ALS", "ALB", "MLS", "MLB"):
        e = index[name]
        rows.append((f"P({name}: x=2+ -> x=1)", int(counts[e, 1].sum()),
                     float(model.phi[e, 1, 0]), 0.97 if name.startswith("AL") else 0.98))
    return pd.DataFrame(rows, columns=["check", "parent_count", "value", "paper"])


def radii(sample: EventSample, model: Model, gated: bool = False,
          dropped: tuple[str, ...] = ()) -> np.ndarray:
    """rho(1), rho(2+) and rho_global with time-weighted Pi(x).

    ``gated`` zeroes the columns of excited types with Phi_{e,x} = 0, which cannot be
    born while the book stays in state x. ``dropped`` zeroes the columns of the named
    excited types in every state.
    """
    matrices = spectral.branching_matrices(model.alpha, model.beta)
    if gated:
        matrices = matrices * model.gate.T[:, None, :]
    matrices[:, :, [events.TYPE_INDEX[name] for name in dropped]] = 0.0
    occupancy = transition.state_occupancy(sample)
    return np.array([
        spectral.spectral_radius(matrices[0]),
        spectral.spectral_radius(matrices[1]),
        spectral.global_spectral_radius(matrices, occupancy),
    ])


def realized_radii(sample: EventSample, model: Model) -> np.ndarray:
    """Radii of the offspring matrices realized inside admissible time."""
    matrices = hawkes.realized_offspring(sample, model.alpha, model.beta, model.gate,
                                         model.by_arrival)
    occupancy = transition.state_occupancy(sample)
    return np.array([
        spectral.spectral_radius(matrices[0]),
        spectral.spectral_radius(matrices[1]),
        spectral.global_spectral_radius(matrices, occupancy),
    ])


def radius_table(sample: EventSample, model: Model,
                 paper: tuple[float, float, float]) -> pd.DataFrame:
    """Spectral radii of eq. (10) next to Table 1, plus alternative conventions."""
    matrices = spectral.branching_matrices(model.alpha, model.beta)
    event_weighted = spectral.global_spectral_radius(matrices,
                                                     transition.event_occupancy(sample))
    primary = radii(sample, model)
    gated = radii(sample, model, gated=True)
    reduced = radii(sample, model, dropped=PRICE_IMPROVING)
    realized = realized_radii(sample, model)
    rows = [(label, value, reported, reporting.radius_verdict(value, reported), *others)
            for label, value, reported, *others
            in zip(RADIUS_LABELS, primary, paper, gated, reduced, realized)]
    rows.append(("rho_global (event-weighted Pi)", event_weighted, paper[2],
                 reporting.radius_verdict(event_weighted, paper[2]), np.nan, np.nan, np.nan))
    return pd.DataFrame(rows, columns=["quantity", "value", "paper", "verdict",
                                       "value_admissible_offspring_only",
                                       "value_without_ALS_ALB_offspring",
                                       "value_realized_in_admissible_time"])


def sensitivity_table(sample: EventSample, base: Model, thresholds: tuple[int, ...],
                      bounds: tuple[float, ...]) -> pd.DataFrame:
    """Spectral radii under other sparsity thresholds and branching-ratio bounds."""
    fitted = [(config.MIN_PARENT_EVENTS, config.MAX_BRANCHING, base)]
    fitted += [(n, config.MAX_BRANCHING, models.fit_model(models.EXSD, sample, n, n))
               for n in thresholds]
    fitted += [(config.MIN_PARENT_EVENTS, bound,
                models.fit_model(models.EXSD, sample, max_branching=bound))
               for bound in bounds]
    rows = []
    for threshold, bound, model in fitted:
        primary = radii(sample, model)
        gated = radii(sample, model, gated=True)
        rows.append((threshold, bound, int(np.sum(model.alpha > 0)),
                     int(np.sum(~model.converged)), *primary, *gated,
                     *realized_radii(sample, model)))
    columns = ["min_events", "max_branching", "nonzero_kernels", "unconverged_types",
               "rho_1", "rho_2+", "rho_global",
               "rho_1_admissible", "rho_2+_admissible", "rho_global_admissible",
               "rho_1_realized", "rho_2+_realized", "rho_global_realized"]
    return pd.DataFrame(rows, columns=columns)


def marking_table(sample: EventSample, base: Model) -> pd.DataFrame:
    """Spectral radii under both readings of the state that marks a parent event."""
    other = models.fit_model(models.EXSD, sample, by_arrival=not base.by_arrival)
    rows = []
    for model in (base, other):
        marking = "arrival state" if model.by_arrival else "resulting state"
        rows.append((marking, *radii(sample, model),
                     *radii(sample, model, dropped=PRICE_IMPROVING),
                     *branching_comparison(model)["value"]))
    columns = ["parent_marked_by", "rho_1", "rho_2+", "rho_global",
               "rho_1_without_ALS_ALB", "rho_2+_without_ALS_ALB",
               "rho_global_without_ALS_ALB"]
    columns += [f"K({STATE_LABELS[x]}) {parent}->{excited}"
                for x, parent, excited, _ in config.PAPER_BRANCHING]
    return pd.DataFrame(rows, columns=columns)


def branching_comparison(model: Model) -> pd.DataFrame:
    """The highlighted entries of Figure 3."""
    matrices = spectral.branching_matrices(model.alpha, model.beta)
    rows = []
    for x, parent, excited, reported in config.PAPER_BRANCHING:
        value = matrices[x, events.TYPE_INDEX[parent], events.TYPE_INDEX[excited]]
        rows.append((STATE_LABELS[x], parent, excited, value, reported,
                     reporting.verdict(value, reported)))
    return pd.DataFrame(rows, columns=["state", "parent", "excited", "value", "paper",
                                       "verdict"])


def kernel_table(model: Model) -> pd.DataFrame:
    """All kernels (alpha, beta, K) indexed by parent, state and excited type."""
    matrices = spectral.branching_matrices(model.alpha, model.beta)
    rows = [
        (EVENT_TYPES[i], STATE_LABELS[x], EVENT_TYPES[j], model.alpha[i, x, j],
         model.beta[i, x, j], matrices[x, i, j])
        for i in range(N_TYPES) for x in range(N_STATES) for j in range(N_TYPES)
        if model.alpha[i, x, j] > 0
    ]
    return pd.DataFrame(rows, columns=["parent", "parent_state", "excited", "alpha_per_s",
                                       "beta_per_s", "branching_ratio"])


def run(sample: EventSample, ticker: str, days: list[str],
        thresholds: tuple[int, ...] = config.MIN_EVENTS_SENSITIVITY,
        directory: Path = reporting.RESULTS_DIR,
        bounds: tuple[float, ...] = config.MAX_BRANCHING_SENSITIVITY
        ) -> dict[str, pd.DataFrame]:
    """Fit ExsdHawkes on ``sample`` and write every table and figure."""
    model = models.fit_model(models.EXSD, sample)
    nu = pd.DataFrame({"event": EVENT_TYPES, "nu_per_s": model.nu,
                       "converged": model.converged})
    tables = {
        "exp1_sample_summary": sample_summary(sample, ticker, days),
        "exp1_transition_probabilities": transition_table(sample, model),
        "exp1_transition_comparison": transition_comparison(model),
        "exp1_boundary_checks": boundary_checks(sample, model),
        "exp1_spectral_radii": radius_table(sample, model, config.PAPER_RADII_8306),
        "exp1_radius_sensitivity": sensitivity_table(sample, model, thresholds, bounds),
        "exp1_marking_sensitivity": marking_table(sample, model),
        "exp1_branching_comparison": branching_comparison(model),
        "exp1_kernels": kernel_table(model),
        "exp1_baselines": nu,
    }
    for name, table in tables.items():
        reporting.save_table(table, name, directory)
    matrices = spectral.branching_matrices(model.alpha, model.beta)
    # The colour scale is cut at 5, the range of the entries highlighted in Figure 3.
    reporting.plot_heatmaps(
        [matrices[0], matrices[1]],
        [f"K(x), {STATE_LABELS[x]} (colour scale cut at 5)" for x in range(N_STATES)],
        list(EVENT_TYPES), "exp1_branching_matrices", vmax=5.0,
        colorbar="branching ratio", directory=directory,
    )
    plot_transitions(model, directory)
    return tables


def plot_transitions(model: Model, directory: Path = reporting.RESULTS_DIR) -> None:
    """Heatmap of phi_e(x, x') with one row per previous state and next state."""
    figure_data = model.phi.reshape(N_TYPES, N_STATES * N_STATES).T
    reporting.plot_grid(
        figure_data,
        [f"{a} -> {b}" for a in STATE_LABELS for b in STATE_LABELS], list(EVENT_TYPES),
        "Transition probabilities phi_e(x, x')", "exp1_transition_probabilities",
        directory=directory,
    )


def main() -> None:
    """Estimate on the full sample of the MUFG ADR."""
    days = events.trading_days()
    sample = events.stack_sessions(events.load_sessions(config.TICKER_8306, days))
    tables = run(sample, config.TICKER_8306, days)
    print(tables["exp1_sample_summary"].to_string(index=False))
    print(tables["exp1_spectral_radii"].to_string(index=False))
    print(tables["exp1_radius_sensitivity"].to_string(index=False))
    print(tables["exp1_boundary_checks"].to_string(index=False))


if __name__ == "__main__":
    main()
