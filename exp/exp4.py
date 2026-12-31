"""Experiment 4: generalization to Mizuho (Section 4.5, Table 1, Figure 9).

Run with ``python -m exp.exp4``.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from exp import exp1
from src import config, events, models, reporting, signature, spectral
from src.events import EVENT_TYPES, N_STATES, STATE_LABELS, DayEvents
from src.models import EXSD
from src.signature import value_at

REAL = "Real data"


def figure9_comparison(table: pd.DataFrame) -> pd.DataFrame:
    """Market curve and simulated mean of Figure 9 next to the replicated values."""
    rows = []
    for source, label, reported in (
        (REAL, "Real data", config.PAPER_FIG9_REAL),
        (EXSD, "ExsdHawkes mean", config.PAPER_FIG9_MEAN),
    ):
        for tau, paper in reported:
            value = value_at(table, f"{source} mean", tau) * 1e9
            rows.append((label, tau, value, paper, reporting.verdict(value, paper)))
    return pd.DataFrame(rows, columns=["curve", "tau_s", "value_1e-9", "paper_1e-9",
                                       "verdict"])


def claim_table(radius: pd.DataFrame, table: pd.DataFrame,
                stability: pd.DataFrame) -> pd.DataFrame:
    """The qualitative statements of Section 4.5 checked on the results."""
    rows = [
        (f"{row.quantity} is sub-critical (< 1)", bool(row.value < 1), f"{row.value:.4f}")
        for row in radius.iloc[:3].itertuples()
    ]
    diverged = int(stability["diverged_paths"].iloc[0])
    real = table[f"{REAL} mean"].to_numpy()
    mean, sd = table[f"{EXSD} mean"].to_numpy(), table[f"{EXSD} sd"].to_numpy()
    inside = np.abs(real - mean) <= sd
    rows += [
        ("no divergent ExsdHawkes path", diverged == 0, f"{diverged} divergent"),
        ("market curve inside the mean +/- SD band at every tau", bool(inside.all()),
         f"{int(inside.sum())} of {len(real)} intervals"),
        ("simulated mean decays from the smallest to the largest tau",
         bool(mean[-1] < mean[0]), f"ratio {mean[-1] / mean[0]:.3f}"),
        ("market curve decays from the smallest to the largest tau",
         bool(real[-1] < real[0]), f"ratio {real[-1] / real[0]:.3f}"),
        ("simulated mean has the order of magnitude of the market curve",
         bool(np.all(np.abs(np.log10(mean / real)) < 1)),
         f"largest ratio {np.max(np.maximum(mean / real, real / mean)):.3f}"),
    ]
    return pd.DataFrame(rows, columns=["claim", "holds", "evidence"])


def run(sessions: list[DayEvents], ticker: str, days: list[str],
        n_paths: int = config.N_PATHS,
        thresholds: tuple[int, ...] = config.MIN_EVENTS_SENSITIVITY,
        directory: Path = reporting.RESULTS_DIR,
        bounds: tuple[float, ...] = config.MAX_BRANCHING_SENSITIVITY
        ) -> dict[str, pd.DataFrame]:
    """Estimate ExsdHawkes, its radii and its signature ensemble for ``ticker``."""
    sample = events.stack_sessions(sessions)
    model = models.fit_model(EXSD, sample)
    ensemble = signature.simulated_signature(model, sessions, n_paths)
    table = signature.signature_table(signature.empirical_signature(sessions),
                                      {EXSD: ensemble})
    stability = signature.stability_table({EXSD: ensemble}, sessions)
    radius = exp1.radius_table(sample, model, config.PAPER_RADII_8411)
    tables = {
        "exp4_sample_summary": exp1.sample_summary(sample, ticker, days),
        "exp4_transition_probabilities": exp1.transition_table(sample, model),
        "exp4_boundary_checks": exp1.boundary_checks(sample, model),
        "exp4_spectral_radii": radius,
        "exp4_radius_sensitivity": exp1.sensitivity_table(sample, model, thresholds, bounds),
        "exp4_kernels": exp1.kernel_table(model),
        "exp4_signature": table,
        "exp4_stability": stability,
        "exp4_figure9_comparison": figure9_comparison(table),
        "exp4_claims": claim_table(radius, table, stability),
    }
    for name, frame in tables.items():
        reporting.save_table(frame, name, directory)
    matrices = spectral.branching_matrices(model.alpha, model.beta)
    reporting.plot_heatmaps(
        [matrices[x] for x in range(N_STATES)],
        [f"K(x), {label} (colour scale cut at 5)" for label in STATE_LABELS],
        list(EVENT_TYPES), "exp4_branching_matrices", vmax=5.0,
        colorbar="branching ratio", directory=directory,
    )
    reporting.plot_signature(
        table["tau_s"].to_numpy(),
        {name: table[f"{name} mean"].to_numpy() for name in (REAL, EXSD)},
        {EXSD: table[f"{EXSD} sd"].to_numpy()},
        "Ensemble volatility signature plot, Mizuho", "exp4_signature", directory,
    )
    return tables


def main() -> None:
    """Run on the full sample of the Mizuho ADR."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=config.N_PATHS,
                        help="simulated sessions")
    args = parser.parse_args()
    days = events.trading_days()
    sessions = events.load_sessions(config.TICKER_8411, days)
    tables = run(sessions, config.TICKER_8411, days, args.paths)
    for name in ("exp4_sample_summary", "exp4_spectral_radii", "exp4_radius_sensitivity",
                 "exp4_claims", "exp4_figure9_comparison"):
        print(tables[name].to_string(index=False))


if __name__ == "__main__":
    main()
