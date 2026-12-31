"""Experiment 2: ensemble simulation and volatility signature plots (MUFG, Figures 1, 2).

Run with ``python -m exp.exp2``.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import config, events, models, reporting, signature
from src.events import DayEvents
from src.models import CONSTANT, EXSD, MODEL_NAMES, POISSON, SD, Model
from src.signature import Ensemble, value_at

REAL = "Real data"
FIG1_COLUMNS = (
    (REAL, config.PAPER_FIG1_REAL), (EXSD, config.PAPER_FIG1_EXSD),
    (SD, config.PAPER_FIG1_SD), (CONSTANT, config.PAPER_FIG1_CONSTANT),
    (POISSON, config.PAPER_FIG1_POISSON),
)


def figure1_comparison(table: pd.DataFrame) -> pd.DataFrame:
    """Every filled cell of the Figure 1 table next to the replicated value."""
    rows = []
    for source, reported in FIG1_COLUMNS:
        for tau, paper in zip(config.PAPER_FIG1_TAUS, reported):
            if paper == 0:
                continue
            value = value_at(table, f"{source} mean", tau) * 1e9
            rows.append((source, tau, value, paper, reporting.verdict(value, paper)))
    return pd.DataFrame(rows, columns=["source", "tau_s", "value_1e-9", "paper_1e-9",
                                       "verdict"])


def figure2_comparison(table: pd.DataFrame) -> pd.DataFrame:
    """Market curve and ExsdHawkes band of Figure 2 next to the replicated values."""
    rows = []
    for tau, paper in config.PAPER_FIG2_REAL:
        rows.append(("Real data", tau, value_at(table, f"{REAL} mean", tau) * 1e9, paper))
    for tau, low, mean, high in config.PAPER_FIG2_BAND:
        sim_mean = value_at(table, f"{EXSD} mean", tau) * 1e9
        sim_sd = value_at(table, f"{EXSD} sd", tau) * 1e9
        rows.append(("ExsdHawkes mean - SD", tau, sim_mean - sim_sd, low))
        rows.append(("ExsdHawkes mean", tau, sim_mean, mean))
        rows.append(("ExsdHawkes mean + SD", tau, sim_mean + sim_sd, high))
    return pd.DataFrame(
        [(*row, reporting.verdict(row[2], row[3])) for row in rows],
        columns=["curve", "tau_s", "value_1e-9", "paper_1e-9", "verdict"],
    )


def claim_table(table: pd.DataFrame, stability: pd.DataFrame) -> pd.DataFrame:
    """The qualitative statements of Sections 4.1 and 4.2 checked on the curves."""
    real = table[f"{REAL} mean"].to_numpy()
    exsd, exsd_sd = table[f"{EXSD} mean"].to_numpy(), table[f"{EXSD} sd"].to_numpy()
    tau = table["tau_s"].to_numpy()
    inside = np.abs(real - exsd) <= exsd_sd
    small = tau <= 1e-2
    diverged = stability.set_index("model")["diverged_paths"]
    rows = [
        ("market curve inside the ExsdHawkes mean +/- SD band at every tau",
         bool(inside.all()), f"{int(inside.sum())} of {len(tau)} intervals"),
        ("market curve flat (within 10%) for tau <= 0.01 s",
         bool(np.ptp(real[small]) <= 0.1 * real[small].mean()),
         f"range/mean {np.ptp(real[small]) / real[small].mean():.3f}"),
        ("market curve decays from tau = 0.01 s to tau = 100 s",
         bool(real[-1] < value_at(table, f"{REAL} mean", 1e-2)),
         f"ratio {real[-1] / value_at(table, f'{REAL} mean', 1e-2):.3f}"),
        ("no divergent ExsdHawkes path", bool(diverged[EXSD] == 0),
         f"{int(diverged[EXSD])} divergent"),
        ("SD-Hawkes diverges (explosive paths)", bool(diverged[SD] > 0),
         f"{int(diverged[SD])} divergent"),
    ]
    for name in (CONSTANT, POISSON):
        below = table[f"{name} mean"].to_numpy() < real
        rows.append((f"{name} underestimates the market curve at every tau",
                     bool(below.all()), f"{int(below.sum())} of {len(tau)} intervals"))
    errors = {
        name: float(np.nanmean(np.abs(np.log(table[f"{name} mean"].to_numpy() / real))))
        for name in MODEL_NAMES
    }
    rows.append(("ExsdHawkes is the closest model to the market curve",
                 min(errors, key=errors.get) == EXSD,
                 "; ".join(f"{name} {value:.3f}" for name, value in errors.items())
                 + " (mean absolute log ratio)"))
    return pd.DataFrame(rows, columns=["claim", "holds", "evidence"])


def simulate_models(fitted: dict[str, Model], sessions: list[DayEvents],
                    n_paths: int) -> dict[str, Ensemble]:
    """One ensemble per model, all driven by the same base seed."""
    return {
        name: signature.simulated_signature(model, sessions, n_paths)
        for name, model in fitted.items()
    }


def run(sessions: list[DayEvents], n_paths: int = config.N_PATHS,
        directory: Path = reporting.RESULTS_DIR) -> dict[str, pd.DataFrame]:
    """Fit the four models, simulate them and write the signature results."""
    sample = events.stack_sessions(sessions)
    fitted = {name: models.fit_model(name, sample) for name in MODEL_NAMES}
    empirical = signature.empirical_signature(sessions)
    ensembles = simulate_models(fitted, sessions, n_paths)
    table = signature.signature_table(empirical, ensembles)
    stability = signature.stability_table(ensembles, sessions)
    tables = {
        "exp2_signature": table,
        "exp2_stability": stability,
        "exp2_figure1_comparison": figure1_comparison(table),
        "exp2_figure2_comparison": figure2_comparison(table),
        "exp2_claims": claim_table(table, stability),
        "exp2_mid_moves": signature.move_table(sessions, ensembles),
    }
    for name, frame in tables.items():
        reporting.save_table(frame, name, directory)
    taus = table["tau_s"].to_numpy()
    means = {name: table[f"{name} mean"].to_numpy() for name in (REAL, *MODEL_NAMES)}
    reporting.plot_signature(
        taus, means, {}, "Ensemble volatility signature plot, MUFG",
        "exp2_signature_models", directory,
    )
    reporting.plot_signature(
        taus, {name: means[name] for name in (REAL, EXSD)},
        {EXSD: table[f"{EXSD} sd"].to_numpy()},
        "ExsdHawkes replication bounds, MUFG", "exp2_signature_band", directory,
    )
    return tables


def main() -> None:
    """Run on the full sample of the MUFG ADR."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", type=int, default=config.N_PATHS,
                        help="ensemble paths per model")
    args = parser.parse_args()
    sessions = events.load_sessions(config.TICKER_8306, events.trading_days())
    tables = run(sessions, args.paths)
    print(tables["exp2_stability"].to_string(index=False))
    print(tables["exp2_claims"].to_string(index=False))
    print(tables["exp2_figure2_comparison"].to_string(index=False))


if __name__ == "__main__":
    main()
