"""Experiment workflows on a five-session slice of the market data."""

from pathlib import Path

import numpy as np
import pytest

from exp import exp1, exp2, exp3, exp4
from src import config, events
from tests.conftest import SLICE_DAYS

pytestmark = pytest.mark.market_data


def test_exp1_respects_the_book_geometry(market_sessions, tmp_path: Path) -> None:
    sample = events.stack_sessions(market_sessions)
    tables = exp1.run(sample, config.TICKER_8306, SLICE_DAYS, thresholds=(100,), bounds=(5.0,),
                      directory=tmp_path)
    phi = tables["exp1_transition_probabilities"]
    observed = phi.groupby(["event", "state"])[["count", "phi"]].sum()
    assert np.allclose(observed.loc[observed["count"] > 0, "phi"], 1.0)
    assert np.all(observed.loc[observed["count"] == 0, "phi"] == 0)
    checks = tables["exp1_boundary_checks"].set_index("check")
    assert checks.loc["ALS gate at x=1 (price-improving order)", "value"] == 0
    for name in ("AMS", "AMB", "ACS", "ACB"):
        row = checks.loc[f"P({name}: x=1 -> x=2+)"]
        assert row["parent_count"] == 0 or row["value"] > 0.9
    radius = tables["exp1_spectral_radii"]
    assert np.all(radius["value"] > 0)
    assert (tmp_path / "exp1_branching_matrices.png").stat().st_size > 0


def test_exp2_writes_signature_of_all_models(market_sessions, tmp_path: Path) -> None:
    tables = exp2.run(market_sessions, n_paths=4, directory=tmp_path)
    table = tables["exp2_signature"]
    assert len(table) == len(config.TAU_GRID)
    assert np.all(table["Real data mean"] > 0)
    assert set(tables["exp2_stability"]["model"]) == set(exp2.MODEL_NAMES)
    assert (tmp_path / "exp2_signature_band.png").exists()


def test_exp3_gated_channels_are_void(market_sessions, tmp_path: Path) -> None:
    sample = events.stack_sessions(market_sessions)
    tables = exp3.run(sample, directory=tmp_path)
    claims = tables["exp3_claims"].set_index("claim")["holds"]
    assert claims["ExsdHawkes assigns no mass to unobserved transitions"]
    assert claims["SD-Hawkes assigns phantom mass to unobserved transitions"]
    assert claims["aggressive channels at s=0 are identically zero at all lags"]
    residual = tables["exp3_event_residuals"]
    exsd = residual[(residual["model"] == "ExsdHawkes") & (residual["n"] > 500)]
    assert np.all(exsd["mean"].between(0.5, 1.5))


def test_exp4_runs_the_pipeline_on_mizuho(mizuho_sessions, tmp_path: Path) -> None:
    tables = exp4.run(mizuho_sessions, config.TICKER_8411, SLICE_DAYS, n_paths=4,
                      thresholds=(100,), bounds=(), directory=tmp_path)
    assert np.all(tables["exp4_signature"]["Real data mean"] > 0)
    assert len(tables["exp4_stability"]) == 1
    assert (tmp_path / "exp4_signature.png").exists()
