"""Shared fixtures: synthetic event samples and a small cached market-data slice."""

import numpy as np
import pytest

from data.data_loader import has_credentials
from src import config, events

SLICE_DAYS = ["2020-10-01", "2020-10-02", "2020-10-05", "2020-10-06", "2020-10-07"]


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: needs the Massive API key")


def make_day(rng: np.random.Generator, n_events: int, horizon: float = 8100.0) -> events.DayEvents:
    """A random session with consistent ``prev_state``."""
    time = np.sort(rng.uniform(0.0, horizon, n_events))
    state = (rng.uniform(size=n_events) < 0.3).astype(np.int64)
    prev_state = np.concatenate([[0], state[:-1]]).astype(np.int64)
    etype = rng.integers(0, events.N_TYPES, n_events)
    return events.DayEvents(
        day="2020-10-01", time=time, etype=etype, state=state, prev_state=prev_state,
        dmid=np.zeros(n_events), quote_time=time, quote_mid=np.full(n_events, 4.0),
    )


@pytest.fixture
def random_sample() -> events.EventSample:
    rng = np.random.default_rng(config.SEED)
    return events.stack_sessions([make_day(rng, 300), make_day(rng, 250)])


def _slice(request: pytest.FixtureRequest, ticker: str) -> list[events.DayEvents]:
    if not has_credentials():
        pytest.skip("MASSIVE_API_KEY is not set")
    cache = request.config.cache.mkdir("lob_slice")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("data.data_loader.CACHE_DIR", cache)
        return events.load_sessions(ticker, SLICE_DAYS)


@pytest.fixture(scope="session")
def market_sessions(request: pytest.FixtureRequest) -> list[events.DayEvents]:
    """Five sessions of the MUFG ADR, cached between test runs."""
    return _slice(request, config.TICKER_8306)


@pytest.fixture(scope="session")
def mizuho_sessions(request: pytest.FixtureRequest) -> list[events.DayEvents]:
    """Five sessions of the Mizuho ADR, cached between test runs."""
    return _slice(request, config.TICKER_8411)
