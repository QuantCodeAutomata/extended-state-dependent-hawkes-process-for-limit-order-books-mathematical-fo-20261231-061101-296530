"""Top-of-book quotes and trades for one ticker and trading day from the Massive REST API.

Each day is cached as a compressed numpy archive outside the repository.
"""

import os
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

API_ROOT = "https://api.massive.com"
PAGE_LIMIT = 50_000
MAX_ATTEMPTS = 6
MAX_PARALLEL = 4
RETRY_STATUSES = {429, 500, 502, 503, 504}
EXCHANGE_TZ = "America/New_York"
CACHE_DIR = Path(os.environ.get("LOB_CACHE_DIR", "/tmp/lob_cache"))

QUOTE_FIELDS = {
    "sip_timestamp": np.int64,
    "sequence_number": np.int64,
    "bid_price": np.float64,
    "ask_price": np.float64,
    "bid_size": np.float64,
    "ask_size": np.float64,
}
TRADE_FIELDS = {
    "sip_timestamp": np.int64,
    "sequence_number": np.int64,
    "price": np.float64,
    "size": np.float64,
    "exchange": np.int64,
}

DayData = dict[str, np.ndarray]


class MarketDataError(RuntimeError):
    """A failed request, a missing credential or an unexpected response."""


def has_credentials() -> bool:
    """Whether the Massive API key is available."""
    load_dotenv()
    return bool(os.environ.get("MASSIVE_API_KEY"))


def _api_key() -> str:
    if not has_credentials():
        raise MarketDataError("MASSIVE_API_KEY is not set")
    return os.environ["MASSIVE_API_KEY"]


def _get(session: requests.Session, url: str, params: dict | None) -> dict:
    """GET one page with bounded exponential backoff on transient failures."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            response = session.get(url, params=params, timeout=120)
        except (requests.ConnectionError, requests.Timeout) as error:
            if attempt == MAX_ATTEMPTS - 1:
                raise MarketDataError(f"transient network error: {type(error).__name__}") from error
            time.sleep(2**attempt)
            continue
        if response.status_code == 200:
            return response.json()
        if response.status_code not in RETRY_STATUSES or attempt == MAX_ATTEMPTS - 1:
            raise MarketDataError(f"HTTP {response.status_code}: {response.text[:200]}")
        time.sleep(float(response.headers.get("Retry-After") or 2**attempt))
    raise MarketDataError("request attempts exhausted")


def _pages(session: requests.Session, url: str, params: dict) -> Iterator[list[dict]]:
    seen: set[str] = set()
    next_params: dict | None = params
    while url:
        payload = _get(session, url, next_params)
        yield payload.get("results", [])
        url, next_params = payload.get("next_url"), None
        if url:
            if url in seen:
                raise MarketDataError("pagination returned a repeated page")
            seen.add(url)


def _fetch_columns(
    session: requests.Session,
    kind: str,
    ticker: str,
    start_ns: int,
    end_ns: int,
    fields: dict[str, type],
) -> dict[str, np.ndarray]:
    """All pages of ``/v3/{kind}/{ticker}`` as one array per field."""
    params = {
        "timestamp.gte": start_ns,
        "timestamp.lt": end_ns,
        "limit": PAGE_LIMIT,
        "order": "asc",
        "sort": "timestamp",
    }
    chunks: dict[str, list[np.ndarray]] = {name: [] for name in fields}
    for rows in _pages(session, f"{API_ROOT}/v3/{kind}/{ticker}", params):
        if not rows:
            continue
        for name, dtype in fields.items():
            # A side absent from the NBBO is omitted from the record; keep it as zero.
            default = 0 if name.startswith(("bid_", "ask_")) else None
            values = [row.get(name, default) for row in rows]
            if any(value is None for value in values):
                raise MarketDataError(f"{kind}/{ticker}: field {name!r} is missing")
            chunks[name].append(np.asarray(values, dtype=dtype))
    return {
        name: np.concatenate(parts) if parts else np.empty(0, dtype=fields[name])
        for name, parts in chunks.items()
    }


def session_bounds_ns(day: str, start: str, end: str) -> tuple[int, int]:
    """Nanosecond UTC bounds of the local exchange window ``[start, end)`` on ``day``."""
    lower = pd.Timestamp(f"{day} {start}", tz=EXCHANGE_TZ)
    upper = pd.Timestamp(f"{day} {end}", tz=EXCHANGE_TZ)
    return lower.value, upper.value


def load_day(ticker: str, day: str, start: str, end: str) -> DayData:
    """Quotes (``q_*``) and trades (``t_*``) of ``ticker`` on ``day`` in the window.

    Both tables are ordered by SIP timestamp and sequence number. ``start`` and
    ``end`` are exchange-local ``HH:MM`` strings.
    """
    tag = f"{start}_{end}".replace(":", "")
    path = CACHE_DIR / ticker / f"{day}_{tag}.npz"
    if path.exists():
        with np.load(path) as archive:
            return {name: archive[name] for name in archive.files}

    start_ns, end_ns = session_bounds_ns(day, start, end)
    data: DayData = {}
    with requests.Session() as session:
        session.headers["Authorization"] = f"Bearer {_api_key()}"
        for prefix, kind, fields in (("q", "quotes", QUOTE_FIELDS), ("t", "trades", TRADE_FIELDS)):
            columns = _fetch_columns(session, kind, ticker, start_ns, end_ns, fields)
            order = np.lexsort((columns["sequence_number"], columns["sip_timestamp"]))
            for name, values in columns.items():
                data[f"{prefix}_{name}"] = values[order]
    if data["q_sip_timestamp"].size == 0 or data["t_sip_timestamp"].size == 0:
        raise MarketDataError(f"{ticker} {day}: empty quotes or trades")
    stamps = data["q_sip_timestamp"]
    if stamps[0] < start_ns or stamps[-1] >= end_ns:
        raise MarketDataError(f"{ticker} {day}: quotes outside the requested window")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part.npz")
    np.savez_compressed(partial, **data)
    partial.replace(path)
    return data


def download(ticker: str, days: list[str], start: str, end: str) -> None:
    """Fill the cache for all ``days`` with a few parallel requests."""
    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        for _ in pool.map(lambda day: load_day(ticker, day, start, end), days):
            pass
