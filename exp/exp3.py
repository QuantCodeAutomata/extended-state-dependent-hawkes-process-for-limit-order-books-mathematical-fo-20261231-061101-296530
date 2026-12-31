"""Experiment 3: residual diagnostics of the competing models (MUFG, Figures 5-8, 10, 11).

Run with ``python -m exp.exp3``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src import config, events, models, reporting, residuals, transition
from src.events import EVENT_TYPES, N_STATES, EventSample
from src.models import CONSTANT, EXSD, MODEL_NAMES, POISSON, SD, Model
from src.residuals import Residuals

# Operational state indices s = 0 (x = 1) and s = 1 (x = 2+) of the figures.
CHANNEL_LABELS = tuple(f"{name}(s={s})" for name in EVENT_TYPES for s in range(N_STATES))
HIGHLIGHTED = ("NMS", "NMB", "NLS", "NLB")
AGGRESSIVE = ("AMS", "AMB")
CHANNEL_MODELS = (EXSD, SD)
PAPER_EVENT_QQ = {
    EXSD: config.PAPER_QQ_EXSD,
    CONSTANT: config.PAPER_QQ_CONSTANT,
    POISSON: config.PAPER_QQ_POISSON,
}
QUANTILE_COLUMNS = [f"q{int(point)}" for point in config.QQ_TABLE_POINTS]


def _quantile_row(values: np.ndarray, paper: tuple[float, ...] | None) -> dict:
    """Replicated and reported residual quantiles with one verdict per point."""
    observed = residuals.empirical_quantiles(values, config.QQ_TABLE_POINTS)
    row = dict(zip(QUANTILE_COLUMNS, observed))
    if paper is None:
        return row
    for column, value, reported in zip(QUANTILE_COLUMNS, observed, paper):
        row[f"paper_{column}"] = reported
        # An empty channel has no residual mass, which the tables record as zero.
        row[f"verdict_{column}"] = reporting.verdict(
            0.0 if len(values) == 0 else value, reported, rounding=0.05
        )
    return row


def event_table(results: dict[str, Residuals]) -> pd.DataFrame:
    """Event-wise residual quantiles and goodness-of-fit statistics of every model."""
    rows = []
    for name, result in results.items():
        paper = PAPER_EVENT_QQ.get(name)
        for e, event in enumerate(EVENT_TYPES):
            values = result.by_type[e]
            row = {"model": name, "event": event, **residuals.goodness_of_fit(values)}
            row.update(_quantile_row(values, paper[e] if paper else None))
            rows.append(row)
    return pd.DataFrame(rows)


def channel_table(results: dict[str, Residuals]) -> pd.DataFrame:
    """Total residuals per (event type, resulting state) for ExsdHawkes and SD-Hawkes."""
    reported = {(event, s): q for event, s, q in config.PAPER_QQ_CHANNELS}
    rows = []
    for name in CHANNEL_MODELS:
        for e, event in enumerate(EVENT_TYPES):
            for s in range(N_STATES):
                values = results[name].by_channel[e][s]
                row = {"model": name, "event": event, "s": s,
                       **residuals.goodness_of_fit(values)}
                paper = reported.get((event, s)) if name == EXSD else None
                row.update(_quantile_row(values, paper))
                rows.append(row)
    return pd.DataFrame(rows)


def phantom_table(fitted: dict[str, Model], results: dict[str, Residuals],
                  counts: np.ndarray) -> pd.DataFrame:
    """Compensator mass on never-observed transitions per (event, resulting state)."""
    rows = []
    for name in CHANNEL_MODELS:
        mass = residuals.phantom_mass(fitted[name], results[name], counts)
        observed = counts.sum(axis=1)
        for e, event in enumerate(EVENT_TYPES):
            for s in range(N_STATES):
                rows.append((name, event, s, int(observed[e, s]), mass[e, s]))
    return pd.DataFrame(rows, columns=["model", "event", "s", "observed_transitions",
                                       "phantom_compensator"])


def correlogram_table(correlation: np.ndarray, labels: tuple[str, ...],
                      sizes: list[int]) -> pd.DataFrame:
    """Lag-wise summary of one correlogram network, split into self and cross panels."""
    active = np.array([n > 0 for n in sizes])
    rows = []
    for i, first in enumerate(labels):
        for j, second in enumerate(labels):
            if not (active[i] and active[j]):
                continue
            lags = correlation[i, j, 1:]
            if np.all(np.isnan(lags)):
                continue
            rows.append((first, second, "self" if i == j else "cross", sizes[i], sizes[j],
                         correlation[i, j, 0], np.nanmean(lags), np.nanmin(lags),
                         np.nanmax(lags), np.nanmax(np.abs(lags))))
    return pd.DataFrame(rows, columns=["first", "second", "panel", "n_first", "n_second",
                                       "lag0", "mean_lag1_20", "min_lag1_20",
                                       "max_lag1_20", "max_abs_lag1_20"])


def self_correlation_table(correlation: np.ndarray, sizes: list[int]) -> pd.DataFrame:
    """Self-correlation of the event-wise NMS and NMB residuals at every lag."""
    low, high = config.PAPER_SELF_CORRELATION_RANGE
    rows = []
    for event in ("NMS", "NMB"):
        i = events.TYPE_INDEX[event]
        for lag in range(1, correlation.shape[2]):
            value = correlation[i, i, lag]
            rows.append((event, lag, sizes[i], value, low, high, bool(low <= value <= high)))
    return pd.DataFrame(rows, columns=["event", "lag", "n", "correlation", "paper_low",
                                       "paper_high", "inside_paper_range"])


def flatness_claims(event_corr: pd.DataFrame) -> list[tuple[str, bool, str]]:
    """Flatness of the event-wise cross-correlograms, by stream length."""
    cross = event_corr[event_corr["panel"] == "cross"]
    high = cross[(cross["n_first"] >= config.HIGH_VOLUME_RESIDUALS)
                 & (cross["n_second"] >= config.HIGH_VOLUME_RESIDUALS)]
    above = int((cross["max_abs_lag1_20"] > config.FLAT_CORRELATION).sum())
    sizes = event_corr.drop_duplicates("first")["n_first"].tolist()
    by_chance = residuals.independent_exceedances(sizes)
    return [
        (f"cross-correlations of high-volume streams are flat past lag 0 "
         f"(max abs <= {config.FLAT_CORRELATION})",
         bool(len(high) > 0 and high["max_abs_lag1_20"].max() <= config.FLAT_CORRELATION),
         f"{len(high)} pairs; largest single lag {high['max_abs_lag1_20'].max():.3f}"),
        (f"all cross-correlations are flat past lag 0 (max abs <= {config.FLAT_CORRELATION})",
         above == 0,
         f"{above} of {len(cross)} pairs above; independent streams of the same lengths "
         f"give {by_chance:.0f}"),
    ]


def claim_table(events_table: pd.DataFrame, channels: pd.DataFrame, phantom: pd.DataFrame,
                event_corr: pd.DataFrame, channel_network: np.ndarray) -> pd.DataFrame:
    """The qualitative statements of Sections 3.7 and 4.4 checked on the residuals."""
    ks = events_table.pivot(index="event", columns="model", values="ks")
    rows = []
    for event in AGGRESSIVE:
        best = ks.loc[event].idxmin()
        rows.append((f"ExsdHawkes has the smallest KS distance for {event}", best == EXSD,
                     "; ".join(f"{m} {ks.loc[event, m]:.3f}" for m in MODEL_NAMES)))
    mean_ks = ks.mean()
    rows.append(("Poisson has the largest mean KS distance across event types",
                 mean_ks.idxmax() == POISSON,
                 "; ".join(f"{m} {mean_ks[m]:.3f}" for m in MODEL_NAMES)))
    total = phantom.groupby("model")["phantom_compensator"].sum()
    rows.append(("ExsdHawkes assigns no mass to unobserved transitions",
                 bool(total[EXSD] == 0), f"{total[EXSD]:.6g}"))
    rows.append(("SD-Hawkes assigns phantom mass to unobserved transitions",
                 bool(total[SD] > 0), f"{total[SD]:.6g}"))
    gated = [CHANNEL_LABELS.index(f"{event}(s=0)") for event in AGGRESSIVE]
    void = np.nan_to_num(channel_network[gated])
    rows.append(("aggressive channels at s=0 are identically zero at all lags",
                 bool(np.all(void == 0)), f"max abs {np.max(np.abs(void)):.3g}"))
    rows.extend(flatness_claims(event_corr))
    return pd.DataFrame(rows, columns=["claim", "holds", "evidence"])


def qq_figures(results: dict[str, Residuals], directory: Path) -> None:
    """QQ plots of Figures 5, 6a and 6b."""
    panels = {
        event: {name: results[name].by_type[e] for name in (EXSD, CONSTANT, POISSON)}
        for e, event in enumerate(EVENT_TYPES)
    }
    reporting.plot_qq(panels, "Event-wise residuals, MUFG", "exp3_qq_events",
                      config.QQ_AXIS_LIMIT, directory=directory)
    for name, suffix in ((EXSD, "exsd"), (SD, "sd")):
        panels = {
            f"{event}(s={s})": {name: results[name].by_channel[e][s]}
            for e, event in enumerate(EVENT_TYPES) for s in range(N_STATES)
        }
        reporting.plot_qq(panels, f"Total residuals by resulting state, {name}, MUFG",
                          f"exp3_qq_channels_{suffix}", config.QQ_AXIS_LIMIT,
                          directory=directory)


def correlogram_figures(event_network: np.ndarray, channel_network: np.ndarray,
                        directory: Path) -> None:
    """Cross-correlogram grids of Figures 7, 8, 10 and 11 (ExsdHawkes)."""
    index = [events.TYPE_INDEX[name] for name in HIGHLIGHTED]
    reporting.plot_correlograms(
        event_network[np.ix_(index, index)], list(HIGHLIGHTED),
        "Event-wise residual cross-correlograms", "exp3_correlogram_highlighted",
        directory,
    )
    for s, suffix in ((1, "s1_active"), (0, "s0_gated")):
        channels = [CHANNEL_LABELS.index(f"{name}(s={s})") for name in AGGRESSIVE]
        reporting.plot_correlograms(
            channel_network[np.ix_(channels, channels)],
            [CHANNEL_LABELS[c] for c in channels],
            f"Aggressive-flow cross-correlograms, s={s}",
            f"exp3_correlogram_aggressive_{suffix}", directory,
        )
    reporting.plot_correlograms(
        event_network, list(EVENT_TYPES), "Event-wise residual cross-correlograms",
        "exp3_correlogram_events", directory,
    )
    reporting.plot_correlograms(
        channel_network, list(CHANNEL_LABELS), "Total residual cross-correlograms",
        "exp3_correlogram_channels", directory,
    )


def run(sample: EventSample, directory: Path = reporting.RESULTS_DIR
        ) -> dict[str, pd.DataFrame]:
    """Fit the four models, compute their residuals and write the diagnostics."""
    fitted = {name: models.fit_model(name, sample) for name in MODEL_NAMES}
    results = {name: residuals.compute_residuals(fitted[name], sample) for name in MODEL_NAMES}
    counts = transition.transition_counts(sample)

    exsd = results[EXSD]
    event_streams = list(exsd.by_type)
    channel_streams = [stream for row in exsd.by_channel for stream in row]
    event_network = residuals.cross_correlogram(event_streams)
    channel_network = residuals.cross_correlogram(channel_streams)
    event_sizes = [len(s) for s in event_streams]
    channel_sizes = [len(s) for s in channel_streams]

    events_frame = event_table(results)
    channels = channel_table(results)
    phantom = phantom_table(fitted, results, counts)
    event_corr = correlogram_table(event_network, EVENT_TYPES, event_sizes)
    tables = {
        "exp3_event_residuals": events_frame,
        "exp3_channel_residuals": channels,
        "exp3_phantom_mass": phantom,
        "exp3_event_correlograms": event_corr,
        "exp3_channel_correlograms": correlogram_table(channel_network, CHANNEL_LABELS,
                                                       channel_sizes),
        "exp3_self_correlation": self_correlation_table(event_network, event_sizes),
        "exp3_claims": claim_table(events_frame, channels, phantom, event_corr,
                                   channel_network),
    }
    for name, frame in tables.items():
        reporting.save_table(frame, name, directory)
    qq_figures(results, directory)
    correlogram_figures(event_network, channel_network, directory)
    return tables


def main() -> None:
    """Run on the full sample of the MUFG ADR."""
    sample = events.stack_sessions(
        events.load_sessions(config.TICKER_8306, events.trading_days())
    )
    tables = run(sample)
    print(tables["exp3_claims"].to_string(index=False))


if __name__ == "__main__":
    main()
