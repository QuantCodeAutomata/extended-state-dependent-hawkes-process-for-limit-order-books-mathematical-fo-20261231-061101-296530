"""Aggregate tables, comparison verdicts and static figures shared by the experiments."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
MODEL_STYLES = {
    "Real data": ("black", "-"),
    "ExsdHawkes": ("red", "-"),
    "SD-Hawkes": ("blue", "--"),
    "Constant Hawkes": ("green", ":"),
    "Poisson": ("gray", "-."),
}


def save_table(table: pd.DataFrame, name: str, directory: Path = RESULTS_DIR) -> Path:
    """Write an aggregate table as ``<directory>/<name>.csv``."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.csv"
    table.to_csv(path, index=False, float_format="%.6g")
    return path


def _save_figure(figure: plt.Figure, name: str, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.close(figure)


def verdict(value: float, paper: float, rounding: float = 0.0) -> str:
    """Grade ``value`` against the reported ``paper`` number.

    Within 10% with the same sign is "reproduced", more than 50% away or of opposite
    sign is "not reproduced". For a reported zero, ``rounding`` is the tolerance.
    """
    if not np.isfinite(value):
        return "not reproduced"
    if paper == 0:
        return "reproduced" if abs(value) <= rounding else "not reproduced"
    difference = abs(value - paper) / abs(paper)
    if value * paper < 0 or difference > 0.5:
        return "not reproduced"
    return "reproduced" if difference <= 0.1 else "partially reproduced"


def radius_verdict(value: float, paper: float) -> str:
    """``verdict`` of a spectral radius, whose side of one is the reported result."""
    if (value < 1) != (paper < 1):
        return "not reproduced"
    return verdict(value, paper)


def plot_heatmaps(matrices: list[np.ndarray], titles: list[str], labels: list[str],
                  name: str, *, vmax: float | None = None, colorbar: str = "value",
                  annotate: bool = True, directory: Path = RESULTS_DIR) -> None:
    """Side by side annotated heatmaps of square matrices (rows: parents)."""
    figure, axes = plt.subplots(1, len(matrices), figsize=(8 * len(matrices), 7),
                                squeeze=False)
    top = vmax or max(float(np.nanmax(m)) for m in matrices)
    for axis, matrix, title in zip(axes[0], matrices, titles):
        image = axis.imshow(matrix, cmap="viridis", vmin=0.0, vmax=top)
        axis.set_xticks(range(len(labels)), labels, rotation=90)
        axis.set_yticks(range(len(labels)), labels)
        axis.set_xlabel("excited event type")
        axis.set_ylabel("parent event type")
        axis.set_title(title)
        if annotate:
            for (i, j), value in np.ndenumerate(matrix):
                if value >= 0.005:
                    axis.text(j, i, f"{value:.2g}", ha="center", va="center", fontsize=6,
                              color="white" if value < 0.6 * top else "black")
        figure.colorbar(image, ax=axis, shrink=0.8, label=colorbar)
    _save_figure(figure, name, directory)


def plot_grid(matrix: np.ndarray, row_labels: list[str], column_labels: list[str],
              title: str, name: str, directory: Path = RESULTS_DIR) -> None:
    """One annotated heatmap of probabilities."""
    figure, axis = plt.subplots(figsize=(11, 0.6 * len(row_labels) + 2))
    image = axis.imshow(matrix, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    axis.set_xticks(range(len(column_labels)), column_labels)
    axis.set_yticks(range(len(row_labels)), row_labels)
    axis.set_xlabel("event type")
    axis.set_ylabel("state transition")
    axis.set_title(title)
    for (i, j), value in np.ndenumerate(matrix):
        axis.text(j, i, f"{100 * value:.0f}", ha="center", va="center", fontsize=8,
                  color="white" if value < 0.6 else "black")
    figure.colorbar(image, ax=axis, label="probability (cells in percent)")
    _save_figure(figure, name, directory)


def plot_signature(taus: np.ndarray, curves: dict[str, np.ndarray],
                   bands: dict[str, np.ndarray], title: str, name: str,
                   directory: Path = RESULTS_DIR) -> None:
    """Volatility signature curves (units 1e-9) with optional +/- one SD bands."""
    figure, axis = plt.subplots(figsize=(9, 5.5))
    for label, values in curves.items():
        color, line = MODEL_STYLES[label]
        axis.plot(taus, values * 1e9, color=color, linestyle=line, marker="o",
                  markersize=3, label=label)
        if label in bands:
            axis.fill_between(taus, (values - bands[label]) * 1e9,
                              (values + bands[label]) * 1e9, color=color, alpha=0.15,
                              label=f"{label} mean ± 1 SD")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("sampling interval τ (seconds)")
    axis.set_ylabel("realized volatility per second (×10⁻⁹)")
    axis.set_title(title)
    axis.legend()
    axis.grid(alpha=0.3)
    _save_figure(figure, name, directory)


def plot_qq(panels: dict[str, dict[str, np.ndarray]], title: str, name: str,
            limit: float, columns: int = 4, directory: Path = RESULTS_DIR) -> None:
    """Exp(1) QQ plots; ``panels[panel][model]`` is an array of residuals.

    Empty residual sets are marked as structural voids.
    """
    rows = int(np.ceil(len(panels) / columns))
    figure, axes = plt.subplots(rows, columns, figsize=(3.6 * columns, 3.2 * rows),
                                squeeze=False)
    for axis in axes.ravel()[len(panels):]:
        axis.set_visible(False)
    for axis, (panel, samples) in zip(axes.ravel(), panels.items()):
        axis.plot([0, limit], [0, limit], color="lightgray", linewidth=1)
        for model, residuals in samples.items():
            if len(residuals) == 0:
                continue
            ordered = np.sort(residuals)
            theory = -np.log1p(-(np.arange(1, len(ordered) + 1) - 0.5) / len(ordered))
            color, line = MODEL_STYLES[model]
            axis.plot(theory, ordered, color=color, linestyle=line, label=model)
        if all(len(r) == 0 for r in samples.values()):
            axis.text(limit / 2, limit / 2, "no residuals", ha="center")
        axis.set_xlim(0, limit)
        axis.set_ylim(0, 2 * limit)
        axis.set_title(f"{panel} (n={max(len(r) for r in samples.values())})", fontsize=10)
        axis.set_xlabel("Exp(1) quantile")
        axis.set_ylabel("residual quantile")
    handles, labels = max((a.get_legend_handles_labels() for a in axes.ravel()),
                          key=lambda pair: len(pair[1]))
    figure.legend(handles, labels, loc="upper center", ncol=len(labels),
                  bbox_to_anchor=(0.5, 1.0))
    figure.suptitle(title, y=1.015)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    _save_figure(figure, name, directory)


def plot_correlograms(correlation: np.ndarray, labels: list[str], title: str, name: str,
                      directory: Path = RESULTS_DIR) -> None:
    """Grid of lag correlations, ``correlation[i, j, lag]``; rows lead, columns lag.

    All panels are drawn on one pair of axes, which stays fast for a 28 x 28 grid.
    """
    size, _, n_lags = correlation.shape
    low, high = -0.2, 1.05
    horizontal = 0.05 + 0.9 * np.arange(n_lags) / max(n_lags - 1, 1)

    def height(value: np.ndarray | float, row: int) -> np.ndarray | float:
        clipped = np.clip(value, low, high)
        return size - 1 - row + 0.05 + 0.9 * (clipped - low) / (high - low)

    figure, axis = plt.subplots(figsize=(1.5 + 0.7 * size, 1.5 + 0.7 * size))
    zero_lines, curves, colors = [], [], []
    for i in range(size):
        for j in range(size):
            zero_lines.append([(j + 0.05, height(0.0, i)), (j + 0.95, height(0.0, i))])
            curves.append(np.column_stack([j + horizontal, height(correlation[i, j], i)]))
            colors.append("red" if i == j else "black")
    axis.add_collection(LineCollection(zero_lines, colors="0.75", linewidths=0.4))
    axis.add_collection(LineCollection(curves, colors=colors, linewidths=0.8))
    axis.set_xlim(0, size)
    axis.set_ylim(0, size)
    axis.set_xticks(np.arange(size) + 0.5, labels, rotation=90, fontsize=7)
    axis.set_yticks(np.arange(size) + 0.5, labels[::-1], fontsize=7)
    axis.xaxis.tick_top()
    axis.set_xticks(np.arange(size + 1), minor=True)
    axis.set_yticks(np.arange(size + 1), minor=True)
    axis.grid(which="minor", color="0.6", linewidth=0.5)
    axis.tick_params(which="both", length=0)
    axis.set_xlabel(f"lagging stream; each cell: lag 0 to {n_lags - 1} (residual index) "
                    f"against correlation {low} to {high}, grey line at zero")
    axis.set_ylabel("leading stream")
    axis.set_title(title)
    _save_figure(figure, name, directory)
