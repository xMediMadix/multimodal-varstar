"""
UMAP colouring plots.

One scatter of the embedding per metadata column. Colouring the same
projection by different quantities is the quickest way to see what the
representation has organised itself around, and equally what it has not:
a strong gradient in observation count means the model is encoding how a
source was observed rather than how it varies.

Numerical columns get two versions. The linear one clips at the 2nd and 98th
percentiles and shows the true scale. The histogram-equalised one colours by
rank instead, which reveals structure in quantities spanning orders of
magnitude, where a linear scale collapses almost everything into one colour.

Author: Mate Madarasz
"""

import colorsys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Twenty maximally distinct colours, shared with the exploration app so that a
# class keeps its colour between the two.
PALETTE = [
    "#607d8b", "#2196f3", "#4caf50", "#9c27b0", "#f44336",
    "#795548", "#ff9800", "#9e9e9e", "#e91e63", "#00bcd4",
    "#cddc39", "#ff5722", "#3f51b5", "#009688", "#ffc107",
    "#8bc34a", "#673ab7", "#03a9f4", "#ff4081", "#ffab00",
]

MIN_POINTS_TO_PLOT = 10


def category_colors(n):
    """A colour per category, extending the palette when it runs out.

    Extra colours step through hue by the golden ratio, which keeps
    consecutive categories far apart in hue and never produces a grey.
    """
    colors = list(PALETTE[:min(n, len(PALETTE))])
    for i in range(max(0, n - len(PALETTE))):
        hue = (i * 0.618033988749895 + 0.15) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.65, 0.85)
        colors.append(f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}")
    return colors


def plot_categorical(ax, xy, values):
    """Scatter coloured by class label.

    Categories are drawn largest first, so rare classes end up on top and stay
    visible instead of being buried under a populous one.
    """
    counts = values.value_counts()
    colors = category_colors(len(counts))

    for i, category in enumerate(counts.index):
        mask = (values == category).values
        if mask.sum():
            ax.scatter(xy[mask, 0], xy[mask, 1], c=[colors[i]], s=4, alpha=0.6,
                       label=f"{category} ({mask.sum()})", rasterized=True)

    ax.legend(fontsize=8, markerscale=3, loc="upper right", framealpha=0.9)


def plot_numerical(ax, xy, values, label, hist_eq=False):
    """Scatter coloured by a continuous quantity."""
    from scipy.stats import rankdata

    valid = np.isfinite(values)
    if valid.sum() < MIN_POINTS_TO_PLOT:
        return False

    vals = values[valid]
    xy_valid = xy[valid]

    if hist_eq:
        vals = rankdata(vals, method="average") / len(vals)
        vmin, vmax = 0.0, 1.0
        suffix = " (hist-eq)"
    else:
        vmin, vmax = np.percentile(vals, 2), np.percentile(vals, 98)
        suffix = ""

    scatter = ax.scatter(xy_valid[:, 0], xy_valid[:, 1], c=vals, cmap="viridis",
                         s=4, alpha=0.6, rasterized=True, vmin=vmin, vmax=vmax)
    plt.colorbar(scatter, ax=ax, label=label + suffix, shrink=0.8)
    return True


def save_coloring(xy, meta, column, is_categorical, title_suffix, save_path,
                  hist_eq=False):
    """Write one colouring of the projection to disk."""
    fig, ax = plt.subplots(figsize=(10, 8))

    if is_categorical:
        plot_categorical(ax, xy, meta[column])
    else:
        values = pd_to_float(meta[column])
        if not plot_numerical(ax, xy, values, column, hist_eq=hist_eq):
            plt.close(fig)
            return False

    ax.set_xlabel("UMAP 1", fontsize=11)
    ax.set_ylabel("UMAP 2", fontsize=11)
    ax.set_title(f"{column} | {title_suffix} (N = {len(xy)})", fontsize=12)
    ax.grid(True, alpha=0.1)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.close(fig)
    return True


def pd_to_float(series):
    """Coerce a column to float, turning anything unparseable into NaN."""
    import pandas as pd
    return pd.to_numeric(series, errors="coerce").values.astype(float)


def save_all_colorings(xy, meta, roles, plots_dir, title_suffix, filename_stem):
    """Write every colouring for one projection.

    Categorical columns get one plot, numerical columns and controls get two,
    linear and histogram-equalised. Each column gets its own directory, so
    repeated evaluations across epochs land side by side and can be flipped
    through like frames.

    Returns
    -------
    int
        Number of files written.
    """
    plots_dir = Path(plots_dir)
    written = 0

    for column in roles["categorical"]:
        if save_coloring(xy, meta, column, True, title_suffix,
                         plots_dir / column / f"{filename_stem}.png"):
            written += 1

    for column in roles["numerical"] + roles["controls"]:
        for hist_eq, tag in ((False, "lin"), (True, "hist")):
            if save_coloring(xy, meta, column, False, title_suffix,
                             plots_dir / column / f"{filename_stem}_{tag}.png",
                             hist_eq=hist_eq):
                written += 1

    return written
