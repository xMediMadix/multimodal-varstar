"""
Figures for the explorer.

Each builder takes plain data and returns a Plotly figure, with no knowledge of
the app around it, so they can be tested and reused on their own.

Author: Mate Madarasz
"""

import numpy as np
import plotly.graph_objects as go
from scipy.stats import rankdata

from src.evaluation.plots import category_colors
from src.explore.sources import waveform

COLOR_A = "#e53935"
COLOR_B = "#1e88e5"
COLOR_UNUSED = "#bdbdbd"
ERR_A = "rgba(229,57,53,0.2)"
ERR_B = "rgba(30,136,229,0.2)"

MARGIN = dict(l=50, r=20, t=35, b=40)

COLOR_SCALES = ("linear", "log", "rank")
COLORMAPS = ("viridis", "inferno", "magma", "plasma", "cividis", "RdBu_r",
             "Spectral_r", "YlOrRd", "YlGnBu")


def empty_figure(title="", height=None):
    """A blank placeholder with a message."""
    fig = go.Figure()
    fig.update_layout(title=title, margin=MARGIN,
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    if height:
        fig.update_layout(height=height)
    return fig


def scaled(values, scale):
    """Colour values under a linear, log or rank scale.

    Rank colours by position in the sorted order, which reveals structure in
    quantities spanning orders of magnitude, where a linear scale would put
    almost everything in one colour.
    """
    values = np.asarray(values, dtype=float)
    out = np.full_like(values, np.nan)
    if scale == "log":
        ok = np.isfinite(values) & (values > 0)
        out[ok] = np.log10(values[ok])
    elif scale == "rank":
        ok = np.isfinite(values)
        out[ok] = rankdata(values[ok]) / ok.sum()
    else:
        out = values
    return out


def latent_figure(df, categorical, coords, color_col, scale, cmap, size,
                  opacity, selected, visible):
    """The UMAP scatter, coloured by one column.

    Every point carries its row index as customdata, which is how a click is
    mapped back to a source. It is passed as a plain list on purpose: Plotly
    encodes NumPy arrays as typed arrays, and a typed-array customdata does
    not reach click events in the browser.

    Parameters
    ----------
    coords : dict
        x, y, optional z, and hover text, for the chosen projection.
    visible : np.ndarray (bool)
        Rows to draw, after filtering.
    """
    fig = go.Figure()
    x, y, z = coords["x"], coords["y"], coords.get("z")
    three_d = z is not None
    visible = visible & np.isfinite(x) & np.isfinite(y)
    scatter = go.Scatter3d if three_d else go.Scattergl

    def points(mask):
        xyz = dict(x=x[mask], y=y[mask])
        if three_d:
            xyz["z"] = z[mask]
        return xyz

    if color_col in categorical:
        values = df[color_col]
        # Largest first, so colours match the saved plots and rare classes are
        # drawn on top.
        order = values.value_counts().index
        colors = category_colors(len(order))
        for i, cls in enumerate(order):
            mask = visible & (values == cls).values
            if mask.any():
                fig.add_trace(scatter(
                    **points(mask), mode="markers", name=f"{cls} ({mask.sum()})",
                    marker=dict(size=size, opacity=opacity, color=colors[i]),
                    hovertext=coords["hover"][mask], hoverinfo="text",
                    customdata=np.where(mask)[0].tolist(),
                ))
    else:
        values = scaled(df[color_col].values, scale)
        mask = visible & np.isfinite(values)
        if not mask.any():
            return empty_figure(f"No finite values of {color_col} to colour by")
        label = color_col + (f" ({scale})" if scale != "linear" else "")
        fig.add_trace(scatter(
            **points(mask), mode="markers", showlegend=False,
            marker=dict(size=size, opacity=opacity, color=values[mask],
                        colorscale=cmap,
                        cmin=np.percentile(values[mask], 2),
                        cmax=np.percentile(values[mask], 98),
                        colorbar=dict(title=label, thickness=15)),
            hovertext=coords["hover"][mask], hoverinfo="text",
            customdata=np.where(mask)[0].tolist(),
        ))

    if selected is not None and visible[selected]:
        sel = np.zeros(len(x), dtype=bool)
        sel[selected] = True
        marker = (dict(size=10, color="gold", symbol="diamond",
                       line=dict(width=2, color="black")) if three_d else
                  dict(size=max(size + 6, 14), color="black", symbol="star",
                       line=dict(width=2, color="gold")))
        fig.add_trace(scatter(**points(sel), mode="markers", marker=marker,
                              showlegend=False, hoverinfo="skip"))

    layout = dict(margin=dict(l=50, r=20, t=20, b=40), clickmode="event",
                  legend=dict(font=dict(size=9)), uirevision="latent")
    if three_d:
        layout["scene"] = dict(xaxis_title="UMAP 1", yaxis_title="UMAP 2",
                               zaxis_title="UMAP 3", uirevision="scene")
    else:
        layout.update(xaxis_title="UMAP 1", yaxis_title="UMAP 2")
    fig.update_layout(**layout)
    return fig


def light_curve_figure(mjd, mag, magerr, idx_a, idx_b):
    """The light curve, coloured by the view each observation went into.

    With length augmentation, some observations are in neither view for this
    draw, and they are shown in grey.
    """
    fig = go.Figure()
    unused = np.setdiff1d(np.arange(len(mjd)), np.concatenate([idx_a, idx_b]))

    if len(unused):
        fig.add_trace(go.Scattergl(
            x=mjd[unused], y=mag[unused], mode="markers",
            marker=dict(size=3, color=COLOR_UNUSED, opacity=0.6),
            name=f"in neither view (N={len(unused)})",
        ))
    for label, idx, color, err_color in (("A", idx_a, COLOR_A, ERR_A),
                                         ("B", idx_b, COLOR_B, ERR_B)):
        error = (dict(array=magerr[idx], visible=True, thickness=0.8, width=0,
                      color=err_color) if magerr is not None else None)
        fig.add_trace(go.Scattergl(
            x=mjd[idx], y=mag[idx], mode="markers", error_y=error,
            marker=dict(size=4, color=color, opacity=0.6),
            name=f"view {label} (N={len(idx)})",
        ))

    fig.update_layout(
        title="Light curve, by training view", xaxis_title="MJD",
        yaxis_title="mag", yaxis=dict(autorange="reversed"), margin=MARGIN,
        legend=dict(x=0.01, y=0.99, font=dict(size=9)),
    )
    return fig


def phase_figure(mjd, mag, period, title, color):
    """The light curve folded on a period, with its smoothed waveform."""
    fig = go.Figure()
    n = len(mjd)
    if period:
        phase = ((mjd - mjd[0]) / period) % 1.0
        fig.add_trace(go.Scattergl(
            x=np.concatenate([phase, phase + 1]), y=np.concatenate([mag, mag]),
            mode="markers", marker=dict(size=3, color=color, opacity=0.5),
        ))
        wave_phase, wave_mag = waveform(mjd, mag, period)
        if wave_phase is not None:
            fig.add_trace(go.Scatter(x=wave_phase, y=wave_mag, mode="lines",
                                     line=dict(width=2.5, color=color)))
        fig.update_layout(title=f"{title} (P = {period:.4f} d, N = {n})")
    else:
        fig.update_layout(title=f"{title}: no period (N = {n})")

    fig.update_layout(xaxis_title="Phase", yaxis_title="mag",
                      yaxis=dict(autorange="reversed"), margin=MARGIN,
                      showlegend=False)
    return fig


def periodogram_figure(pg, title, color, mode, p_min, p_max, n):
    """One view's periodogram, dense or as the CNN receives it.

    Both share a log-period axis and raw GLS power, so switching between
    them shows directly whether a peak survives the binning.
    """
    if pg is None:
        return empty_figure(f"{title}: no periodogram (N = {n})")

    fig = go.Figure()
    if mode == "binned":
        x, y = np.asarray(pg["binned_period"]), np.asarray(pg["binned_power"])
        kind = "binned, as the CNN receives it (before normalisation)"
        line = dict(width=1, color=color, shape="hvh")
    else:
        x, y = np.asarray(pg["dense_period"]), np.asarray(pg["dense_power"])
        kind = f"dense GLS (peaks kept, {len(x):,d} points shown)"
        line = dict(width=0.8, color=color)

    fig.add_trace(go.Scattergl(x=x, y=y, mode="lines", line=line))
    best = pg["best_period"]
    fig.add_vline(x=best, line_dash="dash", line_color=color, line_width=1.5)
    fig.add_vline(x=1.0, line_dash="dot", line_color="grey", line_width=0.8,
                  annotation_text="1 d", annotation_position="top left")
    fig.update_layout(
        title=dict(text=f"{title}: P = {best:.4f} d, N = {n}<br>"
                        f"<sup>{kind}</sup>", font=dict(size=13)),
        xaxis_title="Period (days)", yaxis_title="GLS power",
        xaxis=dict(type="log", range=[np.log10(p_min), np.log10(p_max)]),
        margin=dict(l=45, r=10, t=50, b=40), showlegend=False,
    )
    return fig


def embedding_figure(values, emb_cols):
    """The selected source's embedding, one bar per dimension."""
    if values is None:
        return empty_figure("Embedding: select a source", height=120)
    fig = go.Figure(go.Bar(
        x=[c.replace("emb_", "") for c in emb_cols], y=values,
        marker_color=[COLOR_B if v >= 0 else COLOR_A for v in values],
    ))
    fig.update_layout(title=f"Embedding ({len(emb_cols)} dimensions)",
                      margin=dict(l=40, r=10, t=30, b=25), height=120,
                      xaxis=dict(tickfont=dict(size=8)),
                      yaxis=dict(zeroline=True, zerolinecolor="grey"))
    return fig
