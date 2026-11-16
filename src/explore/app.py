"""
The explorer app.

The logic lives in the Explorer class, as plain methods taking and returning
data, and the Dash callbacks at the bottom only wire those methods to the
page. That keeps everything the app does testable without a browser.

Author: Mate Madarasz
"""

import numpy as np

from src.explore import figures
from src.explore.sources import SourceViewer, to_store
from src.utils.columns import classify_columns

# Two views agree on the period when their peaks are within this fraction.
PERIOD_AGREEMENT = 0.05

IDENTITY_EXPORT = ("file_name", "npz_file", "ra", "dec")


class Explorer:
    """State and computation behind the app, independent of Dash.

    Parameters
    ----------
    target : dict
        From sources.open_directory.
    """

    def __init__(self, target):
        self.target = target
        self.df = target["latent"].reset_index(drop=True)
        self.cfg = target["cfg"]
        self.viewer = SourceViewer(self.cfg, target["data_dir"], target["meta_path"])

        roles = classify_columns(self.df)
        self.categorical = roles["categorical"]
        self.colour_columns = (roles["categorical"] + roles["numerical"]
                               + roles["controls"])
        self.emb_cols = sorted((c for c in self.df.columns if c.startswith("emb_")),
                               key=lambda c: int(c.split("_")[1]))
        self.n = len(self.df)
        self.coords = self._coordinates()

    # ------------------------------------------------------------------
    #  Static parts
    # ------------------------------------------------------------------

    def _hover_text(self):
        """File name, up to two labels and the observation count."""
        df = self.df
        name = df["file_name"] if "file_name" in df.columns else df.index.astype(str)
        parts = [name.astype(str).values]
        for col in self.categorical[:2]:
            parts.append(np.array([f"{col}: {v}" for v in df[col].values]))
        if "n_final" in df.columns:
            parts.append(np.array([f"N = {v}" for v in df["n_final"].values]))
        return np.array(["<br>".join(p) for p in zip(*parts)])

    def _coordinates(self):
        """The UMAP projections present in the latent space table."""
        hover = self._hover_text()
        coords = {}
        if {"umap_1", "umap_2"}.issubset(self.df.columns):
            coords["umap2d"] = {"x": self.df["umap_1"].values.astype(float),
                                "y": self.df["umap_2"].values.astype(float),
                                "hover": hover}
        if {"umap3d_1", "umap3d_2", "umap3d_3"}.issubset(self.df.columns):
            coords["umap3d"] = {"x": self.df["umap3d_1"].values.astype(float),
                                "y": self.df["umap3d_2"].values.astype(float),
                                "z": self.df["umap3d_3"].values.astype(float),
                                "hover": hover}
        return coords

    def default_colour(self):
        return self.colour_columns[0] if self.colour_columns else None

    def latent(self, view, colour, scale, cmap, size, opacity, selected,
               filter_col, filter_values):
        """The scatter for the current controls."""
        if view not in self.coords or colour is None:
            return figures.empty_figure("No UMAP projection in latent_space.csv")
        visible = np.ones(self.n, dtype=bool)
        if filter_col and filter_values:
            visible = self.df[filter_col].isin(filter_values).values
        return figures.latent_figure(self.df, self.categorical, self.coords[view],
                                     colour, scale, cmap, size, opacity,
                                     selected, visible)

    def filter_options(self, column):
        if not column:
            return []
        counts = self.df[column].value_counts()
        return [{"label": f"{value} ({n})", "value": value}
                for value, n in counts.items()]

    # ------------------------------------------------------------------
    #  One source
    # ------------------------------------------------------------------

    def select(self, idx):
        """Load a source and draw its first pair of views.

        Returns the two stores and the info line.
        """
        if not self.viewer.available:
            return None, None, (f"{self._label(idx)}  |  light curves not "
                                f"available at {self.viewer.data_dir}")

        mjd, mag, magerr = self.viewer.load(self.df.at[idx, "npz_file"])
        # Only the peak of the full light curve is used, to fold it, so the
        # curves themselves are not kept: they would otherwise triple what the
        # browser carries on every click.
        full = self.viewer.periodograms(mjd, mag, magerr)
        source = {"idx": idx, "mjd": mjd, "mag": mag, "magerr": magerr,
                  "full": {"best_period": full["best_period"]} if full else None}
        views = self._draw_views(mjd, mag, magerr)
        return to_store(source), to_store(views), self._info(idx, source, views)

    def resplit(self, source_store):
        """A fresh pair of views of the current source."""
        mjd, mag, magerr = self._arrays(source_store)
        views = self._draw_views(mjd, mag, magerr)
        info = self._info(source_store["idx"], source_store, views)
        return to_store(views), info

    def _draw_views(self, mjd, mag, magerr):
        idx_a, idx_b = self.viewer.views(len(mjd))
        views = {"a": idx_a, "b": idx_b}
        for label, idx in (("a", idx_a), ("b", idx_b)):
            views[f"pg_{label}"] = self.viewer.periodograms(
                mjd[idx], mag[idx], magerr[idx] if magerr is not None else None)
        return views

    @staticmethod
    def _arrays(source):
        magerr = source["magerr"]
        return (np.asarray(source["mjd"]), np.asarray(source["mag"]),
                np.asarray(magerr) if magerr is not None else None)

    def _label(self, idx):
        row = self.df.iloc[idx]
        parts = [str(row["file_name"]) if "file_name" in self.df.columns else str(idx)]
        parts += [f"{col}: {row[col]}" for col in self.categorical[:2]]
        return "  |  ".join(parts)

    def _info(self, idx, source, views):
        """One line: identity, labels, counts, and whether the views agree."""
        parts = [self._label(idx), f"N = {len(source['mjd'])}"]
        full = source.get("full")
        if full:
            parts.append(f"P = {full['best_period']:.4f} d")
        pa, pb = views.get("pg_a"), views.get("pg_b")
        if pa and pb:
            ratio = pa["best_period"] / pb["best_period"]
            agree = "agree" if abs(ratio - 1) < PERIOD_AGREEMENT else "disagree"
            parts.append(f"views: P_A = {pa['best_period']:.4f} d, "
                         f"P_B = {pb['best_period']:.4f} d ({agree})")
        return "  |  ".join(parts)

    def render(self, source, views, mode, selected):
        """Every per-source figure, in the order the callback returns them."""
        embedding = figures.embedding_figure(
            self.df.loc[selected, self.emb_cols].values.astype(float)
            if selected is not None else None, self.emb_cols)
        hidden = {"display": "none"}
        panel_style = {} if self.viewer.pg_enabled else hidden

        if source is None or views is None:
            blank = figures.empty_figure("Click a source in the latent space")
            return (blank, blank, blank, blank, blank, blank, embedding,
                    panel_style, panel_style)

        mjd, mag, magerr = self._arrays(source)
        idx_a, idx_b = np.asarray(views["a"]), np.asarray(views["b"])
        lc = figures.light_curve_figure(mjd, mag, magerr, idx_a, idx_b)

        if panel_style is hidden:
            blank = figures.empty_figure()
            return (lc, blank, blank, blank, blank, blank, embedding,
                    panel_style, panel_style)

        def period(pg):
            return pg["best_period"] if pg else None

        full = figures.phase_figure(mjd, mag, period(source["full"]),
                                    "Full light curve, folded", "#555555")
        phase_a = figures.phase_figure(mjd[idx_a], mag[idx_a],
                                       period(views["pg_a"]), "View A", figures.COLOR_A)
        phase_b = figures.phase_figure(mjd[idx_b], mag[idx_b],
                                       period(views["pg_b"]), "View B", figures.COLOR_B)
        p_min, p_max = self.cfg["periodogram"]["p_min"], self.cfg["periodogram"]["p_max"]
        pgram_a = figures.periodogram_figure(views["pg_a"], "View A", figures.COLOR_A,
                                             mode, p_min, p_max, len(idx_a))
        pgram_b = figures.periodogram_figure(views["pg_b"], "View B", figures.COLOR_B,
                                             mode, p_min, p_max, len(idx_b))
        return (lc, full, phase_a, phase_b, pgram_a, pgram_b, embedding,
                panel_style, panel_style)

    def export(self, indices):
        """The selected rows, with identity and every colouring column."""
        columns = [c for c in IDENTITY_EXPORT if c in self.df.columns]
        columns += [c for c in self.colour_columns if c not in columns]
        return self.df.iloc[sorted(set(indices))][columns]


# =============================================================================
#  DASH
# =============================================================================

def _row_index(point):
    """The row index a clicked or selected point carries as customdata."""
    value = point.get("customdata")
    if isinstance(value, list):
        value = value[0] if value else None
    return int(value) if value is not None else None


def create_app(explorer, title):
    """The Dash app, with its layout and callbacks, around an Explorer."""
    import dash
    from dash import Input, Output, State, callback_context, dcc, html, no_update

    ex = explorer
    app = dash.Dash(__name__, title=title)

    small = {"fontSize": "12px"}
    bold = {"fontSize": "12px", "fontWeight": "bold"}
    button = {"padding": "4px 10px", "cursor": "pointer"}

    def dropdown(id_, options, value, width, **kw):
        return dcc.Dropdown(id=id_, options=options, value=value, clearable=False,
                            style={"width": width, "display": "inline-block",
                                   "verticalAlign": "middle", **small}, **kw)

    views = [{"label": " UMAP 2D", "value": "umap2d"},
             {"label": " UMAP 3D", "value": "umap3d"}]
    views = [v for v in views if v["value"] in ex.coords]
    periods_available = ex.viewer.pg_enabled and ex.viewer.available

    app.layout = html.Div([
        dcc.Store(id="selected"), dcc.Store(id="source"), dcc.Store(id="views"),
        dcc.Download(id="download"),

        html.Div([
            html.H2("Latent space explorer", style={"margin": 0, "display": "inline-block"}),
            html.Span(f"  {title}", style={"marginLeft": "12px", "color": "#666"}),
            html.Span(f"  {ex.n:,d} sources, {ex.target['kind']}",
                      style={"marginLeft": "8px", "color": "#999", **small}),
        ], style={"padding": "8px 20px", "borderBottom": "2px solid #ddd",
                  "background": "#f8f8f8"}),

        html.Div([
            html.Div([
                html.Button("<", id="prev", n_clicks=0, style=button),
                html.Button(">", id="next", n_clicks=0, style=button),
                html.Button("Random", id="random", n_clicks=0, style=button),
                html.Button("Resplit", id="resplit", n_clicks=0,
                            title="Draw a new pair of training views",
                            style={**button, "background": "#ff9800", "color": "white",
                                   "border": "none", "borderRadius": "4px"}),
                html.Button("Export selection", id="export", n_clicks=0,
                            title="Lasso or box-select points, then export them",
                            style={**button, "marginLeft": "12px", "background": "#4caf50",
                                   "color": "white", "border": "none",
                                   "borderRadius": "4px"}),
                html.Span(id="export-status", style={"marginLeft": "8px", **small}),
                html.Label("row:", style={"marginLeft": "12px", **small}),
                dcc.Input(id="row", type="number", min=0, max=ex.n - 1, debounce=True,
                          style={"width": "70px", **small}),
            ], style={"display": "flex", "alignItems": "center", "gap": "4px"}),
            html.Div(id="info", style={"fontSize": "13px", "color": "#555",
                                       "marginTop": "4px"}),
        ], style={"padding": "6px 20px", "borderBottom": "1px solid #eee"}),

        html.Div([
            html.Div([
                dcc.Graph(id="lc", style={"height": "280px"}, config={"scrollZoom": True}),
                html.Div(id="full-container", children=[
                    dcc.Graph(id="full", style={"height": "280px"},
                              config={"scrollZoom": True})]),
            ], style={"flex": "1", "minWidth": "400px"}),

            html.Div([
                html.Div([
                    dcc.RadioItems(id="view", options=views,
                                   value=views[0]["value"] if views else None,
                                   inline=True, style={"marginRight": "12px", **small}),
                    html.Label("Colour:", style=bold),
                    dropdown("colour", ex.colour_columns, ex.default_colour(), "160px"),
                    html.Label("Scale:", style={**bold, "marginLeft": "6px"}),
                    dropdown("scale", list(figures.COLOR_SCALES), "linear", "90px"),
                    html.Label("Map:", style={**bold, "marginLeft": "6px"}),
                    dropdown("cmap", list(figures.COLORMAPS), "viridis", "110px"),
                    html.Label("Filter:", style={**bold, "marginLeft": "10px"}),
                    dropdown("filter-col", ex.categorical,
                             ex.categorical[0] if ex.categorical else None, "120px"),
                    dcc.Dropdown(id="filter-values", options=[], value=[], multi=True,
                                 placeholder="all",
                                 style={"width": "260px", "display": "inline-block",
                                        "verticalAlign": "middle", **small}),
                ], style={"display": "flex", "alignItems": "center", "gap": "4px",
                          "flexWrap": "wrap"}),
                html.Div([
                    html.Label("Size:", style=small),
                    html.Div(dcc.Slider(id="size", min=1, max=12, step=0.5, value=4,
                                        marks=None), style={"width": "140px"}),
                    html.Label("Opacity:", style=small),
                    html.Div(dcc.Slider(id="opacity", min=0.05, max=1, step=0.05,
                                        value=0.5, marks=None), style={"width": "140px"}),
                    html.Label("Periodogram:", style={**bold, "marginLeft": "12px"}),
                    dcc.RadioItems(id="pg-mode",
                                   options=[{"label": " dense GLS", "value": "dense"},
                                            {"label": " model input", "value": "binned"}],
                                   value="dense", inline=True,
                                   style={"marginLeft": "8px", **small}),
                ], style={"display": "flex", "alignItems": "center", "gap": "4px",
                          "marginTop": "4px",
                          **({} if periods_available else {"display": "none"})}),
                dcc.Graph(id="latent", style={"height": "520px"},
                          config={"scrollZoom": True}),
            ], style={"flex": "1.2", "minWidth": "500px"}),
        ], style={"display": "flex", "padding": "8px 20px", "gap": "12px"}),

        html.Div(dcc.Graph(id="embedding", style={"height": "120px"},
                           config={"displayModeBar": False}),
                 style={"padding": "0 20px"}),

        html.Div(id="period-panels", children=html.Div([
            html.Div(dcc.Graph(id=name, style={"height": "280px"},
                               config={"scrollZoom": True}), style={"flex": "1"})
            for name in ("phase-a", "phase-b", "pgram-a", "pgram-b")
        ], style={"display": "flex", "padding": "0 20px 10px", "gap": "8px"})),
    ], style={"fontFamily": "Arial, sans-serif"})

    # ------------------------------------------------------------------

    @app.callback(Output("filter-values", "options"), Input("filter-col", "value"))
    def _filter_options(column):
        return ex.filter_options(column)

    @app.callback(
        Output("latent", "figure"),
        Input("view", "value"), Input("colour", "value"), Input("scale", "value"),
        Input("cmap", "value"), Input("size", "value"), Input("opacity", "value"),
        Input("selected", "data"), Input("filter-col", "value"),
        Input("filter-values", "value"),
    )
    def _latent(view, colour, scale, cmap, size, opacity, selected,
                filter_col, filter_values):
        return ex.latent(view, colour, scale, cmap, size, opacity, selected,
                         filter_col, filter_values)

    @app.callback(
        Output("selected", "data"), Output("source", "data"), Output("views", "data"),
        Output("info", "children"), Output("row", "value"),
        Input("latent", "clickData"), Input("prev", "n_clicks"),
        Input("next", "n_clicks"), Input("random", "n_clicks"),
        Input("resplit", "n_clicks"), Input("row", "value"),
        State("selected", "data"), State("source", "data"),
        prevent_initial_call=True,
    )
    def _source(click, _prev, _next, _random, _resplit, row, current, source):
        trigger = callback_context.triggered[0]["prop_id"].split(".")[0]

        if trigger == "resplit":
            if source is None:
                return no_update, no_update, no_update, "Select a source first.", no_update
            views_store, info = ex.resplit(source)
            return no_update, no_update, views_store, info, no_update

        if trigger == "latent":
            idx = _row_index(click["points"][0]) if click else None
        elif trigger == "row":
            idx = int(row) % ex.n if row is not None else None
        elif trigger == "random":
            idx = int(np.random.randint(ex.n))
        else:
            step = 1 if trigger == "next" else -1
            idx = 0 if current is None else (current + step) % ex.n

        if idx is None:
            return (no_update,) * 5
        source_store, views_store, info = ex.select(idx)
        return idx, source_store, views_store, info, idx

    @app.callback(
        Output("lc", "figure"), Output("full", "figure"),
        Output("phase-a", "figure"), Output("phase-b", "figure"),
        Output("pgram-a", "figure"), Output("pgram-b", "figure"),
        Output("embedding", "figure"), Output("period-panels", "style"),
        Output("full-container", "style"),
        Input("source", "data"), Input("views", "data"), Input("pg-mode", "value"),
        State("selected", "data"),
    )
    def _render(source, views_store, mode, selected):
        return ex.render(source, views_store, mode, selected)

    @app.callback(
        Output("download", "data"), Output("export-status", "children"),
        Input("export", "n_clicks"), State("latent", "selectedData"),
        prevent_initial_call=True,
    )
    def _export(_clicks, selection):
        points = (selection or {}).get("points", [])
        indices = [i for i in map(_row_index, points) if i is not None]
        if not indices:
            return no_update, "Nothing selected. Use the lasso or box tool first."
        table = ex.export(indices)
        return (dcc.send_data_frame(table.to_csv, "selected_sources.csv", index=False),
                f"Exported {len(table):,d} sources.")

    return app
