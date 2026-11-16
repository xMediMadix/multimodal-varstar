"""
Column typing.

Decides, for every column in metadata.csv or latent_space.csv, whether it is
an identifier to ignore, a categorical label to classify, a control to watch,
or a numerical feature to correlate against.

Two mechanisms, in order:

  known columns   the ones this pipeline writes itself are matched by exact
                  name against the tables below. We know what they are, so
                  they are never guessed at.
  everything else typed from the pandas dtype and the number of distinct
                  values, never from the column name.

The result can be overridden per role from the config, but the defaults are
meant to be right without one.

Author: Mate Madarasz
"""

import pandas as pd

# Written by the pipeline, carrying no information about the source itself.
IDENTITY_COLUMNS = {
    "file_name", "npz_file", "ra", "dec", "split",
    "n_raw", "n_after_flags", "n_after_aggregation", "n_after_clipping",
}

# Properties of the observing, not of the star. A strong correlation with any
# of these means the embedding is picking up how a source was observed rather
# than how it varies, so they are analysed but reported separately.
CONTROL_COLUMNS = {
    "n_final", "duration_days", "median_mag", "median_magerr",
}

# Genuine measurements of the variability, written by the pipeline.
FEATURE_COLUMNS = {
    "std_mag", "amplitude",
}

# A label set larger than this is more likely to be a measurement than a
# taxonomy. Gaia DR3 variability uses 25 classes and PLAsTiCC 18, so the
# threshold has to sit comfortably above those.
MAX_CATEGORICAL_LEVELS = 50

# ... but not when the table is small, where every column would qualify.
MIN_ROWS_PER_LEVEL = 20


def classify_columns(df, overrides=None, embedding_prefix="emb_"):
    """Assign every column of `df` to a role.

    Parameters
    ----------
    df : pd.DataFrame
        Metadata or latent space table.
    overrides : dict or None
        Optional {role: [column, ...]} taking precedence over everything else.
        Roles: identity, controls, categorical, numerical.
    embedding_prefix : str
        Columns starting with this, plus UMAP coordinates, are the embedding
        itself and are never analysed as metadata.

    Returns
    -------
    roles : dict
        {"identity": [...], "categorical": [...], "numerical": [...],
         "controls": [...], "skipped": [(column, reason), ...]}
    """
    overrides = overrides or {}
    forced = {col: role for role, cols in overrides.items() for col in (cols or [])}

    roles = {"identity": [], "categorical": [], "numerical": [],
             "controls": [], "skipped": []}

    for col in df.columns:
        if col.startswith(embedding_prefix) or col.startswith("umap"):
            continue

        if col in forced:
            role = forced[col]
            if role in roles:
                roles[role].append(col)
            continue

        if col in IDENTITY_COLUMNS:
            roles["identity"].append(col)
            continue
        if col in CONTROL_COLUMNS:
            roles["controls"].append(col)
            continue
        if col in FEATURE_COLUMNS:
            roles["numerical"].append(col)
            continue

        role, reason = _infer_role(df[col])
        if role is None:
            roles["skipped"].append((col, reason))
        else:
            roles[role].append(col)

    return roles


def _infer_role(series):
    """Type one unknown column from its dtype and cardinality.

    Returns (role, None) or (None, reason_for_skipping).
    """
    values = series.dropna()
    n_valid = len(values)

    if n_valid == 0:
        return None, "entirely missing"

    n_unique = values.nunique()
    if n_unique == 1:
        return None, "constant"

    if pd.api.types.is_bool_dtype(series):
        return "categorical", None

    if not pd.api.types.is_numeric_dtype(series):
        # Text, categories, dates. Too many distinct values means free text or
        # an identifier rather than a label set.
        if n_unique > MAX_CATEGORICAL_LEVELS:
            return None, f"{n_unique} distinct text values, treated as an identifier"
        return "categorical", None

    # An integer-valued column with few levels is a label set. Note that a
    # class column encoded as integers becomes float the moment one value is
    # missing, because pandas upcasts, so whole-valued floats are checked too
    # rather than only the integer dtype.
    whole_valued = pd.api.types.is_integer_dtype(series) or (
        (values % 1 == 0).all()
    )
    if whole_valued:
        if n_unique == n_valid:
            return None, "integer with one distinct value per row, treated as an identifier"
        if n_unique <= MAX_CATEGORICAL_LEVELS and n_valid >= n_unique * MIN_ROWS_PER_LEVEL:
            return "categorical", None

    return "numerical", None


def describe_roles(roles):
    """One line per role, for the console."""
    lines = []
    for role in ("categorical", "numerical", "controls"):
        if roles[role]:
            lines.append(f"  {role.capitalize():<12s}: {', '.join(roles[role])}")
    for col, reason in roles["skipped"]:
        lines.append(f"  Skipped '{col}': {reason}")
    return "\n".join(lines)
