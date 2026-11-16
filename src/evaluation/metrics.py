"""
Quantitative evaluation of a latent space.

Two questions, asked of the frozen embedding without ever retraining it:

  what discrete structure did it find? -> a linear classifier is trained on the
      embedding for each categorical column. If a linear boundary separates
      the classes, the representation has already done the organising, and the
      classes occupy distinct regions without the model ever being told they
      exist.

  what continuous properties did it capture? -> each numerical column is
      correlated against every embedding dimension, and separately predicted
      from all of them by a linear probe.

Both are reported for the metadata columns that describe the source, and
separately for the controls, which describe how it was observed rather than
how it varies.

Controls need care, because classes usually differ in how they were observed:
quasars are fainter than pulsators, for instance. An embedding that separates
the classes will then predict brightness through class membership alone. So
when a categorical column exists, each control is also probed within each
class, which measures what the embedding knows about it beyond class. The
warning is based on that. Encoding observing properties is not wrong in
itself, since a well-sampled light curve genuinely looks different from a
sparse one, but structure that simply follows them should not be mistaken for
astrophysics.

Only linear models are used. The point is to measure what the representation
makes available, not to see how much a powerful classifier can extract from
it, and a non-linear model would confuse the two.

Author: Mate Madarasz
"""

import numpy as np
import pandas as pd

N_FOLDS = 5
SEED = 42

# Above this, a control column is worth investigating: the embedding may be
# encoding how sources were observed rather than how they vary.
CONTROL_RHO_WARNING = 0.3
CONTROL_R2_WARNING = 0.2

MIN_VALID = 10

# A strictly positive column spanning more than this factor, such as a period
# from 0.03 to 1000 days, is probed in log space. A linear map cannot follow
# four decades, so a probe on raw values would understate what the embedding
# holds. The rank correlation is unaffected either way.
LOG_DYNAMIC_RANGE = 100


def _embedding_matrix(df, emb_cols, mask=None):
    """Standardised embedding matrix, optionally restricted to some rows."""
    from sklearn.preprocessing import StandardScaler

    values = df.loc[mask, emb_cols].values if mask is not None else df[emb_cols].values
    return StandardScaler().fit_transform(values)


def _make_classifier():
    """The linear classifier used everywhere in this module.

    Balanced class weights, because these catalogues are heavily imbalanced
    and unweighted accuracy would be dominated by the largest class.
    """
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(
        class_weight="balanced", max_iter=2000, solver="lbfgs",
        random_state=SEED,
    )


def print_confusion_matrix(matrix, classes, counts, title, columns=None):
    """Row-normalised confusion matrix, as percentages of each true class.

    columns names the predicted classes when they differ from the true ones,
    as when a model trained on more classes is applied to fewer.
    """
    columns = list(columns) if columns is not None else list(classes)
    print(f"\n  {title}")
    label_width = max(len(str(c)) for c in classes)
    widths = [max(6, len(str(c))) for c in columns]

    header = " " * (label_width + 6) + "  ".join(
        f"{str(c):>{w}s}" for c, w in zip(columns, widths)
    )
    print(f"    {header}")

    for i, cls in enumerate(classes):
        total = matrix[i].sum()
        if total:
            row = "  ".join(
                f"{100 * matrix[i, j] / total:>{w}.1f}"
                for j, w in enumerate(widths)
            )
        else:
            row = "  ".join(f"{'--':>{w}s}" for w in widths)
        print(f"    {str(cls):>{label_width}s}  |  {row}  (n={counts[i]})")


def classify(df, emb_cols, column, protocol="cv"):
    """Recover a categorical column from the frozen embedding.

    Parameters
    ----------
    df : pd.DataFrame
        Latent space table.
    emb_cols : list of str
        Embedding column names.
    column : str
        Categorical column to predict.
    protocol : str
        "cv" cross-validates over train and validation sources, holding the
        test split back entirely. "test" fits on train and validation and
        reports on the held-out test split, which is the unbiased number.
        "both" does each in turn.

    Returns
    -------
    dict or None
        Metrics, or None when the column cannot be evaluated.
    """
    from sklearn.metrics import (
        balanced_accuracy_score, confusion_matrix, f1_score,
    )
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    labelled = df[column].notna()
    if labelled.sum() < MIN_VALID:
        print(f"\n  {column}: only {int(labelled.sum())} labelled sources, "
              f"skipping")
        return None

    frame = df[labelled]
    labels = frame[column].astype(str)

    # Stratified folds need at least one member of every class per fold.
    counts = labels.value_counts()
    too_small = counts[counts < N_FOLDS]
    if len(too_small):
        print(f"\n  {column}: dropping {len(too_small)} class(es) with fewer "
              f"than {N_FOLDS} sources: "
              + ", ".join(f"{c} ({n})" for c, n in too_small.items()))
        keep = ~labels.isin(too_small.index)
        frame, labels = frame[keep], labels[keep]

    if labels.nunique() < 2:
        print(f"  {column}: fewer than two usable classes, skipping")
        return None

    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    classes = list(encoder.classes_)

    has_split = "split" in frame.columns
    results = {}

    protocols = ("cv", "test") if protocol == "both" else (protocol,)

    for mode in protocols:
        if mode == "cv":
            if has_split:
                subset = frame["split"].isin(["train", "val"]).values
            else:
                subset = np.ones(len(frame), dtype=bool)

            if subset.sum() < N_FOLDS * 2:
                continue

            X = _embedding_matrix(frame, emb_cols)[subset]
            y_sub = y[subset]
            cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True,
                                 random_state=SEED)
            y_pred = cross_val_predict(_make_classifier(), X, y_sub, cv=cv)
            y_true = y_sub
            title = (f"{column}, {N_FOLDS}-fold cross-validation"
                     + (" on train+val" if has_split else ""))

        else:
            if not has_split or (frame["split"] == "test").sum() < MIN_VALID:
                continue

            train_mask = frame["split"].isin(["train", "val"]).values
            test_mask = (frame["split"] == "test").values

            scaler = StandardScaler().fit(frame.loc[train_mask, emb_cols].values)
            X_train = scaler.transform(frame.loc[train_mask, emb_cols].values)
            X_test = scaler.transform(frame.loc[test_mask, emb_cols].values)

            clf = _make_classifier().fit(X_train, y[train_mask])
            y_pred = clf.predict(X_test)
            y_true = y[test_mask]
            title = f"{column}, held-out test set"

        entry = {
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "f1_macro": f1_score(y_true, y_pred, average="macro",
                                 zero_division=0),
            "f1_weighted": f1_score(y_true, y_pred, average="weighted",
                                    zero_division=0),
            "n": len(y_true),
            "classes": classes,
            "confusion": confusion_matrix(
                y_true, y_pred, labels=list(range(len(classes))),
            ),
            "title": title,
        }
        results[mode] = entry

    return results or None


def correlate(df, emb_cols, column):
    """Spearman correlation between one column and every embedding dimension.

    The reported |rho| is a maximum over dimensions, so it grows with
    embedding size and is not comparable between models of different width.
    Read it alongside the probe R2 below, which uses every dimension and does
    not have that bias.
    """
    from scipy.stats import spearmanr

    values = pd.to_numeric(df[column], errors="coerce").values
    valid = np.isfinite(values)
    if valid.sum() < MIN_VALID:
        return None

    rhos = np.full(len(emb_cols), np.nan)
    for j, emb_col in enumerate(emb_cols):
        emb_values = df[emb_col].values
        mask = valid & np.isfinite(emb_values)
        if mask.sum() >= MIN_VALID:
            rho, _ = spearmanr(values[mask], emb_values[mask])
            rhos[j] = rho

    if np.all(np.isnan(rhos)):
        return None

    top = int(np.nanargmax(np.abs(rhos)))
    return {
        "top_dim": emb_cols[top],
        "top_rho": float(rhos[top]),
        "abs_max": float(np.nanmax(np.abs(rhos))),
        "abs_mean": float(np.nanmean(np.abs(rhos))),
        "n": int(valid.sum()),
    }


def linear_probe(df, emb_cols, column):
    """Predict a numerical column from the whole embedding, linearly.

    Cross-validated ridge regression, scored as R2 on out-of-fold
    predictions. Unlike the single-dimension correlation, this asks whether
    the quantity is linearly recoverable from the representation as a whole,
    which is usually the more meaningful question and is comparable across
    embeddings of different width.

    A negative R2 simply means the probe does worse than predicting the mean.
    """
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    from sklearn.model_selection import KFold, cross_val_predict

    values = pd.to_numeric(df[column], errors="coerce").values
    valid = np.isfinite(values) & np.isfinite(df[emb_cols].values).all(axis=1)
    if valid.sum() < N_FOLDS * 2:
        return None
    if np.std(values[valid]) < 1e-12:
        return None

    X = _embedding_matrix(df, emb_cols, mask=valid)
    y = values[valid]

    use_log = bool((y > 0).all() and y.max() / y.min() > LOG_DYNAMIC_RANGE)
    if use_log:
        y = np.log10(y)

    cv = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    y_pred = cross_val_predict(Ridge(alpha=1.0), X, y, cv=cv)

    return {"r2": float(r2_score(y, y_pred)), "n": int(valid.sum()),
            "log": use_log}


def within_class_probe(df, emb_cols, column, class_column):
    """The linear probe, fitted separately inside each class.

    Returns the median R2 over classes and its range, or None when no class
    is large enough to cross-validate. A high value means the embedding
    predicts the column beyond what class membership already explains.
    """
    scores = []
    for _, group in df.groupby(class_column):
        if len(group) < N_FOLDS * 2:
            continue
        probe = linear_probe(group, emb_cols, column)
        if probe is not None:
            scores.append(probe["r2"])

    if not scores:
        return None
    return {"median": float(np.median(scores)), "min": float(min(scores)),
            "max": float(max(scores)), "n_classes": len(scores)}


def report_numerical(df, emb_cols, columns, heading, warn=False,
                     class_column=None):
    """Correlation and probe results for a set of numerical columns.

    With class_column, a within-class probe is added, and when warn is set
    the warning is based on it rather than on the overall numbers, which are
    inflated whenever the classes differ in the quantity.
    """
    if not columns:
        return {}

    in_class = class_column is not None
    extra_head = f" {'R2 in class':>12s}" if in_class else ""
    extra_rule = f" {'-' * 12}" if in_class else ""

    print(f"\n  {heading}")
    print(f"  {'Property':<26s} {'top dim':>9s} {'rho':>8s} "
          f"{'|rho| max':>10s} {'|rho| mean':>11s} {'probe R2':>9s}"
          f"{extra_head} {'N':>8s}")
    print(f"  {'-' * 26} {'-' * 9} {'-' * 8} {'-' * 10} {'-' * 11} "
          f"{'-' * 9}{extra_rule} {'-' * 8}")

    results, flagged, logged = {}, [], []

    for column in columns:
        corr = correlate(df, emb_cols, column)
        probe = linear_probe(df, emb_cols, column)

        if corr is None:
            print(f"  {column:<26s} {'--':>9s} {'--':>8s} {'--':>10s} "
                  f"{'--':>11s} {'--':>9s}" + (f" {'--':>12s}" if in_class else "")
                  + f" {'--':>8s}")
            continue

        r2 = probe["r2"] if probe else np.nan
        if probe and probe["log"]:
            logged.append(column)

        within = (within_class_probe(df, emb_cols, column, class_column)
                  if in_class else None)
        within_str = ""
        if in_class:
            within_str = (f" {within['median']:>12.3f}" if within
                          else f" {'--':>12s}")

        dim = corr["top_dim"].replace("emb_", "")
        print(f"  {column:<26s} {dim:>9s} {corr['top_rho']:>+8.3f} "
              f"{corr['abs_max']:>10.3f} {corr['abs_mean']:>11.3f} "
              f"{r2:>9.3f}{within_str} {corr['n']:>8,d}")

        results[column] = {**corr, "r2": r2,
                           "probe_log": bool(probe and probe["log"])}
        if in_class:
            results[column]["r2_within_class"] = within

        if warn:
            if in_class:
                if within and within["median"] > CONTROL_R2_WARNING:
                    flagged.append(column)
            elif (corr["abs_max"] > CONTROL_RHO_WARNING
                  or (probe and probe["r2"] > CONTROL_R2_WARNING)):
                flagged.append(column)

    if logged:
        print(f"\n  Probe fitted on log10 values for: {', '.join(logged)}")
    if in_class:
        print(f"  R2 in class: the probe fitted separately within each group "
              f"of '{class_column}', median over groups.")

    if flagged and in_class:
        print(f"\n  Note: predictable within groups of '{class_column}' "
              f"(median R2 above {CONTROL_R2_WARNING}): {', '.join(flagged)}. "
              f"The embedding encodes these beyond what the grouping explains. "
              f"They describe how a source was observed rather than how it "
              f"varies. That need not harm the science, but check that any "
              f"structure you interpret, such as a subcluster, does not simply "
              f"follow them.")
    elif flagged:
        print(f"\n  Note: above the thresholds (|rho| {CONTROL_RHO_WARNING}, "
              f"R2 {CONTROL_R2_WARNING}): {', '.join(flagged)}. These describe "
              f"how a source was observed rather than how it varies, so a "
              f"strong result suggests the embedding partly encodes the "
              f"observing. With a class column the check could be made within "
              f"class, which separates this from differences between classes.")

    return results


def run_evaluation(df, emb_cols, roles, protocol="cv"):
    """Full evaluation of one latent space.

    Parameters
    ----------
    df : pd.DataFrame
        latent_space.csv contents.
    emb_cols : list of str
        Embedding columns.
    roles : dict
        Column roles from classify_columns().
    protocol : str
        "cv", "test" or "both", passed to classify().

    Returns
    -------
    dict
        Everything printed, for programmatic use.
    """
    results = {"classification": {}, "features": {}, "controls": {}}

    if roles["categorical"]:
        print("\n" + "=" * 70)
        print("  CLASSIFICATION on the frozen embedding (logistic regression)")
        print("=" * 70)

        for column in roles["categorical"]:
            outcome = classify(df, emb_cols, column, protocol=protocol)
            if not outcome:
                continue
            results["classification"][column] = outcome

            for entry in outcome.values():
                print(f"\n  {entry['title']}  (N = {entry['n']:,d})")
                print(f"    balanced accuracy {entry['balanced_accuracy']:.1%}"
                      f"   macro F1 {entry['f1_macro']:.1%}"
                      f"   weighted F1 {entry['f1_weighted']:.1%}")
                print_confusion_matrix(
                    entry["confusion"], entry["classes"],
                    entry["confusion"].sum(axis=1),
                    f"rows are true classes, columns predicted",
                )
    else:
        print("\n  No categorical columns, skipping classification.")

    if roles["numerical"] or roles["controls"]:
        print("\n" + "=" * 70)
        print("  CONTINUOUS PROPERTIES (Spearman, and a linear probe)")
        print("=" * 70)

        results["features"] = report_numerical(
            df, emb_cols, roles["numerical"], "Source properties",
        )
        # The finest labelling available gives the strictest within-class
        # test, since it leaves the least variation to class membership.
        labelled = [(df[c].nunique(), c) for c in roles["categorical"]
                    if df[c].nunique() >= 2]
        class_column = max(labelled)[1] if labelled else None

        results["controls"] = report_numerical(
            df, emb_cols, roles["controls"], "Observational controls",
            warn=True, class_column=class_column,
        )

    return results
