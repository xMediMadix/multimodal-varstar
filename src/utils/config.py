"""
Configuration loading and validation.

Every run starts by validating its config against a schema, before any data is
touched. The point is to fail at start with a message naming the offending key.

Two kinds of check are applied:

  structural  every key must exist in the schema and hold a value of the right
              type. A typo like `mag_normalisation` is reported with the
              nearest valid key rather than dropped in silence.
  semantic    combinations that parse but cannot work, for example an
              aggregation strategy that needs uncertainties when no error
              column is configured.

Errors abort the run. Warnings are printed and the run continues.

Training configs are additionally merged with TRAINING_DEFAULTS, so any key a
user leaves out takes the published value. The merged config is what the run
uses and what is saved with it, so a run directory always records every
setting that produced it, not only the ones the user wrote down.

Author: Mate Madarasz
"""

from copy import deepcopy
from difflib import get_close_matches
from importlib.util import find_spec
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]

AGGREGATION_STRATEGIES = {
    "mag_grid", "weighted_average", "simple_average",
    "select_closest", "select_best_snr", "select_median",
}
STRATEGIES_NEEDING_ERRORS = {"weighted_average", "select_best_snr"}

NUMBER = (int, float)


# =============================================================================
#  SCHEMA
# =============================================================================
# Leaves give the accepted types. `None` is always accepted for a leaf whose
# tuple includes type(None), which is how optional columns are expressed.

PREPROCESSING_SCHEMA = {
    "paths": {
        "raw_lc_dir": (str,),
        "source_catalogue": (str,),
        "output_dir": (str,),
    },
    "input": {
        "columns": {
            "time": (str,),
            "mag": (str,),
            "error": (str, type(None)),
            "flags": (str, type(None)),
        },
    },
    "flag_filtering": {
        "enabled": (bool,),
        "mode": (str,),
        "values": (list,),
    },
    "nightly_aggregation": {
        "enabled": (bool,),
        "strategy": (str,),
        "mag_grid": {"bin_width": NUMBER},
    },
    "sigma_clipping": {
        "enabled": (bool,),
        "mode": (str,),
        "sigma": NUMBER,
        "robust_std_floor": NUMBER,
        "local": {"window_size": (int,), "min_neighbors": (int,)},
        "global": {"iterations": (int,)},
    },
    "min_points_final": (int,),
    "diagnostics": {"n_examples": (int,)},
    "processing": {
        "n_workers": (int, type(None)),
        "progress_bar": (bool,),
    },
    "data_split": {
        "val_fraction": NUMBER,
        "test_fraction": NUMBER,
        "seed": (int,),
        "stratify": (str, type(None)),
    },
}

REQUIRED_KEYS = [
    ("paths", "raw_lc_dir"),
    ("paths", "source_catalogue"),
    ("paths", "output_dir"),
    ("input", "columns", "time"),
    ("input", "columns", "mag"),
]

TRAINING_SCHEMA = {
    "experiment": {"name": (str,), "seed": (int,)},
    "data": {
        "dataset_dir": (str,),
        "mag_normalization": (str,),
        "log_scale": NUMBER,
        "include_errors_in_input": (bool,),
    },
    "augmentation": {
        "split": {"mode": (str,), "max_fraction": NUMBER, "min_points": (int,)},
        "length": {"enabled": (bool,), "min_fraction": NUMBER,
                   "min_points": (int,)},
    },
    "periodogram": {
        "method": (str,),
        "p_min": NUMBER,
        "p_max": NUMBER,
        "n_bins": (int,),
        "n_dense": (int,),
        "normalization": (str,),
        "detrend": {"enabled": (bool,), "method": (str,),
                    "window_days": NUMBER, "polynomial_order": (int,)},
    },
    "model": {
        "lc_encoder": {"enabled": (bool,), "d_model": (int,), "n_heads": (int,),
                       "n_layers": (int,), "d_ff": (int,),
                       "time_encoding": (str,), "n_pool_queries": (int,)},
        "pg_encoder": {"enabled": (bool,), "channels": (list,)},
        "projection": (str,),
        "d_lc_proj": (int,),
        "d_pg_proj": (int,),
        "d_embed": (int,),
        "max_compression_ratio": NUMBER,
        "dropout": NUMBER,
    },
    "loss": {"mode": (str,), "sim_weight": NUMBER, "var_weight": NUMBER,
             "cov_weight": NUMBER, "var_gamma": NUMBER},
    "training": {
        "batch_size": (int,),
        "lr": NUMBER,
        "weight_decay": NUMBER,
        "max_epochs": (int,),
        "grad_clip": NUMBER,
        "early_stop": (int,),
        "scheduler": {"type": (str,), "factor": NUMBER, "patience": (int,),
                      "step_size": (int,)},
        "balanced_sampling": {"enabled": (bool,), "column": (str, type(None)),
                              "strategy": (str,)},
    },
    "monitoring": {
        "eval_epochs": (list,),
        "eval_batch_size": (int,),
        "umap": {"n_neighbors": (int,), "min_dist": NUMBER},
        "wandb": {"enabled": (bool,), "project": (str, type(None))},
    },
    "evaluation": {
        "enabled": (bool,),
        "protocol": (str,),
        "columns": {"identity": (list,), "controls": (list,),
                    "categorical": (list,), "numerical": (list,)},
    },
}

TRAINING_REQUIRED_KEYS = [
    ("experiment", "name"),
    ("data", "dataset_dir"),
]

# The published configuration. Any key left out of a training config takes
# the value here. Balanced sampling is the one deliberate exception: the paper
# used it, but it needs a class column, which a new dataset may not have.
TRAINING_DEFAULTS = {
    "experiment": {"seed": 42},
    "data": {
        "mag_normalization": "global",
        "log_scale": 0.1,
        "include_errors_in_input": False,
    },
    "augmentation": {
        "split": {"mode": "symmetric", "max_fraction": 0.65, "min_points": 15},
        "length": {"enabled": True, "min_fraction": 0.2, "min_points": 20},
    },
    "periodogram": {
        "method": "fastnifty",
        "p_min": 0.03,
        "p_max": 1000.0,
        "n_bins": 1000,
        "n_dense": 200000,
        "normalization": "median",
        "detrend": {"enabled": False, "method": "running_median",
                    "window_days": 180, "polynomial_order": 2},
    },
    "model": {
        "lc_encoder": {"enabled": True, "d_model": 64, "n_heads": 2,
                       "n_layers": 2, "d_ff": 128,
                       "time_encoding": "learnable_fourier",
                       "n_pool_queries": 1},
        "pg_encoder": {"enabled": True, "channels": [16, 32, 64, 64, 64]},
        "projection": "project_fuse",
        "d_lc_proj": 64,
        "d_pg_proj": 64,
        "d_embed": 64,
        "max_compression_ratio": 8.0,
        "dropout": 0.15,
    },
    "loss": {"mode": "combined", "sim_weight": 5.0, "var_weight": 25.0,
             "cov_weight": 5.0, "var_gamma": 0.2},
    "training": {
        "batch_size": 256,
        "lr": 1.0e-4,
        "weight_decay": 1.0e-4,
        "max_epochs": 20,
        "grad_clip": 1.0,
        "early_stop": 6,
        "scheduler": {"type": "plateau", "factor": 0.5, "patience": 3,
                      "step_size": 10},
        "balanced_sampling": {"enabled": False, "column": None,
                              "strategy": "sqrt_inverse"},
    },
    "monitoring": {
        "eval_epochs": [1, 5, 10, 20],
        "eval_batch_size": 16,
        "umap": {"n_neighbors": 100, "min_dist": 0.5},
        "wandb": {"enabled": False, "project": None},
    },
    "evaluation": {
        "enabled": True,
        "protocol": "cv",
        "columns": {"identity": [], "controls": [], "categorical": [],
                    "numerical": []},
    },
}

MAG_NORMALIZATIONS = ("per_sample_mad", "global", "log_amplitude")
SPLIT_MODES = ("symmetric", "asymmetric")
PERIODOGRAM_NORMALIZATIONS = ("median", "none")
DETREND_METHODS = ("running_median", "polynomial")
TIME_ENCODINGS = ("learnable_fourier", "joint_linear")
SCHEDULER_TYPES = ("plateau", "step")
SAMPLING_STRATEGIES = ("sqrt_inverse", "inverse")
EVAL_PROTOCOLS = ("cv", "test", "both")


# =============================================================================
#  LOADING
# =============================================================================

def resolve_path(path_str, project_root=PROJECT_ROOT):
    """Absolute paths are kept, relative ones resolve against the project root."""
    p = Path(path_str)
    return p if p.is_absolute() else (Path(project_root) / p).resolve()


def dataset_paths(cfg, project_root=PROJECT_ROOT):
    """The .npz directory and metadata.csv inside a preprocessed dataset.

    Both are written by prepare_data.py in a fixed layout, so a training
    config only needs to name the dataset directory itself.
    """
    root = resolve_path(cfg["data"]["dataset_dir"], project_root)
    return root / "data", root / "metadata.csv"


def merge_defaults(cfg, defaults):
    """Deep-merge a config over its defaults, returning a new dict.

    Values the user set win. Nested sections are merged key by key, so setting
    one key of a section keeps the defaults for the rest of it.
    """
    merged = deepcopy(defaults)
    for key, value in cfg.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_defaults(value, merged[key])
        else:
            merged[key] = deepcopy(value)
    return merged


def preprocessing_signature(cfg):
    """What in a preprocessing config actually changes the light curves.

    Paths, diagnostics, worker counts and the data split do not, and column
    names may legitimately differ between surveys. What matters is whether
    uncertainties are carried, and which cleaning steps ran with which
    settings. Disabled steps compare equal whatever their other keys say.
    """
    columns = cfg.get("input", {}).get("columns", {})
    signature = {"uncertainties": columns.get("error") is not None}

    flag = cfg.get("flag_filtering", {})
    if flag.get("enabled", False) and columns.get("flags") is not None:
        signature["flag_filtering"] = {
            "mode": flag.get("mode"),
            "values": sorted(flag.get("values", [])),
        }
    else:
        signature["flag_filtering"] = "off"

    agg = cfg.get("nightly_aggregation", {})
    if agg.get("enabled", False):
        strategy = agg.get("strategy", "mag_grid")
        entry = {"strategy": strategy}
        if strategy == "mag_grid":
            entry["bin_width"] = agg.get("mag_grid", {}).get("bin_width", 0.05)
        signature["nightly_aggregation"] = entry
    else:
        signature["nightly_aggregation"] = "off"

    clip = cfg.get("sigma_clipping", {})
    if clip.get("enabled", False):
        mode = clip.get("mode", "local")
        entry = {"mode": mode, "sigma": clip.get("sigma", 5.0),
                 "robust_std_floor": clip.get("robust_std_floor", 0.02)}
        if mode == "local":
            local = clip.get("local", {})
            entry["window_size"] = local.get("window_size", 40)
            entry["min_neighbors"] = local.get("min_neighbors", 5)
        else:
            entry["iterations"] = clip.get("global", {}).get("iterations", 3)
        signature["sigma_clipping"] = entry
    else:
        signature["sigma_clipping"] = "off"

    return signature


def compare_preprocessing(training_cfg, new_cfg):
    """Differences between two preprocessing configs that affect the data.

    Returns a list of readable differences, empty when the two would prepare
    light curves identically.
    """
    a = preprocessing_signature(training_cfg)
    b = preprocessing_signature(new_cfg)
    return [f"{key}: {a[key]} for the training data, {b[key]} here"
            for key in a if a[key] != b[key]]


def load_config(config_path):
    """Read a YAML config into a dict, without validating it.

    Raises
    ------
    FileNotFoundError, ValueError
        If the file is missing, unparseable, or not a mapping.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        try:
            cfg = yaml.safe_load(f)
        except yaml.YAMLError as exc:
            raise ValueError(f"{config_path} is not valid YAML:\n{exc}") from None

    if cfg is None:
        raise ValueError(f"{config_path} is empty.")
    if not isinstance(cfg, dict):
        raise ValueError(
            f"{config_path} must contain a mapping at the top level, "
            f"got {type(cfg).__name__}."
        )
    return cfg


# =============================================================================
#  STRUCTURAL VALIDATION
# =============================================================================

def _type_name(types):
    """Readable name for a tuple of accepted types."""
    names = ["null" if t is type(None) else t.__name__ for t in types]
    return " or ".join(names)

def _check_node(cfg_node, schema_node, path, errors):
    """Recursively compare one config section against its schema section."""
    if not isinstance(cfg_node, dict):
        errors.append(f"{path or 'config'} must be a mapping, "
                      f"got {type(cfg_node).__name__}.")
        return

    for key, value in cfg_node.items():
        full = f"{path}.{key}" if path else key

        if key not in schema_node:
            suggestion = get_close_matches(key, list(schema_node), n=1, cutoff=0.6)
            hint = f" Did you mean '{suggestion[0]}'?" if suggestion else ""
            errors.append(
                f"Unknown config key '{full}'.{hint} "
                f"Valid keys here: {sorted(schema_node)}"
            )
            continue

        expected = schema_node[key]

        if isinstance(expected, dict):
            _check_node(value, expected, full, errors)
            continue

        if value is None and type(None) in expected:
            continue

        if isinstance(value, bool) and bool not in expected:
            errors.append(f"{full} must be {_type_name(expected)}, got a boolean.")
            continue
        if not isinstance(value, expected):
            hint = ""
            if isinstance(value, str) and float in expected:
                try:
                    float(value)
                    hint = (" YAML reads exponents without a decimal point as "
                            "text, so write 1.0e-4 rather than 1e-4.")
                except ValueError:
                    pass
            errors.append(
                f"{full} must be {_type_name(expected)}, "
                f"got {type(value).__name__} ({value!r}).{hint}"
            )


def _check_required(cfg, errors, required=REQUIRED_KEYS):
    """Verify every required key is present and not null."""
    for keys in required:
        node = cfg
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                errors.append(f"Missing required config key: {'.'.join(keys)}")
                break
            node = node[k]
        else:
            if node is None:
                errors.append(f"Required config key {'.'.join(keys)} is null.")


# =============================================================================
#  SEMANTIC VALIDATION
# =============================================================================

def _check_preprocessing_semantics(cfg, errors, warnings, project_root):
    """Checks that need more than one key, or that touch the filesystem."""
    columns = cfg.get("input", {}).get("columns", {})
    has_errors = columns.get("error") is not None
    has_flags = columns.get("flags") is not None

    # --- Paths ---
    paths = cfg.get("paths", {})
    for key in ("raw_lc_dir", "source_catalogue"):
        if key in paths and paths[key]:
            resolved = resolve_path(paths[key], project_root)
            if not resolved.exists():
                errors.append(f"paths.{key} does not exist: {resolved}")

    # --- Flag filtering ---
    flag_cfg = cfg.get("flag_filtering", {})
    if flag_cfg.get("enabled", False):
        if not has_flags:
            errors.append(
                "flag_filtering.enabled is true but input.columns.flags is "
                "null, so there is nothing to filter on."
            )
        mode = flag_cfg.get("mode")
        if mode not in ("keep", "reject"):
            errors.append(
                f"flag_filtering.mode must be 'keep' or 'reject', got {mode!r}."
            )
        if not flag_cfg.get("values"):
            errors.append("flag_filtering.values is empty, so the filter "
                          "would do nothing.")

    # --- Nightly aggregation ---
    agg_cfg = cfg.get("nightly_aggregation", {})
    if agg_cfg.get("enabled", False):
        strategy = agg_cfg.get("strategy", "mag_grid")
        if strategy not in AGGREGATION_STRATEGIES:
            suggestion = get_close_matches(
                strategy, sorted(AGGREGATION_STRATEGIES), n=1, cutoff=0.5)
            hint = f" Did you mean '{suggestion[0]}'?" if suggestion else ""
            errors.append(
                f"Unknown nightly_aggregation.strategy '{strategy}'.{hint} "
                f"Valid: {sorted(AGGREGATION_STRATEGIES)}"
            )
        elif strategy in STRATEGIES_NEEDING_ERRORS and not has_errors:
            errors.append(
                f"nightly_aggregation.strategy '{strategy}' needs photometric "
                f"uncertainties, but input.columns.error is null. Use "
                f"'mag_grid', 'select_closest', 'select_median' or "
                f"'simple_average' instead."
            )
        if strategy == "mag_grid":
            bin_width = agg_cfg.get("mag_grid", {}).get("bin_width", 0.05)
            if bin_width <= 0:
                errors.append("nightly_aggregation.mag_grid.bin_width must be "
                              "positive.")

    # --- Sigma clipping ---
    clip_cfg = cfg.get("sigma_clipping", {})
    if clip_cfg.get("enabled", False):
        mode = clip_cfg.get("mode", "local")
        if mode not in ("local", "global"):
            errors.append(
                f"sigma_clipping.mode must be 'local' or 'global', got {mode!r}."
            )
        if clip_cfg.get("sigma", 5.0) <= 0:
            errors.append("sigma_clipping.sigma must be positive.")
        if mode == "local":
            window = clip_cfg.get("local", {}).get("window_size", 40)
            if window < 3:
                errors.append("sigma_clipping.local.window_size must be at "
                              "least 3.")

    # --- Minimum points ---
    min_pts = cfg.get("min_points_final", 50)
    if min_pts < 30:
        errors.append(
            f"min_points_final is {min_pts}, but must be at least 30. Training "
            f"splits every light curve into two views, and a periodogram "
            f"computed from fewer than 15 observations is dominated by noise "
            f"and aliases. Sources this sparse are better discarded here."
        )

    # --- Split fractions ---
    split_cfg = cfg.get("data_split", {})
    val_frac = split_cfg.get("val_fraction", 0.15)
    test_frac = split_cfg.get("test_fraction", 0.0)
    for name, frac in (("val_fraction", val_frac), ("test_fraction", test_frac)):
        if not 0 <= frac < 1:
            errors.append(f"data_split.{name} must be in [0, 1), got {frac}.")
    if val_frac + test_frac >= 1.0:
        errors.append(
            f"data_split.val_fraction + test_fraction = "
            f"{val_frac + test_frac:.2f} leaves nothing for training."
        )
    if val_frac == 0:
        warnings.append(
            "data_split.val_fraction is 0, so there is no validation set to "
            "monitor training with."
        )

    # --- Workers ---
    n_workers = cfg.get("processing", {}).get("n_workers")
    if n_workers is not None and n_workers < 1:
        errors.append("processing.n_workers must be at least 1, or null for "
                      "the default.")

    # --- Diagnostics ---
    if cfg.get("diagnostics", {}).get("n_examples", 0) < 0:
        errors.append("diagnostics.n_examples cannot be negative.")


# =============================================================================
#  ENTRY POINT
# =============================================================================

def validate_preprocessing_config(cfg, project_root=PROJECT_ROOT):
    """Validate a preprocessing config.

    Returns
    -------
    errors, warnings : list of str
        Errors make the config unusable. Warnings are worth reading but do not
        stop the run.
    """
    errors, warnings = [], []
    _check_node(cfg, PREPROCESSING_SCHEMA, "", errors)
    _check_required(cfg, errors)

    # Semantic checks read values that structural validation may already have
    # rejected, so a bad type can make them raise. They still run, so that one
    # pass reports everything wrong with the file rather than one round per
    # fix, but any crash is caught and reported alongside the rest.
    try:
        _check_preprocessing_semantics(cfg, errors, warnings, project_root)
    except Exception as exc:
        if not errors:
            raise
        errors.append(
            f"Further checks could not run until the problems above are "
            f"fixed ({exc.__class__.__name__}: {exc})."
        )

    return errors, warnings


def _one_of(value, allowed, key, errors):
    """Error unless value is one of allowed, suggesting the closest match."""
    if value in allowed:
        return True
    suggestion = get_close_matches(str(value), list(allowed), n=1, cutoff=0.5)
    hint = f" Did you mean '{suggestion[0]}'?" if suggestion else ""
    errors.append(f"{key} must be one of {list(allowed)}, got {value!r}.{hint}")
    return False


def _check_dataset(cfg, errors, project_root):
    """Checks against the preprocessed dataset itself.

    Returns the metadata frame, or None if the dataset cannot be read.
    """
    import pandas as pd

    data_dir, meta_path = dataset_paths(cfg, project_root)
    root = meta_path.parent

    if not root.exists():
        errors.append(f"data.dataset_dir does not exist: {root}")
        return None
    missing = [p.name for p in (meta_path, data_dir) if not p.exists()]
    if missing:
        errors.append(
            f"data.dataset_dir has no {' or '.join(missing)}. It should be the "
            f"output_dir of a preprocessing run: {root}"
        )
        return None

    meta = pd.read_csv(meta_path)
    n_before = len(errors)
    for column in ("npz_file", "split"):
        if column not in meta.columns:
            errors.append(f"{meta_path} has no '{column}' column. Rerun "
                          f"prepare_data.py to regenerate it.")
    if len(errors) > n_before:
        return None

    counts = meta["split"].value_counts()
    for name in ("train", "val"):
        if counts.get(name, 0) == 0:
            errors.append(f"The dataset has no '{name}' sources, which "
                          f"training needs.")

    batch_size = cfg["training"]["batch_size"]
    if 0 < counts.get("train", 0) < batch_size:
        errors.append(
            f"training.batch_size ({batch_size}) exceeds the {counts['train']} "
            f"training sources, so no complete batch can be formed."
        )
    return meta


def _check_training_semantics(cfg, raw, errors, warnings, project_root):
    """Checks on the merged config that need more than one key."""
    from src.data.periodogram import (
        HAS_NIFTY_LS, MIN_POINTS_PERIODOGRAM, PERIODOGRAM_METHODS,
    )
    from src.losses.vicreg import LOSS_MODES
    from src.models.contrastive import PROJECTION_MODES

    data = cfg["data"]
    aug = cfg["augmentation"]
    pg = cfg["periodogram"]
    model = cfg["model"]
    lc_enc, pg_enc = model["lc_encoder"], model["pg_encoder"]
    loss = cfg["loss"]
    train = cfg["training"]
    mon = cfg["monitoring"]
    ev = cfg["evaluation"]

    # --- Data ---
    _one_of(data["mag_normalization"], MAG_NORMALIZATIONS,
            "data.mag_normalization", errors)
    if data["mag_normalization"] == "log_amplitude" and data["log_scale"] <= 0:
        errors.append("data.log_scale must be positive.")

    # --- Augmentation ---
    split = aug["split"]
    if _one_of(split["mode"], SPLIT_MODES, "augmentation.split.mode", errors):
        if split["mode"] == "asymmetric":
            if not 0.5 < split["max_fraction"] < 1.0:
                errors.append("augmentation.split.max_fraction must be "
                              "between 0.5 and 1, exclusive.")
            if split["min_points"] < MIN_POINTS_PERIODOGRAM:
                errors.append(
                    f"augmentation.split.min_points is {split['min_points']}, "
                    f"but must be at least {MIN_POINTS_PERIODOGRAM}. A periodogram "
                    f"from fewer observations is dominated by noise and aliases."
                )

    length = aug["length"]
    if length["enabled"]:
        if not 0 < length["min_fraction"] <= 1:
            errors.append("augmentation.length.min_fraction must be in (0, 1].")
        if length["min_points"] < MIN_POINTS_PERIODOGRAM:
            errors.append(
                f"augmentation.length.min_points is {length['min_points']}, "
                f"but must be at least {MIN_POINTS_PERIODOGRAM}. A periodogram "
                f"from fewer observations is dominated by noise and aliases."
            )

    # --- Model ---
    if not lc_enc["enabled"] and not pg_enc["enabled"]:
        errors.append("Both model.lc_encoder and model.pg_encoder are "
                      "disabled, so the model has no input.")

    if lc_enc["enabled"]:
        for key in ("d_model", "n_heads", "n_layers", "d_ff", "n_pool_queries"):
            if lc_enc[key] < 1:
                errors.append(f"model.lc_encoder.{key} must be at least 1.")
        if lc_enc["n_heads"] >= 1 and lc_enc["d_model"] % lc_enc["n_heads"]:
            errors.append(
                f"model.lc_encoder.d_model ({lc_enc['d_model']}) must be "
                f"divisible by n_heads ({lc_enc['n_heads']})."
            )
        if _one_of(lc_enc["time_encoding"], TIME_ENCODINGS,
                   "model.lc_encoder.time_encoding", errors):
            if (lc_enc["time_encoding"] == "learnable_fourier"
                    and lc_enc["d_model"] % 2):
                errors.append("model.lc_encoder.d_model must be even with "
                              "time_encoding 'learnable_fourier'.")

    if pg_enc["enabled"]:
        channels = pg_enc["channels"]
        if (len(channels) < 2
                or not all(isinstance(c, int) and not isinstance(c, bool)
                           and c >= 1 for c in channels)):
            errors.append(
                "model.pg_encoder.channels must list at least two positive "
                "integers: the stem width, then one entry per residual block."
            )

    _one_of(model["projection"], PROJECTION_MODES, "model.projection", errors)
    for key in ("d_lc_proj", "d_pg_proj", "d_embed"):
        if model[key] < 1:
            errors.append(f"model.{key} must be at least 1.")
    if model["max_compression_ratio"] <= 1:
        errors.append("model.max_compression_ratio must be greater than 1.")
    if not 0 <= model["dropout"] < 1:
        errors.append("model.dropout must be in [0, 1).")

    # --- Periodogram, only when that branch is in use ---
    if pg_enc["enabled"]:
        if _one_of(pg["method"], PERIODOGRAM_METHODS, "periodogram.method",
                   errors) and pg["method"] == "fastnifty" and not HAS_NIFTY_LS:
            errors.append(
                "periodogram.method is 'fastnifty' but nifty-ls is not "
                "installed. Install it with `pip install nifty-ls`, or use "
                "'fast' for astropy's slower implementation."
            )
        if pg["p_min"] <= 0:
            errors.append("periodogram.p_min must be positive.")
        if pg["p_max"] <= pg["p_min"]:
            errors.append("periodogram.p_max must be greater than p_min.")
        if pg["n_bins"] < 1:
            errors.append("periodogram.n_bins must be at least 1.")
        if pg["n_dense"] < pg["n_bins"]:
            errors.append("periodogram.n_dense must be at least n_bins.")
        _one_of(pg["normalization"], PERIODOGRAM_NORMALIZATIONS,
                "periodogram.normalization", errors)
        if pg["detrend"]["enabled"]:
            _one_of(pg["detrend"]["method"], DETREND_METHODS,
                    "periodogram.detrend.method", errors)

    # --- Loss ---
    if _one_of(loss["mode"], LOSS_MODES, "loss.mode", errors):
        if model["projection"] == "separate" and loss["mode"] != "branches":
            errors.append(
                f"loss.mode '{loss['mode']}' needs a fused embedding, but "
                f"model.projection 'separate' builds none. Use loss.mode "
                f"'branches'."
            )
    for key in ("sim_weight", "var_weight", "cov_weight"):
        if loss[key] < 0:
            errors.append(f"loss.{key} cannot be negative.")
    if loss["var_weight"] == 0:
        warnings.append(
            "loss.var_weight is 0. The variance term is what prevents "
            "collapse, so the embedding will most likely degenerate."
        )
    if loss["var_gamma"] <= 0:
        errors.append("loss.var_gamma must be positive.")

    # --- Training ---
    if train["batch_size"] < 2:
        errors.append("training.batch_size must be at least 2, since the "
                      "variance and covariance terms need a batch.")
    if train["lr"] <= 0:
        errors.append("training.lr must be positive.")
    if train["weight_decay"] < 0:
        errors.append("training.weight_decay cannot be negative.")
    if train["max_epochs"] < 1:
        errors.append("training.max_epochs must be at least 1.")
    if train["early_stop"] < 1:
        errors.append("training.early_stop must be at least 1.")
    if train["grad_clip"] < 0:
        errors.append("training.grad_clip cannot be negative. Use 0 to "
                      "disable clipping.")

    sched = train["scheduler"]
    if _one_of(sched["type"], SCHEDULER_TYPES, "training.scheduler.type",
               errors):
        if not 0 < sched["factor"] < 1:
            errors.append("training.scheduler.factor must be between 0 and 1.")
        if sched["type"] == "plateau" and sched["patience"] < 0:
            errors.append("training.scheduler.patience cannot be negative.")
        if sched["type"] == "step" and sched["step_size"] < 1:
            errors.append("training.scheduler.step_size must be at least 1.")

        # Only keys the user actually wrote are worth warning about.
        user_sched = raw.get("training", {}).get("scheduler", {}) or {}
        ignored = {"plateau": "step_size", "step": "patience"}[sched["type"]]
        if ignored in user_sched:
            warnings.append(
                f"training.scheduler.{ignored} is ignored by the "
                f"'{sched['type']}' scheduler."
            )

    sampling = train["balanced_sampling"]
    if sampling["enabled"]:
        _one_of(sampling["strategy"], SAMPLING_STRATEGIES,
                "training.balanced_sampling.strategy", errors)
        if sampling["column"] is None:
            errors.append("training.balanced_sampling.column must name a "
                          "column when balanced sampling is enabled.")

    # --- Monitoring ---
    epochs = mon["eval_epochs"]
    if not all(isinstance(e, int) and not isinstance(e, bool) and e >= 1
               for e in epochs):
        errors.append("monitoring.eval_epochs must list positive integers.")
    if mon["eval_batch_size"] < 1:
        errors.append("monitoring.eval_batch_size must be at least 1.")
    if mon["umap"]["n_neighbors"] < 2:
        errors.append("monitoring.umap.n_neighbors must be at least 2.")
    if mon["umap"]["min_dist"] < 0:
        errors.append("monitoring.umap.min_dist cannot be negative.")
    if mon["wandb"]["enabled"] and find_spec("wandb") is None:
        errors.append("monitoring.wandb.enabled is true but wandb is not "
                      "installed.")

    # --- Evaluation ---
    if ev["enabled"]:
        _one_of(ev["protocol"], EVAL_PROTOCOLS, "evaluation.protocol", errors)

    # --- Against the dataset ---
    meta = _check_dataset(cfg, errors, project_root)
    if meta is None:
        return

    if sampling["enabled"] and sampling["column"] is not None:
        if sampling["column"] not in meta.columns:
            errors.append(
                f"training.balanced_sampling.column '{sampling['column']}' is "
                f"not a column of the dataset's metadata.csv."
            )

    for role, cols in ev["columns"].items():
        for col in cols:
            if col not in meta.columns:
                errors.append(f"evaluation.columns.{role} lists '{col}', which "
                              f"is not a column of metadata.csv.")

    if ev["enabled"] and ev["protocol"] in ("test", "both"):
        if (meta["split"] == "test").sum() == 0:
            errors.append(
                f"evaluation.protocol '{ev['protocol']}' needs test sources, "
                f"but the dataset has none. Set data_split.test_fraction in "
                f"the preprocessing config, or use protocol 'cv'."
            )


def validate_training_config(raw, project_root=PROJECT_ROOT):
    """Validate a training config and merge it with the defaults.

    Structural checks run on the config as written, so unknown keys and wrong
    types are caught before anything is filled in. Semantic checks run on the
    merged result, since that is what the run will actually use.

    Returns
    -------
    errors, warnings : list of str
    cfg : dict or None
        The merged config, or None when there were structural errors.
    """
    errors, warnings = [], []
    _check_node(raw, TRAINING_SCHEMA, "", errors)
    _check_required(raw, errors, TRAINING_REQUIRED_KEYS)
    if errors:
        return errors, warnings, None

    cfg = merge_defaults(raw, TRAINING_DEFAULTS)
    try:
        _check_training_semantics(cfg, raw, errors, warnings, project_root)
    except Exception as exc:
        if not errors:
            raise
        errors.append(
            f"Further checks could not run until the problems above are "
            f"fixed ({exc.__class__.__name__}: {exc})."
        )
    return errors, warnings, cfg


def report(errors, warnings, config_path):
    """Print the outcome of validation. Returns True when the run may proceed."""
    for message in warnings:
        print(f"  WARNING: {message}")

    if not errors:
        return True

    print(f"\n{len(errors)} problem(s) found in {config_path}:\n")
    for i, message in enumerate(errors, 1):
        print(f"  [{i}] {message}")
    print()
    return False
