"""
Building the training components from a config.

Shared by train.py and by the scripts that load a trained model, so a model
is always rebuilt exactly the way it was trained. Every function expects a
config already merged with its defaults by validate_training_config, so no
default values live here.

Author: Mate Madarasz
"""

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

from src.data.dataset import SplitHalfDataset
from src.losses.vicreg import VICRegLoss
from src.models.contrastive import ContrastiveModel
from src.utils.config import dataset_paths


def build_dataset(cfg, split, global_scale=None):
    """The split-half dataset for one split, or for every source if None.

    global_scale is required when data.mag_normalization is "global". It is
    fitted once on the training split and passed to every dataset, including
    the ones built later at inference.
    """
    data_dir, meta_path = dataset_paths(cfg)
    dataset = SplitHalfDataset(data_dir, meta_path, cfg, split=split)
    if global_scale is not None:
        dataset.set_global_scale(global_scale)
    return dataset


def build_model(cfg, include_errors=None):
    """The contrastive model described by the config.

    include_errors overrides data.include_errors_in_input. It exists because
    the dataset switches the error channel off when the files carry no
    uncertainties, and the model's input width has to follow what the dataset
    actually delivers rather than what was requested.
    """
    model_cfg = cfg["model"]
    lc, pg = model_cfg["lc_encoder"], model_cfg["pg_encoder"]
    if include_errors is None:
        include_errors = cfg["data"]["include_errors_in_input"]

    return ContrastiveModel(
        d_model=lc["d_model"],
        n_heads=lc["n_heads"],
        n_layers=lc["n_layers"],
        d_ff=lc["d_ff"],
        input_dim=3 if include_errors else 2,
        time_encoding=lc["time_encoding"],
        n_pool_queries=lc["n_pool_queries"],
        pg_enabled=pg["enabled"],
        pg_channels=pg["channels"],
        projection=model_cfg["projection"],
        d_lc_proj=model_cfg["d_lc_proj"],
        d_pg_proj=model_cfg["d_pg_proj"],
        d_embed=model_cfg["d_embed"],
        max_compression_ratio=model_cfg["max_compression_ratio"],
        dropout=model_cfg["dropout"],
        lc_enabled=lc["enabled"],
    )


def build_loss(cfg):
    """The VICReg objective described by the config."""
    loss = cfg["loss"]
    return VICRegLoss(
        mode=loss["mode"],
        sim_weight=loss["sim_weight"],
        var_weight=loss["var_weight"],
        cov_weight=loss["cov_weight"],
        var_gamma=loss["var_gamma"],
    )


def build_sampler(train_ds, cfg):
    """A class-balanced sampler, or None when balanced sampling is off.

    Rare classes are drawn more often than their share of the data. With
    "sqrt_inverse" each source is weighted by 1/sqrt(N) for its class, a
    moderate rebalancing; with "inverse" by 1/N, which equalises the classes
    completely but shows the rarest sources many times per epoch. Labels are
    used only to decide how often a source is drawn, never in the loss.
    """
    sampling = cfg["training"]["balanced_sampling"]
    if not sampling["enabled"]:
        return None

    column = sampling["column"]
    labels = train_ds.meta[column]

    n_missing = int(labels.isna().sum())
    if n_missing:
        print(f"  Note: {n_missing} training sources have no '{column}' "
              f"value and are sampled together as one group.")
        labels = labels.fillna("(missing)")

    counts = labels.value_counts()
    power = 0.5 if sampling["strategy"] == "sqrt_inverse" else 1.0
    class_weight = {cls: 1.0 / n ** power for cls, n in counts.items()}

    weights = torch.tensor([class_weight[c] for c in labels],
                           dtype=torch.float64)

    total = sum(class_weight[c] * n for c, n in counts.items())
    width = max(len(str(c)) for c in counts.index)
    print(f"  Balanced sampling, {sampling['strategy']} on '{column}':")
    print(f"    {'':>{width}s}  {'sources':>8s}  {'share':>7s}  {'sampled':>8s}")
    for cls, n in counts.items():
        share = n / len(labels)
        sampled = class_weight[cls] * n / total
        print(f"    {str(cls):>{width}s}  {n:8,d}  {share:7.1%}  {sampled:8.1%}")

    return WeightedRandomSampler(weights, num_samples=len(train_ds),
                                 replacement=True)


def normalization_state(cfg, global_scale):
    """What the model needs to know about input normalisation at inference.

    Stored inside the checkpoint rather than beside it, because global_scale
    is fitted on the training data: it belongs to the trained model, and a
    model file without it cannot be applied correctly.
    """
    data = cfg["data"]
    return {
        "mode": data["mag_normalization"],
        "global_scale": global_scale,
        "log_scale": (data["log_scale"]
                      if data["mag_normalization"] == "log_amplitude" else None),
    }


def select_device():
    """The best available device: CUDA, then Apple Silicon, then the CPU.

    A CPU run is announced rather than passed over in silence. It works, but
    it is far slower, and a GPU that is present yet unavailable, through a
    driver or a build without support, should not look like a deliberate
    choice.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")

    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")

    print("  NOTE: no GPU available, running on the CPU. This works but is "
          "much slower.\n        If you expected a GPU, check that PyTorch "
          "was installed with support for it:\n        "
          "python -c \"import torch; print(torch.__version__, "
          "torch.cuda.is_available())\"")
    return torch.device("cpu")


def seed_everything(seed):
    """Seed every random generator and make GPU arithmetic reproducible.

    TF32 is switched off. It trades precision for speed in convolutions and
    matrix products, and the batch size decides which algorithm runs, so with
    it on, the embeddings change with the inference batch size.
    """
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
