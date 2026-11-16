"""
Latent space evaluation.

Two entry points. The periodic one runs during training on the validation set,
so the projection can be watched taking shape epoch by epoch. The final one
runs once on every source and writes latent_space.csv, which is what every
downstream analysis reads.

Author: Mate Madarasz
"""

from pathlib import Path

import pandas as pd

from src.evaluation.embeddings import extract_embeddings
from src.evaluation.plots import save_all_colorings
from src.utils.columns import classify_columns

UMAP_SEED = 42


def _fit_umap(embeddings, n_components, umap_cfg):
    """Project the embedding down for visualisation.

    UMAP is used for looking at the space, never for measuring it: the
    classification and correlation results are computed on the full embedding,
    because a two-dimensional projection distorts distances and would
    understate what the representation holds.
    """
    from umap import UMAP

    return UMAP(
        n_components=n_components, random_state=UMAP_SEED, n_jobs=1, **umap_cfg
    ).fit_transform(embeddings)


def run_periodic_eval(model, val_dataset, device, out_dir, epoch, meta,
                      umap_cfg, batch_size=64):
    """Project and colour the validation set at one epoch during training.

    Sequential extraction on purpose: the dataset caches the full-light-curve
    periodograms it computes, so every evaluation after the first is much
    cheaper.
    """
    embeddings = extract_embeddings(
        model, val_dataset, device, batch_size, parallel=False,
    )

    try:
        xy = _fit_umap(embeddings, 2, umap_cfg)
    except ImportError:
        print("    umap-learn is not installed, skipping the plots")
        return

    roles = classify_columns(meta)
    n = save_all_colorings(xy, meta, roles, Path(out_dir) / "plots",
                           title_suffix=f"epoch {epoch} (val)",
                           filename_stem=f"epoch_{epoch:03d}")
    print(f"    epoch {epoch}: {n} plots")


def run_final_eval(model, full_dataset, device, out_dir, meta, umap_cfg,
                   batch_size=64):
    """Embed every source, project, colour, and write latent_space.csv.

    Runs on all sources including the test split, because the file is the
    input to the exploration app and to every later analysis, which do their
    own splitting. Nothing here is trained, so nothing leaks.
    """
    out_dir = Path(out_dir)

    embeddings = extract_embeddings(
        model, full_dataset, device, batch_size, parallel=True,
        progress=True, desc="  embedding sources",
    )
    print(f"  Embedded {embeddings.shape[0]:,d} sources "
          f"into {embeddings.shape[1]} dimensions")

    umap_xy = umap_xyz = None
    try:
        print("  Projecting (2D)...")
        umap_xy = _fit_umap(embeddings, 2, umap_cfg)
        print("  Projecting (3D)...")
        umap_xyz = _fit_umap(embeddings, 3, umap_cfg)
    except ImportError:
        print("  umap-learn is not installed, writing embeddings without a "
              "projection")

    if umap_xy is not None:
        roles = classify_columns(meta)
        print("  Plotting...")
        n = save_all_colorings(umap_xy, meta, roles, out_dir / "plots",
                               title_suffix="final", filename_stem="final")
        print(f"  {n} plots written to plots/")

    save_latent_csv(embeddings, umap_xy, umap_xyz, meta, out_dir)


def save_latent_csv(embeddings, umap_xy, umap_xyz, meta, out_dir):
    """Write metadata, embeddings and projections as one table.

    This file is self-contained on purpose: everything downstream reads it and
    nothing else, so a run directory can be analysed without the model, the
    light curves or the config being present.
    """
    result = meta.reset_index(drop=True).copy()

    if len(result) != len(embeddings):
        raise ValueError(
            f"Metadata has {len(result)} rows but there are "
            f"{len(embeddings)} embeddings. They must correspond row by row."
        )

    embedding_frame = pd.DataFrame(
        embeddings,
        columns=[f"emb_{i}" for i in range(embeddings.shape[1])],
    )
    frames = [result, embedding_frame]

    if umap_xy is not None:
        frames.append(pd.DataFrame(umap_xy, columns=["umap_1", "umap_2"]))
    if umap_xyz is not None:
        frames.append(pd.DataFrame(
            umap_xyz, columns=["umap3d_1", "umap3d_2", "umap3d_3"],
        ))

    combined = pd.concat(frames, axis=1)

    csv_path = Path(out_dir) / "latent_space.csv"
    combined.to_csv(csv_path, index=False)
    print(f"  latent_space.csv: {len(combined):,d} rows, "
          f"{len(combined.columns)} columns")
    return csv_path
