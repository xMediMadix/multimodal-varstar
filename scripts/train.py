#!/usr/bin/env python3
"""
Train a model, then evaluate it.

    python scripts/train.py --config config/tutorial/train_demo.yaml
    python scripts/train.py --config config/tutorial/modality_comparison/
    python scripts/train.py --config config/my_config.yaml --dry-run

A single config trains one model into output/<experiment.name>/<NNN_date>/.

A folder trains every config inside it, one after another, into
output/<folder name>/<NNN_date>/<experiment.name>/, and finishes with a table
comparing them. Every config in the folder is validated before the first one
starts, so a mistake in the last file cannot waste the hours spent training
the others. Each experiment runs in its own process, so one that fails does
not take the rest of the batch with it.

--dry-run validates the config, or every config in the folder, and stops.

A run directory holds:
    model_best.pt       the best checkpoint, with its config and the
                        normalisation it was trained with
    latent_space.csv    embeddings, UMAP coordinates and metadata
    evaluation_cv.json  classification and correlation results
    plots/              UMAP colourings, per epoch and final
    train.log           everything printed to the console
    config.json         the merged config the run actually used
    preprocessing.yaml  how the training data was prepared, so inference can
                        check new data against it without the training data
    summary.json        the headline numbers
    <config>.yaml, src/ the config as written and a snapshot of the code

Author: Mate Madarasz
"""

import argparse
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import (
    dataset_paths,
    load_config,
    report,
    validate_training_config,
)
from src.utils.run_manager import TeeLog, new_run_dir, save_json, snapshot

OUTPUT_ROOT = PROJECT_ROOT / "output"
THIS_SCRIPT = Path(__file__).resolve()


# =============================================================================
#  HELPERS
# =============================================================================

def shown(path):
    """A path as short as possible for printing, so commands can be pasted."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


def load_and_validate(config_path):
    """Load and validate one training config.

    Returns the merged config, or None after printing what is wrong.
    """
    try:
        raw = load_config(config_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nERROR: {exc}")
        return None

    errors, warnings, cfg = validate_training_config(raw, PROJECT_ROOT)
    if not report(errors, warnings, config_path):
        return None
    return cfg


class WandbLogger:
    """Weights & Biases logging, or nothing when disabled."""

    def __init__(self, enabled, project=None, name=None, config=None):
        self._wandb = None
        if enabled:
            import wandb

            os.environ["WANDB_SILENT"] = "true"
            wandb.init(project=project, name=name, config=config)
            self._wandb = wandb

    def log(self, data):
        if self._wandb:
            self._wandb.log(data)

    def finish(self):
        if self._wandb:
            self._wandb.finish()


# =============================================================================
#  TRAINING STEPS
# =============================================================================

def build_scheduler(optimizer, cfg):
    """Plateau or step learning-rate schedule.

    Plateau reduces the rate when the validation loss stops improving for
    `patience` epochs. Step reduces it every `step_size` epochs regardless.
    Both multiply it by `factor`.
    """
    from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR

    sched = cfg["training"]["scheduler"]
    if sched["type"] == "step":
        return StepLR(optimizer, step_size=sched["step_size"],
                      gamma=sched["factor"])
    return ReduceLROnPlateau(optimizer, mode="min", factor=sched["factor"],
                             patience=sched["patience"], min_lr=1e-6)


def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip,
                    desc):
    """One pass over the training set. Returns the averaged metrics."""
    import torch
    from tqdm import tqdm

    model.train()
    totals, n_batches = {}, 0

    for batch in tqdm(loader, desc=desc, unit="batch", leave=False):
        output = model(batch, device)
        loss, metrics = criterion(output)

        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + value
        n_batches += 1

    return {key: value / n_batches for key, value in totals.items()}


def validate_epoch(model, loader, criterion, device):
    """One pass over the validation set, without gradients."""
    import torch

    model.eval()
    totals, n_batches = {}, 0
    with torch.no_grad():
        for batch in loader:
            _, metrics = criterion(model(batch, device))
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + value
            n_batches += 1
    return {key: value / max(n_batches, 1) for key, value in totals.items()}


def epoch_line(epoch, train_m, val_m, lr, seconds):
    """One console line per epoch.

    std_min is the smallest per-dimension standard deviation of the embedding.
    If it drifts towards zero, a dimension is collapsing.
    """
    branch_inv = "  ".join(
        f"{key}={value:.4f}" for key, value in val_m.items()
        if key.endswith("_inv") and key not in ("inv", "fused_inv")
    )
    line = (f"[{epoch:03d}] train={train_m['total_loss']:.3f}  "
            f"val={val_m['total_loss']:.3f}  inv={val_m.get('inv', 0):.4f}  "
            f"std_min={val_m.get('std_min', 0):.3f}")
    if branch_inv:
        line += f"  {branch_inv}"
    return line + f"  lr={lr:.1e}  {seconds:.1f}s"


# =============================================================================
#  ONE RUN
# =============================================================================

def run_single(config_path, cfg, run_dir):
    """Train, evaluate and document one model. Returns its summary."""
    import torch
    from torch.utils.data import DataLoader

    from src.data.dataset import collate_fn, seed_worker
    from src.data.normalization import compute_global_scale
    from src.evaluation.latent import run_final_eval, run_periodic_eval
    from src.evaluation.report import evaluate_run, headline
    from src.utils.builders import (
        build_dataset, build_loss, build_model, build_sampler,
        normalization_state, seed_everything, select_device,
    )

    t_start = time.time()
    exp, data = cfg["experiment"], cfg["data"]
    train_cfg, mon, ev = cfg["training"], cfg["monitoring"], cfg["evaluation"]
    pg_cfg = cfg["periodogram"]
    pg_enabled = cfg["model"]["pg_encoder"]["enabled"]

    snapshot(run_dir, PROJECT_ROOT, config_path)
    save_json(run_dir / "config.json", cfg)

    # How the training data was prepared travels with the model, so that
    # inference can check new data against it even where the training data
    # itself is not available.
    preprocessing = dataset_paths(cfg)[1].parent / "preprocessing.yaml"
    if preprocessing.exists():
        shutil.copy2(preprocessing, run_dir / "preprocessing.yaml")

    seed_everything(exp["seed"])
    device = select_device()
    n_workers = max(1, (os.cpu_count() or 2) // 2)
    pin_memory = torch.cuda.is_available()

    print("=" * 78)
    print(f"  Experiment:  {exp['name']}")
    print(f"  Config:      {shown(config_path)}")
    print(f"  Run dir:     {shown(run_dir)}")
    print(f"  Dataset:     {shown(dataset_paths(cfg)[1].parent)}")
    print(f"  Device:      {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    if pg_enabled:
        print(f"  Periodogram: {pg_cfg['method']}, "
              f"P = {pg_cfg['p_min']:g} to {pg_cfg['p_max']:g} d, "
              f"{pg_cfg['n_bins']} bins, {pg_cfg['n_dense']:,} grid points")
    print("=" * 78)

    # --- Data ---
    print("\n[1/4] Data")
    global_scale = None
    if data["mag_normalization"] == "global":
        data_dir, meta_path = dataset_paths(cfg)
        global_scale = compute_global_scale(data_dir, meta_path, split="train")

    train_ds = build_dataset(cfg, "train", global_scale)
    val_ds = build_dataset(cfg, "val", global_scale)
    sampler = build_sampler(train_ds, cfg)

    generator = torch.Generator()
    generator.manual_seed(exp["seed"])
    loader_kwargs = dict(
        collate_fn=collate_fn, num_workers=n_workers, pin_memory=pin_memory,
        worker_init_fn=seed_worker, persistent_workers=True,
    )
    train_dl = DataLoader(
        train_ds, batch_size=train_cfg["batch_size"],
        shuffle=sampler is None, sampler=sampler, drop_last=True,
        generator=generator, prefetch_factor=4, **loader_kwargs,
    )
    # Validation batches follow one random order, fixed for the whole run.
    # Dropping the final partial batch keeps every batch the size the terms
    # are estimated at.
    val_order = torch.randperm(
        len(val_ds), generator=torch.Generator().manual_seed(exp["seed"]),
    ).tolist()
    val_dl = DataLoader(
        val_ds, batch_size=train_cfg["batch_size"], sampler=val_order,
        drop_last=True, prefetch_factor=2, **loader_kwargs,
    )
    print(f"  Train {len(train_ds):,d}  |  Val {len(val_ds):,d}  |  "
          f"{len(train_dl)} batches per epoch, {n_workers} workers")

    # --- Model ---
    print("\n[2/4] Model")
    model = build_model(cfg, include_errors=train_ds.include_errors).to(device)
    for part, count in model.count_parameters().items():
        print(f"  {part:<12s} {count:>9,d} parameters")
    print(model.architecture_summary(
        n_bins=pg_cfg["n_bins"] if pg_enabled else None))

    criterion = build_loss(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"],
                                  weight_decay=train_cfg["weight_decay"])
    scheduler = build_scheduler(optimizer, cfg)

    loss_cfg, sched = cfg["loss"], train_cfg["scheduler"]
    print(f"\n  Loss: VICReg, {loss_cfg['mode']} mode, weights "
          f"{loss_cfg['sim_weight']:g}/{loss_cfg['var_weight']:g}/"
          f"{loss_cfg['cov_weight']:g}, gamma {loss_cfg['var_gamma']:g}")
    print(f"  Optimiser: AdamW, lr {train_cfg['lr']:g}, batch "
          f"{train_cfg['batch_size']}, up to {train_cfg['max_epochs']} epochs, "
          f"early stop after {train_cfg['early_stop']}")
    print(f"  Schedule: {sched['type']}, factor {sched['factor']:g}")

    wandb = WandbLogger(
        enabled=mon["wandb"]["enabled"], project=mon["wandb"]["project"],
        name=f"{exp['name']}/{run_dir.name}", config=cfg,
    )

    # --- Training ---
    print(f"\n[3/4] Training")
    eval_epochs = set(mon["eval_epochs"])
    best_val, best_epoch, stale, epoch = float("inf"), 0, 0, 0
    checkpoint_path = run_dir / "model_best.pt"

    for epoch in range(1, train_cfg["max_epochs"] + 1):
        t0 = time.time()
        train_m = train_one_epoch(model, train_dl, criterion, optimizer, device,
                                  train_cfg["grad_clip"], desc=f"  epoch {epoch}")
        val_m = validate_epoch(model, val_dl, criterion, device)
        val_loss = val_m["total_loss"]

        if not math.isfinite(val_loss):
            raise RuntimeError(
                f"The validation loss became {val_loss} at epoch {epoch}. "
                f"Training has diverged; try a lower training.lr."
            )

        if sched["type"] == "plateau":
            scheduler.step(val_loss)
        else:
            scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        seconds = time.time() - t0
        wandb.log({"epoch": epoch, "lr": lr, "epoch_time": seconds,
                   **{f"train/{k}": v for k, v in train_m.items()},
                   **{f"val/{k}": v for k, v in val_m.items()}})

        line = epoch_line(epoch, train_m, val_m, lr, seconds)
        if val_loss < best_val - 1e-6:
            best_val, best_epoch, stale = val_loss, epoch, 0
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "val_loss": val_loss,
                "val_metrics": val_m,
                "normalization": normalization_state(cfg, global_scale),
                "config": cfg,
            }, checkpoint_path)
            print(line + "  -> best")
        else:
            stale += 1
            print(line)

        if epoch in eval_epochs:
            t_eval = time.time()
            run_periodic_eval(
                model=model, val_dataset=val_ds, device=device,
                out_dir=run_dir, epoch=epoch, meta=val_ds.meta,
                umap_cfg=mon["umap"], batch_size=mon["eval_batch_size"],
            )
            print(f"      ({time.time() - t_eval:.0f}s)")

        if stale >= train_cfg["early_stop"]:
            print(f"  Stopped early: no improvement for "
                  f"{train_cfg['early_stop']} epochs.")
            break

    print(f"  Best validation loss {best_val:.3f} at epoch {best_epoch}")

    # --- Final evaluation ---
    print(f"\n[4/4] Final evaluation")
    checkpoint = torch.load(checkpoint_path, map_location=device,
                            weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    full_ds = build_dataset(cfg, None, global_scale)
    t_eval = time.time()
    run_final_eval(
        model=model, full_dataset=full_ds, device=device, out_dir=run_dir,
        meta=full_ds.meta, umap_cfg=mon["umap"],
        batch_size=mon["eval_batch_size"],
    )
    print(f"  ({time.time() - t_eval:.0f}s)")

    results = None
    if ev["enabled"]:
        results = evaluate_run(run_dir, protocol=ev["protocol"],
                               overrides=ev["columns"])
    wandb.finish()

    runtime = time.time() - t_start
    summary = {
        "experiment": exp["name"],
        "config": str(config_path),
        "run_dir": str(run_dir),
        "best_epoch": best_epoch,
        "best_val_loss": best_val,
        "epochs_run": epoch,
        "runtime_s": round(runtime),
        "evaluation": headline(results) if results else {},
    }
    save_json(run_dir / "summary.json", summary)

    print(f"\n{'=' * 78}")
    print(f"  Done in {runtime / 60:.1f} min. Everything is in {shown(run_dir)}")
    print(f"\n  Explore the latent space:")
    print(f"    python scripts/explore.py {shown(run_dir)}")
    if not ev["enabled"]:
        print(f"\n  Evaluate it:")
        print(f"    python scripts/evaluate.py {shown(run_dir)}")
    print("=" * 78)
    return summary


# =============================================================================
#  A FOLDER OF CONFIGS
# =============================================================================

def run_batch(folder, dry_run=False):
    """Validate every config in a folder, then train each in turn."""
    configs = sorted(list(folder.glob("*.yaml")) + list(folder.glob("*.yml")))
    if not configs:
        print(f"\nERROR: no .yaml files in {folder}")
        sys.exit(1)

    print(f"Validating {len(configs)} config(s) in {shown(folder)}...")
    validated, failed = [], False
    for path in configs:
        cfg = load_and_validate(path)
        if cfg is None:
            failed = True
        else:
            validated.append((path, cfg))
            print(f"  ok  {path.name}  ->  {cfg['experiment']['name']}")

    names = [cfg["experiment"]["name"] for _, cfg in validated]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        print(f"\nERROR: experiment.name must be unique within a folder, "
              f"since each names its own output directory. Repeated: "
              f"{', '.join(duplicates)}")
        failed = True

    if failed:
        print("\nNothing was trained. Fix the problems above and rerun.")
        sys.exit(1)
    if dry_run:
        print(f"\nDry run: all {len(validated)} configs are valid.")
        return

    batch_dir = new_run_dir(OUTPUT_ROOT, folder.name)
    results = []

    with TeeLog(batch_dir / "batch.log"):
        print(f"\nBatch: {len(validated)} experiments into {shown(batch_dir)}")
        print("Each experiment writes its own train.log in its own directory.")

        try:
            for i, (path, cfg) in enumerate(validated, 1):
                name = cfg["experiment"]["name"]
                run_dir = batch_dir / name
                print(f"\n{'#' * 78}\n# [{i}/{len(validated)}] {name}  "
                      f"({path.name})\n{'#' * 78}", flush=True)

                t0 = time.time()
                proc = subprocess.run([
                    sys.executable, str(THIS_SCRIPT),
                    "--config", str(path), "--run-dir", str(run_dir),
                ])
                elapsed = time.time() - t0

                summary_path = run_dir / "summary.json"
                entry = {"experiment": name, "minutes": elapsed / 60,
                         "status": "ok" if proc.returncode == 0
                         else f"failed ({proc.returncode})"}
                if proc.returncode == 0 and summary_path.exists():
                    import json
                    with open(summary_path) as f:
                        s = json.load(f)
                    entry.update(best_epoch=s["best_epoch"],
                                 epochs=s["epochs_run"], **s["evaluation"])
                results.append(entry)
        except KeyboardInterrupt:
            print("\nInterrupted. Summarising what finished.")

        print_batch_summary(results, batch_dir)


def print_batch_summary(results, batch_dir):
    """A comparison table across the batch, also written as summary.csv."""
    import pandas as pd

    if not results:
        return
    table = pd.DataFrame(results)
    table.to_csv(batch_dir / "summary.csv", index=False)

    print(f"\n{'=' * 78}\n  Batch summary\n{'=' * 78}")
    with pd.option_context("display.width", 200, "display.max_columns", 50,
                           "display.float_format", "{:.3f}".format):
        print(table.to_string(index=False))
    print(f"\n  {shown(batch_dir / 'summary.csv')}")
    print("\n  Validation losses are not compared here on purpose: under "
          "different configurations the\n  objective itself differs, so a "
          "lower loss does not mean a better embedding.")


# =============================================================================
#  ENTRY POINT
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Train a model, or every model in a folder of configs.",
    )
    parser.add_argument("--config", required=True,
                        help="A training config file, or a folder of them.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate the config(s) and stop.")
    # Internal: used by batch mode to place each run inside the batch folder.
    parser.add_argument("--run-dir", help=argparse.SUPPRESS)
    args = parser.parse_args()

    config_path = Path(args.config)
    if config_path.is_dir():
        run_batch(config_path, dry_run=args.dry_run)
        return

    cfg = load_and_validate(config_path)
    if cfg is None:
        sys.exit(1)
    if args.dry_run:
        print(f"Dry run: {shown(config_path)} is valid.")
        return

    if args.run_dir:
        run_dir = Path(args.run_dir)
        run_dir.mkdir(parents=True, exist_ok=False)
    else:
        run_dir = new_run_dir(OUTPUT_ROOT, cfg["experiment"]["name"])

    with TeeLog(run_dir / "train.log"):
        try:
            run_single(config_path, cfg, run_dir)
        except KeyboardInterrupt:
            print("\nInterrupted.")
            sys.exit(130)
        except Exception:
            # Printed inside the log context, so the traceback ends up in
            # train.log as well as on the console.
            traceback.print_exc()
            sys.exit(1)


if __name__ == "__main__":
    main()
