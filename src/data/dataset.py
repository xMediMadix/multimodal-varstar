"""
Split-half contrastive dataset.

Each item is two views of one source. The observations are randomly divided
into two subsets, each spanning the full observing baseline but sampling it at
different times, and each is optionally given its own periodogram.

Because the split is random rather than sequential, both views contain
observations from every epoch of the survey, so each independently samples the
full range of variability the source exhibits. For a periodic source both
halves trace the same phase curve; for a stochastic one they share the same
long-term statistics even though the individual events differ. Matching them
therefore forces the model to learn what is common to both, which is the
variability behaviour rather than the specific observations.

The periodogram is computed from raw, pre-normalisation magnitudes, so the
GLS solver works in physical units and can use the uncertainties for
weighting.

Author: Mate Madarasz
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src.data.normalization import normalize
from src.data.periodogram import compute_periodogram, normalize_periodogram


def seed_worker(worker_id):
    """Give every DataLoader worker its own NumPy random stream.
    """
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)


class SplitHalfDataset(Dataset):
    """Two randomly split views of each light curve.

    Parameters
    ----------
    data_dir : str or Path
        Directory of preprocessed .npz files, as written by prepare_data.py.
    metadata_path : str or Path
        metadata.csv from the same run. Needs an npz_file column; a split
        column enables filtering.
    cfg : dict
        The full training config, merged with its defaults by
        validate_training_config, so every key used here is present.
    split : str or None
        Keep only this split ("train", "val", "test"), or all sources if None.
    """

    def __init__(self, data_dir, metadata_path, cfg, split=None):
        self.data_dir = Path(data_dir)
        data, aug, pg = cfg["data"], cfg["augmentation"], cfg["periodogram"]

        # --- Normalisation ---
        self.norm_mode = data["mag_normalization"]
        self.norm_kwargs = {}
        if self.norm_mode == "log_amplitude":
            self.norm_kwargs["log_scale"] = data["log_scale"]
        # "global" additionally needs a scale fitted on the training set,
        # supplied later through set_global_scale().

        self.include_errors = data["include_errors_in_input"]

        # --- Split augmentation ---
        # Symmetric halves are the default. Asymmetric ones make the two views
        # differ in length without discarding anything, which matters when
        # there are few observations per source.
        self.split_asymmetric = aug["split"]["mode"] == "asymmetric"
        self.split_max_frac = aug["split"]["max_fraction"]
        self.split_min_pts = aug["split"]["min_points"]

        # --- Length augmentation ---
        # Without it, the two halves always hold exactly n//2 and n - n//2
        # observations, making sequence length a deterministic function of the
        # observation count. The model can then match the views on length
        # rather than on variability. Downsampling each half independently
        # breaks that shortcut.
        self.length_aug_enabled = aug["length"]["enabled"]
        self.length_aug_min_frac = aug["length"]["min_fraction"]
        self.length_aug_min_pts = aug["length"]["min_points"]

        # --- Periodogram ---
        # Computed only when the periodogram branch exists to receive it.
        self.pg_enabled = cfg["model"]["pg_encoder"]["enabled"]
        if self.pg_enabled:
            self.pg_p_min = pg["p_min"]
            self.pg_p_max = pg["p_max"]
            self.pg_n_bins = pg["n_bins"]
            self.pg_n_dense = pg["n_dense"]
            self.pg_norm = pg["normalization"]
            self.pg_method = pg["method"]
            self.pg_detrend_cfg = dict(pg["detrend"])

        # --- Sources ---
        meta = pd.read_csv(metadata_path)
        if split is not None and "split" in meta.columns:
            meta = meta[meta["split"] == split].reset_index(drop=True)

        self.meta = meta
        self.npz_files = meta["npz_file"].values
        self.n_sources = len(meta)

        if self.n_sources == 0:
            raise ValueError(
                f"No sources in {metadata_path}"
                + (f" for split '{split}'." if split else ".")
            )

        # Whether uncertainties are present is a property of the preprocessing
        # run, so one file settles it for the whole dataset.
        sample = np.load(self.data_dir / self.npz_files[0])
        self._has_errors = "magerr" in sample.files
        if self.include_errors and not self._has_errors:
            warnings.warn(
                "include_errors_in_input is true but the .npz files hold no "
                "'magerr' array, so no error channel will be fed to the model."
            )
            self.include_errors = False

        # Full-light-curve periodograms are identical every time they are
        # requested, so they are kept once computed. Only indices actually
        # evaluated end up here.
        self._full_pgram_cache = {}

    def set_global_scale(self, global_scale):
        """Provide the shared amplitude scale used by mag_normalization "global".

        Must be called before iteration in that mode. The value is fitted on
        the training split, so it is part of the trained model rather than of
        the config, and inference has to reuse the same number.
        """
        self.norm_kwargs["global_scale"] = global_scale

    def __len__(self):
        return self.n_sources

    # -------------------------------------------------------------------------
    #  Internals
    # -------------------------------------------------------------------------

    def _load(self, idx):
        """Load one preprocessed light curve."""
        data = np.load(self.data_dir / self.npz_files[idx])
        magerr = data["magerr"] if self._has_errors else None
        return data["mjd"], data["mag"], magerr

    def _normalize_errors(self, mag, magerr):
        """Scale uncertainties the same way the magnitudes were scaled.

        Returns None when there is nothing to scale. For log_amplitude the
        transform is non-linear, so the MAD is used as a reasonable stand-in.
        """
        if magerr is None or not self.include_errors:
            return None

        if self.norm_mode == "global":
            scale = self.norm_kwargs.get("global_scale", 1.0)
        else:
            scale = float(np.median(np.abs(mag - np.median(mag))))
            if scale < 1e-6:
                scale = float(np.std(mag))
            if scale < 1e-6:
                scale = 1.0

        return (magerr / scale).astype(np.float32)

    def _split_indices(self, n):
        """Divide n observations into two index sets.

        Symmetric mode cuts in half. Asymmetric mode draws the larger share
        from [0.5, max_fraction], clamped so the smaller half never falls
        below min_points, and flips a coin over which side is the larger one
        so that view "a" is not systematically longer than view "b". A light
        curve too short for both halves to reach min_points is cut in half
        instead.
        """
        perm = np.random.permutation(n)

        if self.split_asymmetric and n >= 2 * self.split_min_pts:
            f_max = max(0.5, min(self.split_max_frac,
                                 1.0 - self.split_min_pts / n))
            n_large = int(round(np.random.uniform(0.5, f_max) * n))
            n_large = min(max(n_large, n - n_large), n - self.split_min_pts)
            cut = n_large if np.random.rand() < 0.5 else n - n_large
        else:
            cut = n // 2

        return np.sort(perm[:cut]), np.sort(perm[cut:])

    def _length_augment(self, indices):
        """Randomly drop observations from one half, respecting the floor."""
        frac = np.random.uniform(self.length_aug_min_frac, 1.0)
        n_keep = max(int(len(indices) * frac), self.length_aug_min_pts)
        n_keep = min(n_keep, len(indices))
        if n_keep == len(indices):
            return indices
        keep = np.sort(np.random.choice(len(indices), n_keep, replace=False))
        return indices[keep]

    def sample_views(self, n):
        """Index sets of the two views drawn from a light curve of n points.

        The split, then independent length augmentation of each half, exactly
        as training draws them. Public so that other tools, the explorer in
        particular, show the views the model actually learns from rather than
        an approximation of them.
        """
        idx_a, idx_b = self._split_indices(n)
        if self.length_aug_enabled:
            idx_a = self._length_augment(idx_a)
            idx_b = self._length_augment(idx_b)
        return idx_a, idx_b

    def _periodogram(self, mjd, mag, magerr):
        """Periodogram of one subset, normalised and ready for the CNN."""
        power, _ = compute_periodogram(
            mjd, mag, magerr,
            p_min=self.pg_p_min, p_max=self.pg_p_max,
            n_bins=self.pg_n_bins, n_dense=self.pg_n_dense,
            detrend_cfg=self.pg_detrend_cfg, method=self.pg_method,
        )
        return normalize_periodogram(power, self.pg_norm)

    # -------------------------------------------------------------------------
    #  Access
    # -------------------------------------------------------------------------

    def __getitem__(self, idx):
        """Two views of source `idx`, resampled afresh on every access.

        Because the split is drawn here rather than precomputed, a source seen
        in two different epochs gives two different pairs of views. That is
        where the augmentation comes from.
        """
        mjd, mag, magerr = self._load(idx)

        # Normalise the full light curve first, so both halves share one
        # baseline and one scale.
        t_norm, mag_norm, _ = normalize(
            mjd, mag, mode=self.norm_mode, **self.norm_kwargs,
        )
        err_norm = self._normalize_errors(mag, magerr)

        idx_a, idx_b = self.sample_views(len(mjd))

        result = {
            "time_a": t_norm[idx_a], "mag_a": mag_norm[idx_a],
            "time_b": t_norm[idx_b], "mag_b": mag_norm[idx_b],
            "length_a": len(idx_a), "length_b": len(idx_b),
            "idx": idx,
        }

        if err_norm is not None:
            result["err_a"] = err_norm[idx_a]
            result["err_b"] = err_norm[idx_b]

        if self.pg_enabled:
            err_a = magerr[idx_a] if magerr is not None else None
            err_b = magerr[idx_b] if magerr is not None else None
            result["pgram_a"] = self._periodogram(mjd[idx_a], mag[idx_a], err_a)
            result["pgram_b"] = self._periodogram(mjd[idx_b], mag[idx_b], err_b)

        return result

    def get_full_lc(self, idx):
        """The whole light curve as a single view, for inference.

        No split and no augmentation: the model sees every observation and one
        periodogram computed from all of them, which is better resolved than
        either half-light-curve periodogram it was trained on.

        Returns
        -------
        dict
            time, mag, length, and err and periodogram where applicable.
        """
        mjd, mag, magerr = self._load(idx)

        t_norm, mag_norm, _ = normalize(
            mjd, mag, mode=self.norm_mode, **self.norm_kwargs,
        )

        result = {"time": t_norm, "mag": mag_norm, "length": len(mjd)}

        err_norm = self._normalize_errors(mag, magerr)
        if err_norm is not None:
            result["err"] = err_norm

        if self.pg_enabled:
            if idx not in self._full_pgram_cache:
                self._full_pgram_cache[idx] = self._periodogram(mjd, mag, magerr)
            result["periodogram"] = self._full_pgram_cache[idx]

        return result

    def get_metadata(self, idx):
        """Metadata row for source `idx`, as a dict."""
        return self.meta.iloc[idx].to_dict()


# =============================================================================
#  COLLATION
# =============================================================================

def collate_fn(batch):
    """Pad the two views to the longest in the batch and stack them.

    Light curves vary in length, so each view is padded to its own maximum and
    accompanied by a boolean mask marking the real observations. The mask is
    what stops attention from reading the padding. Periodograms are fixed
    length and need none of this.

    Returns
    -------
    dict of torch.Tensor
        time_a, mag_a, mask_a and their _b counterparts, plus err_* and
        pgram_* where present, and lengths_a, lengths_b, indices.
    """
    batch_size = len(batch)
    max_a = max(item["length_a"] for item in batch)
    max_b = max(item["length_b"] for item in batch)
    has_errors = "err_a" in batch[0]
    has_pgram = "pgram_a" in batch[0]

    out = {
        "time_a": torch.zeros(batch_size, max_a),
        "mag_a": torch.zeros(batch_size, max_a),
        "mask_a": torch.zeros(batch_size, max_a, dtype=torch.bool),
        "time_b": torch.zeros(batch_size, max_b),
        "mag_b": torch.zeros(batch_size, max_b),
        "mask_b": torch.zeros(batch_size, max_b, dtype=torch.bool),
        "lengths_a": torch.zeros(batch_size, dtype=torch.int64),
        "lengths_b": torch.zeros(batch_size, dtype=torch.int64),
        "indices": torch.zeros(batch_size, dtype=torch.int64),
    }
    if has_errors:
        out["err_a"] = torch.zeros(batch_size, max_a)
        out["err_b"] = torch.zeros(batch_size, max_b)
    if has_pgram:
        n_bins = len(batch[0]["pgram_a"])
        out["pgram_a"] = torch.zeros(batch_size, n_bins)
        out["pgram_b"] = torch.zeros(batch_size, n_bins)

    for i, item in enumerate(batch):
        for suffix, length, limit in (("a", item["length_a"], max_a),
                                      ("b", item["length_b"], max_b)):
            out[f"time_{suffix}"][i, :length] = torch.from_numpy(item[f"time_{suffix}"])
            out[f"mag_{suffix}"][i, :length] = torch.from_numpy(item[f"mag_{suffix}"])
            out[f"mask_{suffix}"][i, :length] = True
            out[f"lengths_{suffix}"][i] = length
            if has_errors:
                out[f"err_{suffix}"][i, :length] = torch.from_numpy(item[f"err_{suffix}"])
            if has_pgram:
                out[f"pgram_{suffix}"][i] = torch.from_numpy(item[f"pgram_{suffix}"])

        out["indices"][i] = item["idx"]

    return out
