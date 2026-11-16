"""
Embedding extraction.

Runs the trained model over whole light curves rather than split halves. At
training time the model sees two partial views of each source. At evaluation
it sees everything at once, together with a periodogram computed from every
observation, which is better resolved than either half it was trained on.

Author: Mate Madarasz
"""

import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class _FullLightCurves(Dataset):
    """Adapter exposing get_full_lc through the Dataset interface."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset.get_full_lc(idx)


def eval_collate_fn(batch):
    """Pad a batch of whole light curves and stack them.

    Same padding-plus-mask scheme as training, but with a single view.
    """
    batch_size = len(batch)
    max_len = max(item["length"] for item in batch)
    has_pgram = "periodogram" in batch[0]
    has_err = "err" in batch[0]

    out = {
        "time": torch.zeros(batch_size, max_len),
        "mag": torch.zeros(batch_size, max_len),
        "mask": torch.zeros(batch_size, max_len, dtype=torch.bool),
    }
    if has_err:
        out["err"] = torch.zeros(batch_size, max_len)

    for i, item in enumerate(batch):
        length = item["length"]
        out["time"][i, :length] = torch.from_numpy(item["time"])
        out["mag"][i, :length] = torch.from_numpy(item["mag"])
        out["mask"][i, :length] = True
        if has_err:
            out["err"][i, :length] = torch.from_numpy(item["err"])

    if has_pgram:
        out["periodogram"] = torch.stack(
            [torch.from_numpy(item["periodogram"]) for item in batch]
        )

    return out


def extract_embeddings(model, dataset, device, batch_size=64, parallel=False,
                       progress=False, desc="  embedding"):
    """Embed every source in `dataset`.

    Parameters
    ----------
    model : ContrastiveModel
    dataset : SplitHalfDataset
    device : torch.device
    batch_size : int
    parallel : bool
        True spreads the periodogram computation across DataLoader workers.
        False keeps it in this process, where the dataset's own cache makes
        repeated passes over the same sources cheap. So: parallel for the
        final evaluation, sequential for the per-epoch one.
    progress : bool
        Show a progress bar. Worth it for the final pass, which is slow
        enough to look like a hang.
    desc : str
        Progress bar label.

    Returns
    -------
    np.ndarray (n_sources, d_embed)
    """
    model.eval()

    if parallel:
        n_workers = max(1, (os.cpu_count() or 2) // 2)
        loader = DataLoader(
            _FullLightCurves(dataset), batch_size=batch_size, shuffle=False,
            collate_fn=eval_collate_fn, num_workers=n_workers,
            pin_memory=torch.cuda.is_available(),
        )
        batches = loader
        n_batches = len(loader)
    else:
        def sequential():
            for start in range(0, len(dataset), batch_size):
                stop = min(start + batch_size, len(dataset))
                yield eval_collate_fn(
                    [dataset.get_full_lc(i) for i in range(start, stop)]
                )

        batches = sequential()
        n_batches = (len(dataset) + batch_size - 1) // batch_size

    if progress:
        from tqdm import tqdm
        batches = tqdm(batches, total=n_batches, desc=desc, unit="batch",
                       leave=False)

    embeddings = []
    with torch.no_grad():
        for batch in batches:
            kwargs = {key: batch[key].to(device)
                      for key in ("time", "mag", "mask")}
            for optional in ("periodogram", "err"):
                if optional in batch:
                    kwargs[optional] = batch[optional].to(device)
            embeddings.append(model.encode(**kwargs).cpu().numpy())

    return np.concatenate(embeddings, axis=0)
