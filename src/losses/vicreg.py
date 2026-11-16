"""
VICReg loss for split-half contrastive learning.

Variance-Invariance-Covariance Regularisation (Bardes et al. 2022), with three
complementary terms:

  invariance   pulls the embeddings of a source's two halves together, so the
               representation is stable across different temporal subsets of
               the same source
  variance     keeps the standard deviation of each embedding dimension above
               a threshold, which is what prevents the trivial solution where
               every source maps to the same point
  covariance   decorrelates pairs of dimensions, so they encode different
               aspects of the variability rather than repeating each other

Note that all three terms are element-wise means, that is, averaged over the
embedding dimensions as well as the batch.

Three modes decide which embeddings the terms apply to:

  "branches"   each branch independently. No cross-branch decorrelation, so
               each branch specialises freely.
  "fused"      the fused embedding only. Branch dimensions are decorrelated
               against each other, so the branches compete for capacity.
  "combined"   both. Each branch stays well-conditioned on its own while the
               fused embedding does too. This is what the published model
               uses: with "fused" alone, branch dimensions could collapse
               before reaching the fusion layer, and with no fusion layer at
               all the model cannot learn cross-modal relationships.

Branches are detected from the model output by name, so a new modality needs
no change here: emit "{name}_emb_a" and "{name}_emb_b" and it is picked up.

Author: Mate Madarasz
"""

import warnings

import torch
import torch.nn as nn

LOSS_MODES = ("branches", "fused", "combined")

# Guards the regularised standard deviation against a zero variance, where the
# gradient would otherwise be undefined.
VAR_EPS = 1e-4


def _off_diagonal(matrix):
    """Flattened off-diagonal elements of a square matrix."""
    n = matrix.shape[0]
    return matrix.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def vicreg_components(z_a, z_b, var_gamma=1.0):
    """The three VICReg terms for one pair of embeddings.

    Parameters
    ----------
    z_a, z_b : torch.Tensor (B, D)
        Embeddings of the two views.
    var_gamma : float
        Target standard deviation per dimension.

    Returns
    -------
    inv_loss, var_loss, cov_loss : torch.Tensor
        The three scalar terms, unweighted.
    metrics : dict
        Detached values for logging.
    """
    batch_size, d = z_a.shape

    inv_loss = ((z_a - z_b) ** 2).mean()

    std_a = torch.sqrt(z_a.var(dim=0) + VAR_EPS)
    std_b = torch.sqrt(z_b.var(dim=0) + VAR_EPS)
    var_loss = (torch.relu(var_gamma - std_a).mean()
                + torch.relu(var_gamma - std_b).mean())

    z_a_centred = z_a - z_a.mean(dim=0)
    z_b_centred = z_b - z_b.mean(dim=0)
    cov_a = (z_a_centred.T @ z_a_centred) / max(batch_size - 1, 1)
    cov_b = (z_b_centred.T @ z_b_centred) / max(batch_size - 1, 1)
    cov_loss = (_off_diagonal(cov_a).pow(2).sum() / d
                + _off_diagonal(cov_b).pow(2).sum() / d)

    with torch.no_grad():
        metrics = {
            "inv": inv_loss.item(),
            "var": var_loss.item(),
            "cov": cov_loss.item(),
            "std_mean": ((std_a.mean() + std_b.mean()) / 2).item(),
            "std_min": min(std_a.min().item(), std_b.min().item()),
        }

    return inv_loss, var_loss, cov_loss, metrics


class VICRegLoss(nn.Module):
    """VICReg objective over a model's output embeddings.

    Parameters
    ----------
    mode : str
        One of LOSS_MODES.
    sim_weight, var_weight, cov_weight : float
        Weights of the invariance, variance and covariance terms. Because the
        terms are normalised as described above, these values are not
        comparable with implementations that normalise differently.
    var_gamma : float
        Target standard deviation per dimension for the variance term.
    """

    def __init__(self, mode="combined", sim_weight=5.0, var_weight=25.0,
                 cov_weight=5.0, var_gamma=0.2):
        super().__init__()

        if mode not in LOSS_MODES:
            raise ValueError(
                f"Unknown loss mode: '{mode}'. Use one of {list(LOSS_MODES)}."
            )

        self.mode = mode
        self.sim_weight = sim_weight
        self.var_weight = var_weight
        self.cov_weight = cov_weight
        self.var_gamma = var_gamma

        if var_weight == 0:
            warnings.warn(
                "loss.var_weight is 0. The variance term is what prevents "
                "collapse, so without it the model will most likely map every "
                "source to the same point."
            )

    def _weighted_sum(self, inv, var, cov):
        return (self.sim_weight * inv
                + self.var_weight * var
                + self.cov_weight * cov)

    @staticmethod
    def _detect_branches(output):
        """Branch names present in the model output, from the key naming."""
        branches = []
        for key in output:
            if key.endswith("_emb_a") and key != "emb_a":
                name = key[: -len("_emb_a")]
                if f"{name}_emb_b" in output:
                    branches.append(name)
        return sorted(branches)

    def forward(self, output):
        """Total loss and metrics for one batch.

        Parameters
        ----------
        output : dict
            Model output. Needs emb_a and emb_b for "fused" and "combined",
            and per-branch embeddings for "branches" and "combined".

        Returns
        -------
        loss : torch.Tensor
        metrics : dict
        """
        metrics = {}
        branches = self._detect_branches(output)

        if self.mode in ("fused", "combined"):
            if "emb_a" not in output or "emb_b" not in output:
                raise ValueError(
                    f"loss mode '{self.mode}' needs the fused embedding, but "
                    f"the model output has no 'emb_a'/'emb_b'. This happens "
                    f"with projection mode 'separate', which builds no fusion "
                    f"layer; use loss mode 'branches' instead."
                )
            inv, var, cov, m = vicreg_components(
                output["emb_a"], output["emb_b"], self.var_gamma,
            )
            loss = self._weighted_sum(inv, var, cov)

            prefix = "fused_" if self.mode == "combined" else ""
            for key, value in m.items():
                metrics[f"{prefix}{key}"] = value
        else:
            loss = torch.zeros((), device=output["emb_a"].device
                               if "emb_a" in output
                               else output[f"{branches[0]}_emb_a"].device)

        if self.mode in ("branches", "combined"):
            if not branches:
                raise ValueError(
                    f"loss mode '{self.mode}' needs per-branch embeddings, but "
                    f"none were found in the model output. Expected keys like "
                    f"'lc_emb_a' and 'pg_emb_a'."
                )

            for name in branches:
                inv, var, cov, m = vicreg_components(
                    output[f"{name}_emb_a"], output[f"{name}_emb_b"],
                    self.var_gamma,
                )
                loss = loss + self._weighted_sum(inv, var, cov)
                for key, value in m.items():
                    metrics[f"{name}_{key}"] = value

        # Summary values, so that logging is the same shape whatever the mode.
        if self.mode == "branches":
            metrics["inv"] = sum(metrics[f"{n}_inv"] for n in branches) / len(branches)
            metrics["std_min"] = min(metrics[f"{n}_std_min"] for n in branches)
        elif self.mode == "combined":
            metrics["inv"] = metrics["fused_inv"]
            metrics["std_min"] = metrics["fused_std_min"]

        metrics["total_loss"] = loss.item()
        return loss, metrics
