"""
The contrastive model.

Wires the branch encoders together and produces the embedding that the VICReg
objective is computed on. Both halves of a source pass through the same
shared-weight encoders, so the two embeddings are directly comparable.

Three ways to combine the branches:

  "joint"         concatenate the raw encoder outputs and learn a fusion to
                  d_embed. A single embedding dimension can then encode a
                  cross-modal feature, such as a strong peak near three days
                  together with a sinusoidal shape.

  "separate"      project each branch independently and concatenate. The
                  embedding is partitioned by modality and each half stays
                  interpretable, at the cost of no cross-modal learning.

  "project_fuse"  project each branch, then fuse. When both projection widths
                  equal the encoder outputs, the projections are identities
                  and this reduces exactly to "joint". The published model is
                  in that configuration: project_fuse kept the projection
                  widths tunable during development, and the final choice of
                  identity makes it equivalent to joint.

Author: Mate Madarasz
"""

import math

import torch
import torch.nn as nn

from src.models.lc_encoder import LCEncoder
from src.models.pg_encoder import PeriodogramResNet

PROJECTION_MODES = ("joint", "separate", "project_fuse")


def _build_gradual_mlp(d_in, d_out, max_compression_ratio=4.0):
    """Compress d_in to d_out in as few layers as the ratio limit allows.

    The layer count follows from max_compression_ratio rather than being set
    by hand, with a geometric progression so that each step compresses by the
    same factor. A ratio of 2 with 96 inputs and 16 outputs gives 96, 52, 29,
    16; a ratio of 4 gives 96, 28, 16. Equal dimensions give an identity, so
    no parameters are spent on a layer that has nothing to do.

    Depth here is not free: in the architecture experiments behind the paper,
    extra fusion layers let the model memorise training sources and diverge
    from the validation loss within a few epochs.
    """
    if d_in == d_out:
        return nn.Identity()
    if d_in < d_out:
        return nn.Sequential(nn.Linear(d_in, d_out), nn.GELU())

    total_ratio = d_in / d_out
    n_layers = max(1, math.ceil(
        math.log(total_ratio) / math.log(max_compression_ratio)
    ))
    per_layer_ratio = total_ratio ** (1.0 / n_layers)

    layers = []
    d = d_in
    for i in range(n_layers):
        d_next = d_out if i == n_layers - 1 else max(
            int(round(d / per_layer_ratio)), d_out
        )
        layers.extend([nn.Linear(d, d_next), nn.GELU()])
        d = d_next

    return nn.Sequential(*layers)


def _build_projection(d_in, d_out):
    """One branch projection, or an identity when the widths already match."""
    if d_in == d_out:
        return nn.Identity()
    return nn.Sequential(nn.Linear(d_in, d_out), nn.GELU())


class ContrastiveModel(nn.Module):
    """Two-branch encoder producing one embedding per light curve.

    Either branch can be disabled, which is how the modality comparison in the
    paper was run.

    Parameters
    ----------
    d_model, n_heads, n_layers, d_ff : int
        Light curve Transformer geometry.
    input_dim : int
        2 for (time, mag), 3 to include the uncertainty.
    time_encoding : str
        "joint_linear" or "learnable_fourier".
    n_pool_queries : int
        Attention pooling queries in the light curve branch.
    pg_enabled : bool
        Whether to build the periodogram branch.
    pg_channels : list of int or None
        Periodogram channel progression.
    projection : str
        One of PROJECTION_MODES.
    d_lc_proj, d_pg_proj : int
        Per-branch projection widths, used by "separate" and "project_fuse".
        Setting either equal to its encoder output gives an identity.
    d_embed : int
        Final embedding width, used by "joint" and "project_fuse". Under
        "separate" the embedding is d_lc_proj + d_pg_proj instead.
    max_compression_ratio : float
        Maximum compression per fusion layer, which sets the fusion depth.
    dropout : float
        Shared dropout rate.
    lc_enabled : bool
        Whether to build the light curve branch.
    """

    def __init__(self,
                 d_model=128, n_heads=4, n_layers=3, d_ff=256, input_dim=2,
                 time_encoding="joint_linear", n_pool_queries=1,
                 pg_enabled=True, pg_channels=None,
                 projection="separate",
                 d_lc_proj=32, d_pg_proj=16, d_embed=8,
                 max_compression_ratio=4.0,
                 dropout=0.1,
                 lc_enabled=True):
        super().__init__()

        if projection not in PROJECTION_MODES:
            raise ValueError(
                f"Unknown projection mode: '{projection}'. "
                f"Use one of {list(PROJECTION_MODES)}."
            )
        if not lc_enabled and not pg_enabled:
            raise ValueError(
                "Both branches are disabled, so the model has no input."
            )

        self.projection_mode = projection
        self.pg_enabled = pg_enabled
        self.lc_enabled = lc_enabled
        self.d_model = d_model

        # --- Branch encoders ---
        d_lc_out = 0
        if lc_enabled:
            self.lc_encoder = LCEncoder(
                d_model=d_model, n_heads=n_heads, n_layers=n_layers,
                d_ff=d_ff, dropout=dropout, input_dim=input_dim,
                time_encoding=time_encoding, n_pool_queries=n_pool_queries,
            )
            d_lc_out = self.lc_encoder.d_out

        d_pg_out = 0
        if pg_enabled:
            self.pg_encoder = PeriodogramResNet(
                pg_channels=pg_channels, dropout=dropout,
            )
            d_pg_out = self.pg_encoder.d_out

        # --- Projections ---
        # "joint" fuses the raw encoder outputs, so it builds no projections
        # at all. The other two modes project each branch first.
        if projection in ("separate", "project_fuse"):
            if lc_enabled:
                self.lc_proj = _build_projection(d_lc_out, d_lc_proj)
            if pg_enabled:
                self.pg_proj = _build_projection(d_pg_out, d_pg_proj)
            d_concat = ((d_lc_proj if lc_enabled else 0)
                        + (d_pg_proj if pg_enabled else 0))
        else:
            d_concat = d_lc_out + d_pg_out

        # --- Fusion ---
        if projection == "separate":
            # The concatenation is the embedding; there is nothing to fuse.
            self.d_embed = d_concat
        else:
            self.fusion_head = _build_gradual_mlp(
                d_concat, d_embed, max_compression_ratio,
            )
            self.d_embed = d_embed

    # -------------------------------------------------------------------------
    #  Encoding
    # -------------------------------------------------------------------------

    def _encode_branches(self, time=None, mag=None, mask=None,
                         periodogram=None, err=None):
        """Encode one view and return the branch and fused embeddings.

        The branch embeddings are returned as well as the fused one because
        the VICReg loss can be applied to each branch independently, which
        keeps a branch from collapsing before it reaches the fusion layer.
        """
        result = {}
        parts = []

        if self.lc_enabled and time is not None:
            lc = self.lc_encoder(time, mag, mask, err=err)
            if hasattr(self, "lc_proj"):
                lc = self.lc_proj(lc)
            result["lc_emb"] = lc
            parts.append(lc)

        if self.pg_enabled and periodogram is not None:
            pg = self.pg_encoder(periodogram)
            if hasattr(self, "pg_proj"):
                pg = self.pg_proj(pg)
            result["pg_emb"] = pg
            parts.append(pg)

        if not parts:
            raise ValueError(
                "No branch received input. Check that the batch carries the "
                "keys the enabled branches expect."
            )

        combined = torch.cat(parts, dim=-1)
        result["emb"] = (self.fusion_head(combined)
                         if hasattr(self, "fusion_head") else combined)
        return result

    def encode(self, time, mag, mask, periodogram=None, err=None):
        """Embed a full light curve, as used at inference time.

        Returns
        -------
        (B, d_embed)
        """
        return self._encode_branches(time, mag, mask, periodogram, err)["emb"]

    def forward(self, batch, device):
        """Embed both halves of every source in a training batch.

        Returns
        -------
        dict
            emb_a and emb_b, plus lc_emb_a/lc_emb_b and pg_emb_a/pg_emb_b for
            whichever branches are enabled. The loss detects branches from
            these key names.
        """
        def view_kwargs(suffix):
            kwargs = {
                "time": batch[f"time_{suffix}"].to(device),
                "mag": batch[f"mag_{suffix}"].to(device),
                "mask": batch[f"mask_{suffix}"].to(device),
            }
            if f"pgram_{suffix}" in batch:
                kwargs["periodogram"] = batch[f"pgram_{suffix}"].to(device)
            if f"err_{suffix}" in batch:
                kwargs["err"] = batch[f"err_{suffix}"].to(device)
            return kwargs

        result_a = self._encode_branches(**view_kwargs("a"))
        result_b = self._encode_branches(**view_kwargs("b"))

        output = {"emb_a": result_a["emb"], "emb_b": result_b["emb"]}
        for name in ("lc_emb", "pg_emb"):
            if name in result_a:
                output[f"{name}_a"] = result_a[name]
                output[f"{name}_b"] = result_b[name]
        return output

    # -------------------------------------------------------------------------
    #  Reporting
    # -------------------------------------------------------------------------

    def count_parameters(self):
        """Parameter count per component, plus the total."""
        lc = (sum(p.numel() for p in self.lc_encoder.parameters())
              if self.lc_enabled else 0)
        pg = (sum(p.numel() for p in self.pg_encoder.parameters())
              if self.pg_enabled else 0)
        total = sum(p.numel() for p in self.parameters())

        counts = {}
        if self.lc_enabled:
            counts["lc_encoder"] = lc
        if self.pg_enabled:
            counts["pg_encoder"] = pg
        counts["projection"] = total - lc - pg
        counts["total"] = total
        return counts

    def architecture_summary(self, n_bins=None):
        """Readable description of the architecture as actually built.

        Parameters
        ----------
        n_bins : int or None
            Periodogram length, for the summary line only. The encoder is
            length-agnostic, so this is passed in by the caller from the
            config rather than being known here.
        """
        lines = ["\nArchitecture:"]

        if self.lc_enabled:
            enc = self.lc_encoder
            layer = enc.transformer.layers[0]
            lines.append(
                f"  LC encoder: ({enc.input_dim} features) -> "
                f"Transformer(d={enc.d_model}, h={layer.self_attn.num_heads}, "
                f"L={len(enc.transformer.layers)}, "
                f"ff={layer.linear1.out_features}) -> AttPool -> {enc.d_out}D"
            )
            lines.append(f"  LC proj:    {self._describe_projection('lc_proj', enc.d_out)}")
        else:
            lines.append("  LC encoder: disabled")

        if self.pg_enabled:
            pg = self.pg_encoder
            stem_ch = pg.stem[0].out_channels
            steps, in_ch = [], stem_ch
            for block in pg.res_blocks:
                out_ch = block.conv1.out_channels
                steps.append(f"{in_ch}->{out_ch}")
                in_ch = out_ch
            length = f"{n_bins} bins" if n_bins else "periodogram"
            lines.append(
                f"  PG encoder: ({length}) -> Stem({stem_ch}) -> "
                f"ResBlocks({', '.join(steps)}) -> MaxPool -> {pg.d_out}D"
            )
            lines.append(f"  PG proj:    {self._describe_projection('pg_proj', pg.d_out)}")
        else:
            lines.append("  PG encoder: disabled")

        if hasattr(self, "fusion_head"):
            if isinstance(self.fusion_head, nn.Identity):
                lines.append("  Fusion:     identity")
            else:
                dims = []
                for module in self.fusion_head:
                    if isinstance(module, nn.Linear):
                        if not dims:
                            dims.append(module.in_features)
                        dims.append(module.out_features)
                lines.append(f"  Fusion:     {' -> '.join(str(d) for d in dims)}")
        else:
            lines.append("  Fusion:     none (branches concatenated)")

        lines.append(f"  Embedding:  {self.d_embed}D")
        lines.append(f"  Mode:       {self.projection_mode}")
        return "\n".join(lines)

    def _describe_projection(self, name, d_in):
        """One-line description of a branch projection."""
        if not hasattr(self, name):
            return f"{d_in}D (none, fused directly)"
        module = getattr(self, name)
        if isinstance(module, nn.Identity):
            return f"{d_in}D (identity)"
        return f"{d_in}D -> {module[0].out_features}D"
