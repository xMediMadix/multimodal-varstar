"""
Light curve encoder.

A Transformer over the raw, irregularly sampled time series. Self-attention
suits this input because it relates any pair of observations regardless of
their separation in time, so neither a fixed cadence nor a fixed sequence
length is required. A learned attention pooling then compresses the
variable-length sequence to a fixed-size vector.

Author: Mate Madarasz
"""

import torch
import torch.nn as nn


class AttentionPooling(nn.Module):
    """Compress a variable-length sequence to a fixed-size vector.

    One or more learned query vectors attend over all positions, so the output
    size does not depend on the input length and the network learns which
    observations are worth weighting rather than averaging everything equally.

    With several queries, each attends independently and their outputs are
    concatenated, letting different queries specialise. The published model
    uses a single query.

    Parameters
    ----------
    d_model : int
        Token and query dimension.
    n_queries : int
        Number of learned queries. Output is (B, n_queries * d_model).
    """

    def __init__(self, d_model, n_queries=1):
        super().__init__()
        self.n_queries = n_queries
        self.queries = nn.Parameter(torch.randn(1, n_queries, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, num_heads=1, batch_first=True)

    def forward(self, x, mask=None):
        """
        Parameters
        ----------
        x : (B, L, d_model)
        mask : (B, L) bool, True marks a real observation, False padding.

        Returns
        -------
        (B, d_model) with one query, (B, n_queries * d_model) otherwise.
        """
        batch_size = x.size(0)
        queries = self.queries.expand(batch_size, -1, -1)
        padding_mask = ~mask if mask is not None else None
        out, _ = self.attn(queries, x, x, key_padding_mask=padding_mask)
        if self.n_queries == 1:
            return out.squeeze(1)
        return out.reshape(batch_size, -1)


class LCEncoder(nn.Module):
    """Transformer encoder over (time, magnitude) observations.

    Each observation becomes one token. Time is encoded either jointly with
    magnitude through a single linear layer, or through learnable Fourier
    features that are summed with a separate magnitude projection. The latter
    gives the network explicit temporal structure and lets it discover which
    timescales matter, rather than inferring everything from raw values.

    Parameters
    ----------
    d_model : int
        Transformer width. Must be even for "learnable_fourier", which builds
        d_model dimensions from d_model // 2 sine and cosine pairs.
    n_heads : int
        Attention heads.
    n_layers : int
        Transformer layers.
    d_ff : int
        Feed-forward width inside each layer.
    dropout : float
        Dropout rate.
    input_dim : int
        Features per observation: 2 for (time, mag), 3 to add the uncertainty.
        Feeding uncertainties is usually a bad idea, since they correlate with
        apparent brightness and the network will use them as a shortcut.
    time_encoding : str
        "joint_linear" projects the stacked features in one step.
        "learnable_fourier" encodes time through learned frequencies and
        phases and adds a separate magnitude projection.
    n_pool_queries : int
        Attention pooling queries. Output width is d_model * n_pool_queries.
    """

    def __init__(self, d_model=128, n_heads=4, n_layers=3, d_ff=256,
                 dropout=0.1, input_dim=2, time_encoding="joint_linear",
                 n_pool_queries=1):
        super().__init__()
        self.d_model = d_model
        self.input_dim = input_dim
        self.time_encoding = time_encoding
        self.n_pool_queries = n_pool_queries

        if time_encoding == "joint_linear":
            self.input_proj = nn.Linear(input_dim, d_model)

        elif time_encoding == "learnable_fourier":
            if d_model % 2 != 0:
                raise ValueError(
                    f"time_encoding 'learnable_fourier' needs an even d_model, "
                    f"because it concatenates d_model // 2 sine and cosine "
                    f"terms. Got d_model = {d_model}."
                )
            n_freq = d_model // 2
            self.time_freq = nn.Parameter(torch.randn(n_freq) * 0.1)
            self.time_phase = nn.Parameter(torch.zeros(n_freq))
            self.mag_proj = nn.Linear(1, d_model)
            if input_dim == 3:
                self.err_proj = nn.Linear(1, d_model)
        else:
            raise ValueError(
                f"Unknown time_encoding: '{time_encoding}'. "
                f"Use 'joint_linear' or 'learnable_fourier'."
            )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(d_model)
        self.pool = AttentionPooling(d_model, n_queries=n_pool_queries)

        self.d_out = d_model * n_pool_queries

    def forward(self, time, mag, mask, err=None):
        """
        Parameters
        ----------
        time, mag : (B, L) float
        mask : (B, L) bool, True marks a real observation.
        err : (B, L) float or None

        Returns
        -------
        (B, d_out)
        """
        if self.time_encoding == "joint_linear":
            if err is not None and self.input_dim == 3:
                x = torch.stack([time, mag, err], dim=-1)
            else:
                x = torch.stack([time, mag], dim=-1)
            x = self.input_proj(x)

        else:  # learnable_fourier
            angles = time.unsqueeze(-1) * self.time_freq + self.time_phase
            time_enc = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
            x = time_enc + self.mag_proj(mag.unsqueeze(-1))
            if err is not None and self.input_dim == 3:
                x = x + self.err_proj(err.unsqueeze(-1))

        x = self.transformer(x, src_key_padding_mask=~mask)
        x = self.norm(x)
        return self.pool(x, mask)
