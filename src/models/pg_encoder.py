"""
Periodogram encoder.

A one-dimensional ResNet over the binned GLS power spectrum. Unlike the light
curve, the periodogram is a fixed-length signal on a regular grid, which is
exactly what a convolutional network is good at.

Two choices are deliberate and worth keeping if you adapt this:

Group normalisation rather than batch normalisation. Within a batch, the
periodograms of periodic variables are mostly flat noise floor with a few
sharp peaks, so they look structurally alike. Batch statistics would average
over those flat profiles and wash out the peak differences that distinguish
sources. Group normalisation computes statistics inside each sample and
preserves them.

Max pooling rather than mean pooling at the output. The discriminative
information in a periodogram sits in the peaks, and averaging would dilute it
across hundreds of uninformative noise bins.

Author: Mate Madarasz
"""

import torch.nn as nn


class ResBlock1d(nn.Module):
    """Residual block: conv, norm, ReLU, conv, norm, add the skip, ReLU.

    The skip path becomes a 1x1 convolution whenever the channel count or the
    length changes, so that the addition is well defined.

    Parameters
    ----------
    in_ch, out_ch : int
        Input and output channels.
    stride : int
        Stride of the first convolution. 2 halves the length.
    """

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        n_groups = min(8, out_ch)

        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.GroupNorm(num_groups=n_groups, num_channels=out_ch)

        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.GroupNorm(num_groups=n_groups, num_channels=out_ch)

        self.relu = nn.ReLU()

        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride),
                nn.GroupNorm(num_groups=n_groups, num_channels=out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.skip(x))


class PeriodogramResNet(nn.Module):
    """1D ResNet over the binned power spectrum.

    A wide-kernel stem gives the first layer a broad receptive field, enough to
    see a dominant peak together with its nearby harmonics. Each residual block
    then halves the length, so deeper layers relate increasingly distant
    features, such as the spacing between a fundamental period and its
    harmonics.

    Parameters
    ----------
    pg_channels : list of int or None
        Channel progression. The first element is the stem output, the rest
        are the residual block outputs, one block each. The last element is
        the encoder output width. Defaults to [16, 32, 64, 64].
    dropout : float
        Dropout applied after pooling.
    """

    def __init__(self, pg_channels=None, dropout=0.1):
        super().__init__()

        if pg_channels is None:
            pg_channels = [16, 32, 64, 64]
        if len(pg_channels) < 2:
            raise ValueError(
                f"pg_channels needs at least a stem and one residual block, "
                f"got {pg_channels}."
            )

        stem_ch = pg_channels[0]
        self.stem = nn.Sequential(
            nn.Conv1d(1, stem_ch, kernel_size=7, stride=2, padding=3),
            nn.GroupNorm(num_groups=min(4, stem_ch), num_channels=stem_ch),
            nn.ReLU(),
        )

        blocks = []
        in_ch = stem_ch
        for out_ch in pg_channels[1:]:
            blocks.append(ResBlock1d(in_ch, out_ch, stride=2))
            in_ch = out_ch
        self.res_blocks = nn.Sequential(*blocks)

        self.pool = nn.AdaptiveMaxPool1d(1)
        self.dropout = nn.Dropout(dropout)

        self.d_out = pg_channels[-1]

    def forward(self, periodogram):
        """
        Parameters
        ----------
        periodogram : (B, n_bins) float

        Returns
        -------
        (B, d_out)
        """
        x = periodogram.unsqueeze(1)
        x = self.stem(x)
        x = self.res_blocks(x)
        x = self.pool(x).squeeze(-1)
        return self.dropout(x)
