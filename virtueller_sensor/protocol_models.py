"""Channel-aware Transformer inputs for the fixed KES 27 protocol."""

from math import ceil

import torch
from torch import nn
from torch.nn import functional as F

from image_data import IMAGE_SIZE
from models import FFTP_TIME_PATCH_WIDTH, VibrationClassifier
from preprocessing import ANALYSIS_WINDOW_COUNT, SPECTRUM_BINS


PATCH_SIZE = 16
WIDTH = 64
DEPTH = 2
HEAD_DROPOUT = 0.15
# Adjust the first V1 encoder's feedforward width to match trainable capacity.
V1_FEEDFORWARD_WIDTH = {"vit": 367, "temporal": 117, "fftp": 176}


def architecture(family, representation, head_sizes):
    is_png = representation == "png"
    return {
        "family": family,
        "channels": 1 if is_png else 5,
        "frequency_time_size": list(IMAGE_SIZE if is_png else (SPECTRUM_BINS, ANALYSIS_WINDOW_COUNT)),
        "time_first": not is_png,
        "head_sizes": list(head_sizes),
        "width": WIDTH,
        "depth": DEPTH,
        "head_dropout": HEAD_DROPOUT,
        "patch_size": PATCH_SIZE,
        "time_patch_width": FFTP_TIME_PATCH_WIDTH,
        "v1_feedforward_width": V1_FEEDFORWARD_WIDTH[family] if is_png else None,
    }


class ProtocolSpectrogramClassifier(VibrationClassifier):
    """Preserve the vibration-channel dimension until embedding or sensor fusion."""

    def __init__(self, family, channels, frequency_time_size, time_first, head_sizes, width, depth,
                 head_dropout, patch_size, time_patch_width, v1_feedforward_width):
        frequency, time = frequency_time_size
        if family == "vit":
            padded_frequency = ceil(frequency / patch_size) * patch_size
            padded_time = ceil(time / patch_size) * patch_size
            tokens = (padded_frequency // patch_size) * (padded_time // patch_size) + 1
            super().__init__("transformer", tokens, 1, head_sizes, width, depth, head_dropout=head_dropout)
            self.embedding = nn.Conv2d(channels, width, kernel_size=patch_size, stride=patch_size)
            self.padding = (0, padded_time - time, 0, padded_frequency - frequency)
            self.class_token = nn.Parameter(torch.zeros(1, 1, width))
            nn.init.trunc_normal_(self.class_token, std=0.02)
            if v1_feedforward_width is not None:
                self.encoder.layers.insert(0, nn.TransformerEncoderLayer(
                    width, 4, dim_feedforward=v1_feedforward_width, dropout=0.1,
                    activation="gelu", batch_first=True, norm_first=True,
                ))
                self.encoder.num_layers += 1
        else:
            patch_width = time_patch_width if family == "fftp" else 1
            tokens = ceil(time / patch_width)
            super().__init__("transformer", tokens, frequency * patch_width, head_sizes, width, depth,
                             channels=channels, head_dropout=head_dropout, channel_fusion="temporal-linear")
            self.padding = (0, tokens * patch_width - time)
            if v1_feedforward_width is not None:
                self.temporal_fusion.temporal_encoder = nn.TransformerEncoderLayer(
                    width // 2, 2, dim_feedforward=v1_feedforward_width, dropout=0.1,
                    activation="gelu", batch_first=True, norm_first=True,
                )
        self.spectrogram_family = family
        self.spectrogram_shape = (channels, frequency, time)
        self.time_first = time_first
        self.time_patch_width = time_patch_width

    def forward(self, inputs):
        planes = inputs.transpose(-1, -2) if self.time_first else inputs
        if planes.ndim != 4 or planes.shape[1:] != self.spectrogram_shape:
            raise ValueError(f"Expected spectrogram planes of shape {self.spectrogram_shape}.")
        if self.spectrogram_family == "vit":
            patches = self.embedding(F.pad(planes, self.padding)).flatten(2).transpose(1, 2)
            cls = self.class_token.expand(len(patches), -1, -1).to(patches.dtype)
            encoded = self.encoder(torch.cat((cls, patches), dim=1) + self.position)
            embedding = self.head_dropout(self.normalization(encoded[:, 0]))
            return tuple(head(embedding) for head in self.heads)
        if self.spectrogram_family == "fftp":
            width = self.time_patch_width
            planes = F.pad(planes, self.padding).unfold(-1, width, width).transpose(2, 3).flatten(3)
            return super().forward(planes)
        return super().forward(planes.transpose(-1, -2))
