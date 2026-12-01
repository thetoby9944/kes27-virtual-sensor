"""Temporal, ViT and FFTP Transformers for (channel, frequency, time) spectrograms."""

from math import ceil

import torch
from torch import nn
from torch.nn import functional as F


def encoder_layer(width, heads, feedforward):
    return nn.TransformerEncoderLayer(width, heads, dim_feedforward=feedforward, dropout=0.1, activation="gelu",
                                      batch_first=True, norm_first=True)


class TemporalChannelFusion(nn.Module):
    """Encode each vibration channel over time, then combine the channels linearly at every time step."""

    def __init__(self, channels, tokens, embedding_width, output_width):
        super().__init__()
        self.channel_identity = nn.Parameter(torch.empty(channels, 1, embedding_width))
        self.position = nn.Parameter(torch.empty(1, tokens, embedding_width))
        nn.init.trunc_normal_(self.channel_identity, std=0.02)
        nn.init.trunc_normal_(self.position, std=0.02)
        self.temporal_encoder = encoder_layer(embedding_width, 2, 2 * embedding_width)
        self.channel_weights = nn.Parameter(torch.empty(channels, embedding_width, output_width))
        bound = (channels * embedding_width) ** -0.5
        nn.init.uniform_(self.channel_weights, -bound, bound)

    def forward(self, embeddings):
        encoded = embeddings + self.channel_identity + self.position
        encoded = self.temporal_encoder(encoded.flatten(0, 1)).reshape_as(embeddings)
        return torch.einsum("bctd,cdf->btf", encoded, self.channel_weights)


class SpectrogramTransformer(nn.Module):
    """Classify a spectrogram with one of three tokenizations and one linear head per target.

    temporal: one token per time step. fftp: one token per group of time steps. Both embed every vibration
    channel separately and fuse the channels before the shared encoder. vit: square patches over all channels
    plus a class token. The single-channel V1 inputs get one wider encoder layer to match trainable capacity.
    """

    def __init__(self, family, channels, frequency_time_size, time_first, head_sizes, width, depth,
                 head_dropout, patch_size, time_patch_width, v1_feedforward_width):
        super().__init__()
        frequency, time = frequency_time_size
        self.family = family
        self.time_first = time_first
        self.input_shape = (channels, frequency, time)
        self.time_patch_width = time_patch_width
        # Modules are created in the order of the published runs, so a seed reproduces their initial weights.
        if family == "vit":
            rows, columns = ceil(frequency / patch_size), ceil(time / patch_size)
            tokens = rows * columns + 1
            self.padding = (0, columns * patch_size - time, 0, rows * patch_size - frequency)
            self.embedding = nn.Linear(1, width)  # Replaced by the patch embedding below.
        else:
            patch_width = time_patch_width if family == "fftp" else 1
            tokens = ceil(time / patch_width)
            self.padding = (0, tokens * patch_width - time)
            self.embedding = nn.Linear(frequency * patch_width, width // 2)
            self.temporal_fusion = TemporalChannelFusion(channels, tokens, width // 2, width)
        self.position = nn.Parameter(torch.zeros(1, tokens, width))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.encoder = nn.TransformerEncoder(encoder_layer(width, 4, 2 * width), num_layers=depth,
                                             enable_nested_tensor=False)
        self.normalization = nn.LayerNorm(width)
        self.head_dropout = nn.Dropout(head_dropout)
        self.heads = nn.ModuleList(nn.Linear(width, classes) for classes in head_sizes)
        if family == "vit":
            self.embedding = nn.Conv2d(channels, width, kernel_size=patch_size, stride=patch_size)
            self.class_token = nn.Parameter(torch.zeros(1, 1, width))
            nn.init.trunc_normal_(self.class_token, std=0.02)
            if v1_feedforward_width is not None:
                self.encoder.layers.insert(0, encoder_layer(width, 4, v1_feedforward_width))
                self.encoder.num_layers += 1
        elif v1_feedforward_width is not None:
            self.temporal_fusion.temporal_encoder = encoder_layer(width // 2, 2, v1_feedforward_width)

    def forward(self, inputs):
        planes = inputs.transpose(-1, -2) if self.time_first else inputs
        if planes.shape[1:] != self.input_shape:
            raise ValueError(f"Expected spectrograms of shape (batch, {', '.join(map(str, self.input_shape))}).")
        if self.family == "vit":
            patches = self.embedding(F.pad(planes, self.padding)).flatten(2).transpose(1, 2)
            cls = self.class_token.expand(len(patches), -1, -1).to(patches.dtype)
            pooled = self.encoder(torch.cat((cls, patches), dim=1) + self.position)[:, 0]
        else:
            if self.family == "fftp":
                width = self.time_patch_width
                tokens = F.pad(planes, self.padding).unfold(-1, width, width).transpose(2, 3).flatten(3)
            else:
                tokens = planes.transpose(-1, -2)
            sequence = self.temporal_fusion(self.embedding(tokens))
            pooled = self.encoder(sequence + self.position).mean(dim=1)
        embedding = self.head_dropout(self.normalization(pooled))
        return tuple(head(embedding) for head in self.heads)
