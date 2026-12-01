"""Temporal CNN and Transformer with the same input and classification heads."""

import math

import torch
from torch import nn
from torch.nn import functional as F


MODELS = ("cnn", "transformer")
IMAGE_MODELS = ("temporal", "vit", "fftp")
FFTP_TIME_PATCH_WIDTH = 4
CHANNEL_FUSIONS = ("attention", "temporal-linear", "temporal-softmax")


class TemporalChannelFusion(nn.Module):
    """Encode each sensor in time before combining its features at every window."""

    def __init__(self, channels, tokens, embedding_width, output_width, softmax=False):
        super().__init__()
        self.channel_identity = nn.Parameter(torch.empty(channels, 1, embedding_width))
        self.position = nn.Parameter(torch.empty(1, tokens, embedding_width))
        nn.init.trunc_normal_(self.channel_identity, std=0.02)
        nn.init.trunc_normal_(self.position, std=0.02)
        self.temporal_encoder = nn.TransformerEncoderLayer(
            d_model=embedding_width, nhead=2, dim_feedforward=2 * embedding_width,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.channel_weights = nn.Parameter(torch.empty(channels, embedding_width, output_width))
        bound = (channels * embedding_width) ** -0.5
        self.channel_query = None
        if softmax:
            self.channel_query = nn.Parameter(torch.empty(channels, embedding_width))
            nn.init.trunc_normal_(self.channel_query, std=0.02)
            # Initialize a positive temperature of one with a lower bound of 0.05.
            self.raw_temperature = nn.Parameter(torch.tensor(math.log(math.expm1(0.95))))
            # Preserve the initial output scale when all five channels have equal weight.
            bound *= channels
        nn.init.uniform_(self.channel_weights, -bound, bound)

    def temperature(self):
        return 0.05 + F.softplus(self.raw_temperature.float())

    def channel_attention(self, encoded):
        # Cosine scores keep the temperature identifiable independently of query scale.
        features = F.normalize(encoded.float(), dim=-1)
        queries = F.normalize(self.channel_query.float(), dim=-1)
        scores = (features * queries[:, None, :]).sum(dim=-1)
        return (scores / self.temperature()).softmax(dim=1)

    def forward(self, embeddings):
        encoded = embeddings + self.channel_identity + self.position
        encoded = self.temporal_encoder(encoded.flatten(0, 1)).reshape_as(embeddings)
        if self.channel_query is not None:
            attention = self.channel_attention(encoded)
            encoded = encoded * attention.unsqueeze(-1).to(encoded.dtype)
        return torch.einsum("bctd,cdf->btf", encoded, self.channel_weights)


class VibrationClassifier(nn.Module):
    def __init__(self, family, tokens, features, head_sizes, width, depth, channels=None,
                 head_dropout=0.0, channel_fusion="attention"):
        super().__init__()
        embedding_width = width if channels is None else width // 2
        self.embedding = nn.Linear(features, embedding_width)
        self.channel_encoder = None
        self.temporal_fusion = None
        if channel_fusion in ("temporal-linear", "temporal-softmax"):
            if channels is None or family != "transformer":
                raise ValueError("Temporal fusion requires a channel-aware Transformer.")
            self.temporal_fusion = TemporalChannelFusion(
                channels, tokens, embedding_width, width, softmax=channel_fusion == "temporal-softmax",
            )
        elif channels is not None:
            self.channel_identity = nn.Parameter(torch.empty(channels, embedding_width))
            self.channel_query = nn.Parameter(torch.empty(1, 1, embedding_width))
            nn.init.trunc_normal_(self.channel_identity, std=0.02)
            nn.init.trunc_normal_(self.channel_query, std=0.02)
            self.channel_encoder = nn.MultiheadAttention(
                embedding_width, num_heads=2, batch_first=True, dropout=0.1,
            )
            self.channel_projection = nn.Linear(embedding_width, width)
        if family == "cnn":
            layers = []
            for _ in range(depth):
                layers.extend([nn.Conv1d(width, width, kernel_size=5, padding=2), nn.GELU()])
            self.encoder = nn.Sequential(*layers)
        else:
            self.position = nn.Parameter(torch.zeros(1, tokens, width))
            nn.init.trunc_normal_(self.position, std=0.02)
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    d_model=width,
                    nhead=4,
                    dim_feedforward=width * 2,
                    dropout=0.1,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                ),
                num_layers=depth,
                enable_nested_tensor=False,
            )
        self.family = family
        self.normalization = nn.LayerNorm(width)
        self.head_dropout = nn.Dropout(head_dropout)
        self.heads = nn.ModuleList(nn.Linear(width, classes) for classes in head_sizes)

    def forward(self, inputs):
        sequence = self.embedding(inputs)
        if self.temporal_fusion is not None:
            sequence = self.temporal_fusion(sequence)
        elif self.channel_encoder is not None:
            # Each time window attends over its V1-V5 tokens before temporal attention.
            batch, _, windows, _ = sequence.shape
            channels = (sequence.transpose(1, 2) + self.channel_identity).flatten(0, 1)
            query = self.channel_query.expand(batch * windows, -1, -1)
            sequence, _ = self.channel_encoder(query, channels, channels, need_weights=False)
            sequence = self.channel_projection(sequence.reshape(batch, windows, -1))
        if self.family == "cnn":
            sequence = self.encoder(sequence.transpose(1, 2)).transpose(1, 2)
        else:
            sequence = self.encoder(sequence + self.position)
        embedding = self.head_dropout(self.normalization(sequence.mean(dim=1)))
        return tuple(head(embedding) for head in self.heads)


class SpectrogramImageClassifier(VibrationClassifier):
    """Classify one intensity plane whose columns are time and rows are frequency."""

    def __init__(self, family, image_size, head_sizes, width, depth, head_dropout=0.0, patch_size=16,
                 time_patch_width=FFTP_TIME_PATCH_WIDTH):
        height, time = image_size
        if family not in IMAGE_MODELS:
            raise ValueError(f"Unknown image model: {family}")
        if family == "vit":
            if patch_size <= 0 or height % patch_size or time % patch_size:
                raise ValueError("ViT patch size must divide both image dimensions.")
            tokens = (height // patch_size) * (time // patch_size) + 1
            features = patch_size ** 2
        elif family == "fftp":
            if time_patch_width <= 0 or time % time_patch_width:
                raise ValueError("FFTP patch width must divide the image width.")
            tokens, features = time // time_patch_width, height * time_patch_width
        else:
            tokens, features = time, height
        super().__init__("transformer", tokens, features, head_sizes, width, depth, head_dropout=head_dropout)
        self.image_family = family
        self.image_size = tuple(image_size)
        self.patch_size = patch_size
        self.time_patch_width = time_patch_width
        if family == "vit":
            self.class_token = nn.Parameter(torch.zeros(1, 1, width))
            nn.init.trunc_normal_(self.class_token, std=0.02)

    def image_tokens(self, images):
        if images.ndim != 4 or images.shape[1:] != (1, *self.image_size):
            raise ValueError("Expected (batch, 1, frequency, time) spectrogram images.")
        plane = images[:, 0]
        if self.image_family == "temporal":
            return plane.transpose(1, 2)
        if self.image_family == "fftp":
            width = self.time_patch_width
            # Group consecutive time columns and retain every frequency row.
            return plane.unfold(2, width, width).transpose(1, 2).flatten(2)
        patch = self.patch_size
        return plane.unfold(1, patch, patch).unfold(2, patch, patch).reshape(len(images), -1, patch ** 2)

    def forward(self, inputs):
        tokens = self.image_tokens(inputs)
        if self.image_family != "vit":
            return super().forward(tokens)
        sequence = self.embedding(tokens)
        cls = self.class_token.expand(len(tokens), -1, -1).to(sequence.dtype)
        encoded = self.encoder(torch.cat((cls, sequence), dim=1) + self.position)
        embedding = self.head_dropout(self.normalization(encoded[:, 0]))
        return tuple(head(embedding) for head in self.heads)
