"""Training-only PCA fitted separately to each raw vibration channel."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class RawPCA:
    center: torch.Tensor
    components: torch.Tensor
    explained_variance_ratio: torch.Tensor
    target_fraction: float
    training_windows: int

    @classmethod
    def fit(cls, dataset, indices, training_windows, statistics, target_fraction):
        mean, std = statistics
        channels, _, width = dataset.read_channels("raw", indices[0], 0).shape
        count = 0
        total = torch.zeros((channels, width), dtype=torch.float64)
        cross_products = torch.zeros((channels, width, width), dtype=torch.float64)
        for index in indices:
            raw = dataset.read_channels("raw", index, list(training_windows))
            vectors = torch.from_numpy((raw - mean) / std).transpose(0, 1).reshape(channels, -1, width).double()
            count += vectors.shape[1]
            total += vectors.sum(dim=1)
            cross_products.baddbmm_(vectors.mT, vectors)
        if count < 2:
            raise ValueError("Raw PCA requires at least two training analysis windows.")
        center = total / count
        covariance = (cross_products - count * center.unsqueeze(-1) * center.unsqueeze(-2)) / (count - 1)
        eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
        eigenvalues = eigenvalues.flip(-1).clamp_min_(0)
        variance = eigenvalues.sum(dim=-1, keepdim=True)
        if not torch.isfinite(variance).all() or (variance <= 0).any():
            raise ValueError("Raw PCA requires finite training data with nonzero variance in each channel.")
        ratios = eigenvalues / variance
        cutoff = (ratios.cumsum(dim=-1) < target_fraction).sum(dim=-1) + 1
        # Keep a common width that meets the threshold for every channel.
        rank = min(int(cutoff.max()), width)
        components = eigenvectors[..., -rank:].flip(-1).mT.contiguous()
        largest = components.abs().argmax(dim=-1, keepdim=True)
        components *= components.gather(-1, largest).sign()
        return cls(center.float(), components.float(), ratios[:, :rank], target_fraction, count)

    def transform(self, values):
        center = self.center.to(values.device).unsqueeze(-2)
        components = self.components.to(values.device)
        return (values - center) @ components.mT

    def metadata(self):
        retained = self.explained_variance_ratio.sum(dim=-1)
        return {
            "target_variance": self.target_fraction,
            "retained_variance": float(retained.min()),
            "retained_variance_by_channel": retained.tolist(),
            "input_values_per_channel": self.components.shape[-1],
            "components_per_channel": self.components.shape[-2],
            "vibration_channels": self.components.shape[0],
            "training_analysis_windows": self.training_windows,
            "fit_data": "normalized raw training analysis windows, per vibration channel",
            "whiten": False,
        }

    def state_dict(self):
        return {
            **self.metadata(),
            "center": self.center,
            "component_matrix": self.components,
            "explained_variance_ratio": self.explained_variance_ratio,
        }
