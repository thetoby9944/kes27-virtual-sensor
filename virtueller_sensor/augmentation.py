"""Training-time transforms for channel-by-window-by-value batches."""

from dataclasses import replace

import torch
from torch.utils.data import default_collate

from preprocessing import ANALYSIS_HOP_SAMPLES, ANALYSIS_WINDOW_SAMPLES, SPECTRUM_BINS


RAW_SHIFT = 16
RAW_GAIN = 0.03
RAW_NOISE = 0.02
RAW_PROBABILITY = 0.8
FEATURE_NOISE = 0.025
FEATURE_MASK_PROBABILITY = 0.25
FREQUENCY_MASK_WIDTH = 5
FREQUENCY_MASK_PROBABILITY = 0.5
TIME_MASK_WIDTH = 3
TIME_MASK_PROBABILITY = 0.5
CHANNEL_MASK_PROBABILITY = 0.10


def augmentation_settings(representation, strength=1.0):
    settings = {
        "time_mask_max_windows": TIME_MASK_WIDTH,
        "time_mask_probability_per_example": min(1.0, TIME_MASK_PROBABILITY * strength),
        "single_channel_mask_probability_per_example": min(1.0, CHANNEL_MASK_PROBABILITY * strength),
    }
    if representation == "raw":
        settings.update(
            shift_max_samples=round(RAW_SHIFT * strength), channel_gain_max_fraction=RAW_GAIN * strength,
            noise_std_in_training_units=RAW_NOISE * strength,
            waveform_transform_probability=min(1.0, RAW_PROBABILITY * strength),
        )
    if representation in ("spectrogram", "mixed"):
        settings.update(frequency_mask_max_bins=FREQUENCY_MASK_WIDTH,
                        frequency_mask_probability_per_channel=min(1.0, FREQUENCY_MASK_PROBABILITY * strength))
    if representation in ("classical", "mixed"):
        settings.update(feature_noise_std=FEATURE_NOISE * strength,
                        single_feature_mask_probability_per_channel=min(1.0, FEATURE_MASK_PROBABILITY * strength))
    return settings


def block_mask(size, shape, max_width, probability, device):
    """Draw a short contiguous mask independently for each leading index."""
    width = torch.randint(1, min(size, max_width) + 1, shape, device=device)
    start = (torch.rand(shape, device=device) * (size - width + 1)).long()
    active = torch.rand(shape, device=device) < probability
    index = torch.arange(size, device=device)
    return active[..., None] & (index >= start[..., None]) & (index < (start + width)[..., None])


def raw_waveform(inputs, settings):
    """Perturb the covered waveform, then restore exactly the original overlap."""
    batch, channels, _, _ = inputs.shape
    device = inputs.device
    waveform = torch.cat((inputs[:, :, 0], inputs[:, :, 1:, -ANALYSIS_HOP_SAMPLES:].flatten(2)), dim=-1)
    samples = waveform.shape[-1]
    max_shift = settings["shift_max_samples"]
    shift = torch.randint(-max_shift, max_shift + 1, (batch, 1, 1), device=device)
    indices = (torch.arange(samples, device=device) + shift).clamp_(0, samples - 1)
    shifted = waveform.gather(-1, indices.expand(-1, channels, -1))
    gain = 1 + settings["channel_gain_max_fraction"] * (2 * torch.rand((batch, channels, 1), device=device) - 1)
    changed = shifted * gain + settings["noise_std_in_training_units"] * torch.randn_like(shifted)
    active = torch.rand((batch, 1, 1), device=device) < settings["waveform_transform_probability"]
    return torch.where(active, changed, waveform).unfold(-1, ANALYSIS_WINDOW_SAMPLES, ANALYSIS_HOP_SAMPLES)


def spectrogram_mask(inputs, settings):
    batch, channels, _, bins = inputs.shape
    mask = block_mask(bins, (batch, channels), settings["frequency_mask_max_bins"],
                      settings["frequency_mask_probability_per_channel"], inputs.device)
    return inputs.masked_fill(mask.unsqueeze(-2), 0)


def feature_jitter(inputs, settings):
    batch, channels, _, features = inputs.shape
    mask = block_mask(features, (batch, channels), 1, settings["single_feature_mask_probability_per_channel"],
                      inputs.device)
    return (inputs + settings["feature_noise_std"] * torch.randn_like(inputs)).masked_fill(mask.unsqueeze(-2), 0)


class TrainBatchAugmentation:
    """Collate one train batch, with PCA applied after any raw waveform shift."""

    def __init__(self, representation, pca=None, device=None, strength=1.0):
        self.representation = representation
        self.settings = augmentation_settings(representation, strength)
        self.pca = None if pca is None else replace(
            pca, center=pca.center.to(device), components=pca.components.to(device),
        )

    def __call__(self, batch):
        inputs, labels, recordings = batch if isinstance(batch, tuple) else default_collate(batch)
        if self.representation == "raw":
            inputs = raw_waveform(inputs, self.settings)
            if self.pca is not None:
                inputs = self.pca.transform(inputs)
        elif self.representation == "spectrogram":
            inputs = spectrogram_mask(inputs, self.settings)
        elif self.representation == "classical":
            inputs = feature_jitter(inputs, self.settings)
        else:
            inputs = torch.cat([
                spectrogram_mask(inputs[..., :SPECTRUM_BINS], self.settings),
                feature_jitter(inputs[..., SPECTRUM_BINS:], self.settings),
            ], dim=-1)

        batch_size, channels, windows, _ = inputs.shape
        time = block_mask(windows, (batch_size,), self.settings["time_mask_max_windows"],
                          self.settings["time_mask_probability_per_example"], inputs.device)
        inputs = inputs.masked_fill(time[:, None, :, None], 0)
        if channels > 1:
            sensor = block_mask(channels, (batch_size,), 1,
                                self.settings["single_channel_mask_probability_per_example"], inputs.device)
            inputs = inputs.masked_fill(sensor[:, :, None, None], 0)
        return inputs, labels, recordings
