"""The frozen KES 27 protocol v1: 3 models x 2 inputs x 2 prediction heads x 6 age splits, seed 11."""

from dataclasses import dataclass
from hashlib import file_digest, sha256
from itertools import product
from math import ceil
from pathlib import Path
import sys

import matplotlib
import numpy as np
from PIL import __version__ as pillow_version
import pytorch_lightning as pl
import torch

from data import PNG_SIZE
from model import SpectrogramTransformer
from preprocess import AGES, LOAD_POINTS, SPECTRUM_BINS, SPEED_LEVELS, STFT_FRAMES, TORQUE_LEVELS, WINDOW_COUNT


PROTOCOL = "kes27-v1"
SEEDS = (11,)
REPRESENTATIONS = ("png", "spectrogram")
FAMILIES = ("temporal", "vit", "fftp")
HEADS = ("joint", "separate")

EPOCHS = 250
WARMUP_EPOCHS = 37.5
BATCH_SIZE = 64
PRECISION = "16-mixed"
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.05

WIDTH = 64
DEPTH = 2
HEAD_DROPOUT = 0.15
PATCH_SIZE = 16
FFTP_TIME_PATCH_WIDTH = 4
# Feedforward width of the extra V1 encoder layer that matches the five-channel models' trainable capacity.
V1_FEEDFORWARD_WIDTH = {"vit": 367, "temporal": 117, "fftp": 176}

PNG_AUGMENTATION = {"time_mask_max_columns": 10, "frequency_mask_max_rows": 5, "probability_per_axis": 0.5}
STFT_AUGMENTATION = {
    "time_mask_max_windows": 3, "time_mask_probability_per_example": 0.5,
    "single_channel_mask_probability_per_example": 0.1,
    "frequency_mask_max_bins": 5, "frequency_mask_probability_per_channel": 0.5,
}
# Positions within the central 20 s of each recording: one PNG per second, one STFT window per 2 s.
# Training and validation come from the training ages, separated by a gap. Testing uses all 20 s of the test ages.
DATA_WINDOWS = {
    "png": {"train": tuple(range(14)), "gap": (14, 15), "validation": tuple(range(16, 20)),
            "test": tuple(range(20))},
    "spectrogram": {"train": tuple(range(7)), "gap": (7,), "validation": (8, 9), "test": tuple(range(WINDOW_COUNT))},
}


@dataclass(frozen=True)
class AgeSplit:
    protocol: str
    fold: str
    train_ages: tuple
    test_ages: tuple

    def recordings(self, corpus):
        """Indices of the training and test recordings in a corpus."""
        return (np.flatnonzero(np.isin(corpus.age, self.train_ages)),
                np.flatnonzero(np.isin(corpus.age, self.test_ages)))


SPLITS = (
    AgeSplit("young-to-older", "250-to-500", ("250",), ("500",)),
    AgeSplit("youngest-to-oldest", "000-to-750", ("000",), ("750",)),
    *(AgeSplit("leave-one-age-out", f"test-{age}", tuple(a for a in AGES if a != age), (age,)) for age in AGES),
)


def architecture(family, representation, head_sizes):
    is_png = representation == "png"
    return {
        "family": family, "channels": 1 if is_png else 5,
        "frequency_time_size": list(PNG_SIZE if is_png else (SPECTRUM_BINS, STFT_FRAMES)),
        "time_first": not is_png, "head_sizes": list(head_sizes), "width": WIDTH, "depth": DEPTH,
        "head_dropout": HEAD_DROPOUT, "patch_size": PATCH_SIZE, "time_patch_width": FFTP_TIME_PATCH_WIDTH,
        "v1_feedforward_width": V1_FEEDFORWARD_WIDTH[family] if is_png else None,
    }


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def source_metadata(corpora):
    png, cache = corpora["png"], corpora["spectrogram"]
    images = sha256()
    for paths in png.paths:
        for path in paths:
            images.update(f"{path.name}:{digest(path)}\n".encode())
    return {
        "png": {
            "directory": str(png.directory), "selected_files": sum(map(len, png.paths)),
            "selected_png_sha256": images.hexdigest(), "original_image_indices": list(png.image_indices),
            "intensity": "inverse viridis palette, nearest RGB",
            "normalization": "global z-score fitted on train pixels",
        },
        "spectrogram": {
            "directory": str(cache.directory), "archive_sources": cache.sources,
            "normalization": "z-score per vibration channel and frequency bin fitted on train windows",
            "cache_sha256": {age: {name: digest(cache.directory / age / name)
                                   for name in ("metadata.json", "spectrogram.npy")} for age in AGES},
        },
    }


def build_plan(corpora, output):
    """List every run with its exact settings, data sizes and input provenance."""
    head_sizes = {"joint": [len(LOAD_POINTS)], "separate": [len(SPEED_LEVELS), len(TORQUE_LEVELS)]}
    models = {}
    with torch.device("meta"):
        for representation, family, head in product(REPRESENTATIONS, FAMILIES, HEADS):
            config = architecture(family, representation, head_sizes[head])
            parameters = sum(p.numel() for p in SpectrogramTransformer(**config).parameters())
            models[representation, family, head] = config, parameters
    runs = []
    for split, (rep, family, head), seed in product(SPLITS, models, SEEDS):
        train, test = split.recordings(corpora[rep])
        windows = DATA_WINDOWS[rep]
        config, parameters = models[rep, family, head]
        steps = ceil(len(train) * len(windows["train"]) / BATCH_SIZE)
        runs.append({
            "protocol": split.protocol, "fold": split.fold,
            "train_ages": ["LK" + age for age in split.train_ages], "test_ages": ["LK" + age for age in split.test_ages],
            "preprocessing": rep, "model": family, "head": head, "seed": seed,
            "architecture": config, "parameters": parameters,
            "run_directory": f"{rep}/{split.protocol}/{split.fold}/{family}/{head}/{seed}",
            "train_recordings": len(train), "test_recordings": len(test),
            "train_examples": len(train) * len(windows["train"]),
            "validation_examples": len(train) * len(windows["validation"]),
            "test_examples": len(test) * len(windows["test"]),
            "optimizer_steps_per_epoch": steps, "total_optimizer_steps": EPOCHS * steps,
            "warmup_steps": int(EPOCHS * steps * (WARMUP_EPOCHS / EPOCHS)),
        })
    runs.sort(key=lambda job: FAMILIES.index(job["model"]))
    return {
        "protocol_version": PROTOCOL, "output": str(output), "total_runs": len(runs), "seeds": list(SEEDS),
        "training": {
            "max_epochs": EPOCHS, "early_stopping": False, "checkpoint_metric": "val_loss",
            "batch_size": BATCH_SIZE, "precision": PRECISION, "deterministic_algorithms": True,
            "optimizer": "Chicks4FreeID Muon + AdamW", "peak_learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY, "scheduler": "cosine", "warmup_epochs": WARMUP_EPOCHS,
            "minimum_lr": 0.0, "loss": "mean cross-entropy across heads",
            "recording_prediction": "argmax of mean window softmax probabilities per head",
            "augmentation_strength": 1.0, "augmentation": {"png": PNG_AUGMENTATION, "spectrogram": STFT_AUGMENTATION},
        },
        "load_points": {str(point): list(label) for point, label in LOAD_POINTS.items()},
        "split_seconds_within_central_20": {"train": [0, 14], "gap": [14, 16], "validation": [16, 20], "test": [0, 20]},
        "input_window_indices": {
            "png": {stage: [5 + index for index in indices] for stage, indices in DATA_WINDOWS["png"].items()},
            "spectrogram": {stage: list(indices) for stage, indices in DATA_WINDOWS["spectrogram"].items()},
        },
        "input_window_index_reference": {"png": "original 30 images", "spectrogram": "cached central 20 seconds"},
        "sources": source_metadata(corpora),
        "code_sha256": {path.name: digest(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
        "software": {"python": sys.version.split()[0], "torch": str(torch.__version__),
                     "lightning": pl.__version__, "numpy": np.__version__, "cuda": torch.version.cuda,
                     "matplotlib": matplotlib.__version__, "pillow": pillow_version},
        "runs": runs,
    }
