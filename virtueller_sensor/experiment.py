"""Recording-level splits and label definitions for the ablation."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from preprocessing import (
    AGES, ANALYSIS_WINDOW_COUNT, ANALYSIS_WINDOW_SAMPLES, CACHE_VERSION, CLASSICAL_FEATURE_COUNT,
    LEGACY_CACHE_VERSION, RED_LOAD_POINTS, REPRESENTATIONS, SPECTRUM_BINS, SPEED_LEVELS,
    TORQUE_LEVELS, WINDOW_COUNT,
)


LEGACY_PROTOCOLS = ("young-to-old", "old-to-young", "mixed-ages")
AGE_TRANSFERS = {
    "youngest-to-oldest": (AGES[0], AGES[-1]),
    "young-to-older": (AGES[1], AGES[2]),
}
PROTOCOLS = (*LEGACY_PROTOCOLS, *AGE_TRANSFERS, "mixed-77-train", "mixed-20-test")
TASKS = ("joint", "separate")
RUN_VERSION = 5
VALUES_PER_CHANNEL = {
    "raw": ANALYSIS_WINDOW_SAMPLES,
    "spectrogram": SPECTRUM_BINS,
    "classical": CLASSICAL_FEATURE_COUNT,
}


@dataclass(frozen=True)
class Split:
    protocol: str
    fold: str
    train: np.ndarray
    test: np.ndarray


class Dataset:
    def __init__(self, directory, representations=REPRESENTATIONS):
        required = set(representations)
        if "mixed" in required:
            required.remove("mixed")
            required.update(("spectrogram", "classical"))
        if not required or not required.issubset(VALUES_PER_CHANNEL):
            raise ValueError("Unknown or missing prepared-data representation.")
        self.records = []
        self.sources = {}
        self.arrays = {}
        self.locations = []
        points_by_age = {}
        for age in AGES:
            folder = Path(directory) / age
            metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            self.sources[age] = metadata["source"]
            version = self.sources[age]["version"]
            if version not in (LEGACY_CACHE_VERSION, CACHE_VERSION):
                raise ValueError("Prepared data use an incompatible cache version.")
            records = metadata["records"]
            points_by_age[age] = [record["point"] for record in records]
            if any(
                RED_LOAD_POINTS.get(record["point"]) != (record["speed_level_rpm"], record["torque_level_nm"])
                for record in records
            ):
                raise ValueError(f"{age}: nominal labels do not match the selected load points.")
            self.arrays[age] = {
                rep: np.load(folder / f"{rep}.npy", mmap_mode="r", allow_pickle=False)
                for rep in VALUES_PER_CHANNEL if rep in required
            }
            channels = len(self.sources[age]["channels"])
            for rep, array in self.arrays[age].items():
                width = VALUES_PER_CHANNEL[rep]
                if version == LEGACY_CACHE_VERSION:
                    input_shape = (ANALYSIS_WINDOW_COUNT, channels * width)
                else:
                    input_shape = (channels, ANALYSIS_WINDOW_COUNT, width)
                expected_shape = (len(records), WINDOW_COUNT, *input_shape)
                if array.shape != expected_shape:
                    raise ValueError(f"{age}: {rep} cache has shape {array.shape}, expected {expected_shape}.")
            self.locations.extend((age, index) for index in range(len(records)))
            self.records.extend(records)
        selected = list(RED_LOAD_POINTS)[:len(points_by_age[AGES[0]])]
        if not selected or any(points != selected for points in points_by_age.values()):
            raise ValueError("The four load collectives must contain the same ordered measurement indices.")
        if len({tuple(source["channels"]) for source in self.sources.values()}) != 1:
            raise ValueError("All ages must use the same ordered acceleration channels.")
        self.age = np.array([record["age"] for record in self.records])
        self.point = np.array([record["point"] for record in self.records])
        self.speed = np.array([record["speed_level_rpm"] for record in self.records])
        self.torque = np.array([record["torque_level_nm"] for record in self.records])

    def read_channels(self, representation, record_index, window=slice(None)):
        """Return (..., vibration channel, analysis window, value)."""
        if representation == "mixed":
            return np.concatenate([
                self.read_channels("spectrogram", record_index, window),
                self.read_channels("classical", record_index, window),
            ], axis=-1)
        age, index = self.locations[record_index]
        data = np.asarray(self.arrays[age][representation][index, window], dtype=np.float32)
        if self.sources[age]["version"] == CACHE_VERSION:
            return data
        channels = len(self.sources[age]["channels"])
        width = VALUES_PER_CHANNEL[representation]
        if representation == "spectrogram":
            return data.reshape(*data.shape[:-1], channels, width).swapaxes(-3, -2)
        return np.moveaxis(data.reshape(*data.shape[:-1], width, channels), -1, -3)

    def read(self, representation, record_index, window=slice(None)):
        """Read the flattened layout used by archived experiments."""
        if representation == "mixed":
            return np.concatenate([
                self.read("spectrogram", record_index, window),
                self.read("classical", record_index, window),
            ], axis=-1)
        data = self.read_channels(representation, record_index, window)
        channels, tokens, width = data.shape[-3:]
        ordered = data.swapaxes(-3, -2) if representation == "spectrogram" else np.moveaxis(data, -3, -1)
        return ordered.reshape(*data.shape[:-3], tokens, channels * width)

    def channel_statistics(self, representation, train, windows):
        """Fit scalers per vibration channel and, when applicable, per value index."""
        channels, _, width = self.read_channels(representation, train[0], 0).shape
        raw = representation == "raw"
        shape = (channels, 1, 1 if raw else width)
        total = np.zeros(shape, dtype=np.float64)
        squares = np.zeros_like(total)
        count = 0
        sum_axes = (0, 2, 3) if raw else (0, 2)
        products = "nctf,nctf->c" if raw else "nctf,nctf->cf"
        for index in np.sort(train):
            values = self.read_channels(representation, index, windows)
            if values.ndim == 3:
                values = values[None]
            total += values.sum(axis=sum_axes, dtype=np.float64).reshape(shape)
            squares += np.einsum(products, values, values, dtype=np.float64).reshape(shape)
            count += values.shape[0] * values.shape[2] * (width if raw else 1)
        mean = total / count
        std = np.sqrt(np.maximum(squares / count - mean ** 2, 0))
        std[std < 1e-8] = 1
        return mean.astype(np.float32), std.astype(np.float32)

    def training_statistics(self, representation, train, windows=slice(None)):
        example = self.read(representation, train[0], 0)
        channels = len(self.sources[AGES[0]]["channels"])
        size = channels if representation == "raw" else example.shape[-1]
        total = np.zeros(size, dtype=np.float64)
        squares = np.zeros_like(total)
        count = 0
        for index in np.sort(train):
            values = self.read(representation, index, windows).reshape(-1, size)
            total += values.sum(axis=0, dtype=np.float64)
            squares += np.einsum("nf,nf->f", values, values, dtype=np.float64)
            count += len(values)
        mean = total / count
        std = np.sqrt(np.maximum(squares / count - mean ** 2, 0))
        std[std < 1e-8] = 1
        if representation == "raw":
            repeats = example.shape[-1] // channels
            mean, std = np.tile(mean, repeats), np.tile(std, repeats)
        return mean.astype(np.float32), std.astype(np.float32)


def recording_splits(dataset, protocols, seed):
    youngest = dataset.age == AGES[0]
    if "young-to-old" in protocols:
        yield Split("young-to-old", AGES[0], np.flatnonzero(youngest), np.flatnonzero(~youngest))
    if "old-to-young" in protocols:
        yield Split("old-to-young", AGES[0], np.flatnonzero(~youngest), np.flatnonzero(youngest))
    for protocol, (train_age, test_age) in AGE_TRANSFERS.items():
        if protocol in protocols:
            yield Split(protocol, f"{train_age}-to-{test_age}",
                        np.flatnonzero(dataset.age == train_age),
                        np.flatnonzero(dataset.age == test_age))
    if "mixed-ages" in protocols or "mixed-77-train" in protocols:
        rng = np.random.default_rng(seed)
        sampled = np.zeros(len(dataset.records), dtype=bool)
        for point in np.unique(dataset.point):
            indices = np.flatnonzero(dataset.point == point)
            sampled[rng.choice(indices)] = True
        selected = np.flatnonzero(sampled)
        remaining = np.flatnonzero(~sampled)
        if "mixed-ages" in protocols:
            yield Split("mixed-ages", "random", remaining, selected)
        if "mixed-77-train" in protocols:
            yield Split("mixed-77-train", "random", selected, remaining)
    if "mixed-20-test" in protocols:
        rng = np.random.default_rng(seed)
        test_count = int(np.ceil(len(dataset.records) * 0.20))
        test_points = rng.choice(np.unique(dataset.point), size=test_count, replace=False)
        held_out = np.zeros(len(dataset.records), dtype=bool)
        for point in test_points:
            held_out[rng.choice(np.flatnonzero(dataset.point == point))] = True
        yield Split("mixed-20-test", "random-20", np.flatnonzero(~held_out), np.flatnonzero(held_out))


class Targets:
    def __init__(self, dataset, task, train, levels=None):
        self.task = task
        if task == "joint":
            pairs = np.column_stack([dataset.speed, dataset.torque])
            self.classes = np.unique(pairs[train], axis=0)
            lookup = {tuple(pair): i for i, pair in enumerate(self.classes)}
            self.encoded = np.array([[lookup.get(tuple(pair), -1)] for pair in pairs])
            self.head_sizes = (len(self.classes),)
        else:
            self.classes = (np.array(SPEED_LEVELS), np.array(TORQUE_LEVELS)) if levels is None else levels
            if levels is None:
                self.encoded = np.column_stack([
                    np.searchsorted(self.classes[0], dataset.speed),
                    np.searchsorted(self.classes[1], dataset.torque),
                ])
            else:
                lookups = [{int(value): i for i, value in enumerate(values)} for values in levels]
                self.encoded = np.column_stack([
                    [lookups[0].get(value, -1) for value in dataset.speed],
                    [lookups[1].get(value, -1) for value in dataset.torque],
                ])
            self.head_sizes = tuple(len(levels) for levels in self.classes)

    def decode(self, predictions):
        if self.task == "joint":
            speed, torque = self.classes[predictions[:, 0]].T
        else:
            speed = self.classes[0][predictions[:, 0]]
            torque = self.classes[1][predictions[:, 1]]
        return {"pred_speed_rpm": speed, "pred_torque_nm": torque}

    def label_values(self):
        if self.task == "joint":
            return self.classes.tolist()
        return [levels.tolist() for levels in self.classes]


def balanced_accuracy(correct, classes):
    return float(np.mean([correct[classes == label].mean() for label in np.unique(classes)]))


def prediction_metrics(rows):
    speed = np.array([int(row["speed_level_rpm"]) for row in rows])
    torque = np.array([int(row["torque_level_nm"]) for row in rows])
    speed_ok = speed == [int(row["pred_speed_rpm"]) for row in rows]
    torque_ok = torque == [int(row["pred_torque_nm"]) for row in rows]
    _, pairs = np.unique(np.column_stack([speed, torque]), axis=0, return_inverse=True)
    return {
        "accuracy_speed": float(speed_ok.mean()),
        "accuracy_torque": float(torque_ok.mean()),
        "accuracy_pair": float((speed_ok & torque_ok).mean()),
        "balanced_accuracy_speed": balanced_accuracy(speed_ok, speed),
        "balanced_accuracy_torque": balanced_accuracy(torque_ok, torque),
        "balanced_accuracy_pair": balanced_accuracy(speed_ok & torque_ok, pairs),
    }
