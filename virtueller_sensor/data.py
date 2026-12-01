"""The two model inputs (V1 PNGs and the five-channel STFT cache), their labels and the evaluation metrics."""

import json
from pathlib import Path
import re

from matplotlib import colormaps
import numpy as np
from PIL import Image
import torch
from torch.utils.data import TensorDataset

from preprocess import (AGES, CACHE_VERSION, LOAD_POINTS, SENSORS, SPECTRUM_BINS, SPEED_LEVELS, STFT_FRAMES,
                        TORQUE_LEVELS, WINDOW_COUNT)


PNG_NAME = re.compile(r"Spek(\d{3})_(\d+)_(\d+)_(-?\d+)-(\d+)\.png", re.IGNORECASE)
PNG_SIZE = (128, 128)
PNG_PER_RECORDING = 30
PNG_CENTRAL_20_SECONDS = range(5, 25)
# Version 3 caches, used for the published runs, store each STFT frame as channel-major (channel, bin) values.
FLAT_CACHE_VERSION = 3
LABEL_KEYS = ("age", "point", "speed_level_rpm", "torque_level_nm")


class RecordingBatches(TensorDataset):
    """(input, label, recording position) tensors that a DataLoader indexes one whole batch at a time."""

    def __init__(self, recording_indices, *tensors):
        super().__init__(*tensors)
        self.indices = recording_indices

    def __getitems__(self, indices):
        return self[indices]


def decode_viridis(path, palette, lookup):
    """Map every pixel to the nearest viridis palette entry, i.e. back to the rendered intensity index."""
    with Image.open(path) as image:
        if image.format != "PNG" or image.size != PNG_SIZE or image.mode not in ("RGB", "RGBA"):
            raise ValueError(f"Unexpected image format: {path}")
        pixels = np.asarray(image)
    if pixels.shape[-1] == 4 and not (pixels[:, :, 3] == 255).all():
        raise ValueError(f"Unexpected non-opaque pixels: {path}")
    rgb = pixels[:, :, :3].astype(np.uint32)
    codes = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    missing = np.unique(codes[lookup[codes] < 0])
    if len(missing):
        colors = np.column_stack([missing >> 16, (missing >> 8) & 255, missing & 255]).astype(np.int32)
        offsets = colors[:, None, :] - palette
        lookup[missing] = np.einsum("ijk,ijk->ij", offsets, offsets).argmin(axis=1)
    return lookup[codes].astype(np.uint8)


class PngCorpus:
    """The original single-sensor V1 spectrogram PNGs: frequency rows by time columns, one image per second."""

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.image_indices = tuple(PNG_CENTRAL_20_SECONDS)
        recordings = {}
        for path in sorted(self.directory.glob("*.png")):
            match = PNG_NAME.fullmatch(path.name)
            if not match:
                raise ValueError(f"Unrecognized spectrogram filename: {path.name}")
            age, point, window, torque, speed = match.groups()
            point, window, torque, speed = map(int, (point, window, torque, speed))
            if point not in LOAD_POINTS:
                continue
            if age not in AGES or LOAD_POINTS[point] != (speed, -torque):
                raise ValueError(f"PNG label disagrees with the nominal load point: {path.name}")
            recordings.setdefault((age, point), {})[window] = path
        if set(recordings) != {(age, point) for age in AGES for point in LOAD_POINTS}:
            raise ValueError(f"{self.directory} must contain every nominal load point at every age.")
        if any(set(windows) != set(range(PNG_PER_RECORDING)) for windows in recordings.values()):
            raise ValueError(f"Every recording needs exactly {PNG_PER_RECORDING} images.")
        keys = sorted(recordings)
        self.records = [dict(zip(LABEL_KEYS, (age, point, *LOAD_POINTS[point]))) for age, point in keys]
        self.paths = [tuple(recordings[key][i] for i in self.image_indices) for key in keys]
        self.age, self.point, self.speed, self.torque = (np.array([r[k] for r in self.records]) for k in LABEL_KEYS)
        self.images = None

    def decode(self):
        palette = colormaps["viridis"](np.arange(256), bytes=True)[:, :3].astype(np.int32)
        lookup = np.full(1 << 24, -1, dtype=np.int16)
        self.images = np.stack([[decode_viridis(path, palette, lookup) for path in paths] for paths in self.paths])

    def statistics(self, indices, windows):
        """Global intensity mean and standard deviation over the training images."""
        total = squares = 0.0
        count = 0
        for index in indices:
            values = self.images[index, list(windows)].astype(np.float64)
            total += values.sum()
            squares += np.einsum("ijk,ijk->", values, values)
            count += values.size
        mean = total / count
        return float(mean), float(np.sqrt(max(squares / count - mean ** 2, 0)))

    def tensors(self, indices, windows, statistics, targets, device):
        values = self.images[np.ix_(indices, windows)]
        data = torch.from_numpy(values.reshape(-1, 1, *PNG_SIZE)).to(device, dtype=torch.float32)
        data.sub_(statistics[0]).div_(statistics[1])
        labels = torch.as_tensor(np.repeat(targets.encoded[indices], len(windows), axis=0), device=device)
        recordings = torch.as_tensor(np.repeat(np.arange(len(indices)), len(windows)), device=device)
        return RecordingBatches(indices, data, labels, recordings)


class SpectrogramCache:
    """Five-channel log-power STFT inputs written by preprocess.py: ten 2 s windows per recording."""

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.records, self.sources, self.arrays, self.locations = [], {}, {}, []
        expected = [(point, *LOAD_POINTS[point]) for point in LOAD_POINTS]
        for age in AGES:
            folder = self.directory / age
            metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
            source, records = metadata["source"], metadata["records"]
            if source["version"] not in (FLAT_CACHE_VERSION, CACHE_VERSION) or tuple(source["channels"]) != SENSORS:
                raise ValueError(f"{folder}: incompatible cache version or channel order.")
            if [(r["point"], r["speed_level_rpm"], r["torque_level_nm"]) for r in records] != expected:
                raise ValueError(f"{folder}: the cache must list every nominal load point once, in index order.")
            array = np.load(folder / "spectrogram.npy", mmap_mode="r", allow_pickle=False)
            layout = ((STFT_FRAMES, len(SENSORS) * SPECTRUM_BINS) if source["version"] == FLAT_CACHE_VERSION else
                      (len(SENSORS), STFT_FRAMES, SPECTRUM_BINS))
            if array.shape != (len(records), WINDOW_COUNT, *layout):
                raise ValueError(f"{folder}: spectrogram.npy has shape {array.shape}.")
            self.sources[age], self.arrays[age] = source, array
            self.locations += [(age, row) for row in range(len(records))]
            self.records += records
        self.age, self.point, self.speed, self.torque = (np.array([r[k] for r in self.records]) for k in LABEL_KEYS)

    def read(self, index, windows):
        """Return float32 (window, channel, frame, frequency bin) values of one recording."""
        age, row = self.locations[index]
        data = np.asarray(self.arrays[age][row, list(windows)], dtype=np.float32)
        if self.sources[age]["version"] == FLAT_CACHE_VERSION:
            data = data.reshape(*data.shape[:-1], len(SENSORS), SPECTRUM_BINS).swapaxes(-3, -2)
        return data

    def statistics(self, indices, windows):
        """Mean and standard deviation per vibration channel and frequency bin over the training windows."""
        total = np.zeros((len(SENSORS), 1, SPECTRUM_BINS))
        squares = np.zeros_like(total)
        count = 0
        for index in np.sort(indices):
            values = self.read(index, windows)
            total += values.sum(axis=(0, 2), dtype=np.float64).reshape(total.shape)
            squares += np.einsum("nctf,nctf->cf", values, values, dtype=np.float64).reshape(total.shape)
            count += values.shape[0] * values.shape[2]
        mean = total / count
        std = np.sqrt(np.maximum(squares / count - mean ** 2, 0))
        std[std < 1e-8] = 1
        return mean.astype(np.float32), std.astype(np.float32)

    def tensors(self, indices, windows, statistics, targets, device):
        values = np.stack([self.read(index, windows) for index in indices])
        values -= statistics[0]
        values /= statistics[1]
        labels = np.repeat(targets.encoded[indices], len(windows), axis=0)
        recordings = np.repeat(np.arange(len(indices)), len(windows))
        return RecordingBatches(indices, torch.as_tensor(values.reshape(-1, *values.shape[2:]), device=device),
                                torch.as_tensor(labels, device=device), torch.as_tensor(recordings, device=device))


class Targets:
    """Encode labels as one joint load-point class or as separate speed and torque classes."""

    def __init__(self, corpus, head, train):
        self.head = head
        if head == "joint":
            pairs = np.column_stack([corpus.speed, corpus.torque])
            self.classes = np.unique(pairs[train], axis=0)
            lookup = {tuple(pair): i for i, pair in enumerate(self.classes)}
            self.encoded = np.array([[lookup.get(tuple(pair), -1)] for pair in pairs])
        else:
            self.classes = (np.array(SPEED_LEVELS), np.array(TORQUE_LEVELS))
            self.encoded = np.column_stack([np.searchsorted(self.classes[0], corpus.speed),
                                            np.searchsorted(self.classes[1], corpus.torque)])
        self.head_sizes = (len(self.classes),) if head == "joint" else tuple(map(len, self.classes))

    def decode(self, predictions):
        if self.head == "joint":
            speed, torque = self.classes[predictions[:, 0]].T
        else:
            speed, torque = self.classes[0][predictions[:, 0]], self.classes[1][predictions[:, 1]]
        return {"pred_speed_rpm": speed, "pred_torque_nm": torque}

    def label_values(self):
        return self.classes.tolist() if self.head == "joint" else [levels.tolist() for levels in self.classes]


def prediction_metrics(rows):
    """Recording-level accuracy of speed, torque, and both together (the load point)."""
    speed = np.array([int(row["speed_level_rpm"]) for row in rows])
    torque = np.array([int(row["torque_level_nm"]) for row in rows])
    speed_ok = speed == [int(row["pred_speed_rpm"]) for row in rows]
    torque_ok = torque == [int(row["pred_torque_nm"]) for row in rows]
    return {"accuracy_speed": float(speed_ok.mean()), "accuracy_torque": float(torque_ok.mean()),
            "accuracy_pair": float((speed_ok & torque_ok).mean())}
