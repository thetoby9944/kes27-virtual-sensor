"""Decode the existing single-sensor Matplotlib spectrograms."""

import hashlib
from pathlib import Path
import re

from matplotlib import colormaps
import numpy as np
from PIL import Image
import torch
from torch.utils.data import TensorDataset

from experiment import AGE_TRANSFERS, Split
from preprocessing import AGES


IMAGE_PATTERN = re.compile(r"Spek(\d{3})_(\d+)_(\d+)_(-?\d+)-(\d+)\.png", re.IGNORECASE)
IMAGE_PROTOCOLS = ("young-to-older", "youngest-to-oldest", "leave-one-age-out")
IMAGE_SIZE = (128, 128)
IMAGE_COUNT = 30
TRAIN_WINDOWS = tuple(range(21))
GAP_WINDOWS = (21, 22, 23)
VALIDATION_WINDOWS = tuple(range(24, IMAGE_COUNT))


class ViridisDecoder:
    """Approximate the inverse colormap, including colors from image resampling."""

    def __init__(self):
        self.palette = colormaps["viridis"](np.arange(256), bytes=True)[:, :3].astype(np.int32)
        self.lookup = np.full(1 << 24, -1, dtype=np.int16)
        self.distances = np.zeros(1 << 24, dtype=np.float32)
        self.pixels = self.exact = 0
        self.distance_sum = self.max_distance = 0.0

    def decode(self, path):
        with Image.open(path) as image:
            if image.format != "PNG" or image.size != IMAGE_SIZE or image.mode not in ("RGB", "RGBA"):
                raise ValueError(f"Unexpected image format: {path}")
            pixels = np.asarray(image)
            if pixels.shape[-1] == 4 and not (pixels[:, :, 3] == 255).all():
                raise ValueError(f"Unexpected non-opaque pixels: {path}")
            rgb = pixels[:, :, :3].astype(np.uint32)
        codes = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
        missing = np.unique(codes[self.lookup[codes] < 0])
        if len(missing):
            colors = np.column_stack([missing >> 16, (missing >> 8) & 255, missing & 255]).astype(np.int32)
            offsets = colors[:, None, :] - self.palette
            squared = np.einsum("ijk,ijk->ij", offsets, offsets)
            indices = squared.argmin(axis=1)
            self.lookup[missing] = indices
            self.distances[missing] = np.sqrt(squared[np.arange(len(missing)), indices])
        residual = self.distances[codes]
        self.pixels += codes.size
        self.exact += int(np.count_nonzero(residual == 0))
        self.distance_sum += float(residual.sum(dtype=np.float64))
        self.max_distance = max(self.max_distance, float(residual.max()))
        return self.lookup[codes].astype(np.uint8)

    def metadata(self):
        return {
            "colormap": "viridis",
            "conversion": "nearest RGB palette entry",
            "intensity_encoding": "uint8 index of rendered magnitude",
            "display_db_range": [-125, 0],
            "exact_rgb_fraction": self.exact / self.pixels,
            "mean_rgb_distance": self.distance_sum / self.pixels,
            "maximum_rgb_distance": self.max_distance,
        }


class ImageCorpus:
    """Group 30 ordered PNGs by age and recording index."""

    def __init__(self, directory, *, load_points=None, image_indices=None):
        self.directory = Path(directory).resolve()
        image_indices = tuple(range(IMAGE_COUNT)) if image_indices is None else tuple(image_indices)
        if not image_indices or tuple(sorted(set(image_indices))) != image_indices or (
            image_indices[0] < 0 or image_indices[-1] >= IMAGE_COUNT
        ):
            raise ValueError("Image indices must be ordered, unique and within the recording.")
        groups = {}
        labels = {}
        fingerprint = hashlib.sha256()
        for path in sorted(self.directory.glob("*.png")):
            match = IMAGE_PATTERN.fullmatch(path.name)
            if not match:
                raise ValueError(f"Unrecognized spectrogram filename: {path.name}")
            age, point, window, torque, speed = match.groups()
            point, window, torque, speed = map(int, (point, window, torque, speed))
            if load_points is not None and point not in load_points:
                continue
            key = (age, point)
            if age not in AGES or torque >= 0 or speed <= 0:
                raise ValueError(f"Unexpected label: {path.name}")
            if load_points is not None and load_points[point] != (speed, -torque):
                raise ValueError(f"PNG label disagrees with nominal load point: {path.name}")
            if labels.setdefault(key, (speed, -torque)) != (speed, -torque):
                raise ValueError(f"Inconsistent labels within recording {key}")
            windows = groups.setdefault(key, {})
            if window in windows:
                raise ValueError(f"Duplicate image window: {path.name}")
            windows[window] = path
            if window in image_indices:
                stat = path.stat()
                fingerprint.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
        if not groups:
            raise ValueError(f"No PNG spectrograms in {directory}")
        self.records, self.paths = [], []
        points = {}
        for (age, point), windows in sorted(groups.items()):
            if set(windows) != set(range(IMAGE_COUNT)):
                raise ValueError(f"Missing or extra image windows for LK{age}, recording {point}")
            speed, torque = labels[(age, point)]
            points.setdefault(age, {})[point] = (speed, torque)
            self.records.append({"age": age, "point": point, "speed_level_rpm": speed, "torque_level_nm": torque})
            self.paths.append(tuple(windows[i] for i in image_indices))
        if set(points) != set(AGES) or any(points[age] != points[AGES[0]] for age in AGES):
            raise ValueError("Age levels must contain the same recording indices and label pairs.")
        if load_points is not None and points[AGES[0]] != load_points:
            raise ValueError("PNG recordings are missing one or more nominal load points.")
        self.image_indices = image_indices
        self.age = np.array([r["age"] for r in self.records])
        self.point = np.array([r["point"] for r in self.records])
        self.speed = np.array([r["speed_level_rpm"] for r in self.records])
        self.torque = np.array([r["torque_level_nm"] for r in self.records])
        self.levels = (np.unique(self.speed), np.unique(self.torque))
        self.fingerprint = fingerprint.hexdigest()
        self.images = None
        self.decode_metadata = None

    def decode(self):
        decoder = ViridisDecoder()
        images = np.empty((len(self.records), len(self.image_indices), *IMAGE_SIZE), dtype=np.uint8)
        for index, paths in enumerate(self.paths):
            for window, path in enumerate(paths):
                images[index, window] = decoder.decode(path)
        self.images = images
        self.decode_metadata = decoder.metadata()

    def statistics(self, indices, windows=TRAIN_WINDOWS):
        """Fit a global intensity scaler using training pixels only."""
        total = squares = 0.0
        count = 0
        for index in indices:
            values = self.images[index, list(windows)].astype(np.float64)
            total += values.sum()
            squares += np.einsum("ijk,ijk->", values, values)
            count += values.size
        mean = total / count
        std = np.sqrt(max(squares / count - mean ** 2, 0))
        if std == 0:
            raise ValueError("Training image intensities have zero variance.")
        return float(mean), float(std)

    def batch_dataset(self, indices, windows, statistics, targets, device):
        values = self.images[np.ix_(indices, windows)]
        data = torch.from_numpy(values.reshape(-1, 1, *IMAGE_SIZE)).to(device, dtype=torch.float32)
        data.sub_(statistics[0]).div_(statistics[1])
        labels = torch.as_tensor(np.repeat(targets.encoded[indices], len(windows), axis=0), device=device)
        recordings = torch.as_tensor(np.repeat(np.arange(len(indices)), len(windows)), device=device)
        return ImageBatches(indices, data, labels, recordings)


class ImageBatches(TensorDataset):
    def __init__(self, recording_indices, *tensors):
        super().__init__(*tensors)
        self.indices = recording_indices

    def __getitems__(self, indices):
        return self[indices]


def image_splits(corpus, protocols):
    for protocol in protocols:
        if protocol == "leave-one-age-out":
            for age in AGES:
                yield Split(protocol, f"test-{age}", np.flatnonzero(corpus.age != age),
                            np.flatnonzero(corpus.age == age))
        else:
            source, target = AGE_TRANSFERS[protocol]
            yield Split(protocol, f"{source}-to-{target}", np.flatnonzero(corpus.age == source),
                        np.flatnonzero(corpus.age == target))
