"""Pair the recorder files and cache vibration inputs at recording level."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd


AGES = ("000", "250", "500", "750")
REPRESENTATIONS = ("raw", "spectrogram", "classical", "mixed")
SENSORS = tuple(f"Seed_Beschleunigung_V{i}" for i in range(1, 6))
CONTROL = ("FC_KS.M5.n_act", "FC_KS.M5.T_meas")
TIME = ("Date", "Time")
FS = 5000
CONTROL_FS = 1000
RECORDING_SECONDS = 20
WINDOW_SECONDS = 2
WINDOW_COUNT = RECORDING_SECONDS // WINDOW_SECONDS
WINDOW_SAMPLES = WINDOW_SECONDS * FS
ANALYSIS_WINDOW_SAMPLES = 256
ANALYSIS_HOP_SAMPLES = 128
ANALYSIS_WINDOW_COUNT = 1 + (WINDOW_SAMPLES - ANALYSIS_WINDOW_SAMPLES) // ANALYSIS_HOP_SAMPLES
SPECTRUM_BINS = ANALYSIS_WINDOW_SAMPLES // 2 + 1
CLASSICAL_FEATURE_COUNT = 12
LEGACY_CACHE_VERSION = 3
CACHE_VERSION = 4
ENTRY = re.compile(r"Recorder_Seed(?:_(\d+))?\.rec")

# Recorder indices, in ascending nominal torque order for each red speed column.
TORQUE_LEVELS = (25, 75, 125, 175, 225, 275, 325, 375, 425, 470, 510)
RED_INDICES_BY_SPEED = {
    250: (259, 228, 91, 190, 133, 214, 230, 183, 43, 101, 155),
    750: (278, 106, 42, 125, 61, 279, 38, 288, 53, 199, 280),
    1250: (132, 65, 64, 157, 4, 179, 270, 2, 149, 189, 193),
    1750: (20, 239, 114, 274, 253, 75, 121, 286, 158, 212, 96),
    2250: (82, 206, 187, 36, 175, 145, 219, 224, 178, 59, 277),
    2750: (9, 273, 165, 136, 227, 34, 62, 41, 72),
    3250: (185, 103, 24, 203, 140, 192, 137),
    3750: (122, 290, 208, 83, 54, 213),
}
SPEED_LEVELS = tuple(RED_INDICES_BY_SPEED)
RED_LOAD_POINTS = dict(sorted(
    (index, (speed, torque))
    for speed, indices in RED_INDICES_BY_SPEED.items()
    for index, torque in zip(indices, TORQUE_LEVELS)
))


def recorder_pairs(archive):
    members = {}
    for name in archive.namelist():
        match = ENTRY.fullmatch(PurePosixPath(name).name)
        if match:
            number = int(match[1] or 0)
            if number in members:
                raise ValueError(f"{archive.filename}: duplicate recorder index {number}")
            members[number] = name
    indices = sorted(members)
    if not indices or len(indices) % 3 or indices != list(range(indices[0], indices[-1] + 1)):
        raise ValueError(f"{archive.filename}: expected consecutive temperature/control/vibration triplets")
    return [(members[i], members[i + 1]) for i in indices[1::3]]


def read_record(archive, name, columns):
    with archive.open(name) as stream:
        return pd.read_csv(
            stream,
            sep=";",
            encoding="latin1",
            skiprows=[1],
            usecols=[*TIME, *columns],
            dtype={column: np.float32 for column in columns},
        )


def recording_clock(frame, rate, name):
    def timestamp(row):
        return datetime.strptime(f"{row.Date} {row.Time}", "%d.%m.%Y %H:%M:%S.%f")

    if len(frame) < 2:
        raise ValueError(f"{name}: too few samples")
    first = timestamp(frame.iloc[0])
    step = (timestamp(frame.iloc[1]) - first).total_seconds()
    span = (timestamp(frame.iloc[-1]) - first).total_seconds()
    if abs(step * rate - 1) > 0.01 or abs(span * rate - (len(frame) - 1)) > 1:
        raise ValueError(f"{name}: timestamps disagree with {rate} Hz")
    return first


def load_recording(archive, control_name, vibration_name, channels):
    vibration = read_record(archive, vibration_name, channels)
    control = read_record(archive, control_name, CONTROL)
    vibration_start = recording_clock(vibration, FS, vibration_name)
    control_start = recording_clock(control, CONTROL_FS, control_name)
    sample_count = RECORDING_SECONDS * FS
    start = (len(vibration) - sample_count) // 2
    if start < 0:
        raise ValueError(f"{vibration_name}: fewer than {RECORDING_SECONDS} seconds")

    offset = (vibration_start - control_start).total_seconds() + start / FS
    first_control = int(np.ceil(offset * CONTROL_FS - 1e-6))
    control_count = RECORDING_SECONDS * CONTROL_FS
    if first_control < 0 or first_control + control_count > len(control):
        raise ValueError(f"{control_name}: control data do not cover the vibration interval")
    control_slice = control.iloc[first_control:first_control + control_count]
    labels = control_slice.loc[:, list(CONTROL)].to_numpy()
    valid = np.isfinite(labels).all(axis=1) & (np.abs(labels) < 1e6).all(axis=1)
    if valid.mean() < 0.99:
        raise ValueError(f"{control_name}: more than 1% invalid control samples")
    speed, torque = np.median(labels[valid], axis=0).tolist()

    data = vibration.iloc[start:start + sample_count].loc[:, list(channels)].to_numpy()
    if not np.isfinite(data).all() or np.abs(data).max() >= 1e6:
        raise ValueError(f"{vibration_name}: invalid acceleration samples")
    metadata = {
        "speed_rpm": speed,
        "torque_nm": torque,
        "control_file": control_name,
        "vibration_file": vibration_name,
        "vibration_samples_recorded": len(vibration),
        "first_sample_used": start,
    }
    return data.reshape(WINDOW_COUNT, WINDOW_SAMPLES, len(channels)), metadata


def analysis_windows(windows):
    """Split each 2 s example into aligned windows of samples and vibration channels."""
    views = np.lib.stride_tricks.sliding_window_view(windows, ANALYSIS_WINDOW_SAMPLES, axis=1)
    return np.swapaxes(views[:, ::ANALYSIS_HOP_SAMPLES], -1, -2)


def _log_spectrogram(segments):
    taper = np.hanning(ANALYSIS_WINDOW_SAMPLES).astype(np.float32)
    spectrum = np.fft.rfft(np.swapaxes(segments, -1, -2) * taper, axis=-1)
    power = np.abs(spectrum / taper.sum()) ** 2
    return np.log(np.maximum(power, 1e-12)).swapaxes(1, 2)


def log_spectrogram(windows):
    return _log_spectrogram(analysis_windows(windows))


def _classical_features(segments):
    mean = segments.mean(axis=2)
    centered = segments - mean[:, :, None, :]
    rms = np.sqrt(np.mean(segments ** 2, axis=2))
    std = np.sqrt(np.mean(centered ** 2, axis=2))
    peak = np.max(np.abs(segments), axis=2)
    standardized = centered / np.maximum(std[:, :, None, :], 1e-8)
    skew = np.mean(standardized ** 3, axis=2)
    kurtosis = np.mean(standardized ** 4, axis=2)
    taper = np.hanning(ANALYSIS_WINDOW_SAMPLES).astype(np.float32)
    frequency_power = np.abs(
        np.fft.rfft(centered * taper[None, None, :, None], axis=2) / taper.sum()
    ) ** 2
    frequencies = np.fft.rfftfreq(ANALYSIS_WINDOW_SAMPLES, 1 / FS)
    edges = (0, 100, 300, 700, 1500, FS / 2 + 1)
    bands = [
        np.log(np.maximum(frequency_power[:, :, (frequencies >= low) & (frequencies < high)].sum(axis=2), 1e-12))
        for low, high in zip(edges, edges[1:])
    ]
    return np.stack(
        [mean, rms, std, peak, peak / np.maximum(rms, 1e-8), skew, kurtosis, *bands], axis=-1
    ).swapaxes(1, 2)


def classical_features(windows):
    return _classical_features(analysis_windows(windows))


def recording_features(windows):
    """Return one channel-by-window-by-value tensor for each 2 s input."""
    segments = analysis_windows(windows)
    return {
        "raw": np.moveaxis(segments, -1, 1),
        "spectrogram": _log_spectrogram(segments),
        "classical": _classical_features(segments),
    }


def prepare_age(data_dir, output, age, channels, limit):
    source = data_dir / f"Test_LK_{age}.zip"
    fingerprint = {
        "version": CACHE_VERSION,
        "archive": source.name,
        "archive_bytes": source.stat().st_size,
        "archive_mtime_ns": source.stat().st_mtime_ns,
        "channels": list(channels),
        "limit_per_age": limit,
    }
    destination = output / age
    metadata_path = destination / "metadata.json"
    if metadata_path.is_file():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        compatible = (fingerprint, {**fingerprint, "version": LEGACY_CACHE_VERSION})
        if existing["source"] in compatible and all(
            (destination / f"{name}.npy").is_file() for name in REPRESENTATIONS[:-1]
        ):
            print(f"LK {age}: {len(existing['records'])} Aufnahmen bereits vorbereitet", flush=True)
            return
        raise ValueError(f"{destination}: settings differ or cache is incomplete. Choose a fresh output directory.")

    with ZipFile(source) as archive, TemporaryDirectory(prefix=f"{age}-", dir=output) as temporary:
        pairs = recorder_pairs(archive)
        selected = list(RED_LOAD_POINTS)[:limit]
        if any(index >= len(pairs) for index in selected):
            raise ValueError(f"{source.name}: archive is missing selected load points")
        temporary = Path(temporary)
        staged = temporary / age
        staged.mkdir()
        arrays = {}
        records = []
        for row, index in enumerate(selected):
            control_name, vibration_name = pairs[index]
            windows, metadata = load_recording(archive, control_name, vibration_name, channels)
            speed, torque = RED_LOAD_POINTS[index]
            if abs(metadata["speed_rpm"] - speed) > 10 or abs(abs(metadata["torque_nm"]) - torque) > 12.5:
                raise ValueError(f"{source.name}: recording {index} disagrees with its nominal load point")
            features = recording_features(windows)
            if row == 0:
                for name, values in features.items():
                    arrays[name] = np.lib.format.open_memmap(
                        staged / f"{name}.npy",
                        mode="w+",
                        dtype=np.float16 if name == "spectrogram" else np.float32,
                        shape=(len(selected), *values.shape),
                    )
            for name, values in features.items():
                arrays[name][row] = values
            records.append({"age": age, "point": index, "speed_level_rpm": speed, "torque_level_nm": torque, **metadata})
            if (row + 1) % 50 == 0:
                print(f"LK {age}: {row + 1}/{len(selected)}", flush=True)
        for array in arrays.values():
            array.flush()
        del array
        arrays.clear()
        (staged / "metadata.json").write_text(
            json.dumps({"source": fingerprint, "records": records}, indent=2), encoding="utf-8"
        )
        staged.rename(destination)
    print(f"LK {age}: {len(records)} Aufnahmen vorbereitet", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("prepared"))
    parser.add_argument("--channels", choices=SENSORS, nargs="+", default=list(SENSORS))
    parser.add_argument("--limit-per-age", type=int)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1 or (args.limit_per_age is not None and args.limit_per_age < 1):
        parser.error("worker and recording counts must be positive")
    if len(set(args.channels)) != len(args.channels):
        parser.error("each channel can be selected only once")
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(prepare_age, args.data_dir, args.output, age, args.channels, args.limit_per_age)
            for age in AGES
        ]
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
