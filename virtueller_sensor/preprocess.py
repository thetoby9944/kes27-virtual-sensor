"""Build the five-channel log-power STFT cache from the four recorder archives."""

from argparse import ArgumentParser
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
SENSORS = tuple(f"Seed_Beschleunigung_V{i}" for i in range(1, 6))
CONTROL = ("FC_KS.M5.n_act", "FC_KS.M5.T_meas")
TIME = ("Date", "Time")
FS = 5000
CONTROL_FS = 1000
RECORDING_SECONDS = 20
WINDOW_SECONDS = 2
WINDOW_COUNT = RECORDING_SECONDS // WINDOW_SECONDS
WINDOW_SAMPLES = WINDOW_SECONDS * FS
STFT_SAMPLES = 256
STFT_HOP = 128
STFT_FRAMES = 1 + (WINDOW_SAMPLES - STFT_SAMPLES) // STFT_HOP
SPECTRUM_BINS = STFT_SAMPLES // 2 + 1
CACHE_VERSION = 4
RECORDER_ENTRY = re.compile(r"Recorder_Seed(?:_(\d+))?\.rec")

# The 77 nominal load points recorded at every age: recorder indices per speed, in ascending torque order.
TORQUE_LEVELS = (25, 75, 125, 175, 225, 275, 325, 375, 425, 470, 510)
RECORDINGS_BY_SPEED = {
    250: (259, 228, 91, 190, 133, 214, 230, 183, 43, 101, 155),
    750: (278, 106, 42, 125, 61, 279, 38, 288, 53, 199, 280),
    1250: (132, 65, 64, 157, 4, 179, 270, 2, 149, 189, 193),
    1750: (20, 239, 114, 274, 253, 75, 121, 286, 158, 212, 96),
    2250: (82, 206, 187, 36, 175, 145, 219, 224, 178, 59, 277),
    2750: (9, 273, 165, 136, 227, 34, 62, 41, 72),
    3250: (185, 103, 24, 203, 140, 192, 137),
    3750: (122, 290, 208, 83, 54, 213),
}
SPEED_LEVELS = tuple(RECORDINGS_BY_SPEED)
LOAD_POINTS = dict(sorted(
    (index, (speed, torque))
    for speed, indices in RECORDINGS_BY_SPEED.items()
    for index, torque in zip(indices, TORQUE_LEVELS)
))


def recorder_pairs(archive):
    """Return the (control, vibration) file pair of every temperature/control/vibration recorder triplet."""
    members = {}
    for name in archive.namelist():
        match = RECORDER_ENTRY.fullmatch(PurePosixPath(name).name)
        if match:
            if int(match[1] or 0) in members:
                raise ValueError(f"{archive.filename}: duplicate recorder index in {name}")
            members[int(match[1] or 0)] = name
    indices = sorted(members)
    if not indices or len(indices) % 3 or indices != list(range(indices[0], indices[-1] + 1)):
        raise ValueError(f"{archive.filename}: expected consecutive temperature/control/vibration triplets")
    return [(members[i], members[i + 1]) for i in indices[1::3]]


def read_record(archive, name, columns):
    with archive.open(name) as stream:
        return pd.read_csv(stream, sep=";", encoding="latin1", skiprows=[1], usecols=[*TIME, *columns],
                           dtype={column: np.float32 for column in columns})


def start_time(frame, rate, name):
    def timestamp(row):
        return datetime.strptime(f"{row.Date} {row.Time}", "%d.%m.%Y %H:%M:%S.%f")

    first = timestamp(frame.iloc[0])
    step = (timestamp(frame.iloc[1]) - first).total_seconds()
    span = (timestamp(frame.iloc[-1]) - first).total_seconds()
    if abs(step * rate - 1) > 0.01 or abs(span * rate - (len(frame) - 1)) > 1:
        raise ValueError(f"{name}: timestamps disagree with {rate} Hz")
    return first


def load_recording(archive, control_name, vibration_name):
    """Cut the central 20 s of vibration and measure speed and torque over the same interval."""
    vibration = read_record(archive, vibration_name, SENSORS)
    control = read_record(archive, control_name, CONTROL)
    sample_count = RECORDING_SECONDS * FS
    start = (len(vibration) - sample_count) // 2
    if start < 0:
        raise ValueError(f"{vibration_name}: fewer than {RECORDING_SECONDS} seconds")

    offset = (start_time(vibration, FS, vibration_name) - start_time(control, CONTROL_FS, control_name)).total_seconds()
    first_control = int(np.ceil((offset + start / FS) * CONTROL_FS - 1e-6))
    control_count = RECORDING_SECONDS * CONTROL_FS
    if first_control < 0 or first_control + control_count > len(control):
        raise ValueError(f"{control_name}: control data do not cover the vibration interval")
    labels = control.iloc[first_control:first_control + control_count].loc[:, list(CONTROL)].to_numpy()
    valid = np.isfinite(labels).all(axis=1) & (np.abs(labels) < 1e6).all(axis=1)
    if valid.mean() < 0.99:
        raise ValueError(f"{control_name}: more than 1% invalid control samples")
    speed, torque = np.median(labels[valid], axis=0).tolist()

    data = vibration.iloc[start:start + sample_count].loc[:, list(SENSORS)].to_numpy()
    if not np.isfinite(data).all() or np.abs(data).max() >= 1e6:
        raise ValueError(f"{vibration_name}: invalid acceleration samples")
    metadata = {
        "speed_rpm": speed, "torque_nm": torque, "control_file": control_name, "vibration_file": vibration_name,
        "vibration_samples_recorded": len(vibration), "first_sample_used": start,
    }
    return data.reshape(WINDOW_COUNT, WINDOW_SAMPLES, len(SENSORS)), metadata


def log_power_stft(windows):
    """Map (window, sample, channel) to (window, channel, frame, frequency bin) log power."""
    frames = np.lib.stride_tricks.sliding_window_view(windows, STFT_SAMPLES, axis=1)[:, ::STFT_HOP]
    taper = np.hanning(STFT_SAMPLES).astype(np.float32)
    power = np.abs(np.fft.rfft(frames * taper, axis=-1) / taper.sum()) ** 2
    return np.log(np.maximum(power, 1e-12)).swapaxes(1, 2)


def prepare_age(data_dir, output, age):
    archive_path = data_dir / f"Test_LK_{age}.zip"
    source = {
        "version": CACHE_VERSION, "archive": archive_path.name, "archive_bytes": archive_path.stat().st_size,
        "archive_mtime_ns": archive_path.stat().st_mtime_ns, "channels": list(SENSORS),
    }
    destination = output / age
    if (destination / "metadata.json").is_file():
        if json.loads((destination / "metadata.json").read_text(encoding="utf-8"))["source"] != source:
            raise ValueError(f"{destination} was built from different settings. Choose a fresh output directory.")
        print(f"LK{age}: already prepared", flush=True)
        return

    with ZipFile(archive_path) as archive, TemporaryDirectory(prefix=f"{age}-", dir=output) as temporary:
        pairs = recorder_pairs(archive)
        staged = Path(temporary) / age
        staged.mkdir()
        spectrogram = np.lib.format.open_memmap(
            staged / "spectrogram.npy", mode="w+", dtype=np.float16,
            shape=(len(LOAD_POINTS), WINDOW_COUNT, len(SENSORS), STFT_FRAMES, SPECTRUM_BINS),
        )
        records = []
        for row, (index, (speed, torque)) in enumerate(LOAD_POINTS.items()):
            windows, metadata = load_recording(archive, *pairs[index])
            if abs(metadata["speed_rpm"] - speed) > 10 or abs(abs(metadata["torque_nm"]) - torque) > 12.5:
                raise ValueError(f"{archive_path.name}: recording {index} disagrees with its nominal load point")
            spectrogram[row] = log_power_stft(windows)
            records.append({"age": age, "point": index, "speed_level_rpm": speed, "torque_level_nm": torque,
                            **metadata})
        spectrogram.flush()
        del spectrogram
        (staged / "metadata.json").write_text(json.dumps({"source": source, "records": records}, indent=2),
                                              encoding="utf-8")
        staged.rename(destination)
    print(f"LK{age}: {len(records)} recordings prepared", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("."), help="folder with Test_LK_<age>.zip")
    parser.add_argument("--output", type=Path, default=Path("prepared"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as executor:
        for future in [executor.submit(prepare_age, args.data_dir, args.output, age) for age in AGES]:
            future.result()


if __name__ == "__main__":
    main()
