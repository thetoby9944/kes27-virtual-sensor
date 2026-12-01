"""Fixed 72-run KES 27 protocol with matched load points and model capacity."""

from argparse import ArgumentParser
import csv
from functools import partial
from hashlib import file_digest, sha256
from itertools import product
import json
from math import ceil
import os
from pathlib import Path
from statistics import mean, stdev
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from filelock import FileLock
import matplotlib
import numpy as np
from PIL import __version__ as pillow_version
import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
import torch
from torch.utils.data import DataLoader, Sampler

from augmentation import TrainBatchAugmentation, augmentation_settings
from experiment import Dataset, Targets, prediction_metrics
from image_data import ImageCorpus
from models import IMAGE_MODELS
from preprocessing import AGES, RED_LOAD_POINTS, SENSORS, WINDOW_COUNT
from protocol_models import ProtocolSpectrogramClassifier, architecture
from run_baseline import Windows, collated_batch, predict_recordings, prediction_rows
from run_experiments import ROOT, STANDARD_SPLITS, recording_split, write_summary
from run_images import LEARNING_RATE, WEIGHT_DECAY, augment_images, save_json
from training import MetricHistory, ValidationLossAverage, VibrationTraining


PROTOCOL = "kes27-v1"
EPOCHS = 250
WARMUP_EPOCHS = 37.5
BATCH_SIZE = 64
PRECISION = "16-mixed"
SELECTION_METRIC = "val_loss"
METRICS = ("accuracy_pair", "accuracy_speed", "accuracy_torque")
HEADS = ("joint", "separate")
REPRESENTATIONS = ("png", "spectrogram")
PNG_AUGMENTATION = {
    "time_mask_max_columns": 10,
    "frequency_mask_max_rows": 5,
    "probability_per_axis": 0.5,
}
TENSOR_AUGMENTATION = augmentation_settings("spectrogram")
DATA_WINDOWS = {
    "png": {"train": tuple(range(14)), "gap": (14, 15), "validation": tuple(range(16, 20)),
            "test": tuple(range(20))},
    "spectrogram": {"train": tuple(range(7)), "gap": (7,), "validation": (8, 9),
                    "test": tuple(range(WINDOW_COUNT))},
}
CODE_FILES = (
    "augmentation.py", "experiment.py", "image_data.py", "models.py", "muon.py", "preprocessing.py",
    "protocol_models.py", "run_baseline.py", "run_experiments.py", "run_images.py",
    "run_protocol_v1.py", "training.py",
)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def source_metadata(corpora):
    png = corpora["png"]
    images = sha256()
    for group in png.paths:
        for path in group:
            images.update(f"{path.name}:{digest(path)}\n".encode())
    return {
        "png": {
            "directory": str(png.directory),
            "selected_files": sum(map(len, png.paths)),
            "selected_png_sha256": images.hexdigest(),
            "original_image_indices": list(png.image_indices),
            "intensity": "inverse viridis palette, nearest RGB",
            "normalization": "global z-score fitted on train pixels",
        },
        "spectrogram": {
            "directory": str(ROOT / "prepared"),
            "archive_sources": corpora["spectrogram"].sources,
            "normalization": "z-score per vibration channel and frequency bin fitted on train windows",
            "cache_sha256": {
                age: {name: digest(ROOT / "prepared" / age / name)
                      for name in ("metadata.json", "spectrogram.npy")}
                for age in AGES
            },
        },
    }


def load_corpora():
    png = ImageCorpus(ROOT / "spectrogram", load_points=RED_LOAD_POINTS, image_indices=range(5, 25))
    tensor = Dataset(ROOT / "prepared", ("spectrogram",))
    if any(tuple(source["channels"]) != SENSORS for source in tensor.sources.values()):
        raise ValueError("The prepared cache must contain V1 through V5, in that order.")
    keys = ("age", "point", "speed_level_rpm", "torque_level_nm")
    expected = {(age, point, speed, torque) for age in AGES
                for point, (speed, torque) in RED_LOAD_POINTS.items()}
    for corpus in (png, tensor):
        labels = [tuple(record[key] for key in keys) for record in corpus.records]
        if set(labels) != expected or len(labels) != len(expected):
            raise ValueError("Both inputs must contain every nominal load point exactly once per age.")
    return {"png": png, "spectrogram": tensor}


def run_parameters(corpora):
    head_sizes = {"joint": [len(RED_LOAD_POINTS)], "separate": [len(levels) for levels in corpora["png"].levels]}
    models = {}
    with torch.device("meta"):
        for representation, family, head in product(REPRESENTATIONS, IMAGE_MODELS, HEADS):
            config = architecture(family, representation, head_sizes[head])
            model = ProtocolSpectrogramClassifier(**config)
            models[representation, family, head] = (config, sum(p.numel() for p in model.parameters()))
    return models


def build_plan(corpora, seeds, output):
    models = run_parameters(corpora)
    runs = []
    for (train, test), (rep, family, head), seed in product(STANDARD_SPLITS, models, seeds):
        split = recording_split(corpora[rep], train, test)
        windows = DATA_WINDOWS[rep]
        config, parameters = models[rep, family, head]
        relative = Path(rep) / split.protocol / split.fold / family / head / str(seed)
        steps = ceil(len(split.train) * len(windows["train"]) / BATCH_SIZE)
        runs.append({
            "protocol": split.protocol, "fold": split.fold,
            "train_ages": ["LK" + age for age in train], "test_ages": ["LK" + age for age in test],
            "preprocessing": rep, "model": family, "head": head, "seed": seed,
            "architecture": config, "parameters": parameters, "run_directory": relative.as_posix(),
            "train_recordings": len(split.train), "test_recordings": len(split.test),
            "train_examples": len(split.train) * len(windows["train"]),
            "validation_examples": len(split.train) * len(windows["validation"]),
            "test_examples": len(split.test) * len(windows["test"]),
            "optimizer_steps_per_epoch": steps, "total_optimizer_steps": EPOCHS * steps,
            "warmup_steps": int(EPOCHS * steps * (WARMUP_EPOCHS / EPOCHS)),
        })
    runs.sort(key=lambda job: IMAGE_MODELS.index(job["model"]))
    return {
        "protocol_version": PROTOCOL, "output": str(output), "total_runs": len(runs), "seeds": list(seeds),
        "training": {
            "max_epochs": EPOCHS, "early_stopping": False, "checkpoint_metric": SELECTION_METRIC,
            "batch_size": BATCH_SIZE, "precision": PRECISION, "deterministic_algorithms": True,
            "optimizer": "Chicks4FreeID Muon + AdamW", "peak_learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY, "scheduler": "cosine", "warmup_epochs": WARMUP_EPOCHS,
            "minimum_lr": 0.0, "loss": "mean cross-entropy across heads",
            "recording_prediction": "argmax of mean window softmax probabilities per head",
            "augmentation_strength": 1.0, "augmentation": {"png": PNG_AUGMENTATION,
                                                          "spectrogram": TENSOR_AUGMENTATION},
        },
        "load_points": {str(point): list(label) for point, label in RED_LOAD_POINTS.items()},
        "split_seconds_within_central_20": {"train": [0, 14], "gap": [14, 16],
                                           "validation": [16, 20], "test": [0, 20]},
        "input_window_indices": {
            "png": {stage: [5 + index for index in indices] for stage, indices in DATA_WINDOWS["png"].items()},
            "spectrogram": {stage: list(indices) for stage, indices in DATA_WINDOWS["spectrogram"].items()},
        },
        "input_window_index_reference": {"png": "original 30 images", "spectrogram": "cached central 20 seconds"},
        "sources": source_metadata(corpora),
        "code_sha256": {name: digest(Path(__file__).with_name(name)) for name in CODE_FILES},
        "software": {"python": sys.version.split()[0], "torch": str(torch.__version__),
                     "lightning": pl.__version__, "numpy": np.__version__, "cuda": torch.version.cuda,
                     "matplotlib": matplotlib.__version__, "pillow": pillow_version},
        "runs": runs,
    }


def epoch_seed(seed, epoch, stream):
    return int.from_bytes(sha256(f"{seed}:{epoch}:{stream}".encode()).digest()[:8], "little")


class EpochSampler(Sampler):
    """Recreate the same example order independently at each epoch, including on resume."""

    def __init__(self, size, seed):
        self.size = size
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.size

    def __iter__(self):
        generator = torch.Generator().manual_seed(epoch_seed(self.seed, self.epoch, "sampler"))
        return iter(torch.randperm(self.size, generator=generator).tolist())


class ProtocolTraining(VibrationTraining):
    @staticmethod
    def build_model(architecture):
        return ProtocolSpectrogramClassifier(**architecture)

    def __init__(self, seed, **kwargs):
        super().__init__(**kwargs)
        self.save_hyperparameters({"seed": seed})

    def on_train_epoch_start(self):
        # Isolate dropout and augmentation from loader and checkpoint restoration RNG.
        torch.manual_seed(epoch_seed(self.hparams.seed, self.current_epoch, "training"))


def loader(corpus, rep, indices, stage, statistics, targets, device, seed):
    windows = DATA_WINDOWS[rep][stage]
    if rep == "png":
        batch = corpus.batch_dataset(indices, windows, statistics, targets, device)
    else:
        batch = Windows(corpus, indices, rep, statistics, targets.encoded, windows).to_device(device)
    collate = collated_batch
    sampler = None
    if stage == "train":
        sampler = EpochSampler(len(batch), seed)
        collate = (partial(augment_images, settings=PNG_AUGMENTATION) if rep == "png" else
                   TrainBatchAugmentation(rep, strength=1.0))
    return DataLoader(batch, batch_size=BATCH_SIZE, sampler=sampler, collate_fn=collate, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


def train_run(job, corpus, split, statistics, output, plan_sha, device):
    folder = output / job["run_directory"]
    seed, task, rep = (job[key] for key in ("seed", "head", "preprocessing"))
    targets = Targets(corpus, task, split.train)
    if list(targets.head_sizes) != job["architecture"]["head_sizes"] or (targets.encoded[split.test] < 0).any():
        raise ValueError(f"{job['fold']}: training and test classes differ.")
    config = {
        **job, "plan_sha256": plan_sha, "classes": targets.label_values(),
        "normalization_statistics": [np.asarray(statistic).tolist() for statistic in statistics],
        "train_recording_ids": [[str(corpus.age[i]), int(corpus.point[i])] for i in split.train],
        "test_recording_ids": [[str(corpus.age[i]), int(corpus.point[i])] for i in split.test],
        "decode": corpus.decode_metadata if rep == "png" else None,
    }
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "config.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
        raise ValueError(f"Run settings differ in {folder}")
    save_json(path, config)
    report_path = folder / "run.json"
    best_path = folder / "checkpoints" / "best.ckpt"
    last_path = folder / "checkpoints" / "last.ckpt"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["config"] != config or report["epochs_completed"] != EPOCHS or not all(
            path.is_file() for path in (folder / "predictions.csv", folder / "model.pt", best_path, last_path)
        ):
            raise ValueError(f"Completed run is inconsistent in {folder}")
        return report

    pl.seed_everything(seed, workers=True)
    module = ProtocolTraining(seed=seed, architecture=job["architecture"], task=task, classes=targets.label_values(),
                              learning_rate=LEARNING_RATE, weight_decay=WEIGHT_DECAY, scheduler="cosine",
                              warmup_fraction=WARMUP_EPOCHS / EPOCHS, chicks4freeid_optimizer=True, optimizer="muon")
    history = MetricHistory()
    checkpoint_options = dict(dirpath=best_path.parent, save_top_k=1, enable_version_counter=False,
                              save_on_train_epoch_end=True)
    checkpoint = ModelCheckpoint(filename="best", monitor=SELECTION_METRIC, mode="min", **checkpoint_options)
    latest = ModelCheckpoint(filename="last", **checkpoint_options)
    trainer = pl.Trainer(
        max_epochs=EPOCHS, accelerator="gpu", devices=1, deterministic=True, precision=PRECISION,
        callbacks=[history, ValidationLossAverage(5), checkpoint, latest, LearningRateMonitor(logging_interval="step")],
        logger=CSVLogger(save_dir=str(folder), name="csv"), log_every_n_steps=1, num_sanity_val_steps=0,
        enable_progress_bar=False, enable_model_summary=False, default_root_dir=folder,
    )
    last = torch.load(last_path, map_location="cpu", weights_only=True) if last_path.exists() else None
    if last is not None and last["epoch"] + 1 == EPOCHS:
        history.load_state_dict(last["callbacks"][history.state_key])
    else:
        train = loader(corpus, rep, split.train, "train", statistics, targets, device, seed)
        val = loader(corpus, rep, split.train, "validation", statistics, targets, device, seed)
        trainer.fit(module, train, val, ckpt_path=str(last_path) if last is not None else None)
        del train, val
    epochs = list(history.epochs)
    if [row["epoch"] for row in epochs] != list(range(1, EPOCHS + 1)):
        raise RuntimeError(f"Expected {EPOCHS} completed epochs for {folder}")
    final = torch.load(last_path, map_location="cpu", weights_only=True)
    if final["global_step"] != job["total_optimizer_steps"] or any(
        lr != 0.0 for lr in final["lr_schedulers"][0]["_last_lr"]
    ):
        raise RuntimeError(f"Final checkpoint did not complete the planned cosine schedule in {folder}")
    best = min(epochs, key=lambda row: row[SELECTION_METRIC])
    selected = torch.load(best_path, map_location="cpu", weights_only=True)
    if selected["epoch"] + 1 != best["epoch"]:
        raise RuntimeError(f"Best checkpoint disagrees with validation history in {folder}")

    test = loader(corpus, rep, split.test, "test", statistics, targets, device, seed)
    trainer.test(module, dataloaders=test, ckpt_path=str(best_path), verbose=False)
    model = module.model.to(device)
    with trainer.precision_plugin.forward_context():
        decoded = predict_recordings(model, test, targets, device)
    if rep == "png":
        rows = [
            {**corpus.records[index], **{key: int(values[i]) for key, values in decoded.items()}}
            for i, index in enumerate(split.test)
        ]
    else:
        rows = prediction_rows(corpus, split, targets, decoded)
    metrics = prediction_metrics(rows)
    for metric in METRICS:
        if abs(metrics[metric] - float(trainer.callback_metrics["test_record_" + metric])) > 1e-6:
            raise RuntimeError(f"Recording-level {metric} disagrees with Lightning.")
    write_summary(folder / "predictions.csv", rows)
    staging = folder / "model.pt.tmp"
    torch.save({"model": {key: value.cpu() for key, value in module.model.state_dict().items()},
                "config": config}, staging)
    staging.replace(folder / "model.pt")
    report = {
        "config": config, "epochs": epochs, "epochs_completed": len(epochs), "early_stopped": False,
        "selected_checkpoint_epoch": best["epoch"], "selected_validation_loss": best[SELECTION_METRIC],
        "metrics": metrics, "test_recordings": len(rows),
    }
    save_json(report_path, report)
    return report


def summarize(output, rows, seeds):
    write_summary(output / "summary.csv", rows)
    groups, folds = {}, {}
    for row in rows:
        model = tuple(row[key] for key in ("preprocessing", "model", "head"))
        groups.setdefault((*model, row["protocol"], row["fold"]), []).append(row)
        if row["protocol"] == "leave-one-age-out":
            folds.setdefault((*model, row["seed"]), []).append(row)
    for (rep, family, head, seed), results in folds.items():
        if len(results) == len(AGES):
            averaged = {metric: mean(row[metric] for row in results) for metric in METRICS}
            key = rep, family, head, "leave-one-age-out", "mean-four-folds"
            groups.setdefault(key, []).append({"seed": seed, **averaged})
    summary = []
    for (rep, family, head, protocol, fold), group in groups.items():
        values = {}
        for metric in METRICS:
            scores = [row[metric] for row in group]
            values[metric + "_mean"] = mean(scores)
            values[metric + "_std"] = stdev(scores) if len(scores) > 1 else None
        summary.append({
            "preprocessing": rep, "model": family, "head": head, "protocol": protocol, "fold": fold,
            "seeds_completed": len(group), "seeds_planned": len(seeds),
            "seeds": "+".join(str(row["seed"]) for row in group), **values,
        })
    write_summary(output / "summary_by_seed.csv", summary)


def execute(plan, corpora, output):
    if not torch.cuda.is_available():
        raise SystemExit("This protocol uses CUDA with 16-bit mixed precision.")
    torch.set_num_threads(4)
    path = output / "plan.json"
    if output.exists() and not path.exists() and any(item.name != ".training.lock" for item in output.iterdir()):
        raise ValueError(f"Output is already occupied: {output}")
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != plan:
        raise ValueError(f"Existing plan differs in {output}. Choose a fresh output directory.")
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(output / ".training.lock", timeout=0):
        plan_bytes = json.dumps(plan, indent=2, allow_nan=False)
        if path.exists():
            if json.loads(path.read_text(encoding="utf-8")) != plan:
                raise ValueError(f"Existing plan differs in {output}. Choose a fresh output directory.")
        else:
            if any(item.name != ".training.lock" for item in output.iterdir()):
                raise ValueError(f"Output is already occupied: {output}")
            save_json(path, plan)
        plan_sha = sha256(plan_bytes.encode()).hexdigest()
        runtime = {
            "device": torch.cuda.get_device_name(0), "cudnn": torch.backends.cudnn.version(),
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        }
        runtime_path = output / "runtime.json"
        if runtime_path.exists() and json.loads(runtime_path.read_text(encoding="utf-8")) != runtime:
            raise ValueError("The saved runtime differs. Choose a fresh output directory.")
        save_json(runtime_path, runtime)
        corpora["png"].decode()
        stats, rows = {}, []
        for job in plan["runs"]:
            rep = job["preprocessing"]
            corpus = corpora[rep]
            train_ages = [age[2:] for age in job["train_ages"]]
            test_ages = [age[2:] for age in job["test_ages"]]
            split = recording_split(corpus, train_ages, test_ages)
            key = rep, tuple(train_ages)
            if key not in stats:
                windows = DATA_WINDOWS[rep]["train"]
                stats[key] = (corpus.statistics(split.train, windows) if rep == "png" else
                              corpus.channel_statistics(rep, split.train, list(windows)))
            print(f"[{len(rows) + 1}/{plan['total_runs']}] {job['run_directory']}", flush=True)
            report = train_run(job, corpus, split, stats[key], output, plan_sha, torch.device("cuda"))
            rows.append({
                **{key: job[key] for key in ("protocol", "fold", "preprocessing", "model", "head", "seed",
                                             "parameters", "test_recordings", "run_directory")},
                "train_ages": "+".join(job["train_ages"]), "test_ages": "+".join(job["test_ages"]),
                "epochs_completed": report["epochs_completed"], "selected_epoch": report["selected_checkpoint_epoch"],
                **{metric: report["metrics"][metric] for metric in METRICS},
            })
            summarize(output, rows, plan["seeds"])


def main(argv):
    parser = ArgumentParser(prog="run_experiments.py --protocol-v1", description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11])
    parser.add_argument("--output", type=Path, default=ROOT / "runs_protocol_v1")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan-only", action="store_true", help="print the full plan (default)")
    mode.add_argument("--execute", action="store_true", help="train or resume the approved plan")
    args = parser.parse_args(argv)
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct unsigned 32-bit seeds.")
    output = args.output.resolve()
    corpora = load_corpora()
    plan = build_plan(corpora, args.seeds, output)
    if args.execute:
        execute(plan, corpora, output)
    else:
        print(json.dumps(plan, indent=2, allow_nan=False))
