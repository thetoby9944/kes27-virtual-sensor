"""Compare the temporal Transformer and ViT on the existing PNG spectrograms."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory


def restrict_network(event, arguments):
    if event in {
        "socket.connect", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo",
        "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo",
    }:
        raise OSError("Network calls are disabled during local image training.")


if __name__ == "__main__":
    sys.addaudithook(restrict_network)

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader

from augmentation import block_mask
from experiment import TASKS, Targets, prediction_metrics
from image_data import (
    GAP_WINDOWS, IMAGE_COUNT, IMAGE_PROTOCOLS, IMAGE_SIZE, TRAIN_WINDOWS, VALIDATION_WINDOWS,
    ImageCorpus, image_splits,
)
from models import FFTP_TIME_PATCH_WIDTH, IMAGE_MODELS
from preprocessing import AGES
from run_baseline import collated_batch, predict_recordings
from training import MetricHistory, ValidationLossAverage, VibrationTraining


AUGMENTATION = {"time_mask_max_columns": 5, "frequency_mask_max_rows": 5, "probability_per_axis": 0.575}
SMOOTHING_EPOCHS = 5
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.05


def augment_images(batch, settings=AUGMENTATION):
    images, labels, recordings = batch
    count, _, height, width = images.shape
    probability = settings["probability_per_axis"]
    time = block_mask(width, (count,), settings["time_mask_max_columns"], probability, images.device)
    frequency = block_mask(height, (count,), settings["frequency_mask_max_rows"], probability, images.device)
    mask = time[:, None, None, :] | frequency[:, None, :, None]
    return images.masked_fill(mask, 0), labels, recordings


class ImageTraining(VibrationTraining):
    def log(self, name, value, *args, **kwargs):
        kwargs["logger"] = False
        return super().log(name, value, *args, **kwargs)


class ImageHistory(MetricHistory):
    def __init__(self, destination):
        super().__init__()
        self.destination = destination

    def on_train_epoch_end(self, trainer, pl_module):
        super().on_train_epoch_end(trainer, pl_module)
        row = self.epochs[-1]
        epoch = row["epoch"]
        if epoch == 1 or epoch % 25 == 0:
            print(f"  epoch {epoch}: val loss {row['val_loss']:.5f}, "
                  f"smoothed {row['val_loss_smoothed']:.5f}", flush=True)
        save_json(self.destination / "progress.json", row)


def save_json(path, value):
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        staged.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
        staged.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def split_info(corpus, split):
    return {
        "protocol": split.protocol,
        "fold": split.fold,
        "train_ages": sorted(set(corpus.age[split.train].tolist())),
        "test_ages": sorted(set(corpus.age[split.test].tolist())),
        "train_recordings": len(split.train),
        "test_recordings": len(split.test),
        "train_images": len(split.train) * len(TRAIN_WINDOWS),
        "validation_images": len(split.train) * len(VALIDATION_WINDOWS),
        "test_images": len(split.test) * IMAGE_COUNT,
    }


def train_case(args, corpus, split, statistics, family, task, device, *, reference=None):
    targets = Targets(corpus, task, split.train, levels=corpus.levels)
    relevant = np.concatenate((split.train, split.test))
    if (targets.encoded[relevant] < 0).any():
        raise ValueError(f"{split.fold}: a test label has no corresponding training class.")
    architecture = {
        "family": family, "image_size": list(IMAGE_SIZE), "head_sizes": list(targets.head_sizes),
        "width": 64, "depth": 2, "head_dropout": 0.15, "patch_size": args.patch_size,
    }
    if family == "fftp":
        architecture["time_patch_width"] = FFTP_TIME_PATCH_WIDTH
    warmup = min(37.5 / args.epochs, 0.25)
    config = {
        **split_info(corpus, split), "architecture": architecture, "task": task, "seed": args.seed,
        "epochs": args.epochs, "patience": args.patience, "smoothing_epochs": SMOOTHING_EPOCHS,
        "batch_size": args.batch_size, "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
        "optimizer": "Chicks4FreeID AdamW + Muon", "scheduler": "cosine", "warmup_fraction": warmup,
        "precision": args.precision, "device": device.type,
        "source_directory": str(corpus.directory), "image_fingerprint": corpus.fingerprint,
        "source": "pregenerated V1 Matplotlib PNGs",
        "input_layout": ["intensity", "frequency rows", "time columns"],
        "decode": corpus.decode_metadata,
        "train_image_indices": list(TRAIN_WINDOWS), "gap_image_indices": list(GAP_WINDOWS),
        "validation_image_indices": list(VALIDATION_WINDOWS),
        "normalization": {"mean": statistics[0], "std": statistics[1], "fit": "training pixels only"},
        "augmentation": AUGMENTATION, "classes": targets.label_values(),
    }
    folder = args.output / split.protocol / split.fold / family / task / str(args.seed)
    if reference is not None and not folder.exists() and (reference / "run.json").is_file():
        previous = json.loads((reference / "run.json").read_text(encoding="utf-8"))
        if previous["config"] == config and all(
            (reference / name).is_file() for name in ("predictions.csv", "model.pt", "checkpoints/best.ckpt")
        ):
            return previous, reference
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "config.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != config:
        raise ValueError(f"{folder}: this run has different settings. Choose a new output directory.")
    save_json(path, config)
    report_path = folder / "run.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["config"] != config or not all((folder / name).is_file() for name in ("predictions.csv", "model.pt")):
            raise ValueError(f"{folder}: the completed run is inconsistent.")
        return report, folder

    print(f"{split.fold} | {task} | {family} | up to {args.epochs} epochs", flush=True)
    pl.seed_everything(args.seed, workers=True)
    test = corpus.batch_dataset(split.test, tuple(range(IMAGE_COUNT)), statistics, targets, device)
    loader_options = {"batch_size": args.batch_size, "num_workers": 0}
    test_loader = DataLoader(test, collate_fn=collated_batch, **loader_options)
    module = ImageTraining(architecture, task, targets.label_values(), LEARNING_RATE, WEIGHT_DECAY,
                           scheduler="cosine", warmup_fraction=warmup,
                           chicks4freeid_optimizer=True, optimizer="muon")
    history = ImageHistory(folder)
    checkpoint = ModelCheckpoint(
        dirpath=folder / "checkpoints", filename="best", monitor="val_loss", mode="min", save_top_k=1,
        enable_version_counter=False, save_on_train_epoch_end=True,
    )
    latest = ModelCheckpoint(dirpath=folder / "checkpoints", filename="last", save_top_k=1,
                             enable_version_counter=False, save_on_train_epoch_end=True)
    stopping = EarlyStopping(monitor="val_loss_smoothed", patience=args.patience, mode="min",
                             check_on_train_epoch_end=False)
    callbacks = [history, checkpoint, latest, ValidationLossAverage(SMOOTHING_EPOCHS), stopping]
    trainer = pl.Trainer(
        max_epochs=args.epochs, accelerator="gpu" if device.type == "cuda" else "cpu", devices=1,
        logger=False, callbacks=callbacks, num_sanity_val_steps=0, precision=args.precision,
        enable_progress_bar=False, enable_model_summary=False, default_root_dir=folder,
    )
    resume = folder / "checkpoints" / "last.ckpt"
    best_path = folder / "checkpoints" / "best.ckpt"
    fit_finished = False
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        saved_stopping = saved["callbacks"][stopping.state_key]
        fit_finished = saved["epoch"] + 1 >= args.epochs or saved_stopping["wait_count"] >= args.patience
        if fit_finished:
            history.load_state_dict(saved["callbacks"][history.state_key])
            print(f"  evaluating the saved fit after {len(history.epochs)} epochs", flush=True)
    if not fit_finished:
        train = corpus.batch_dataset(split.train, TRAIN_WINDOWS, statistics, targets, device)
        validation = corpus.batch_dataset(split.train, VALIDATION_WINDOWS, statistics, targets, device)
        train_loader = DataLoader(train, shuffle=True, generator=torch.Generator().manual_seed(args.seed),
                                  collate_fn=augment_images, **loader_options)
        val_loader = DataLoader(validation, collate_fn=collated_batch, **loader_options)
        trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader,
                    ckpt_path=str(resume) if resume.exists() else None)
    # Testing restores callback state from the best epoch, so keep the full history first.
    epochs = list(history.epochs)
    trainer.test(module, dataloaders=test_loader, ckpt_path=str(best_path), verbose=False)
    # Logger-disabled metrics still populate the callback metrics used for model selection.
    test_metrics = {key: float(value.detach().cpu()) for key, value in trainer.callback_metrics.items()
                    if key.startswith("test_")}
    model = module.model.to(device)
    with trainer.precision_plugin.forward_context():
        decoded = predict_recordings(model, test_loader, targets, device)
    rows = [
        {**corpus.records[index], **{key: int(values[i]) for key, values in decoded.items()}}
        for i, index in enumerate(split.test)
    ]
    metrics = prediction_metrics(rows)
    for metric in ("accuracy_pair", "accuracy_speed", "accuracy_torque"):
        if abs(metrics[metric] - test_metrics["test_record_" + metric]) > 1e-6:
            raise RuntimeError(f"Inconsistent recording-level {metric}.")
    best = min(epochs, key=lambda row: row["val_loss"])
    report = {
        "config": config, "epochs": epochs, "epochs_completed": len(epochs),
        "selected_checkpoint_epoch": best["epoch"], "selected_validation_loss": best["val_loss"],
        "parameters": sum(weight.numel() for weight in model.parameters()),
        "test_recordings": len(rows), "metrics": metrics,
        "train_recordings": [corpus.records[i] for i in split.train],
        "test_loss": test_metrics["test_loss"],
    }
    with TemporaryDirectory(dir=folder) as temporary:
        staged = Path(temporary)
        write_csv(staged / "predictions.csv", rows)
        torch.save({"model": {key: weight.cpu() for key, weight in model.state_dict().items()},
                    "config": config}, staged / "model.pt")
        for name in ("predictions.csv", "model.pt"):
            (staged / name).replace(folder / name)
    save_json(report_path, report)
    print(f"  finished: {metrics['accuracy_pair']:.1%} load-point accuracy, "
          f"epoch {best['epoch']}/{len(epochs)} selected", flush=True)
    return report, folder


def summarize(output, fingerprint):
    reports = []
    for path in sorted(output.glob("*/*/*/*/*/run.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run["config"]["image_fingerprint"] == fingerprint:
            reports.append(run)
    rows = [
        {
            "protocol": run["config"]["protocol"], "fold": run["config"]["fold"],
            "model": run["config"]["architecture"]["family"], "head": run["config"]["task"],
            "seed": run["config"]["seed"],
            "test_recordings": run["test_recordings"], "parameters": run["parameters"],
            "epochs": run["epochs_completed"], "selected_epoch": run["selected_checkpoint_epoch"],
            **run["metrics"],
        }
        for run in reports
    ]
    groups = {}
    for row in rows:
        if row["protocol"] == "leave-one-age-out":
            groups.setdefault((row["model"], row["head"], row["seed"]), []).append(row)
    averages = [
        {
            "model": family, "head": task, "seed": seed, "folds": len(folds),
            **{name: mean(row[name] for row in folds) for name in (
                "accuracy_pair", "accuracy_speed", "accuracy_torque"
            )},
        }
        for (family, task, seed), folds in groups.items()
        if {row["fold"] for row in folds} == {f"test-{age}" for age in AGES}
    ]
    save_json(output / "summary.json", {"runs": rows, "leave_one_age_out_means": averages})
    write_csv(output / "summary.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("spectrogram"))
    parser.add_argument("--output", type=Path, default=Path("runs_png_transformers"))
    parser.add_argument("--protocols", nargs="+", choices=IMAGE_PROTOCOLS, default=IMAGE_PROTOCOLS[:2])
    parser.add_argument("--models", nargs="+", choices=IMAGE_MODELS, default=("temporal", "vit"))
    parser.add_argument("--tasks", nargs="+", choices=TASKS)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--precision", choices=("32-true", "16-mixed", "bf16-mixed"))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.patience, args.batch_size, args.patch_size) < 1 or args.seed < 0:
        parser.error("Epochs, patience, batch size and patch size must be positive and seed nonnegative.")
    if any(size % args.patch_size for size in IMAGE_SIZE):
        parser.error("Patch size must divide the height and width.")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    args.precision = args.precision or ("16-mixed" if device.type == "cuda" else "32-true")
    torch.set_num_threads(4)
    corpus = ImageCorpus(args.images)
    splits = list(image_splits(corpus, dict.fromkeys(args.protocols)))
    print(json.dumps([split_info(corpus, split) for split in splits], indent=2), flush=True)
    if args.plan_only:
        return
    print(f"Decoding {len(corpus.records) * IMAGE_COUNT:,} original PNGs", flush=True)
    corpus.decode()
    print(json.dumps(corpus.decode_metadata, indent=2), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for split in splits:
        statistics = corpus.statistics(split.train)
        tasks = args.tasks or (("separate", "joint") if split.protocol == "young-to-older" else TASKS)
        for task in dict.fromkeys(tasks):
            for family in dict.fromkeys(args.models):
                train_case(args, corpus, split, statistics, family, task, device)
                summarize(args.output, corpus.fingerprint)


if __name__ == "__main__":
    main()
