"""Train CNN and Transformer ablations and export per-recording predictions."""

import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __name__ == "__main__" and "--local-only" in sys.argv:
    def prohibit_network(event, arguments):
        if event in {
            "socket.connect", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo",
            "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo",
        }:
            raise OSError("Network connections and name resolution are disabled for local training.")

    sys.addaudithook(prohibit_network)

import numpy as np
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import (
    DeviceStatsMonitor, EarlyStopping, LearningRateMonitor, ModelCheckpoint, WeightAveraging,
)
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
from torch.utils.data import DataLoader, Dataset as TorchDataset, TensorDataset

from augmentation import TrainBatchAugmentation, augmentation_settings
from experiment import (
    Dataset, LEGACY_PROTOCOLS, PROTOCOLS, RUN_VERSION, TASKS, Targets, prediction_metrics,
    recording_splits,
)
from models import CHANNEL_FUSIONS, MODELS
from muon import MOMENTUM, NS_STEPS
from preprocessing import AGES, REPRESENTATIONS, SPEED_LEVELS, TORQUE_LEVELS, WINDOW_COUNT
from raw_pca import RawPCA
from training import (
    ADAPTIVE_WARMUP_EPOCHS, PLATEAU_OPTIONS, WSD_COOLDOWN, WSD_FLOOR, WSD_SCHEDULES, WSD_WARMUP,
    ContinuationEarlyStopping, MetricHistory,
    ValidationLossAverage, VibrationTraining,
)


class Windows(TorchDataset):
    def __init__(self, dataset, indices, representation, statistics, targets, windows=None):
        self.dataset = dataset
        self.indices = indices
        self.representation = representation
        self.mean, self.std = statistics
        self.targets = targets
        self.windows = tuple(range(WINDOW_COUNT)) if windows is None else tuple(windows)

    def __len__(self):
        return len(self.indices) * len(self.windows)

    def __getitem__(self, index):
        recording, position = divmod(index, len(self.windows))
        window = self.windows[position]
        original = self.indices[recording]
        data = self.dataset.read_channels(self.representation, original, window)
        return (data - self.mean) / self.std, self.targets[original], recording

    def to_device(self, device, pca=None):
        values = np.stack([
            self.dataset.read_channels(self.representation, index, list(self.windows))
            for index in self.indices
        ])
        values -= self.mean
        values /= self.std
        labels = np.repeat(self.targets[self.indices], len(self.windows), axis=0)
        recordings = np.repeat(np.arange(len(self.indices)), len(self.windows))
        values = torch.as_tensor(values.reshape(-1, *values.shape[2:]), device=device)
        if pca is not None:
            values = pca.transform(values)
        return BatchedWindows(
            self.indices, values, torch.as_tensor(labels, device=device),
            torch.as_tensor(recordings, device=device),
        )


class BatchedWindows(TensorDataset):
    def __init__(self, recording_indices, *tensors):
        super().__init__(*tensors)
        self.indices = recording_indices

    def __getitems__(self, indices):
        return self[indices]


def collated_batch(batch):
    return batch


def validation_windows(args):
    validation_start = WINDOW_COUNT - args.validation_windows
    training_stop = validation_start - args.validation_gap_windows
    return tuple(range(training_stop)), tuple(range(validation_start, WINDOW_COUNT))


@torch.inference_mode()
def predict_recordings(model, test, targets, device):
    model.eval()
    probabilities = [
        np.zeros((len(test.dataset.indices), size), dtype=np.float64)
        for size in targets.head_sizes
    ]
    for inputs, _, recording in test:
        logits = model(inputs.to(device))
        recording = recording.cpu().numpy()
        for accumulated, head in zip(probabilities, logits):
            np.add.at(accumulated, recording, head.float().softmax(dim=1).cpu().numpy())
    classes = np.column_stack([values.argmax(axis=1) for values in probabilities])
    return targets.decode(classes)


def prediction_rows(dataset, split, targets, decoded):
    rows = []
    for i, record_index in enumerate(split.test):
        record = dataset.records[record_index]
        rows.append({
            "age": record["age"],
            "point": record["point"],
            "measured_speed_rpm": record["speed_rpm"],
            "measured_torque_nm": record["torque_nm"],
            "speed_level_rpm": record["speed_level_rpm"],
            "torque_level_nm": record["torque_level_nm"],
            "known_target": bool(np.all(targets.encoded[record_index] >= 0)),
            **{key: int(values[i]) for key, values in decoded.items()},
        })
    return rows


def configuration(args, dataset, split, representation, family, task, seed, pca=None):
    config = {
        "version": RUN_VERSION,
        "protocol": split.protocol,
        "fold": split.fold,
        "representation": representation,
        "model": family,
        "task": task,
        "seed": seed,
        "framework": "pytorch_lightning",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "scheduler": args.scheduler,
        "warmup_fraction": args.warmup_fraction,
        "early_stopping_patience": args.patience,
        "precision": args.precision,
        "num_workers": args.num_workers,
        "device_stats": args.device_stats,
        "validation": {
            "method": "temporal blocks within source recordings",
            "training_windows": list(validation_windows(args)[0]),
            "validation_windows": list(validation_windows(args)[1]),
            "gap_windows": args.validation_gap_windows,
            "selection_metric": "val_loss",
        },
        "width": args.width,
        "depth": args.depth,
        "input_layout": ["vibration_channel", "analysis_window", "value"],
        "channel_order": list(dataset.sources[AGES[0]]["channels"]),
        "channel_fusion": "learned attention pooling per analysis window",
        "speed_levels_rpm": list(SPEED_LEVELS),
        "torque_levels_nm": list(TORQUE_LEVELS),
        "sources": dataset.sources,
    }
    if args.chicks4freeid_optimizer:
        config["optimizer_recipe"] = {
            "reference": "Chicks4FreeID ViT-B/16",
            "name": "AdamW",
            "betas": [0.9, 0.95],
            "epsilon": 1e-8,
            "reference_learning_rate": 0.001,
            "reference_batch_size": 4096,
            "no_decay": ["bias", "normalization", "classifier"],
        }
    if args.optimizer == "muon":
        config["optimizer_recipe"]["name"] = "Muon + AdamW"
        config["optimizer_recipe"]["muon"] = {
            "applies_to": "channel-attention and temporal-encoder matrices, with Q, K and V updated separately",
            "momentum": MOMENTUM,
            "nesterov": True,
            "newton_schulz_steps": NS_STEPS,
            "learning_rate_adjustment": "match_rms_adamw",
        }
    if args.cache_windows:
        config["cache_training_and_validation_on_device"] = True
    if pca is not None:
        config["raw_pca"] = pca.metadata()
    if args.augment:
        config["training_augmentation"] = augmentation_settings(representation, args.augmentation_strength)
    if args.head_dropout:
        config["head_dropout"] = args.head_dropout
    if args.channel_fusion in ("temporal-linear", "temporal-softmax"):
        config["channel_fusion"] = "per-sensor temporal attention followed by learnable linear fusion"
        if args.channel_fusion == "temporal-softmax":
            config["channel_fusion"] = "per-sensor temporal attention followed by cosine-score softmax fusion"
            config["channel_temperature"] = {"initial": 1.0, "minimum": 0.05, "trainable": True}
        if args.optimizer == "muon":
            config["optimizer_recipe"]["muon"]["applies_to"] = (
                "per-sensor and fused temporal encoder matrices, with Q, K and V updated separately"
            )
    if args.early_stop_smoothing > 1:
        config["validation"]["early_stopping_metric"] = "val_loss_smoothed"
        config["validation"]["trailing_mean_epochs"] = args.early_stop_smoothing
    if args.scheduler in ("plateau", "inverse-sqrt"):
        config["warmup_epochs"] = ADAPTIVE_WARMUP_EPOCHS
    if args.scheduler == "plateau":
        config["plateau"] = {"monitor": "val_loss_smoothed", **PLATEAU_OPTIONS}
    if args.ema_decay is not None:
        config["ema_decay"] = args.ema_decay
    if args.cosine_epochs is not None:
        config["cosine_epochs"] = args.cosine_epochs
        config["continuation_learning_rate"] = args.continuation_lr
        config["validation"]["patience_starts_after_epoch"] = args.cosine_epochs
    if args.scheduler in WSD_SCHEDULES:
        config["warmup_fraction"] = WSD_WARMUP
        config["wsd"] = {"cooldown_fraction": WSD_COOLDOWN, "minimum_lr_ratio": WSD_FLOOR}
        config["validation"]["patience_starts_after_epoch"] = args.epochs - int(args.epochs * WSD_COOLDOWN)
    return config


def train_run(args, dataset, split, representation, family, task, seed, statistics, device, pca=None):
    config = configuration(args, dataset, split, representation, family, task, seed, pca)
    relative = Path(split.protocol) / split.fold / representation / family / task / str(seed)
    destination = (args.output / relative).resolve()
    if (destination / "run.json").is_file():
        saved = json.loads((destination / "run.json").read_text(encoding="utf-8"))
        if saved["config"] != config or not all(
            (destination / name).is_file() for name in ("predictions.csv", "model.pt")
        ):
            raise ValueError(f"{destination}: settings differ or run is incomplete. Choose a fresh output directory.")
        print(f"{relative.as_posix()} bereits abgeschlossen", flush=True)
        return

    destination.mkdir(parents=True, exist_ok=True)
    config_path = destination / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError(f"{destination}: settings differ from the interrupted run.")
    else:
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(f"{relative.as_posix()} gestartet · bis zu {args.epochs} Epochen", flush=True)
    pl.seed_everything(seed, workers=True)
    targets = Targets(dataset, task, split.train)
    train_windows, val_windows = validation_windows(args)
    train = Windows(dataset, split.train, representation, statistics, targets.encoded, train_windows)
    validation = Windows(dataset, split.train, representation, statistics, targets.encoded, val_windows)
    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "persistent_workers": args.num_workers > 0,
        "pin_memory": device.type == "cuda",
    }
    test = Windows(dataset, split.test, representation, statistics, targets.encoded)
    cached_options = dict(loader_options, pin_memory=False, collate_fn=collated_batch)
    if pca is not None:
        test = test.to_device(device, pca)
        test_loader = DataLoader(test, **cached_options)
    else:
        test_loader = DataLoader(test, **loader_options)
    if args.cache_windows or pca is not None:
        train = train.to_device(device, None if args.augment else pca)
        validation = validation.to_device(device, pca)
        loader_options = cached_options
    channels, tokens, features = validation[0][0].shape
    train_options = loader_options
    if args.augment:
        train_options = dict(loader_options, collate_fn=TrainBatchAugmentation(
            representation, pca, device if pca is not None else None, args.augmentation_strength,
        ))
    train_loader = DataLoader(
        train, shuffle=True, generator=torch.Generator().manual_seed(seed), **train_options,
    )
    val_loader = DataLoader(validation, **loader_options)
    model_config = {
        "family": family,
        "tokens": tokens,
        "features": features,
        "channels": channels,
        "head_sizes": list(targets.head_sizes),
        "width": args.width,
        "depth": args.depth,
    }
    if args.head_dropout:
        model_config["head_dropout"] = args.head_dropout
    if args.channel_fusion != "attention":
        model_config["channel_fusion"] = args.channel_fusion
    module = VibrationTraining(
        model_config, task, targets.label_values(), args.learning_rate, args.weight_decay,
        args.scheduler, args.warmup_fraction, chicks4freeid_optimizer=args.chicks4freeid_optimizer,
        optimizer=args.optimizer, cosine_epochs=args.cosine_epochs, continuation_lr=args.continuation_lr,
    )
    history = MetricHistory()
    checkpoint = ModelCheckpoint(
        dirpath=destination / "checkpoints", filename="best", monitor="val_loss",
        mode="min", save_top_k=1, enable_version_counter=False,
        save_on_train_epoch_end=True,
    )
    latest = ModelCheckpoint(
        dirpath=destination / "checkpoints", filename="last", save_top_k=1,
        enable_version_counter=False, save_on_train_epoch_end=True,
    )
    callbacks = [history, checkpoint, latest, LearningRateMonitor(logging_interval="step")]
    averaging = None
    if args.ema_decay is not None:
        averaging = WeightAveraging(device=device, use_buffers=False,
                                    multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(args.ema_decay))
        callbacks.append(averaging)
    stopping_metric = "val_loss"
    if args.early_stop_smoothing > 1:
        stopping_metric = "val_loss_smoothed"
        callbacks.append(ValidationLossAverage(args.early_stop_smoothing))
    if args.device_stats:
        callbacks.append(DeviceStatsMonitor())
    if args.patience is not None:
        options = dict(monitor=stopping_metric, mode="min", patience=args.patience, check_on_train_epoch_end=False)
        start_epoch = config["validation"].get("patience_starts_after_epoch")
        if start_epoch is not None:
            callbacks.append(ContinuationEarlyStopping(start_epoch, **options))
        else:
            callbacks.append(EarlyStopping(**options))
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="gpu" if device.type == "cuda" else "cpu",
        devices=1,
        logger=[
            TensorBoardLogger(save_dir=str(destination), name="tensorboard", version=""),
            CSVLogger(save_dir=str(destination), name="csv"),
        ],
        callbacks=callbacks,
        num_sanity_val_steps=0,
        log_every_n_steps=1,
        precision=args.precision,
        check_val_every_n_epoch=1,
        enable_progress_bar=False,
        default_root_dir=destination,
    )
    last_checkpoint = destination / "checkpoints" / "last.ckpt"
    trainer.fit(
        module, train_dataloaders=train_loader, val_dataloaders=val_loader,
        ckpt_path=str(last_checkpoint) if last_checkpoint.is_file() else None,
    )
    epochs = list(history.epochs)
    if averaging is not None:
        # The checkpoint state_dict already contains the validation-time averaged weights.
        trainer.callbacks.remove(averaging)
    test_metrics = trainer.test(module, dataloaders=test_loader, ckpt_path=checkpoint.best_model_path)[0]
    model = module.model.to(device)
    with trainer.precision_plugin.forward_context():
        decoded = predict_recordings(model, test_loader, targets, device)
    rows = prediction_rows(dataset, split, targets, decoded)

    report = {
        "config": config,
        "runtime": {
            "device": str(device), "torch": str(torch.__version__), "lightning": pl.__version__,
        },
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "head_sizes": targets.head_sizes,
        "training_loss_by_epoch": [row["train_loss_epoch"] for row in epochs],
        "validation_loss_by_epoch": [row["val_loss"] for row in epochs],
        "epochs": epochs,
        "epochs_completed": len(epochs),
        "early_stopped": len(epochs) < args.epochs,
        "selected_checkpoint_epoch": min(epochs, key=lambda row: row["val_loss"])["epoch"],
        "selected_checkpoint": "checkpoints/best.ckpt",
        "selected_validation_loss": float(checkpoint.best_model_score),
        "test_metrics_lightning": test_metrics,
        "train_recordings": [[dataset.records[i]["age"], dataset.records[i]["point"]] for i in split.train],
        "test_recordings": len(rows),
        "test_targets_absent_from_training": sum(not row["known_target"] for row in rows),
        "metrics": prediction_metrics(rows),
        "metrics_by_age": {
            age: prediction_metrics([row for row in rows if row["age"] == age])
            for age in AGES if any(row["age"] == age for row in rows)
        },
    }
    if args.early_stop_smoothing > 1:
        report["validation_loss_smoothed_by_epoch"] = [row["val_loss_smoothed"] for row in epochs]
    if args.channel_fusion == "temporal-softmax":
        report["selected_channel_temperature"] = float(model.temporal_fusion.temperature().detach())
    with TemporaryDirectory(dir=destination) as temporary:
        staged = Path(temporary)
        (staged / "run.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        with (staged / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        parameters = {
            "model": {key: value.cpu() for key, value in model.state_dict().items()},
            "architecture": model_config,
            "mean": torch.from_numpy(statistics[0]),
            "std": torch.from_numpy(statistics[1]),
            "classes": targets.label_values(),
            "experiment": config,
        }
        if pca is not None:
            parameters["raw_pca"] = pca.state_dict()
        torch.save(parameters, staged / "model.pt")
        for name in ("predictions.csv", "model.pt", "run.json"):
            (staged / name).replace(destination / name)
    print(f"{relative.as_posix()} abgeschlossen", flush=True)


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, default=Path("prepared"))
    parser.add_argument("--local-only", action="store_true",
                        help="disable outbound Python network calls during local training")
    parser.add_argument("--output", type=Path, default=Path("runs_lightning"))
    parser.add_argument("--models", choices=MODELS, nargs="+", default=["transformer"])
    parser.add_argument("--representations", choices=REPRESENTATIONS, nargs="+", default=list(REPRESENTATIONS))
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=list(TASKS))
    parser.add_argument("--protocols", choices=PROTOCOLS, nargs="+", default=list(LEGACY_PROTOCOLS))
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[11],
        help="training seeds, also used to draw the mixed-age split (default: one run with seed 11)",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chicks4freeid-optimizer", action="store_true",
                        help="use the ViT-B/16 optimizer groups, scaled learning rate and cosine warmup")
    parser.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    parser.add_argument("--learning-rate", type=float, help="override the default learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--scheduler", choices=("constant", "cosine", "plateau", "inverse-sqrt", *WSD_SCHEDULES),
                        default="constant")
    parser.add_argument("--ema-decay", type=float, help="validate and save exponentially averaged model weights")
    parser.add_argument("--warmup-fraction", type=float, default=0.25)
    parser.add_argument("--cosine-epochs", type=int, help="duration of the original cosine schedule before continuation")
    parser.add_argument("--continuation-lr", type=float, help="constant learning rate after the cosine schedule")
    parser.add_argument("--validation-windows", type=int, default=2)
    parser.add_argument("--validation-gap-windows", type=int, default=1)
    parser.add_argument("--patience", type=int, help="early stopping patience in validation epochs")
    parser.add_argument("--early-stop-smoothing", type=int, default=1,
                        help="trailing validation epochs averaged for early stopping")
    parser.add_argument("--channel-fusion", choices=CHANNEL_FUSIONS, default="attention",
                        help="method for combining the vibration channels")
    parser.add_argument("--precision", choices=("32-true", "16-mixed", "bf16-mixed"), default="32-true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--cache-windows", action="store_true",
                        help="cache normalized training and validation windows on the training device")
    parser.add_argument("--raw-pca-variance", type=float,
                        help="retain this fraction of raw training variance with per-window PCA")
    parser.add_argument("--augment", action="store_true",
                        help="apply representation-specific random perturbations to training batches")
    parser.add_argument("--augmentation-strength", type=float, default=1.0,
                        help="multiply augmentation probabilities and continuous perturbation magnitudes")
    parser.add_argument("--head-dropout", type=float, default=0.0,
                        help="dropout on the pooled embedding before the classifier heads")
    parser.add_argument("--device-stats", action="store_true", help="also log detailed device statistics")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    return parser


def main():
    parser = argument_parser()
    args = parser.parse_args()
    if args.chicks4freeid_optimizer:
        args.weight_decay = 0.05
        if args.scheduler == "constant":
            args.scheduler = "cosine"
    if args.learning_rate is None:
        args.learning_rate = 0.001 * args.batch_size / 4096 if args.chicks4freeid_optimizer else 0.001
    if args.optimizer == "muon" and (args.models != ["transformer"] or not args.chicks4freeid_optimizer):
        parser.error("Muon requires the Transformer and --chicks4freeid-optimizer")
    if args.channel_fusion in ("temporal-linear", "temporal-softmax") and args.models != ["transformer"]:
        parser.error("Temporal fusion requires --models transformer")
    if args.early_stop_smoothing < 1:
        parser.error("--early-stop-smoothing must be positive")
    if args.scheduler == "plateau" and args.early_stop_smoothing == 1:
        parser.error("Plateau scheduling requires --early-stop-smoothing greater than one")
    if args.raw_pca_variance is not None and not 0 < args.raw_pca_variance <= 1:
        parser.error("--raw-pca-variance must be in (0, 1]")
    if not 0 <= args.head_dropout < 1:
        parser.error("--head-dropout must be in [0, 1)")
    if not np.isfinite(args.augmentation_strength) or args.augmentation_strength <= 0:
        parser.error("--augmentation-strength must be finite and positive")
    if (args.cache_windows or args.raw_pca_variance is not None) and args.num_workers:
        parser.error("Device-cached windows and raw PCA require --num-workers 0")
    if min(args.epochs, args.batch_size, args.width, args.depth, args.threads) < 1 or args.width % 4:
        parser.error("sizes must be positive and width must be divisible by 4")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning rate must be finite and positive")
    if args.ema_decay is not None and not 0 < args.ema_decay < 1:
        parser.error("--ema-decay must be in (0, 1)")
    if (args.cosine_epochs is None) != (args.continuation_lr is None):
        parser.error("--cosine-epochs and --continuation-lr must be specified together")
    if args.cosine_epochs is not None and (
        args.scheduler != "cosine" or not 0 < args.cosine_epochs < args.epochs
        or not 0 < args.continuation_lr < args.learning_rate
    ):
        parser.error("Continuation requires cosine scheduling, a shorter cosine phase, and a lower learning rate")
    if not np.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight decay must be finite and nonnegative")
    if not 0 <= args.warmup_fraction < 1:
        parser.error("warmup fraction must be in [0, 1)")
    if args.validation_windows < 1 or args.validation_gap_windows < 0 or not validation_windows(args)[0]:
        parser.error("validation and gap must leave at least one training window")
    if args.num_workers < 0 or (args.patience is not None and args.patience < 0):
        parser.error("worker count and patience must be nonnegative")
    if min(args.seeds) < 0 or max(args.seeds) >= 2**63:
        parser.error("random seeds must be nonnegative 63-bit integers")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation")
    torch.set_num_threads(args.threads)
    dataset = Dataset(args.prepared, args.representations)
    for seed in args.seeds:
        for split in recording_splits(dataset, args.protocols, seed):
            if np.intersect1d(split.train, split.test).size:
                raise RuntimeError("A recording appears in training and test.")
            for representation in args.representations:
                train_windows, _ = validation_windows(args)
                statistics = dataset.channel_statistics(representation, split.train, list(train_windows))
                pca = None
                if representation == "raw" and args.raw_pca_variance is not None:
                    pca = RawPCA.fit(dataset, split.train, train_windows, statistics, args.raw_pca_variance)
                    info = pca.metadata()
                    print(f"{split.protocol}: raw PCA {info['components_per_channel']} components per channel, "
                          f"{info['retained_variance']:.3%} minimum channel variance retained", flush=True)
                for family in args.models:
                    for task in args.tasks:
                        train_run(args, dataset, split, representation, family, task, seed,
                                  statistics, device, pca)


if __name__ == "__main__":
    main()
