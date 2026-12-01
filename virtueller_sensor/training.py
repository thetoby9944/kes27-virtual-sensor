"""Train and evaluate one planned run: loaders, augmentation, Lightning module, checkpoint selection, test."""

import csv
from functools import partial
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
import torch
from torch import nn
from torch.utils.data import DataLoader, Sampler
from torchmetrics import MeanMetric, MetricCollection

from data import LABEL_KEYS, Targets, prediction_metrics
from model import SpectrogramTransformer
from muon import muon_adamw
from protocol import (BATCH_SIZE, DATA_WINDOWS, EPOCHS, LEARNING_RATE, PNG_AUGMENTATION, PRECISION,
                      STFT_AUGMENTATION, WARMUP_EPOCHS, WEIGHT_DECAY)


ACCURACIES = ("accuracy_speed", "accuracy_torque", "accuracy_pair")


def write_json(path, value):
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        staged.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
        staged.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def epoch_seed(seed, epoch, stream):
    return int.from_bytes(sha256(f"{seed}:{epoch}:{stream}".encode()).digest()[:8], "little")


class EpochSampler(Sampler):
    """Shuffle with a seed derived from (seed, epoch), so a resumed run sees the same order."""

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


def block_mask(size, shape, max_width, probability, device):
    """Per leading index, mask 1 to max_width consecutive positions with the given probability."""
    width = torch.randint(1, min(size, max_width) + 1, shape, device=device)
    start = (torch.rand(shape, device=device) * (size - width + 1)).long()
    active = torch.rand(shape, device=device) < probability
    index = torch.arange(size, device=device)
    return active[..., None] & (index >= start[..., None]) & (index < (start + width)[..., None])


def mask_png(batch, settings):
    """Zero one random block of time columns and one of frequency rows per image."""
    images, labels, recordings = batch
    count, _, height, width = images.shape
    probability = settings["probability_per_axis"]
    time = block_mask(width, (count,), settings["time_mask_max_columns"], probability, images.device)
    frequency = block_mask(height, (count,), settings["frequency_mask_max_rows"], probability, images.device)
    return images.masked_fill(time[:, None, None, :] | frequency[:, None, :, None], 0), labels, recordings


def mask_stft(batch, settings):
    """Zero random frequency bins per channel, then a block of frames, then one whole channel."""
    inputs, labels, recordings = batch
    count, channels, frames, bins = inputs.shape
    frequency = block_mask(bins, (count, channels), settings["frequency_mask_max_bins"],
                           settings["frequency_mask_probability_per_channel"], inputs.device)
    inputs = inputs.masked_fill(frequency.unsqueeze(-2), 0)
    time = block_mask(frames, (count,), settings["time_mask_max_windows"],
                      settings["time_mask_probability_per_example"], inputs.device)
    inputs = inputs.masked_fill(time[:, None, :, None], 0)
    channel = block_mask(channels, (count,), 1, settings["single_channel_mask_probability_per_example"],
                         inputs.device)
    return inputs.masked_fill(channel[:, :, None, None], 0), labels, recordings


def keep_batch(batch):
    return batch


def loader(corpus, representation, indices, stage, statistics, targets, device, seed):
    """Normalized windows on the device, with augmentation and a deterministic order for training."""
    windows = DATA_WINDOWS[representation][stage]
    dataset = corpus.tensors(indices, windows, statistics, targets, device)
    sampler, collate = None, keep_batch
    if stage == "train":
        sampler = EpochSampler(len(dataset), seed)
        collate = partial(mask_png, settings=PNG_AUGMENTATION) if representation == "png" else partial(
            mask_stft, settings=STFT_AUGMENTATION)
    return DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler, collate_fn=collate, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


class MetricHistory(pl.Callback):
    def __init__(self):
        self.epochs = []

    def on_train_epoch_end(self, trainer, pl_module):
        self.epochs.append({
            "epoch": trainer.current_epoch + 1,
            **{name: float(value.detach().cpu()) for name, value in trainer.callback_metrics.items()
               if name.startswith(("train_", "val_")) and not name.endswith("_step")},
        })

    def state_dict(self):
        return {"epochs": self.epochs}

    def load_state_dict(self, state_dict):
        self.epochs = state_dict["epochs"]


class LoadPointModule(pl.LightningModule):
    """Mean cross-entropy over the heads. Validation averages window probabilities per recording."""

    def __init__(self, architecture, head, classes, seed, learning_rate, weight_decay, warmup_fraction):
        super().__init__()
        self.save_hyperparameters()
        self.model = SpectrogramTransformer(**architecture)
        self.criterion = nn.CrossEntropyLoss()
        self.register_buffer(
            "class_pairs", torch.tensor(classes if head == "joint" else [], dtype=torch.long).reshape(-1, 2))
        self.train_accuracy = MetricCollection({name: MeanMetric() for name in ACCURACIES})
        self.validation_outputs = []

    def forward(self, inputs):
        return self.model(inputs)

    def loss(self, logits, labels):
        return sum(self.criterion(head, labels[:, i]) for i, head in enumerate(logits)) / len(logits)

    def correct(self, predictions, labels):
        if self.hparams.head == "joint":
            predictions, labels = self.class_pairs[predictions[:, 0]], self.class_pairs[labels[:, 0]]
        correct = predictions == labels
        return {"accuracy_speed": correct[:, 0].float(), "accuracy_torque": correct[:, 1].float(),
                "accuracy_pair": correct.all(dim=1).float()}

    def on_train_epoch_start(self):
        # Dropout and augmentation draw from a per-epoch seed, independent of checkpoint restoration.
        torch.manual_seed(epoch_seed(self.hparams.seed, self.current_epoch, "training"))

    def training_step(self, batch, batch_idx):
        inputs, labels, _ = batch
        logits = self(inputs)
        loss = self.loss(logits, labels)
        self.log("train_loss", loss, on_step=True, on_epoch=True, batch_size=len(inputs))
        values = self.correct(torch.stack([head.argmax(dim=1) for head in logits], dim=1), labels)
        for name, metric in self.train_accuracy.items():
            metric.update(values[name])
            self.log(f"train_window_{name}", metric, on_step=False, on_epoch=True)
        return loss

    def on_validation_epoch_start(self):
        self.validation_outputs.clear()

    def validation_step(self, batch, batch_idx):
        inputs, labels, recordings = batch
        logits = self(inputs)
        self.log("val_loss", self.loss(logits, labels), on_step=False, on_epoch=True, batch_size=len(inputs))
        self.validation_outputs.append(([head.float().softmax(dim=1) for head in logits], labels, recordings))

    def on_validation_epoch_end(self):
        labels = torch.cat([item[1] for item in self.validation_outputs])
        recordings = torch.cat([item[2] for item in self.validation_outputs])
        unique, indices = torch.unique(recordings, sorted=True, return_inverse=True)
        totals = torch.zeros((len(unique), labels.shape[1]), device=self.device).index_add_(0, indices, labels.float())
        expected = (totals / torch.bincount(indices)[:, None]).long()
        predicted = []
        for head in range(len(self.validation_outputs[0][0])):
            probabilities = torch.cat([item[0][head] for item in self.validation_outputs])
            summed = torch.zeros((len(unique), probabilities.shape[1]), device=self.device)
            predicted.append(summed.index_add_(0, indices, probabilities).argmax(dim=1))
        for name, values in self.correct(torch.stack(predicted, dim=1), expected).items():
            self.log(f"val_record_{name}", values.mean(), on_step=False, on_epoch=True)
        self.validation_outputs.clear()

    def configure_optimizers(self):
        """Linear warmup, then cosine decay to zero at the last optimizer step."""
        optimizer = muon_adamw(self.model, lr=self.hparams.learning_rate, weight_decay=self.hparams.weight_decay)
        total_steps = int(self.trainer.estimated_stepping_batches)
        warmup = int(total_steps * self.hparams.warmup_fraction)

        def multiplier(step):
            if step < warmup:
                return (step + 1) / max(1, warmup)
            progress = (step - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1 + math.cos(math.pi * min(1, progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}


@torch.inference_mode()
def predict_recordings(model, test, targets, device):
    """Average the window softmax probabilities of each test recording and take the argmax per head."""
    model.eval()
    probabilities = [np.zeros((len(test.dataset.indices), size), dtype=np.float64) for size in targets.head_sizes]
    for inputs, _, recording in test:
        logits = model(inputs.to(device))
        recording = recording.cpu().numpy()
        for accumulated, head in zip(probabilities, logits):
            np.add.at(accumulated, recording, head.float().softmax(dim=1).cpu().numpy())
    return targets.decode(np.column_stack([values.argmax(axis=1) for values in probabilities]))


def train_run(job, corpus, train, test, statistics, output, plan_sha256, device):
    """Train for the planned epochs, keep the lowest validation loss checkpoint and predict the test ages."""
    folder = output / job["run_directory"]
    if (folder / "run.json").is_file():
        return
    seed, head, rep = job["seed"], job["head"], job["preprocessing"]
    targets = Targets(corpus, head, train)
    if list(targets.head_sizes) != job["architecture"]["head_sizes"] or (targets.encoded[test] < 0).any():
        raise ValueError(f"{folder}: training and test classes differ.")
    config = {
        **job, "plan_sha256": plan_sha256, "classes": targets.label_values(),
        "normalization_statistics": [np.asarray(statistic).tolist() for statistic in statistics],
        "train_recording_ids": [[str(corpus.age[i]), int(corpus.point[i])] for i in train],
        "test_recording_ids": [[str(corpus.age[i]), int(corpus.point[i])] for i in test],
    }
    folder.mkdir(parents=True, exist_ok=True)

    pl.seed_everything(seed, workers=True)
    module = LoadPointModule(job["architecture"], head, targets.label_values(), seed, LEARNING_RATE, WEIGHT_DECAY,
                             WARMUP_EPOCHS / EPOCHS)
    history = MetricHistory()
    checkpoints = folder / "checkpoints"
    options = dict(dirpath=checkpoints, save_top_k=1, enable_version_counter=False, save_on_train_epoch_end=True)
    trainer = pl.Trainer(
        max_epochs=EPOCHS, accelerator="gpu", devices=1, deterministic=True, precision=PRECISION,
        callbacks=[history, ModelCheckpoint(filename="best", monitor="val_loss", mode="min", **options),
                   ModelCheckpoint(filename="last", **options)],
        logger=CSVLogger(save_dir=str(folder), name="csv"), log_every_n_steps=1, num_sanity_val_steps=0,
        enable_progress_bar=False, enable_model_summary=False, default_root_dir=folder,
    )
    last_path = checkpoints / "last.ckpt"
    last = torch.load(last_path, map_location="cpu", weights_only=True) if last_path.exists() else None
    if last is not None and last["epoch"] + 1 == EPOCHS:
        history.load_state_dict(last["callbacks"][history.state_key])
    else:
        trainer.fit(module, loader(corpus, rep, train, "train", statistics, targets, device, seed),
                    loader(corpus, rep, train, "validation", statistics, targets, device, seed),
                    ckpt_path=str(last_path) if last is not None else None)
    epochs = history.epochs
    if [row["epoch"] for row in epochs] != list(range(1, EPOCHS + 1)):
        raise RuntimeError(f"Expected {EPOCHS} completed epochs in {folder}")
    selected = min(epochs, key=lambda row: row["val_loss"])
    best = torch.load(checkpoints / "best.ckpt", map_location="cpu", weights_only=True)
    if best["epoch"] + 1 != selected["epoch"]:
        raise RuntimeError(f"The best checkpoint disagrees with the validation history in {folder}")
    module.load_state_dict(best["state_dict"])

    test_loader = loader(corpus, rep, test, "test", statistics, targets, device, seed)
    with trainer.precision_plugin.forward_context():
        decoded = predict_recordings(module.model.to(device), test_loader, targets, device)
    rows = [{**{key: corpus.records[index][key] for key in LABEL_KEYS},
             **{key: int(values[i]) for key, values in decoded.items()}} for i, index in enumerate(test)]
    write_csv(folder / "predictions.csv", rows)
    torch.save({"model": {key: value.cpu() for key, value in module.model.state_dict().items()}, "config": config},
               folder / "model.pt")
    write_json(folder / "run.json", {
        "config": config, "epochs": epochs, "epochs_completed": len(epochs),
        "selected_checkpoint_epoch": selected["epoch"], "selected_validation_loss": selected["val_loss"],
        "metrics": prediction_metrics(rows), "test_recordings": len(rows),
    })
