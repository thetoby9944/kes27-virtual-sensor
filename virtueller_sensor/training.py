"""Lightning training, epoch metrics, and recording-level evaluation."""

from collections import deque
import math

import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping
import torch
from torch import nn
from torchmetrics import MeanMetric, MetricCollection

from models import IMAGE_MODELS, SpectrogramImageClassifier, VibrationClassifier
from muon import chicks4freeid_optimizer


ADAPTIVE_WARMUP_EPOCHS = 37.5
PLATEAU_OPTIONS = {"factor": 0.5, "patience": 12, "min_lr": 1e-5}
WSD_SCHEDULES = ("wsd-linear", "wsd-sqrt", "wsd-cosine")
WSD_WARMUP = 0.03
WSD_COOLDOWN = 0.20
WSD_FLOOR = 0.05


def wsd_multiplier(step, total_steps, shape):
    warmup_steps = max(1, int(total_steps * WSD_WARMUP))
    cooldown_steps = max(1, int(total_steps * WSD_COOLDOWN))
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    cooldown_start = total_steps - cooldown_steps
    progress = min(1.0, max(0.0, (step - cooldown_start) / cooldown_steps))
    if shape == "wsd-sqrt":
        decay = math.sqrt(progress)
    elif shape == "wsd-cosine":
        decay = (1 - math.cos(math.pi * progress)) / 2
    else:
        decay = progress
    return WSD_FLOOR + (1 - WSD_FLOOR) * (1 - decay)


class ValidationLossAverage(pl.Callback):
    """Log a trailing validation mean while retaining the original loss."""

    def __init__(self, window):
        self.losses = deque(maxlen=window)

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        loss = trainer.callback_metrics["val_loss"]
        self.losses.append(float(loss.detach()))
        pl_module.log("val_loss_smoothed", sum(self.losses) / len(self.losses),
                      on_step=False, on_epoch=True)

    def state_dict(self):
        return {"losses": list(self.losses)}

    def load_state_dict(self, state_dict):
        self.losses.clear()
        self.losses.extend(state_dict["losses"])


class MetricHistory(pl.Callback):
    def __init__(self):
        self.epochs = []

    def on_train_epoch_end(self, trainer, pl_module):
        self.epochs.append({
            "epoch": trainer.current_epoch + 1,
            **{
                name: float(value.detach().cpu())
                for name, value in trainer.callback_metrics.items()
                if name.startswith(("train_", "val_")) and not name.endswith("_step")
            },
        })

    def state_dict(self):
        return {"epochs": self.epochs}

    def load_state_dict(self, state_dict):
        self.epochs = state_dict["epochs"]


class ContinuationEarlyStopping(EarlyStopping):
    """Start measuring patience at the transition into the final training phase."""

    def __init__(self, start_epoch, **kwargs):
        super().__init__(**kwargs)
        self.start_epoch = start_epoch

    def on_validation_end(self, trainer, pl_module):
        if trainer.current_epoch + 1 >= self.start_epoch:
            super().on_validation_end(trainer, pl_module)


class VibrationTraining(pl.LightningModule):
    def __init__(
        self, architecture, task, classes, learning_rate=0.001, weight_decay=0.01,
        scheduler="constant", warmup_fraction=0.25, chicks4freeid_optimizer=False,
        optimizer="adamw", cosine_epochs=None, continuation_lr=None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = self.build_model(architecture)
        self.criterion = nn.CrossEntropyLoss()
        self.register_buffer(
            "class_pairs",
            torch.tensor(classes if task == "joint" else [], dtype=torch.long).reshape(-1, 2),
        )
        names = ("accuracy_speed", "accuracy_torque", "accuracy_pair")
        self.train_accuracy = MetricCollection({name: MeanMetric() for name in names})
        self.evaluation_outputs = {"val": [], "test": []}

    def forward(self, inputs):
        return self.model(inputs)

    @staticmethod
    def build_model(architecture):
        classifier = SpectrogramImageClassifier if architecture["family"] in IMAGE_MODELS else VibrationClassifier
        return classifier(**architecture)

    def loss(self, logits, labels):
        return sum(self.criterion(head, labels[:, i]) for i, head in enumerate(logits)) / len(logits)

    def correct(self, predictions, labels):
        if self.hparams.task == "joint":
            predicted = self.class_pairs[predictions[:, 0]]
            expected = self.class_pairs[labels[:, 0]]
        else:
            predicted, expected = predictions, labels
        correct = predicted == expected
        return {
            "accuracy_speed": correct[:, 0].float(),
            "accuracy_torque": correct[:, 1].float(),
            "accuracy_pair": correct.all(dim=1).float(),
        }

    def training_step(self, batch, batch_idx):
        inputs, labels, _ = batch
        logits = self(inputs)
        loss = self.loss(logits, labels)
        self.log("train_loss", loss, on_step=True, on_epoch=True, batch_size=len(inputs))
        predictions = torch.stack([head.argmax(dim=1) for head in logits], dim=1)
        values = self.correct(predictions, labels)
        for name, metric in self.train_accuracy.items():
            metric.update(values[name])
            self.log(f"train_window_{name}", metric, on_step=False, on_epoch=True)
        return loss

    def evaluation_step(self, batch, stage):
        inputs, labels, recordings = batch
        logits = self(inputs)
        loss = self.loss(logits, labels)
        self.log(f"{stage}_loss", loss, on_step=False, on_epoch=True, batch_size=len(inputs))
        self.evaluation_outputs[stage].append((
            [head.float().softmax(dim=1).detach() for head in logits],
            labels.detach(), recordings.detach(),
        ))

    def validation_step(self, batch, batch_idx):
        self.evaluation_step(batch, "val")

    def test_step(self, batch, batch_idx):
        self.evaluation_step(batch, "test")

    def recording_metrics(self, stage):
        outputs = self.evaluation_outputs[stage]
        labels = torch.cat([item[1] for item in outputs])
        recordings = torch.cat([item[2] for item in outputs])
        unique, indices = torch.unique(recordings, sorted=True, return_inverse=True)
        totals = torch.zeros((len(unique), labels.shape[1]), device=self.device)
        totals.index_add_(0, indices, labels.float())
        counts = torch.bincount(indices)
        expected = (totals / counts[:, None]).long()
        predicted_heads = []
        for head in range(len(outputs[0][0])):
            probabilities = torch.cat([item[0][head] for item in outputs])
            aggregated = torch.zeros((len(unique), probabilities.shape[1]), device=self.device)
            aggregated.index_add_(0, indices, probabilities)
            predicted_heads.append(aggregated.argmax(dim=1))
        correct = self.correct(torch.stack(predicted_heads, dim=1), expected)
        for name, values in correct.items():
            self.log(f"{stage}_record_{name}", values.mean(), on_step=False, on_epoch=True)
        outputs.clear()

    def on_validation_epoch_start(self):
        self.evaluation_outputs["val"].clear()

    def on_validation_epoch_end(self):
        self.recording_metrics("val")
        if self.hparams.architecture.get("channel_fusion") == "temporal-softmax":
            self.log("val_channel_temperature", self.model.temporal_fusion.temperature(),
                     on_step=False, on_epoch=True)

    def on_test_epoch_start(self):
        self.evaluation_outputs["test"].clear()

    def on_test_epoch_end(self):
        self.recording_metrics("test")

    def lr_scheduler_step(self, scheduler, metric):
        if self.hparams.scheduler == "plateau":
            in_warmup = self.global_step < self.plateau_warmup_steps
            if in_warmup == isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                return
        super().lr_scheduler_step(scheduler, metric)

    def configure_optimizers(self):
        if self.hparams.chicks4freeid_optimizer:
            optimizer = chicks4freeid_optimizer(
                self.model, lr=self.hparams.learning_rate, weight_decay=self.hparams.weight_decay,
                optimizer=self.hparams.optimizer,
            )
        else:
            optimizer = torch.optim.AdamW(
                self.parameters(), lr=self.hparams.learning_rate, weight_decay=self.hparams.weight_decay,
            )
        if self.hparams.scheduler == "constant":
            return optimizer
        total_steps = int(self.trainer.estimated_stepping_batches)
        if self.hparams.scheduler in WSD_SCHEDULES:
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lambda step: wsd_multiplier(step, total_steps, self.hparams.scheduler),
            )
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
        if self.hparams.scheduler in ("plateau", "inverse-sqrt"):
            warmup = max(1, int(total_steps * ADAPTIVE_WARMUP_EPOCHS / self.trainer.max_epochs))
            if self.hparams.scheduler == "inverse-sqrt":
                scheduler = torch.optim.lr_scheduler.LambdaLR(
                    optimizer, lambda step: min((step + 1) / warmup, math.sqrt(warmup / (step + 1))),
                )
                return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}
            self.plateau_warmup_steps = warmup
            warmup_scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lambda step: min((step + 1) / warmup, 1.0),
            )
            plateau_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **PLATEAU_OPTIONS)
            return [optimizer], [
                {"scheduler": warmup_scheduler, "interval": "step"},
                {"scheduler": plateau_scheduler, "interval": "epoch", "monitor": "val_loss_smoothed"},
            ]
        if self.hparams.cosine_epochs is not None:
            total_steps = total_steps * self.hparams.cosine_epochs // self.trainer.max_epochs
        warmup = int(total_steps * self.hparams.warmup_fraction)

        def multiplier(step):
            if self.hparams.continuation_lr is not None and step >= total_steps:
                return self.hparams.continuation_lr / self.hparams.learning_rate
            if step < warmup:
                return (step + 1) / max(1, warmup)
            progress = (step - warmup) / max(1, total_steps - warmup)
            return 0.5 * (1 + math.cos(math.pi * min(1, progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
