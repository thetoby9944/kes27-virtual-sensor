"""Single-device Muon for Transformer hidden weights with auxiliary AdamW."""

import math

import torch


MOMENTUM = 0.95
NS_STEPS = 5


def chicks4freeid_optimizer(model, *, lr, weight_decay, optimizer="muon"):
    """Keep the classifier, bias and normalization exclusions of the ViT recipe."""
    decay, no_decay = [], []
    matrices, packed_qkv = [], []
    for name, parameter in model.named_parameters():
        if name.startswith("heads.") or not parameter.requires_grad:
            continue
        attention_weight = name.startswith((
            "encoder.", "channel_encoder.", "temporal_fusion.temporal_encoder.",
        )) and parameter.ndim == 2
        if optimizer == "muon" and attention_weight:
            group = packed_qkv if name.endswith("in_proj_weight") else matrices
        else:
            group = no_decay if parameter.ndim <= 1 or name.endswith("_bias") else decay
        group.append(parameter)
    groups = [
        {"name": "backbone", "params": decay},
        {"name": "backbone_no_decay", "params": no_decay, "weight_decay": 0.0},
        {"name": "classifier", "params": model.heads.parameters(), "weight_decay": 0.0},
    ]
    if optimizer == "muon":
        return MuonAdamW(matrices, packed_qkv, groups, lr=lr, weight_decay=weight_decay)
    return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))


def orthogonalize(update):
    # Quintic Newton-Schulz iteration. The shorter dimension defines the Gram matrix.
    transpose = update.size(-2) > update.size(-1)
    if transpose:
        update = update.mT
    norms = torch.linalg.vector_norm(update, dim=(-2, -1), keepdim=True)
    update = (update / norms.clamp_min(1e-7)).to(torch.bfloat16)
    for _ in range(NS_STEPS):
        gram = update @ update.mT
        polynomial = -4.7750 * gram + 2.0315 * (gram @ gram)
        update = 3.4445 * update + polynomial @ update
    return update.mT if transpose else update


class MuonAdamW(torch.optim.Optimizer):
    """Expose both kinds of updates as one optimizer to Lightning and AMP."""

    def __init__(self, matrices, packed_qkv, auxiliary_groups, *, lr, weight_decay):
        self.adamw = torch.optim.AdamW(
            auxiliary_groups, lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95),
        )
        groups = [
            {"name": "muon", "params": matrices, "qkv": False},
            {"name": "muon_qkv", "params": packed_qkv, "qkv": True},
        ]
        for group in groups:
            group.update(lr=lr, weight_decay=weight_decay, momentum=MOMENTUM)
        super().__init__([*groups, *self.adamw.param_groups], {})
        self._bind_adamw()

    def _bind_adamw(self):
        self.adamw.param_groups = self.param_groups[2:]
        self.adamw.state = self.state

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self._bind_adamw()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.adamw.step()
        for group in self.param_groups[:2]:
            lr, decay, momentum = group["lr"], group["weight_decay"], group["momentum"]
            for param in group["params"]:
                if param.grad is None:
                    continue
                state = self.state[param]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(param)
                buffer = state["momentum_buffer"]
                buffer.lerp_(param.grad, 1 - momentum)
                update = param.grad.lerp(buffer, momentum)
                if group["qkv"]:
                    update = update.reshape(3, param.shape[0] // 3, param.shape[1])
                # Match AdamW's update RMS at the same base learning rate.
                scale = 0.2 * math.sqrt(max(update.shape[-2:]))
                param.mul_(1 - lr * decay)
                param.add_(orthogonalize(update).reshape_as(param), alpha=-lr * scale)
        return loss
