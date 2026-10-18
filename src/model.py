"""A plain multilayer perceptron for Task 7-2.

Task 7-2 must use a non-CNN method.  This model therefore contains fully
connected layers only: there is no ``nn.Conv2d``, no pooling and no spatial
weight sharing anywhere in the Task 7-2 classifier.

Architecture values (depth, width, activation, dropout) are NOT official project
requirements.  They are configuration, so that the controlled experiments
required by Task 7 can vary them and record what changed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn

from labels import NUM_CLASSES

ACTIVATIONS = {
    "relu": nn.ReLU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "gelu": nn.GELU,
}


@dataclass
class MLPConfig:
    """Configuration of one MLP.

    Defaults are implementation defaults for a first sensible baseline, not
    project requirements.  Every field is recorded with each experiment.
    """

    n_features: int = 1024          # input_size**2 of the chosen resolution
    hidden_sizes: tuple[int, ...] = (256,)
    activation: str = "relu"
    dropout: float = 0.0
    n_classes: int = NUM_CLASSES

    def __post_init__(self) -> None:
        if self.n_features <= 0:
            raise ValueError("n_features must be positive")
        if self.activation not in ACTIVATIONS:
            raise ValueError(
                f"activation must be one of {sorted(ACTIVATIONS)}, got {self.activation!r}"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        # Accept a list from JSON/argparse as well as a tuple.
        object.__setattr__(self, "hidden_sizes", tuple(int(h) for h in self.hidden_sizes))
        if any(h <= 0 for h in self.hidden_sizes):
            raise ValueError(f"hidden sizes must be positive, got {self.hidden_sizes}")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["hidden_sizes"] = list(self.hidden_sizes)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MLPConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        payload = {k: v for k, v in data.items() if k in known}
        if "hidden_sizes" in payload and isinstance(payload["hidden_sizes"], list):
            payload["hidden_sizes"] = tuple(payload["hidden_sizes"])
        return cls(**payload)


class MLP(nn.Module):
    """Flatten -> fully connected stack -> 7 logits.

    ``forward`` expects a flat ``(batch, n_features)`` tensor, which is what
    :class:`dataset.CharacterDataset` produces.
    """

    def __init__(self, config: MLPConfig) -> None:
        super().__init__()
        self.config = config

        layers: list[nn.Module] = []
        in_features = config.n_features
        activation_factory = ACTIVATIONS[config.activation]
        for hidden in config.hidden_sizes:
            layers.append(nn.Linear(in_features, hidden))
            layers.append(activation_factory())
            if config.dropout > 0:
                layers.append(nn.Dropout(p=config.dropout))
            in_features = hidden
        layers.append(nn.Linear(in_features, config.n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() > 2:
            x = x.flatten(start_dim=1)
        return self.net(x)

    # -- introspection used by the report --------------------------------
    def count_parameters(self, trainable_only: bool = True) -> int:
        params = self.parameters()
        if trainable_only:
            return int(sum(p.numel() for p in params if p.requires_grad))
        return int(sum(p.numel() for p in params))

    def layer_summary(self) -> list[dict[str, Any]]:
        """Per-module shapes, so the report can state the real architecture."""
        summary: list[dict[str, Any]] = []
        for name, module in self.net.named_children():
            if isinstance(module, nn.Linear):
                summary.append({
                    "name": f"net.{name}",
                    "type": "Linear",
                    "in_features": module.in_features,
                    "out_features": module.out_features,
                    "parameters": int(
                        sum(p.numel() for p in module.parameters())
                    ),
                })
            elif isinstance(module, nn.Dropout):
                summary.append({"name": f"net.{name}", "type": "Dropout", "p": module.p})
            else:
                summary.append({"name": f"net.{name}", "type": type(module).__name__})
        return summary


def build_model(config: MLPConfig) -> MLP:
    return MLP(config)


def assert_no_convolution(model: nn.Module) -> None:
    """Guard rail: the Task 7-2 classifier must contain no convolutional layer.

    Called by the training script so that a configuration mistake cannot quietly
    turn the non-CNN baseline into a CNN.
    """
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d,
                               nn.ConvTranspose1d, nn.ConvTranspose2d,
                               nn.ConvTranspose3d)):
            raise AssertionError(
                f"Task 7-2 must not use convolutional layers, found {type(module).__name__} "
                f"at {name!r}"
            )


def describe_architecture(config: MLPConfig) -> str:
    parts: list[str] = [f"{config.n_features}"]
    parts.extend(str(h) for h in config.hidden_sizes)
    parts.append(str(config.n_classes))
    chain = " -> ".join(parts)
    extra = f" ({config.activation}"
    if config.dropout > 0:
        extra += f", dropout {config.dropout}"
    extra += ")"
    return chain + extra


def parse_hidden_sizes(value: str | Sequence[int] | None) -> tuple[int, ...]:
    """Parse ``--hidden-sizes``.

    Accepts ``"256"``, ``"512,256"``, ``"[512, 256]"`` or an already-parsed
    sequence.  An empty string means "no hidden layer" (a pure linear model),
    which is a legitimate extreme point for the depth experiment.
    """
    if value is None:
        return (256,)
    if isinstance(value, (list, tuple)):
        return tuple(int(v) for v in value)
    text = str(value).strip()
    if text in ("", "[]", "none", "None"):
        return ()
    text = text.strip("[]()")
    return tuple(int(part) for part in text.replace(",", " ").split())
