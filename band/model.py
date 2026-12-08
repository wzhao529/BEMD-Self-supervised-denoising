"""Spatial backbone of the denoising model."""

from __future__ import annotations

from copy import deepcopy
from math import isfinite
from typing import Type

import torch
from torch import nn

from .settings import defaults_section


def _make_layer(block: Type[nn.Module], count: int, **kwargs) -> nn.Sequential:
    return nn.Sequential(*(block(**deepcopy(kwargs)) for _ in range(count)))


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.attention(x)


class RCAB(nn.Module):
    def __init__(self, channels: int, reduction: int, res_scale: float):
        super().__init__()
        self.res_scale = float(res_scale)
        self.rcab = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            ChannelAttention(channels, reduction),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rcab(x) * self.res_scale + x


class ResidualGroup(nn.Module):
    def __init__(self, channels: int, blocks: int, reduction: int, res_scale: float):
        super().__init__()
        self.residual_group = _make_layer(
            RCAB,
            blocks,
            channels=channels,
            reduction=reduction,
            res_scale=res_scale,
        )
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.residual_group(x)) + x


class BAND2D(nn.Module):
    """Residual channel attention network for single-slice processing."""

    def __init__(
        self,
        num_in_ch: int | None = None,
        num_feat: int | None = None,
        num_group: int | None = None,
        num_block: int | None = None,
        squeeze_factor: int | None = None,
        res_scale: float | None = None,
        image_range: float | None = None,
        image_mean: float | None = None,
    ):
        super().__init__()
        options = {
            "num_in_ch": num_in_ch,
            "num_feat": num_feat,
            "num_group": num_group,
            "num_block": num_block,
            "squeeze_factor": squeeze_factor,
            "res_scale": res_scale,
            "image_range": image_range,
            "image_mean": image_mean,
        }
        if None in options.values():
            defaults = defaults_section("library_model")
            options = {key: defaults[key] if value is None else value for key, value in options.items()}
        self.config = {
            "num_in_ch": int(options["num_in_ch"]),
            "num_feat": int(options["num_feat"]),
            "num_group": int(options["num_group"]),
            "num_block": int(options["num_block"]),
            "squeeze_factor": int(options["squeeze_factor"]),
            "res_scale": float(options["res_scale"]),
            "image_range": float(options["image_range"]),
            "image_mean": float(options["image_mean"]),
        }
        num_in_ch = self.config["num_in_ch"]
        num_feat = self.config["num_feat"]
        self.img_range = self.config["image_range"]
        if not isfinite(self.img_range) or self.img_range <= 0.0:
            raise ValueError("Image intensity range must be finite and positive")
        image_mean = self.config["image_mean"]
        if not isfinite(image_mean):
            raise ValueError("Image intensity mean must be finite")
        self.mean = torch.tensor((image_mean,)).view(1, 1, 1, 1)
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, padding=1)
        self.body = _make_layer(
            ResidualGroup,
            self.config["num_group"],
            channels=num_feat,
            blocks=self.config["num_block"],
            reduction=self.config["squeeze_factor"],
            res_scale=self.config["res_scale"],
        )
        self.conv_after_body = nn.Conv2d(num_feat, num_feat, 3, padding=1)
        self.conv_last = nn.Conv2d(num_feat, 1, 3, padding=1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        mean = self.mean.to(device=image.device, dtype=image.dtype)
        features = self.conv_first((image - mean) * self.img_range)
        residual = self.conv_after_body(self.body(features)) + features
        return self.conv_last(residual) / self.img_range + mean


def update_ema(model, ema, decay):
    """Apply an exponential moving average and copy frozen parameters and non-floating buffers unchanged."""
    with torch.no_grad():
        frozen = {n for n, p in model.named_parameters() if not p.requires_grad}
        source = model.state_dict()
        for name, value in ema.state_dict().items():
            if name in frozen or not torch.is_floating_point(value):
                value.copy_(source[name])
            else:
                value.lerp_(source[name], 1.0 - decay)
