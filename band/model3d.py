"""Lightweight axial 3D residual channel attention model initialized from the 2D denoiser."""

from __future__ import annotations

from typing import Any, Mapping

import torch
from torch import nn

from .model import BAND2D
from .settings import defaults_section


def apply_2d(module: nn.Module, volume: torch.Tensor) -> torch.Tensor:
    """Stack axial slices into the batch dimension and apply the 2D module once."""

    if volume.ndim != 5:
        raise ValueError(f"Expected 3D model input shaped [B, C, D, H, W], got {tuple(volume.shape)}")
    batch, channels, depth, height, width = volume.shape
    flat = volume.permute(0, 2, 1, 3, 4).reshape(batch * depth, channels, height, width)
    output = module(flat)
    out_channels, out_height, out_width = output.shape[1:]
    return output.reshape(batch, depth, out_channels, out_height, out_width).permute(
        0, 2, 1, 3, 4
    ).contiguous()


class AxialFeatureAdapter(nn.Module):
    """Depthwise axial residual module with a learnable gate per feature channel.

    A zero gate preserves the initial output of the 2D model. The axial kernel
    starts as the neighbor average minus the center so the gate receives a
    gradient on the first update.
    """

    def __init__(self, channels: int, kernel_size: int | None = None):
        super().__init__()
        if kernel_size is None:
            kernel_size = int(defaults_section("volume")["z_kernel"])
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError("z_kernel must be an odd integer of at least 3")
        radius = kernel_size // 2
        self.gate = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))
        self.conv = nn.Conv3d(
            channels,
            channels,
            kernel_size=(kernel_size, 1, 1),
            padding=(radius, 0, 0),
            padding_mode="replicate",
            groups=channels,
            bias=False,
        )
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.weight[:, 0, radius, 0, 0] = -1.0
            neighbor_weight = 1.0 / (kernel_size - 1)
            for index in range(kernel_size):
                if index != radius:
                    self.conv.weight[:, 0, index, 0, 0] = neighbor_weight

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return features + torch.tanh(self.gate) * self.conv(features)


class BAND(nn.Module):
    """A 2D spatial backbone with two lightweight axial 3D feature adapters."""

    required_halo = 1

    def __init__(
        self,
        num_in_ch: int | None = None,
        num_feat: int | None = None,
        num_group: int | None = None,
        num_block: int | None = None,
        squeeze_factor: int | None = None,
        res_scale: float | None = None,
        z_kernel: int | None = None,
        image_range: float | None = None,
        image_mean: float | None = None,
    ):
        super().__init__()
        if z_kernel is None:
            z_kernel = int(defaults_section("volume")["z_kernel"])
        if z_kernel != 3:
            raise ValueError("The model requires three consecutive input slices")
        spatial = BAND2D(
            num_in_ch=num_in_ch,
            num_feat=num_feat,
            num_group=num_group,
            num_block=num_block,
            squeeze_factor=squeeze_factor,
            res_scale=res_scale,
            image_range=image_range,
            image_mean=image_mean,
        )
        if spatial.config["num_in_ch"] != 1:
            raise ValueError("The axial 3D model requires single-channel grayscale volumes")
        self.config = {
            **spatial.config,
            "z_kernel": int(z_kernel),
        }
        self.img_range = spatial.img_range
        self.register_buffer("mean", spatial.mean.reshape(1, 1, 1, 1, 1), persistent=False)
        self.conv_first = spatial.conv_first
        self.body = spatial.body
        self.conv_after_body = spatial.conv_after_body
        self.conv_last = spatial.conv_last
        self.z_input = AxialFeatureAdapter(spatial.config["num_feat"], z_kernel)
        self.z_body = AxialFeatureAdapter(spatial.config["num_feat"], z_kernel)

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        """Predict the center slice from an independent three-slice window."""
        if volume.ndim != 5 or volume.shape[2] != 3:
            raise ValueError("Expected input shaped [batch, 1, 3, height, width]")
        mean = self.mean.to(device=volume.device, dtype=volume.dtype)
        features = apply_2d(self.conv_first, (volume - mean) * self.img_range)
        features = self.z_input(features)
        body = apply_2d(self.body, features)
        body = self.z_body(body)
        residual = self.conv_after_body(body[:, :, 1]) + features[:, :, 1]
        return self.conv_last(residual) / self.img_range + mean[:, :, 0]


def initialize_from_2d(model: BAND, state: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Copy all spatial weights while zero gates preserve the initial 2D output."""

    state = {
        (key[len("module.") :] if key.startswith("module.") else key): value
        for key, value in state.items()
    }
    result = model.load_state_dict(state, strict=False)
    unexpected = list(result.unexpected_keys)
    missing = list(result.missing_keys)
    allowed = {"z_input.gate", "z_input.conv.weight", "z_body.gate", "z_body.conv.weight"}
    if unexpected or set(missing) != allowed:
        raise RuntimeError(f"Could not expand the 2D weights: missing={missing}, unexpected={unexpected}")
    return {"copied": len(state), "new_axial_parameters": sorted(missing)}
