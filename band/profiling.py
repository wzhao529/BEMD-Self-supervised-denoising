"""Helpers for measuring runtime and model computation."""

from __future__ import annotations

import copy
from typing import Sequence

import torch
from torch import nn


def synchronize(device: torch.device) -> None:
    """Wait for queued GPU operations before measuring elapsed time."""

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def model_complexity(model: nn.Module, input_shape: Sequence[int]) -> dict[str, object]:
    """Count model parameters and the work in convolutional and linear layers.

    Count each multiply-accumulate as two floating-point operations. Run shape
    propagation on the meta device to avoid allocating full-resolution GPU tensors.
    """

    total_macs = 0

    def hook(module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal total_macs
        if isinstance(module, (nn.Conv2d, nn.Conv3d)):
            kernel_elements = 1
            for value in module.kernel_size:
                kernel_elements *= int(value)
            macs_per_output = kernel_elements * module.in_channels // module.groups
            total_macs += int(output.numel()) * macs_per_output
        elif isinstance(module, nn.Linear):
            total_macs += int(output.numel()) * module.in_features

    profiled_model = copy.deepcopy(model).to("meta").eval()
    handles = [
        module.register_forward_hook(hook)
        for module in profiled_model.modules()
        if isinstance(module, (nn.Conv2d, nn.Conv3d, nn.Linear))
    ]
    try:
        with torch.no_grad():
            profiled_model(torch.empty(tuple(int(v) for v in input_shape), device="meta"))
    finally:
        for handle in handles:
            handle.remove()

    parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    return {
        "input_shape": [int(value) for value in input_shape],
        "parameters": int(parameters),
        "trainable_parameters": int(trainable_parameters),
        "macs": int(total_macs),
        "flops": int(2 * total_macs),
        "gmacs": float(total_macs / 1e9),
        "gflops": float(2 * total_macs / 1e9),
        "convention": "Convolutional and linear layers only. One multiply-accumulate counts as two FLOPs.",
    }
