"""Training data from single noisy measurements."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .io_utils import list_images, read_gray
from .noise import decompose_modes
from .settings import defaults_section


def _crop_and_augment_pair(
    context: np.ndarray,
    candidate: np.ndarray,
    crop_size: int,
    augmentation_probability: float,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = context.shape[-2:]
    if height < crop_size or width < crop_size:
        pad_y = max(0, crop_size - height)
        pad_x = max(0, crop_size - width)
        context = np.pad(context, ((0, 0), (0, pad_y), (0, pad_x)), mode="reflect")
        candidate = np.pad(candidate, ((0, pad_y), (0, pad_x)), mode="reflect")
        height, width = context.shape[-2:]
    top = random.randint(0, height - crop_size)
    left = random.randint(0, width - crop_size)
    context = context[:, top : top + crop_size, left : left + crop_size]
    candidate = candidate[top : top + crop_size, left : left + crop_size]
    if random.random() < augmentation_probability:
        context = np.flip(context, axis=-1)
        candidate = np.flip(candidate, axis=1)
    if random.random() < augmentation_probability:
        context = np.flip(context, axis=-2)
        candidate = np.flip(candidate, axis=0)
    if random.random() < augmentation_probability:
        context = np.swapaxes(context, -2, -1)
        candidate = candidate.T
    return np.ascontiguousarray(context), np.ascontiguousarray(candidate)


class SingleNoiseDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        crop_size: int | None = None,
        repeat: int | None = None,
        candidate_paths: list[Path] | None = None,
        context_slices: int | None = None,
        augmentation_probability: float | None = None,
    ):
        if None in (crop_size, repeat, context_slices, augmentation_probability):
            defaults = defaults_section("data")
            crop_size = defaults["crop_size"] if crop_size is None else crop_size
            repeat = defaults["repeat"] if repeat is None else repeat
            context_slices = defaults["context_slices"] if context_slices is None else context_slices
            if augmentation_probability is None:
                augmentation_probability = defaults["augmentation_probability"]
        self.paths = list_images(root)
        self.crop_size = int(crop_size)
        self.repeat = max(1, int(repeat))
        self.augmentation_probability = float(augmentation_probability)
        if not 0.0 <= self.augmentation_probability <= 1.0:
            raise ValueError("Augmentation probability must be between 0 and 1")
        if context_slices not in {1, 3}:
            raise ValueError("context_slices must be 1 or 3")
        self.context_slices = int(context_slices)
        if self.context_slices > 1 and len({p.parent for p in self.paths}) != 1:
            raise ValueError("Training on adjacent slices requires a single directory of contiguous slices")
        if candidate_paths is not None and len(candidate_paths) != len(self.paths):
            raise ValueError("The number of cached mode residuals must match the number of training images")
        self.candidate_paths = candidate_paths

    def __len__(self) -> int:
        return len(self.paths) * self.repeat

    def __getitem__(self, index: int) -> dict[str, object]:
        image_index = index % len(self.paths)
        path = self.paths[image_index]
        if self.context_slices == 1:
            context = read_gray(path)[None]
        else:
            neighbor_indices = (
                max(0, image_index - 1),
                image_index,
                min(len(self.paths) - 1, image_index + 1),
            )
            context = np.stack([read_gray(self.paths[value]) for value in neighbor_indices])
        if self.candidate_paths is None:
            _, candidate = decompose_modes(context[self.context_slices // 2])
        else:
            candidate = np.load(self.candidate_paths[image_index]).astype(np.float32, copy=False)
        context, candidate = _crop_and_augment_pair(
            context, candidate, self.crop_size, self.augmentation_probability
        )
        image = context[self.context_slices // 2]
        return {
            "image": torch.from_numpy(image).unsqueeze(0),
            "context": torch.from_numpy(context),
            "noise_candidate": torch.from_numpy(candidate).unsqueeze(0),
            "path": str(path),
        }
