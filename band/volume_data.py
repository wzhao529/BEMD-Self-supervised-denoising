"""Contiguous axial volume crops for self-supervised training on single measurements."""

from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .io_utils import list_images, read_gray
from .settings import defaults_section


def _augment_crop(
    volume: np.ndarray,
    candidates: np.ndarray,
    crop_size: int,
    augmentation_probability: float,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = volume.shape[-2:]
    if height < crop_size or width < crop_size:
        pad_y, pad_x = max(0, crop_size - height), max(0, crop_size - width)
        volume = np.pad(volume, ((0, 0), (0, pad_y), (0, pad_x)), mode="reflect")
        candidates = np.pad(candidates, ((0, 0), (0, pad_y), (0, pad_x)), mode="reflect")
        height, width = volume.shape[-2:]
    top = random.randint(0, height - crop_size)
    left = random.randint(0, width - crop_size)
    volume = volume[:, top : top + crop_size, left : left + crop_size]
    candidates = candidates[:, top : top + crop_size, left : left + crop_size]
    if random.random() < augmentation_probability:
        volume, candidates = np.flip(volume, -1), np.flip(candidates, -1)
    if random.random() < augmentation_probability:
        volume, candidates = np.flip(volume, -2), np.flip(candidates, -2)
    if random.random() < augmentation_probability:
        volume, candidates = np.swapaxes(volume, -2, -1), np.swapaxes(candidates, -2, -1)
    return np.ascontiguousarray(volume), np.ascontiguousarray(candidates)


class SingleNoiseVolumeDataset(Dataset):
    """Return core slices, replicated boundary slices, and aligned in-plane crops."""

    def __init__(
        self,
        root: str | Path,
        candidate_paths: list[Path],
        crop_size: int | None = None,
        core_depth: int | None = None,
        z_halo: int | None = None,
        repeat: int | None = None,
        augmentation_probability: float | None = None,
    ):
        if None in (crop_size, core_depth, z_halo, repeat, augmentation_probability):
            defaults = defaults_section("volume")
            crop_size = defaults["crop_size"] if crop_size is None else crop_size
            core_depth = defaults["core_depth"] if core_depth is None else core_depth
            z_halo = defaults["z_halo"] if z_halo is None else z_halo
            repeat = defaults["repeat"] if repeat is None else repeat
            if augmentation_probability is None:
                augmentation_probability = defaults["augmentation_probability"]
        self.root = Path(root).expanduser().resolve()
        self.paths = list_images(self.root)
        if len(candidate_paths) != len(self.paths):
            raise ValueError("The number of cached mode residuals must match the number of volume slices")
        if core_depth < 1 or z_halo < 0:
            raise ValueError("core_depth must be positive and z_halo must be nonnegative")
        self.candidate_by_path = {
            path: candidate for path, candidate in zip(self.paths, candidate_paths)
        }
        self.crop_size = int(crop_size)
        self.core_depth = int(core_depth)
        self.z_halo = int(z_halo)
        self.repeat = max(1, int(repeat))
        self.augmentation_probability = float(augmentation_probability)
        if not 0.0 <= self.augmentation_probability <= 1.0:
            raise ValueError("Augmentation probability must be between 0 and 1")
        grouped: dict[Path, list[Path]] = defaultdict(list)
        for path in self.paths:
            grouped[path.parent].append(path)
        self.volumes = list(grouped.values())  # Slices are already in natural axial order.
        self.samples: list[tuple[int, int]] = []
        for volume_index, paths in enumerate(self.volumes):
            for start in range(len(paths)):
                self.samples.append((volume_index, start))

    def __len__(self) -> int:
        return len(self.samples) * self.repeat

    def __getitem__(self, index: int) -> dict[str, object]:
        volume_index, core_start = self.samples[index % len(self.samples)]
        paths = self.volumes[volume_index]
        raw_indices = range(
            core_start - self.z_halo,
            core_start + self.core_depth + self.z_halo,
        )
        indices = [min(max(value, 0), len(paths) - 1) for value in raw_indices]
        volume = np.stack([read_gray(paths[value]) for value in indices])
        candidates = np.stack(
            [np.load(self.candidate_by_path[paths[value]]).astype(np.float32, copy=False) for value in indices]
        )
        volume, candidates = _augment_crop(
            volume, candidates, self.crop_size, self.augmentation_probability
        )
        core_mask = np.zeros(len(indices), dtype=np.bool_)
        valid = min(self.core_depth, max(0, len(paths) - core_start))
        core_mask[self.z_halo : self.z_halo + valid] = True
        return {
            "volume": torch.from_numpy(volume).unsqueeze(0),
            "noise_candidate": torch.from_numpy(candidates).unsqueeze(0),
            "core_mask": torch.from_numpy(core_mask),
            "replicate_from": torch.tensor([i - core_start + self.z_halo for i in indices]),
        }
