"""Helpers for images, configuration, random seeds, and model weights."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import yaml
from PIL import Image


IMAGE_SUFFIXES = {".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg"}


def list_images(root: str | Path) -> list[Path]:
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {root}")
    paths = sorted(
        (path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: tuple(
            int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", str(path.relative_to(root)))
        ),
    )
    if not paths:
        raise RuntimeError(f"No supported images found in directory: {root}")
    return paths


def read_gray(path: str | Path) -> np.ndarray:
    image = Image.open(path)
    array = np.asarray(image)
    original_dtype = array.dtype
    if array.ndim == 3:
        array = np.asarray(image.convert("L"))
    if array.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image at {path}, got shape {array.shape}")
    array = array.astype(np.float32)
    maximum = float(array.max())
    if original_dtype == np.uint8:
        scale = 255.0
    elif original_dtype == np.uint16:
        scale = 65535.0
    elif maximum <= 1.0:
        scale = 1.0
    elif maximum <= 255.0:
        scale = 255.0
    elif maximum <= 65535.0:
        scale = 65535.0
    else:
        raise ValueError(f"Could not infer the image intensity range for {path} with maximum {maximum}")
    return np.clip(array / scale, 0.0, 1.0)


def save_gray(image: np.ndarray, path: str | Path, bit_depth: int = 8) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if bit_depth == 16:
        output = np.clip(np.rint(np.asarray(image) * 65535.0), 0, 65535).astype(np.uint16)
        Image.fromarray(output).save(path)
    elif bit_depth == 8:
        output = np.clip(np.rint(np.asarray(image) * 255.0), 0, 255).astype(np.uint8)
        Image.fromarray(output, mode="L").save(path)
    else:
        raise ValueError("bit_depth must be 8 or 16")


def gray_bit_depth(path: str | Path) -> int:
    """Return 16 for unsigned 16-bit grayscale images and 8 otherwise."""

    return 16 if np.asarray(Image.open(path)).dtype == np.uint16 else 8


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).expanduser().open("r", encoding="utf-8") as stream:
        result = yaml.safe_load(stream)
    if not isinstance(result, dict):
        raise TypeError("The top level of config.yaml must be a mapping")
    return result


def save_json(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def seed_everything(seed: int, deterministic: bool = False) -> None:
    torch.use_deterministic_algorithms(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("Warning: CUDA is unavailable. Using CPU instead.")
        return torch.device("cpu")
    return torch.device(requested)


def atomic_torch_save(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def evenly_spaced(items: Iterable[Any], count: int) -> list[Any]:
    values = list(items)
    if count <= 0 or count >= len(values):
        return values
    indices = np.linspace(0, len(values) - 1, count, dtype=int)
    return [values[index] for index in indices]


def validate_output_dir(output_dir, *input_dirs):
    output = Path(output_dir).expanduser().resolve()
    for directory in input_dirs:
        if directory is None:
            continue
        source = Path(directory).expanduser().resolve()
        if output == source or source in output.parents:
            raise ValueError("The output directory must be outside all input and reference directories")


def unique_image_names(paths):
    mapping = {}
    for path in paths:
        if path.name in mapping:
            raise ValueError(f"Duplicate image filename: {path.name}. Process each volume separately.")
        mapping[path.name] = path
    return mapping
