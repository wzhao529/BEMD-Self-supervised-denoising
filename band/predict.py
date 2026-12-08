"""Denoise three-slice windows from one volume and save the resulting slices."""
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .io_utils import gray_bit_depth, list_images, read_gray, save_gray, save_json
from .model3d import BAND
from .profiling import model_complexity, synchronize
from .settings import checkpoint_noise_scale, uses_correction


@torch.inference_mode()
def predict(input_dir, model_path, output_dir, device):
    start = time.perf_counter()
    paths = list_images(input_dir)
    if len({p.parent for p in paths}) != 1:
        raise ValueError("Pass a single directory containing one continuous volume")
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    if checkpoint.get("model_type") != "BAND":
        raise ValueError("Use the three-slice checkpoint produced by the second training stage")
    model = BAND(**checkpoint["model_config"]).to(device).eval()
    model.load_state_dict(checkpoint["params_ema"])
    model.requires_grad_(False)
    settings = checkpoint["inference_config"]
    correction = 0.0
    if uses_correction(settings):
        correction = settings["correction_strength"] / checkpoint_noise_scale(checkpoint) ** 2
    del checkpoint

    @lru_cache(maxsize=3)
    def read(index):
        return read_gray(paths[index])

    height, width = read(0).shape
    complexity = model_complexity(model, (1, 1, 3, height, width))
    forward_seconds = 0.0
    for center, path in enumerate(paths):
        images = (read(max(center - 1, 0)), read(center), read(min(center + 1, len(paths) - 1)))
        window = torch.from_numpy(np.stack(images))[None, None].to(device)
        synchronize(device)
        tick = time.perf_counter()
        estimate = model(window)
        output = estimate + correction * (estimate - window[:, :, 1])
        synchronize(device)
        forward_seconds += time.perf_counter() - tick
        save_gray(output[0, 0].clamp(0, 1).cpu().numpy(),
                  Path(output_dir) / path.name, bit_depth=gray_bit_depth(path))
    profile = dict(slices=len(paths), z_window=3, model_inference_seconds=forward_seconds,
                   test_total_seconds=time.perf_counter()-start, complexity=complexity)
    save_json(profile, Path(output_dir) / "runtime_profile.json")
    print(f"Saved {len(paths)} denoised slices to {output_dir}")
