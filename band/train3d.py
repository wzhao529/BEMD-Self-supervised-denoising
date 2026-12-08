"""Train the axial model on a volume with self-supervision."""

from __future__ import annotations

import copy
import logging
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader

from .io_utils import (
    atomic_torch_save,
    list_images,
    read_gray,
    save_json,
    seed_everything,
    select_device,
    validate_output_dir,
)
from .model import update_ema
from .model3d import BAND, initialize_from_2d
from .noise import BANDPairSynthesizer, NoiseCalibration
from .profiling import model_complexity, synchronize
from .reproducibility import record_training
from .settings import (
    CONFIG_CORRECTED,
    CONFIG_LATENT,
    MODE_CORRECTED,
    MODE_DIRECT,
    checkpoint_noise_scale,
    is_auto,
    load_config,
    normalize_axial_noise_model,
    normalize_objective,
    uses_correction,
)
from .train import _dataset_identity, _prepare_noise_candidates
from .volume_data import SingleNoiseVolumeDataset


def _logger(path: Path) -> logging.Logger:
    logger = logging.getLogger("band.train3d")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s: %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _load(path: str | Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _flatten(volume: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    batch, channels, depth, height, width = volume.shape
    flat = volume.permute(0, 2, 1, 3, 4).reshape(batch * depth, channels, height, width)
    return flat, batch, depth


def _restore(flat: torch.Tensor, batch: int, depth: int) -> torch.Tensor:
    channels, height, width = flat.shape[1:]
    return flat.reshape(batch, depth, channels, height, width).permute(0, 2, 1, 3, 4).contiguous()


def _core_values(volume: torch.Tensor, core_mask: torch.Tensor) -> torch.Tensor:
    mask = core_mask[:, None, :, None, None].expand_as(volume)
    return volume.masked_select(mask)


def _smooth_xy(volume: torch.Tensor, window: int) -> torch.Tensor:
    planes, batch, depth = _flatten(volume)
    smooth = F.avg_pool2d(planes.float(), window, stride=1, padding=window // 2, count_include_pad=False)
    return _restore(smooth, batch, depth)


def predict_core(model, volume):
    """Predict each supervised center slice from its own three-slice window."""
    windows = volume.unfold(2, 3, 1).permute(0, 2, 1, 5, 3, 4)
    batch, centers, channels, depth, height, width = windows.shape
    predictions = model(windows.reshape(batch * centers, channels, depth, height, width))
    return predictions.reshape(batch, centers, 1, height, width).transpose(1, 2)


def train_volume_model(
    train_dir: str | Path,
    output_dir: str | Path,
    config_path: str | Path,
    init_model: str | Path,
    iterations_override: int | None = None,
    device_override: str | None = None,
) -> Path:
    if iterations_override is not None and iterations_override <= 0:
        raise ValueError("The number of iterations must be positive")
    config = load_config(config_path)
    seed = int(config["seed"])
    seed_everything(seed, bool(config["deterministic"]))
    device = select_device(device_override or str(config["device"]))
    validate_output_dir(output_dir, train_dir)
    output = Path(output_dir).expanduser().resolve()
    models_dir = output / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    logger = _logger(output / "train3d.log")

    paths = list_images(train_dir)
    identity = _dataset_identity(train_dir, paths)
    checkpoint = _load(init_model, device)
    checkpoint_identity = checkpoint.get("dataset_identity", {})
    if checkpoint_identity.get("fingerprint") not in {None, identity["fingerprint"]}:
        raise ValueError("The stage 1 checkpoint must come from the current training data")
    calibration = NoiseCalibration.from_dict(checkpoint["calibration"])
    calibration.save(output / "calibration.json")
    save_json(checkpoint.get("calibration_identity", identity), output / "calibration_meta.json")
    volume_config = config["volume"]
    width = int(volume_config["z_kernel"])
    base_config = dict(checkpoint["model_config"], z_kernel=width)
    model = BAND(**base_config).to(device)
    initialize_from_2d(model, checkpoint["params_ema"])
    model.requires_grad_(False)
    model.z_input.requires_grad_(True)
    model.z_body.requires_grad_(True)
    halo = model.required_halo
    if int(volume_config["z_halo"]) != halo:
        raise ValueError("A three-slice window requires one boundary slice on each side")
    candidate_paths = _prepare_noise_candidates(paths, output, identity, logger)
    dataset = SingleNoiseVolumeDataset(
        train_dir,
        candidate_paths,
        crop_size=int(volume_config["crop_size"]),
        core_depth=int(volume_config["core_depth"]),
        z_halo=halo,
        repeat=int(volume_config["repeat"]),
        augmentation_probability=float(volume_config["augmentation_probability"]),
    )
    if max(map(len, dataset.volumes)) < 2:
        raise ValueError("Axial training requires at least two adjacent slices")
    workers = int(volume_config["workers"])
    batch_size = min(int(volume_config["batch_size"]), len(dataset))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        drop_last=len(dataset) >= batch_size,
        persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )

    ema = copy.deepcopy(model).eval()
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    logger.info("Loaded the 2D EMA weights. Axial input window: %d slices", width)

    synthesis_config = {**config["synthesis"], **checkpoint.get("synthesis_config", {})}
    synthesizer = BANDPairSynthesizer(calibration, device, **synthesis_config)
    train_config = config["train3d"]
    iterations = int(iterations_override if iterations_override is not None else train_config["iterations"])
    image_height, image_width = read_gray(paths[0]).shape
    complexity = model_complexity(model, (1, 1, width, image_height, image_width))
    logger.info(
        "Complexity per full slice: %d parameters, %d trainable parameters, input shape %s, %.3f GMACs, %.3f GFLOPs",
        complexity["parameters"],
        complexity["trainable_parameters"],
        complexity["input_shape"],
        complexity["gmacs"],
        complexity["gflops"],
    )
    optimizer = Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=float(train_config["learning_rate"]),
        betas=tuple(float(value) for value in train_config["betas"]),
    )
    raw_milestones = train_config["milestones"]
    if is_auto(raw_milestones):
        milestones = [int(iterations * float(ratio)) for ratio in train_config["auto_milestone_ratios"]]
    elif isinstance(raw_milestones, str):
        raise ValueError("Learning-rate milestones must be a list of integers or 'auto'")
    else:
        milestones = [int(value) for value in raw_milestones]
    scheduler = MultiStepLR(optimizer, milestones, float(train_config["gamma"]))
    amp = device.type == "cuda" and bool(train_config["amp"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema_decay = float(train_config["ema_decay"])
    ema_warmup_offset = int(train_config["ema_warmup_offset"])
    z_weight = float(train_config["z_gradient_weight"])
    gradient_window = int(train_config["gradient_window"])
    if gradient_window < 1 or gradient_window % 2 == 0:
        raise ValueError("The gradient smoothing window must be a positive odd integer")
    if z_weight < 0 or not torch.isfinite(torch.tensor(z_weight)):
        raise ValueError("The axial gradient weight must be finite and nonnegative")
    if z_weight > 0 and dataset.core_depth < 2:
        raise ValueError("Axial gradient loss requires at least two adjacent supervised center slices")
    axial_noise = normalize_axial_noise_model(train_config["axial_noise_model"])
    correlated_noise = axial_noise == "calibrated_ar1"
    axial_label = "calibrated first-order axial correlation" if correlated_noise else "independent slices"
    save_interval = int(train_config["save_interval"])
    log_interval = int(train_config["log_interval"])
    grad_clip = float(train_config["grad_clip"])
    spatial_config = config["train"]
    noise_scale = checkpoint_noise_scale(checkpoint, float(spatial_config["noise_scale"]))
    requested_objective = checkpoint.get("training_objective", spatial_config["objective"])
    objective = normalize_objective(
        calibration.recommended_training_objective if is_auto(requested_objective) else requested_objective
    )
    inference_settings = checkpoint.get("inference_config", {})
    if checkpoint.get("stage") == "warmup" and not uses_correction(inference_settings):
        objective = CONFIG_LATENT
    raw_strength = spatial_config["correction_strength"]
    strength = (
        calibration.recommended_correction_strength
        if is_auto(raw_strength)
        else float(raw_strength)
    )
    strength = inference_settings.get("correction_strength", strength)
    logger.info(
        "Starting axial training with %d slices, %d samples, depth %d, batch size %d, %d steps, objective %s, "
        "correction strength %.3f, and axial gradient weight %.4f",
        len(paths),
        len(dataset),
        dataset.core_depth + 2 * dataset.z_halo,
        batch_size,
        iterations,
        objective,
        strength,
        z_weight,
    )

    resolved = copy.deepcopy(config)
    resolved["device"] = str(device)
    resolved["model"] = model.config
    resolved.setdefault("volume", {}).update(z_halo=halo, z_kernel=width)
    resolved["train3d"].update(iterations=iterations, milestones=milestones, axial_noise_model=axial_noise)
    logger.info("Axial noise model: %s. Calibrated lag-one correlation: %.6f", axial_label, calibration.axial_correlation)
    resolved["train"].update(objective=objective, correction_strength=strength, noise_scale=noise_scale)
    resolved["synthesis"] = dict(synthesis_config, noise_gain=synthesizer.noise_gain,
                                 latent_variance_gain=synthesizer.latent_variance_gain)
    if iterations < 1 or save_interval < 1 or log_interval < 1 or ema_warmup_offset < 0:
        raise ValueError("Iterations and intervals must be positive. The EMA offset must be nonnegative.")
    record_training(output, config, resolved, identity)
    iteration = 0
    running = 0.0
    last_time = time.perf_counter()
    model.train()
    synchronize(device)
    training_started = time.perf_counter()
    while iteration < iterations:
        for batch in loader:
            if iteration >= iterations:
                break
            iteration += 1
            measurement = batch["volume"].to(device, non_blocking=True)
            candidate = batch["noise_candidate"].to(device, non_blocking=True)
            core_mask = batch["core_mask"].to(device, non_blocking=True)
            flat_measurement, batch_count, depth = _flatten(measurement)
            flat_candidate, _, _ = _flatten(candidate)
            noise_depth = depth if correlated_noise else 1
            if objective == CONFIG_LATENT:
                flat_source, flat_target, diagnostics = synthesizer.make_pair(
                    flat_measurement, flat_candidate, volume_depth=noise_depth
                )
                pixel_loss_name = "l1"
            else:
                flat_source, flat_target, diagnostics = synthesizer.make_corrected_pair(
                    flat_measurement, flat_candidate, noise_scale, volume_depth=noise_depth
                )
                pixel_loss_name = "mse"
            source = _restore(flat_source, batch_count, depth)
            target = _restore(flat_target, batch_count, depth)
            indices = batch["replicate_from"].to(device)[:, None, :, None, None].expand_as(source)
            source = source.gather(2, indices)
            target = target.gather(2, indices)[:, :, 1:-1]
            core_mask = core_mask[:, 1:-1]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                prediction = predict_core(model, source)
                if pixel_loss_name == "mse":
                    pixel_loss = F.mse_loss(_core_values(prediction, core_mask), _core_values(target, core_mask))
                else:
                    pixel_loss = F.l1_loss(_core_values(prediction, core_mask), _core_values(target, core_mask))
                z_loss = prediction.new_zeros(())
                if z_weight > 0.0 and prediction.shape[2] > 1:
                    pair_mask = core_mask[:, 1:] & core_mask[:, :-1]
                    pred_gradient = prediction[:, :, 1:] - prediction[:, :, :-1]
                    target_gradient = target[:, :, 1:] - target[:, :, :-1]
                    if pair_mask.any():
                        pred_gradient = _smooth_xy(pred_gradient, gradient_window)
                        target_gradient = _smooth_xy(target_gradient, gradient_window)
                        gradient_loss = F.mse_loss if pixel_loss_name == "mse" else F.l1_loss
                        z_loss = gradient_loss(
                            _core_values(pred_gradient, pair_mask),
                            _core_values(target_gradient, pair_mask),
                        )
                loss = pixel_loss + z_weight * z_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            update_ema(model, ema, min(ema_decay, (iteration - 1) / (iteration + ema_warmup_offset)))
            running += float(loss.detach())
            if iteration == 1 or iteration % log_interval == 0:
                divisor = 1 if iteration == 1 else log_interval
                detail = (f"gates=({model.z_input.gate.detach().tanh().abs().mean():.4f},"
                          f"{model.z_body.gate.detach().tanh().abs().mean():.4f})")
                logger.info(
                    "Step %d/%d, loss=%.6f, pixel loss=%.6f, axial loss=%.6f, %s, "
                    "target noise RMS=%.5f, time=%.3f seconds/step",
                    iteration,
                    iterations,
                    running / divisor,
                    float(pixel_loss.detach()),
                    float(z_loss.detach()),
                    detail,
                    diagnostics["target_noise_rms"],
                    (time.perf_counter() - last_time) / divisor,
                )
                running = 0.0
                last_time = time.perf_counter()
            if iteration % save_interval == 0 or iteration == iterations:
                synchronize(device)
                training_seconds = time.perf_counter() - training_started
                output_checkpoint = {
                    "iteration": iteration,
                    "seed": seed,
                    "config": config,
                    "resolved_config": resolved,
                    "model_type": "BAND",
                    "params": model.state_dict(),
                    "params_ema": ema.state_dict(),
                    "model_config": model.config,
                    "calibration": calibration.__dict__,
                    "calibration_identity": checkpoint.get("calibration_identity", identity),
                    "synthesis_config": synthesis_config,
                    "resolved_synthesis_config": {
                        "empirical_fraction": synthesizer.empirical_fraction,
                        "low_frequency_fraction": synthesizer.low_frequency_fraction,
                        "noise_gain": synthesizer.noise_gain,
                        "latent_variance_gain": synthesizer.latent_variance_gain,
                        "latent_window_size": synthesizer.latent_window_size,
                    },
                    "training_objective": objective,
                    "noise_scale": noise_scale,
                    "inference_config": {
                        "mode": MODE_CORRECTED if objective == CONFIG_CORRECTED else MODE_DIRECT,
                        "correction_strength": strength,
                    },
                    "dataset_identity": identity,
                    "complexity": complexity,
                    "runtime_profile": {
                        "noise_estimation_seconds": float(
                            checkpoint.get("runtime_profile", {}).get(
                                "noise_estimation_seconds", 0.0
                            )
                        ),
                        "model_training_seconds": training_seconds,
                    },
                }
                numbered = models_dir / f"BAND_3d_{iteration:06d}.pth"
                atomic_torch_save(output_checkpoint, numbered)
                inference_keys = ("model_type", "model_config", "params_ema", "inference_config", "noise_scale")
                inference_state = {key: output_checkpoint[key] for key in inference_keys}
                atomic_torch_save(inference_state, models_dir / "BAND.pth")
                logger.info("Saved axial checkpoint to %s", numbered)
    synchronize(device)
    training_seconds = time.perf_counter() - training_started
    runtime_profile = {
        "noise_estimation_seconds": float(
            checkpoint.get("runtime_profile", {}).get("noise_estimation_seconds", 0.0)
        ),
        "model_training_seconds": training_seconds,
        "iterations": iterations,
        "images": len(paths),
        "complexity": complexity,
    }
    save_json(runtime_profile, output / "runtime_profile.json")
    logger.info("Axial training took %.3f seconds", training_seconds)
    logger.info("Saved runtime statistics to %s", output / "runtime_profile.json")
    return models_dir / "BAND.pth"
