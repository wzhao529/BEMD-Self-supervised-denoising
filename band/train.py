"""Calibrate noise and train the spatial model on a single volume."""

from __future__ import annotations

import copy
import hashlib
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader

from .data import SingleNoiseDataset
from .io_utils import (
    atomic_torch_save,
    list_images,
    read_gray,
    save_json,
    seed_everything,
    select_device,
    validate_output_dir,
)
from .model import BAND2D, update_ema
from .native_training import deploy, native_pair, risk_difference
from .noise import (BANDPairSynthesizer, NoiseCalibration, calibrate_noise, decompose_modes,
                    validate_synthesis_settings)
from .profiling import model_complexity, synchronize
from .reproducibility import file_sha256, record_training
from .settings import (
    CONFIG_CORRECTED,
    MODE_CORRECTED,
    MODE_DIRECT,
    is_auto,
    load_config,
    normalize_calibration_mode,
    normalize_objective,
)


def _build_logger(path: Path) -> logging.Logger:
    logger = logging.getLogger("band.train")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s: %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def _dataset_identity(train_dir: str | Path, paths: list[Path]) -> dict[str, Any]:
    """Fingerprint the input images to prevent reuse of stale calibration parameters."""

    root = Path(train_dir).expanduser().resolve()
    content_digest = hashlib.sha256()
    files = []
    for path in paths:
        try:
            relative = path.relative_to(root)
        except ValueError:
            relative = path
        file_hash = file_sha256(path)
        files.append({"path": relative.as_posix(), "sha256": file_hash})
        content_digest.update(f"{relative.as_posix()}|{file_hash}\n".encode("utf-8"))
    return {
        "image_count": len(paths),
        "fingerprint": content_digest.hexdigest(),
        "fingerprint_kind": "sha256_content_v1",
        "files": files,
    }


def _prepare_noise_candidates(
    paths: list[Path],
    output: Path,
    dataset_identity: dict[str, Any],
    logger: logging.Logger,
) -> list[Path]:
    """Cache full-slice mode residuals for reuse across training crops."""

    cache_dir = output / "noise_candidates"
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = output / "noise_candidates_meta.json"
    expected_meta = {
        **dataset_identity,
        "preprocessing": getattr(decompose_modes, "cache_tag", "band_modes_v1"),
    }
    cached_meta = None
    if meta_path.is_file():
        import json

        cached_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    candidate_paths = [cache_dir / f"{index:06d}.npy" for index in range(len(paths))]
    if cached_meta == expected_meta and all(path.is_file() for path in candidate_paths):
        logger.info("Reusing cached full-slice mode residuals from %s", cache_dir)
        return candidate_paths

    logger.info("Computing mode residuals for %d slices", len(paths))
    started = time.perf_counter()
    for source_path, cache_path in zip(paths, candidate_paths):
        _, candidate = decompose_modes(read_gray(source_path))
        np.save(cache_path, candidate.astype(np.float32, copy=False))
    save_json(expected_meta, meta_path)
    logger.info("Cached mode residuals in %.2f seconds", time.perf_counter() - started)
    return candidate_paths


def train_model(
    train_dir: str | Path,
    output_dir: str | Path,
    config_path: str | Path,
    iterations_override: int | None = None,
    recalibrate: bool = False,
    device_override: str | None = None,
    init_model: str | Path | None = None,
) -> Path:
    if iterations_override is not None and iterations_override <= 0:
        raise ValueError("The number of iterations must be positive")
    config = load_config(config_path)
    seed = int(config["seed"])
    seed_everything(seed, bool(config["deterministic"]))
    device = select_device(device_override or str(config["device"]))
    validate_output_dir(output_dir, train_dir)

    initial_state = None
    if init_model is not None:
        init_path = Path(init_model).expanduser().resolve()
        initial_checkpoint = torch.load(init_path, map_location="cpu", weights_only=True)
        if not isinstance(initial_checkpoint, dict) or initial_checkpoint.get("model_type") == "BAND":
            raise ValueError("Use a BAND_2d.pth checkpoint compatible with the stage 1 model")
        initial_state = initial_checkpoint.get("params_ema")
        if initial_state is None:
            initial_state = initial_checkpoint.get("params")
        if not isinstance(initial_state, dict):
            raise ValueError("The initialization checkpoint is missing stage 1 weights")
        del initial_checkpoint

    output = Path(output_dir).expanduser().resolve()
    models_dir = output / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    logger = _build_logger(output / "train.log")

    paths = list_images(train_dir)
    dataset_identity = _dataset_identity(train_dir, paths)
    calibration_config = config["calibration"]
    calibration_mode = normalize_calibration_mode(calibration_config["mode"])
    synthesis_config = validate_synthesis_settings(config["synthesis"])
    calibration_path = output / "calibration.json"
    calibration_meta_path = output / "calibration_meta.json"
    saved_identity = None
    if calibration_meta_path.is_file():
        import json

        saved_identity = json.loads(calibration_meta_path.read_text(encoding="utf-8"))
    max_images = int(calibration_config["max_images"])
    if max_images < 1:
        raise ValueError("The maximum number of calibration images must be positive")
    calibration_identity = dict(dataset_identity, calibration_mode=calibration_mode, calibration_max_images=max_images,
                                preprocessing=getattr(decompose_modes, "cache_tag", "band_modes_v1"),
                                implementation_sha256={"noise.py": file_sha256(Path(__file__).with_name("noise.py"))})
    expected_method = "band_single_v1"
    calibration_matches = calibration_path.is_file() and saved_identity == calibration_identity
    if calibration_matches:
        try:
            calibration_matches = (
                NoiseCalibration.load(calibration_path).method
                == expected_method
            )
        except (OSError, ValueError, TypeError):
            calibration_matches = False
    noise_estimation_seconds = 0.0
    noise_estimation_performed = False
    if recalibrate or not calibration_matches:
        if calibration_path.is_file() and not recalibrate:
            logger.warning("Existing calibration does not match this run. Recalibrating.")
        logger.info("Estimating noise parameters from %d slices, with a limit of %d", len(paths), max_images)
        noise_started = time.perf_counter()
        calibration = calibrate_noise(paths, max_images=max_images)
        noise_estimation_seconds = time.perf_counter() - noise_started
        noise_estimation_performed = True
        calibration.save(calibration_path)
        save_json(calibration_identity, calibration_meta_path)
        logger.info(
            "Saved noise parameters to %s. Variance slope=%.6e, intercept=%.6e, "
            "fit R-squared=%.4f, Gaussian fraction=%.3f, correction strength=%.3f",
            calibration_path,
            calibration.variance_slope,
            calibration.variance_intercept,
            calibration.fit_r2,
            calibration.gaussian_fraction,
            calibration.recommended_correction_strength,
        )
    else:
        calibration = NoiseCalibration.load(calibration_path)
        logger.info("Reusing matching noise parameters from %s", calibration_path)
    logger.info(
        "Noise estimation took %.3f seconds (%s)",
        noise_estimation_seconds,
        "recalibrated" if noise_estimation_performed else "cached",
    )

    candidate_paths = _prepare_noise_candidates(paths, output, dataset_identity, logger)
    data_config = config["data"]
    dataset = SingleNoiseDataset(
        train_dir,
        crop_size=int(data_config["crop_size"]),
        repeat=int(data_config["repeat"]),
        candidate_paths=candidate_paths,
        context_slices=int(data_config["context_slices"]),
        augmentation_probability=float(data_config["augmentation_probability"]),
    )
    batch_size = min(int(data_config["batch_size"]), len(dataset))
    workers = int(data_config["workers"])
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        drop_last=len(dataset) >= batch_size,
        persistent_workers=workers > 0,
        generator=generator,
    )

    model_config = dict(config["model"])
    expected_channels = int(data_config["context_slices"])
    model_config.setdefault("num_in_ch", expected_channels)
    if int(model_config["num_in_ch"]) != expected_channels:
        raise ValueError("The number of model input channels must match the number of context slices")
    train_config = config["train"]
    noise_scale = float(train_config["noise_scale"])
    raw_strength = train_config["correction_strength"]
    correction_strength = (calibration.recommended_correction_strength
                           if is_auto(raw_strength)
                           else float(raw_strength))
    model = BAND2D(**model_config).to(device)
    ema = copy.deepcopy(model).eval()
    if initial_state is not None:
        model.load_state_dict(initial_state, strict=True)
        del initial_state
        ema.load_state_dict(model.state_dict(), strict=True)
        logger.info("Initialized model weights from %s", init_path)
    for parameter in ema.parameters():
        parameter.requires_grad_(False)
    image_height, image_width = read_gray(paths[0]).shape
    complexity = model_complexity(
        model,
        (1, expected_channels, image_height, image_width),
    )
    logger.info(
        "Model complexity: %d parameters, %d trainable parameters, input shape %s, %.3f GMACs, %.3f GFLOPs",
        complexity["parameters"],
        complexity["trainable_parameters"],
        complexity["input_shape"],
        complexity["gmacs"],
        complexity["gflops"],
    )
    synthesizer = BANDPairSynthesizer(
        calibration,
        device,
        **synthesis_config,
    )

    logger.info(
        "Noise gain=%.6f, latent variance gain=%.6f, empirical fraction=%.6f, low-frequency fraction=%.6f, "
        "low-frequency scale=%.6f, carrier clipping threshold=%.6f, window size=%d. "
        "Calibration recommends noise gain=%.6f and latent variance gain=%.6f",
        synthesizer.noise_gain, synthesizer.latent_variance_gain,
        synthesizer.empirical_fraction, synthesizer.low_frequency_fraction,
        synthesizer.low_frequency_sigma, synthesizer.carrier_clip, synthesizer.latent_window_size,
        calibration.recommended_noise_gain, calibration.recommended_latent_variance_gain,
    )

    optimizer = Adam(
        model.parameters(),
        lr=float(train_config["learning_rate"]),
        betas=tuple(float(value) for value in train_config["betas"]),
    )
    auto_schedule = train_config["auto_schedule"]
    strong_fit = calibration.fit_r2 >= float(auto_schedule["fit_threshold"])
    raw_iterations = train_config["iterations"]
    automatic_iterations = (
        int(auto_schedule["strong_iterations" if strong_fit else "weak_iterations"])
        if is_auto(raw_iterations)
        else int(raw_iterations)
    )
    iterations = int(iterations_override if iterations_override is not None else automatic_iterations)
    raw_milestones = train_config["milestones"]
    if is_auto(raw_milestones):
        milestones = (
            [int(iterations * float(ratio)) for ratio in auto_schedule["milestone_ratios"]]
            if strong_fit else [iterations + 1]
        )
    elif isinstance(raw_milestones, str):
        raise ValueError("Learning-rate milestones must be a list of integers or 'auto'")
    else:
        milestones = [int(value) for value in raw_milestones]
    scheduler = MultiStepLR(
        optimizer,
        milestones=milestones,
        gamma=float(train_config["gamma"]),
    )
    amp_enabled = device.type == "cuda" and bool(train_config["amp"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    raw_save_interval = train_config["save_interval"]
    save_interval = (
        max(int(auto_schedule["minimum_save_interval"]), iterations // int(auto_schedule["save_divisor"]))
        if is_auto(raw_save_interval)
        else int(raw_save_interval)
    )
    log_interval = int(train_config["log_interval"])
    ema_decay = float(train_config["ema_decay"])
    ema_warmup_offset = int(train_config["ema_warmup_offset"])
    grad_clip = float(train_config["grad_clip"])
    requested_objective = train_config["objective"]
    objective = normalize_objective(
        calibration.recommended_training_objective
        if is_auto(requested_objective)
        else requested_objective
    )
    raw_warmup = train_config["warmup_iterations"]
    warmup_iterations = (
        (
            max(int(auto_schedule["minimum_warmup"]), iterations // int(auto_schedule["warmup_divisor"]))
            if strong_fit else iterations // int(auto_schedule["weak_warmup_divisor"])
        )
        if is_auto(raw_warmup)
        else int(raw_warmup)
    )
    phase_profiles = {}
    native_training = bool(train_config["native_warmup"])
    native_interval = int(train_config["native_pair_interval"])
    native_risk_interval = int(train_config["native_risk_interval"])
    epsilon = float(train_config["risk_epsilon"])
    teacher = None
    amplification = 1.0
    if native_training:
        teacher_step = train_config["native_teacher_step"]
        if teacher_step is not None and not is_auto(teacher_step) and int(teacher_step) != warmup_iterations:
            raise ValueError("The teacher snapshot step must match the final warm-up step")
        if expected_channels != 1 or objective != CONFIG_CORRECTED:
            raise ValueError("Training on native measurements requires a single input slice and the corrected-pair objective")
        if noise_scale <= 0 or correction_strength < 0 or native_interval < 2 or native_risk_interval < 1 or not 0 < epsilon <= 1:
            raise ValueError("Invalid parameters for training on native measurements")
        amplification += correction_strength / noise_scale**2
    if objective == CONFIG_CORRECTED and noise_scale <= 0.0:
        raise ValueError("Noise scale must be positive")
    resolved = copy.deepcopy(config)
    resolved["device"] = str(device)
    resolved["model"] = model.config
    resolved["train"].update(iterations=iterations, milestones=milestones, objective=objective,
                              warmup_iterations=warmup_iterations, correction_strength=correction_strength,
                              save_interval=save_interval)
    resolved.setdefault("synthesis", {}).update(noise_gain=synthesizer.noise_gain,
        latent_variance_gain=synthesizer.latent_variance_gain,
        empirical_fraction=synthesizer.empirical_fraction,
        low_frequency_fraction=synthesizer.low_frequency_fraction)
    if iterations < 1 or save_interval < 1 or log_interval < 1 or warmup_iterations < 0 or ema_warmup_offset < 0:
        raise ValueError("Iterations and intervals must be positive. Warm-up steps and EMA offset must be nonnegative.")
    record_training(output, config, resolved, dataset_identity)
    parameter_count = int(complexity["parameters"])
    logger.info(
        "Starting training on %s with %d slices, batch size %d, %d parameters, %d steps, objective %s, and %d warm-up steps. "
        "Noise scale=%.3f, correction strength=%.3f, empirical fraction=%.3f, low-frequency fraction=%.3f",
        device,
        len(dataset.paths),
        batch_size,
        parameter_count,
        iterations,
        objective,
        warmup_iterations,
        noise_scale,
        correction_strength,
        synthesizer.empirical_fraction,
        synthesizer.low_frequency_fraction,
    )

    iteration = 0
    running_loss = 0.0
    last_time = time.perf_counter()
    model.train()
    synchronize(device)
    training_started = time.perf_counter()
    while iteration < iterations:
        for batch in loader:
            if iteration >= iterations:
                break
            iteration += 1
            measurement = batch["image"].to(device, non_blocking=True)
            context = batch["context"].to(device, non_blocking=True)
            candidate = batch["noise_candidate"].to(device, non_blocking=True)
            correcting = objective == CONFIG_CORRECTED and iteration > warmup_iterations
            native_risk = native_training and not correcting and iteration % native_risk_interval == 0
            if native_training and correcting and iteration == warmup_iterations + 1 and warmup_iterations:
                teacher = copy.deepcopy(ema).eval().requires_grad_(False)
                logger.info("Froze the EMA teacher at step %d. Continuing to train the student.", iteration - 1)
            if native_training and (not correcting or iteration % native_interval == 0):
                noise, latent, _ = synthesizer.sample_noise(measurement, candidate)
                diagnostics = {"target_noise_rms": float(noise.square().mean().sqrt())}
                if native_risk:
                    source, target = measurement, measurement
                    stage = "measurement-risk warm-up"
                else:
                    if teacher is not None:
                        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                            latent = deploy(teacher(measurement), measurement, amplification).clamp(0, 1)
                    source, target = native_pair(noise, latent, amplification)
                    stage = "measurement-pair training" if correcting else "measurement-pair warm-up"
            elif correcting:
                source, target, diagnostics = synthesizer.make_corrected_pair(
                    measurement,
                    candidate,
                    noise_scale,
                )
                stage = "corrected-pair training"
            else:
                source, target, diagnostics = synthesizer.make_pair(measurement, candidate)
                stage = "latent-pair warm-up"
            if context.shape[1] > 1:
                source_context = context.clone()
                source_context[:, context.shape[1] // 2 : context.shape[1] // 2 + 1] = source
                source = source_context
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                prediction = model(source)
                # Conditional-mean correction uses squared error. Latent-target warm-up uses absolute error.
                if native_risk:
                    probe = source + epsilon * noise
                    residual = deploy(prediction, source, amplification) - source
                    probe_residual = deploy(model(probe), probe, amplification) - probe
                    loss = risk_difference(residual, probe_residual, torch.zeros_like(source),
                                           noise, epsilon).mean() / amplification**2
                else:
                    loss = F.mse_loss(prediction, target) if (correcting or native_training) else F.l1_loss(prediction, target)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if native_training:
                update_ema(model, ema, min(ema_decay, (iteration - 1) / (iteration + ema_warmup_offset)))
            else:
                with torch.no_grad():
                    source_state = model.state_dict()
                    for name, value in ema.state_dict().items():
                        if torch.is_floating_point(value):
                            value.mul_(ema_decay).add_(source_state[name].detach(), alpha=1.0 - ema_decay)
                        else:
                            value.copy_(source_state[name])
            running_loss += float(loss.detach())

            if iteration == 1 or iteration % log_interval == 0:
                divisor = 1 if iteration == 1 else log_interval
                logger.info(
                    "Step %d/%d, phase=%s, loss=%.6f, target noise RMS=%.5f, time=%.3f seconds/step",
                    iteration,
                    iterations,
                    stage,
                    running_loss / divisor,
                    diagnostics["target_noise_rms"],
                    (time.perf_counter() - last_time) / divisor,
                )
                running_loss = 0.0
                last_time = time.perf_counter()

            if iteration % save_interval == 0 or iteration == iterations or (native_training and iteration == warmup_iterations):
                synchronize(device)
                training_seconds = time.perf_counter() - training_started
                checkpoint = {
                    "iteration": iteration,
                    "seed": seed,
                    "config": config,
                    "resolved_config": resolved,
                    "params": model.state_dict(),
                    "params_ema": ema.state_dict(),
                    "model_config": model.config,
                    "stage": "formal" if correcting else "warmup",
                    "calibration": calibration.__dict__,
                    "calibration_identity": calibration_identity,
                    "synthesis_config": synthesis_config,
                    "training_objective": objective,
                    "requested_training_objective": "auto" if is_auto(requested_objective) else objective,
                    "noise_scale": noise_scale,
                    "resolved_synthesis_config": {
                        "empirical_fraction": synthesizer.empirical_fraction,
                        "low_frequency_fraction": synthesizer.low_frequency_fraction,
                        "noise_gain": synthesizer.noise_gain,
                        "latent_variance_gain": synthesizer.latent_variance_gain,
                        "latent_window_size": synthesizer.latent_window_size,
                    },
                    "inference_config": {
                        "mode": MODE_CORRECTED if correcting or native_training else MODE_DIRECT,
                        "samples": int(train_config["inference_samples"]),
                        "correction_strength": correction_strength,
                    },
                    "dataset_identity": dataset_identity,
                    "complexity": phase_profiles.get("formal" if correcting else "warmup", complexity),
                    "phase_profiles": phase_profiles,
                    "runtime_profile": {
                        "noise_estimation_seconds": noise_estimation_seconds,
                        "noise_estimation_performed": noise_estimation_performed,
                        "model_training_seconds": training_seconds,
                    },
                }
                numbered = models_dir / f"BAND_2d_{iteration:06d}.pth"
                atomic_torch_save(checkpoint, numbered)
                atomic_torch_save(checkpoint, models_dir / "BAND_2d.pth")
                logger.info("Saved checkpoint to %s", numbered)

    synchronize(device)
    training_seconds = time.perf_counter() - training_started
    runtime_profile = {
        "noise_estimation_seconds": noise_estimation_seconds,
        "noise_estimation_performed": noise_estimation_performed,
        "model_training_seconds": training_seconds,
        "iterations": iterations,
        "images": len(paths),
        "complexity": checkpoint["complexity"],
        "phase_profiles": phase_profiles,
    }
    save_json(runtime_profile, output / "runtime_profile.json")
    logger.info("Model training took %.3f seconds", training_seconds)
    logger.info("Saved runtime statistics to %s", output / "runtime_profile.json")
    return models_dir / "BAND_2d.pth"
