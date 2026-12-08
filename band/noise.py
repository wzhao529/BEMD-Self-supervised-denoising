"""Mode decomposition, noise calibration, and training pair synthesis."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from numbers import Integral, Real
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter, sobel, uniform_filter

from .io_utils import evenly_spaced, read_gray, save_json
from .settings import CONFIG_CORRECTED, defaults_section, is_auto, normalize_objective


SYNTHESIS_KEYS = {
    "noise_gain", "empirical_fraction", "low_frequency_fraction",
    "low_frequency_sigma", "carrier_clip", "latent_window_size", "latent_variance_gain",
}
ESTIMATOR_SYNTHESIS_KEYS = (
    "empirical_fraction", "low_frequency_fraction", "low_frequency_sigma", "carrier_clip",
)


@lru_cache(maxsize=32)
def _axial_root(depth: int, rho: float) -> torch.Tensor:
    """Compute the symmetric square root of a stationary first-order correlation matrix."""
    if not np.isfinite(rho) or abs(rho) >= 1:
        raise ValueError("Axial correlation must be finite and strictly between -1 and 1")
    offsets = np.arange(depth)
    covariance = rho ** np.abs(offsets[:, None] - offsets[None, :])
    values, vectors = np.linalg.eigh(covariance)
    return torch.from_numpy((vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T)


def validate_synthesis_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Fill in missing synthesis settings and validate their values."""
    unknown = settings.keys() - SYNTHESIS_KEYS
    if unknown:
        raise ValueError(f"Unknown noise synthesis settings: {sorted(unknown)}")
    values = settings.copy()
    missing = SYNTHESIS_KEYS - values.keys()
    if missing:
        defaults = defaults_section("library_synthesis")
        values.update({key: defaults[key] for key in missing})
    automatic = {"noise_gain", "latent_variance_gain", "empirical_fraction", "low_frequency_fraction"}
    for key, value in values.items():
        if key in automatic and is_auto(value):
            values[key] = "auto"
            continue
        if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
            expected = "a finite number or 'auto'" if key in automatic else "a finite number"
            raise ValueError(f"Noise synthesis setting {key} must be {expected}")
        if key == "latent_window_size":
            if not isinstance(value, Integral) or value < 3 or value % 2 == 0:
                raise ValueError("The latent window size must be an odd integer of at least 3")
            values[key] = int(value)
        else:
            if value < 0 or (key in {"low_frequency_sigma", "carrier_clip"} and value == 0):
                raise ValueError(f"Invalid value for noise synthesis setting {key}: {value}")
            values[key] = float(value)
    fractions = [values[key] for key in ("empirical_fraction", "low_frequency_fraction")]
    if any(isinstance(value, float) and value >= 1.0 for value in fractions):
        raise ValueError("Each noise synthesis fraction must be less than 1")
    if all(isinstance(value, float) for value in fractions) and sum(fractions) >= 1.0:
        raise ValueError("The empirical and low-frequency noise fractions must sum to less than 1")
    return values


@dataclass
class NoiseCalibration:
    variance_slope: float
    variance_intercept: float
    correlation_kernel: list[list[float]]
    latent_sigma: float = 1.15
    structure_percentile: float = 35.0
    source_images: int = 0
    fit_samples: int = 0
    fit_r2: float = 0.0
    representative_signal: float = 0.25
    signal_dependent_fraction: float = 0.0
    gaussian_fraction: float = 1.0
    axial_correlation: float = 0.0
    recommended_correction_strength: float = 0.20
    recommended_empirical_fraction: float = 0.25
    recommended_low_frequency_fraction: float = 0.05
    recommended_noise_gain: float = 1.25
    recommended_latent_variance_gain: float = 1.25
    recommended_latent_window_size: int = 5
    recommended_training_objective: str = CONFIG_CORRECTED
    method: str = "band_single_v1"

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> "NoiseCalibration":
        allowed = set(cls.__dataclass_fields__)
        fields = {key: value for key, value in values.items() if key in allowed}
        if "recommended_training_objective" in fields:
            fields["recommended_training_objective"] = normalize_objective(fields["recommended_training_objective"])
        return cls(**fields)

    @classmethod
    def load(cls, path: str | Path) -> "NoiseCalibration":
        import json

        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def save(self, path: str | Path) -> None:
        save_json(asdict(self), path)


def _decompose_modes_full(
    image: np.ndarray,
    siftings: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the latent image, noise carrier, and unattenuated two-mode residual."""

    image = np.asarray(image, dtype=np.float32)
    current = image.copy()
    for size in (3, 5):
        mode = current.copy()
        for _ in range(siftings):
            upper = maximum_filter(mode, size=size, mode="reflect")
            lower = minimum_filter(mode, size=size, mode="reflect")
            mode = mode - 0.5 * (upper + lower)
        current = current - mode
    raw_candidate = image - current
    smooth = gaussian_filter(image, 1.15, mode="reflect")
    gradient = np.hypot(sobel(smooth, axis=0), sobel(smooth, axis=1))
    object_mask = smooth > 0.01
    threshold = (
        np.percentile(gradient[object_mask], 35.0)
        if object_mask.any()
        else np.percentile(gradient, 35.0)
    )
    structure_weight = np.clip(gradient / max(float(threshold) * 2.5, 1e-6), 0.0, 1.0)
    candidate = 0.55 * raw_candidate + 0.45 * (image - smooth)
    latent = image - (1.0 - structure_weight) * candidate
    return (
        np.clip(latent, 0.0, 1.0),
        candidate.astype(np.float32),
        raw_candidate.astype(np.float32),
    )


def decompose_modes(image: np.ndarray, siftings: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Approximate two high-frequency empirical modes of a two-dimensional signal."""

    latent, candidate, _ = _decompose_modes_full(image, siftings)
    return latent, candidate


def _flat_region_samples(
    latent: np.ndarray,
    candidate: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    local_mean = uniform_filter(latent, size=9, mode="reflect")
    residual_mean = uniform_filter(candidate, size=9, mode="reflect")
    local_variance = np.maximum(
        uniform_filter(candidate * candidate, size=9, mode="reflect") - residual_mean * residual_mean,
        0.0,
    )
    gradient = np.hypot(sobel(latent, axis=0), sobel(latent, axis=1))
    support = latent > 0.01
    threshold = np.percentile(gradient[support], 35.0) if support.any() else np.percentile(gradient, 35.0)
    flat = support & (gradient <= threshold)
    sampling_grid = np.zeros_like(flat)
    sampling_grid[4::8, 4::8] = True
    selected = flat & sampling_grid
    return local_mean[selected], local_variance[selected], flat


def _fit_signal_variance(
    means: np.ndarray,
    variances: np.ndarray,
    bins: int = 32,
) -> tuple[float, float, float, int]:
    valid = np.isfinite(means) & np.isfinite(variances) & (means >= 0.0) & (variances >= 0.0)
    means, variances = means[valid], variances[valid]
    if len(means) < 32:
        raise RuntimeError("Too few flat regions are available for noise calibration")
    edges = np.quantile(means, np.linspace(0.0, 1.0, bins + 1))
    x_values, y_values, weights = [], [], []
    for lower, upper in zip(edges[:-1], edges[1:]):
        selected = (means >= lower) & (means <= upper)
        if selected.sum() < 8:
            continue
        x_values.append(float(np.median(means[selected])))
        y_values.append(float(np.median(variances[selected])))
        weights.append(float(np.sqrt(selected.sum())))
    x = np.asarray(x_values)
    y = np.asarray(y_values)
    weight = np.asarray(weights)
    design = np.column_stack((x, np.ones_like(x))) * weight[:, None]
    target = y * weight
    candidates = []
    unconstrained, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    if np.all(unconstrained >= 0.0):
        candidates.append(unconstrained)
    candidates.append(
        np.array(
            [max(float(np.dot(design[:, 0], target) / max(np.dot(design[:, 0], design[:, 0]), 1e-12)), 0.0), 0.0]
        )
    )
    candidates.append(
        np.array(
            [0.0, max(float(np.dot(design[:, 1], target) / max(np.dot(design[:, 1], design[:, 1]), 1e-12)), 0.0)]
        )
    )
    solution = min(candidates, key=lambda value: float(np.sum((design @ value - target) ** 2)))
    prediction = solution[0] * x + solution[1]
    denominator = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum((y - prediction) ** 2)) / denominator if denominator > 0.0 else 0.0
    return float(solution[0]), float(solution[1]), r2, len(means)


def _estimate_correlation_kernel(
    candidates: list[np.ndarray],
    images: list[np.ndarray],
    masks: list[np.ndarray],
    slope: float,
    intercept: float,
    size: int = 9,
) -> np.ndarray:
    spectrum_sum = None
    spectrum_count = 0
    for residual, image, mask in zip(candidates, images, masks):
        sigma = np.sqrt(np.maximum(slope * image + intercept, 1e-10))
        standardized = residual / sigma
        standardized = standardized * gaussian_filter(mask.astype(np.float32), 2.0)
        standardized -= standardized.mean()
        spectrum = np.abs(np.fft.fft2(standardized)) ** 2
        spectrum = spectrum / max(float(spectrum.mean()), 1e-12)
        spectrum_sum = spectrum if spectrum_sum is None else spectrum_sum + spectrum
        spectrum_count += 1
    if not spectrum_count:
        raise ValueError("No residuals are available for correlation estimation")
    mean_spectrum = gaussian_filter(spectrum_sum / spectrum_count, 1.0, mode="wrap")
    impulse = np.fft.fftshift(np.fft.ifft2(np.sqrt(np.maximum(mean_spectrum, 1e-8))).real)
    center_y, center_x = np.array(impulse.shape) // 2
    radius = size // 2
    kernel = impulse[
        center_y - radius : center_y + radius + 1,
        center_x - radius : center_x + radius + 1,
    ]
    identity = np.zeros_like(kernel)
    identity[radius, radius] = 1.0
    kernel = 0.75 * kernel + 0.25 * identity
    return (kernel / max(float(np.sqrt(np.sum(kernel * kernel))), 1e-12)).astype(np.float32)


def calibrate_noise(paths: list[Path], max_images: int | None = None) -> NoiseCalibration:
    if max_images is None:
        max_images = int(defaults_section("calibration")["standalone_max_images"])
    selected = evenly_spaced(paths, max_images)
    means_all, variances_all = [], []
    candidates, latents, masks = [], [], []
    carrier_gain_ratios = []
    for path in selected:
        image = read_gray(path)
        latent, candidate, raw_candidate = _decompose_modes_full(image)
        means, variances, flat = _flat_region_samples(latent, candidate)
        means_all.append(means)
        variances_all.append(variances)
        candidates.append(candidate)
        latents.append(latent)
        masks.append(flat)
        centered_candidate = candidate[flat] - float(candidate[flat].mean())
        centered_raw = raw_candidate[flat] - float(raw_candidate[flat].mean())
        carrier_energy = float(np.mean(centered_candidate * centered_candidate))
        raw_energy = float(np.mean(centered_raw * centered_raw))
        if carrier_energy > 1e-12 and raw_energy > 0.0:
            carrier_gain_ratios.append(float(np.sqrt(raw_energy / carrier_energy)))
    all_variances = np.concatenate(variances_all)
    slope, intercept, r2, sample_count = _fit_signal_variance(
        np.concatenate(means_all),
        all_variances,
    )
    intercept = max(intercept, float(np.median(all_variances)) * 0.05, 1e-8)
    kernel = _estimate_correlation_kernel(candidates, latents, masks, slope, intercept)
    representative_signal = max(float(np.median(np.concatenate(means_all))), 1e-3)
    # The carrier blends two high-frequency empirical modes. Shrink an unreliable
    # signal-dependent slope toward the additive model while preserving total
    # variance at the representative signal intensity.
    total_variance = slope * representative_signal + intercept
    slope = slope * float(np.clip(r2, 0.0, 1.0))
    intercept = max(total_variance - slope * representative_signal, 1e-8)
    signal_variance = slope * representative_signal
    signal_fraction = signal_variance / max(signal_variance + intercept, 1e-12)
    gaussian_fraction = float(np.clip(1.0 - signal_fraction, 0.0, 1.0))
    # Bound the correction using the estimated fraction of additive noise.
    correction_strength = float(np.clip(gaussian_fraction, 0.20, 0.80))

    axial_values = []
    for first, second, first_mask, second_mask in zip(
        candidates[:-1], candidates[1:], masks[:-1], masks[1:]
    ):
        valid = first_mask & second_mask
        if valid.sum() < 256:
            continue
        a = first[valid].astype(np.float64)
        b = second[valid].astype(np.float64)
        a -= a.mean()
        b -= b.mean()
        denominator = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
        if denominator > 0.0:
            axial_values.append(float(np.dot(a, b) / denominator))
    axial_correlation = float(np.clip(np.median(axial_values), 0.0, 0.8)) if axial_values else 0.0
    carrier_noise_gain = float(np.clip(np.median(carrier_gain_ratios), 1.0, 1.5)) if carrier_gain_ratios else 1.0
    return NoiseCalibration(
        variance_slope=slope,
        variance_intercept=intercept,
        correlation_kernel=kernel.tolist(),
        source_images=len(selected),
        fit_samples=sample_count,
        fit_r2=r2,
        representative_signal=representative_signal,
        signal_dependent_fraction=float(signal_fraction),
        gaussian_fraction=gaussian_fraction,
        axial_correlation=axial_correlation,
        recommended_correction_strength=correction_strength,
        recommended_empirical_fraction=0.25,
        recommended_low_frequency_fraction=0.05,
        recommended_noise_gain=carrier_noise_gain,
        recommended_latent_variance_gain=carrier_noise_gain * carrier_noise_gain,
        method="band_single_v1",
    )


def _filter_reflect(image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    radius_y, radius_x = kernel.shape[-2] // 2, kernel.shape[-1] // 2
    return F.conv2d(F.pad(image, (radius_x, radius_x, radius_y, radius_y), mode="reflect"), kernel)


def _gaussian_kernel(size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coordinates = torch.arange(size, device=device, dtype=dtype) - size // 2
    kernel = torch.exp(-(coordinates * coordinates) / (2.0 * sigma * sigma))
    kernel /= kernel.sum()
    return torch.outer(kernel, kernel).view(1, 1, size, size)


class BANDPairSynthesizer:
    """Synthesize training pairs with a calibrated noise model."""

    def __init__(
        self,
        calibration: NoiseCalibration,
        device: torch.device,
        noise_gain: float | str | None = None,
        empirical_fraction: float | str | None = None,
        low_frequency_fraction: float | str | None = None,
        low_frequency_sigma: float | None = None,
        carrier_clip: float | None = None,
        latent_window_size: int | None = None,
        latent_variance_gain: float | str | None = None,
    ):
        overrides = {
            "noise_gain": noise_gain, "latent_variance_gain": latent_variance_gain,
            "empirical_fraction": empirical_fraction, "low_frequency_fraction": low_frequency_fraction,
            "low_frequency_sigma": low_frequency_sigma, "carrier_clip": carrier_clip,
            "latent_window_size": latent_window_size,
        }
        settings = validate_synthesis_settings({key: value for key, value in overrides.items() if value is not None})
        settings = validate_synthesis_settings({
            key: getattr(calibration, f"recommended_{key}") if is_auto(value) else value
            for key, value in settings.items()
        })
        self.calibration = calibration
        self.device = device
        self.noise_gain = settings["noise_gain"]
        self.empirical_fraction = settings["empirical_fraction"]
        self.low_frequency_fraction = settings["low_frequency_fraction"]
        self.parametric_fraction = 1.0 - self.empirical_fraction - self.low_frequency_fraction
        self.low_frequency_sigma = settings["low_frequency_sigma"]
        self.carrier_clip = settings["carrier_clip"]
        self.latent_window_size = settings["latent_window_size"]
        self.latent_variance_gain = settings["latent_variance_gain"]
        kernel = torch.tensor(calibration.correlation_kernel, dtype=torch.float32, device=device)
        self.correlation_kernel = kernel.view(1, 1, *kernel.shape)

    @staticmethod
    def _standardize(field: torch.Tensor) -> torch.Tensor:
        field = field - field.mean(dim=(-2, -1), keepdim=True)
        rms = torch.sqrt(torch.mean(field * field, dim=(-2, -1), keepdim=True) + 1e-8)
        return field / rms

    @staticmethod
    def _shuffle_carrier(field: torch.Tensor) -> torch.Tensor:
        batch = field.shape[0]
        if batch > 1:
            shift = int(torch.randint(1, batch, (), device=field.device).item())
            field = torch.roll(field, shifts=shift, dims=0)
        transformed = []
        height, width = field.shape[-2:]
        for sample in field:
            sample = torch.rot90(
                sample,
                int(torch.randint(0, 4, (), device=field.device).item()),
                dims=(-2, -1),
            )
            if bool(torch.randint(0, 2, (), device=field.device).item()):
                sample = torch.flip(sample, dims=(-1,))
            if bool(torch.randint(0, 2, (), device=field.device).item()):
                sample = torch.flip(sample, dims=(-2,))
            offset_y = int(torch.randint(0, height, (), device=field.device).item())
            offset_x = int(torch.randint(0, width, (), device=field.device).item())
            transformed.append(torch.roll(sample, shifts=(offset_y, offset_x), dims=(-2, -1)))
        return torch.stack(transformed, dim=0)

    def latent_and_sigma(self, measurement: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        uniform = torch.full(
            (1, 1, self.latent_window_size, self.latent_window_size),
            1.0 / (self.latent_window_size * self.latent_window_size),
            device=measurement.device,
            dtype=measurement.dtype,
        )
        local_mean = _filter_reflect(measurement, uniform)
        local_variance = torch.clamp(
            _filter_reflect(measurement * measurement, uniform) - local_mean * local_mean,
            min=0.0,
        )
        noise_variance = self.latent_variance_gain * (
            self.calibration.variance_slope * local_mean + self.calibration.variance_intercept
        )
        shrinkage = torch.clamp(local_variance - noise_variance, min=0.0) / (local_variance + 1e-8)
        latent = (local_mean + shrinkage * (measurement - local_mean)).clamp(0.0, 1.0)
        sigma = torch.sqrt(
            torch.clamp(
                self.calibration.variance_slope * latent + self.calibration.variance_intercept,
                min=1e-10,
            )
        )
        return latent, sigma

    @torch.no_grad()
    def sample_noise(
        self,
        measurement: torch.Tensor,
        noise_candidate: torch.Tensor,
        gain: float = 1.0,
        *, volume_depth: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample calibrated zero-mean noise and return the latent image and standard deviation."""

        latent, sigma = self.latent_and_sigma(measurement)
        empirical = self._shuffle_carrier(noise_candidate / sigma.clamp_min(1e-5))
        empirical = self._standardize(torch.clamp(empirical, -self.carrier_clip, self.carrier_clip))
        parametric = self._standardize(
            _filter_reflect(torch.randn_like(measurement), self.correlation_kernel.to(measurement.dtype))
        )
        low_size = max(7, int(round(self.low_frequency_sigma * 6.0)) | 1)
        low_kernel = _gaussian_kernel(
            low_size,
            self.low_frequency_sigma,
            measurement.device,
            measurement.dtype,
        )
        low_frequency = self._standardize(_filter_reflect(torch.randn_like(measurement), low_kernel))
        noise = (
            self.parametric_fraction**0.5 * parametric
            + self.empirical_fraction**0.5 * empirical
            + self.low_frequency_fraction**0.5 * low_frequency
        )
        noise = self._standardize(noise)
        if volume_depth < 1 or noise.shape[0] % volume_depth:
            raise ValueError("The flattened batch size must be a multiple of the volume depth")
        rho = self.calibration.axial_correlation
        if volume_depth > 1 and rho != 0.0:
            # Sample each volume independently in batch, depth, channel, height, width order.
            field = noise.reshape(-1, volume_depth, noise[0].numel())
            root = _axial_root(volume_depth, float(rho)).to(noise)
            noise = self._standardize((root @ field).reshape_as(noise))
        support = torch.sigmoid((latent - 0.004) / 0.002)
        scaled_noise = support * (self.noise_gain * float(gain)) * sigma * noise
        return scaled_noise, latent, sigma

    @torch.no_grad()
    def make_pair(
        self,
        measurement: torch.Tensor,
        noise_candidate: torch.Tensor,
        *, volume_depth: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        scaled_noise, latent, _ = self.sample_noise(measurement, noise_candidate, volume_depth=volume_depth)
        target = (latent + scaled_noise).clamp(-0.05, 1.05)
        diagnostics = {
            "target_noise_rms": float(torch.sqrt(torch.mean((target - latent) ** 2)).item()),
            "latent_shift_rms": float(torch.sqrt(torch.mean((measurement - latent) ** 2)).item()),
        }
        return measurement, target, diagnostics

    @torch.no_grad()
    def make_corrected_pair(
        self,
        measurement: torch.Tensor,
        noise_candidate: torch.Tensor,
        noise_scale: float,
        *, volume_depth: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Add synthetic noise to the measurement and use the original measurement as the target."""

        if noise_scale <= 0.0:
            raise ValueError("The noise scale must be greater than zero")
        added_noise, latent, _ = self.sample_noise(
            measurement, noise_candidate, gain=float(noise_scale), volume_depth=volume_depth
        )
        source = (measurement + added_noise).clamp(-0.05, 1.05)
        diagnostics = {
            "target_noise_rms": float(torch.sqrt(torch.mean(added_noise**2)).item()),
            "latent_shift_rms": float(torch.sqrt(torch.mean((measurement - latent) ** 2)).item()),
        }
        return source, measurement, diagnostics
