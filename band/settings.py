"""Load runtime settings and normalize legacy configuration and checkpoint fields."""

from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

import yaml


CONFIG_CORRECTED = "corrected_pairs"
CONFIG_LATENT = "latent_pairs"
MODE_CORRECTED = "linear_correction"
MODE_DIRECT = "direct"


def default_config_path(*, use_working_directory=True):
    package_config = Path(__file__).resolve().with_name("config.yaml")
    source_root = package_config.parent.parent
    if (source_root / "pyproject.toml").is_file():
        return source_root / "config.yaml"
    if package_config.is_file():
        return package_config
    current_config = Path("config.yaml").resolve()
    if use_working_directory and current_config.is_file():
        return current_config
    target_config = source_root / "share" / "band" / "config.yaml"
    if target_config.is_file():
        return target_config
    try:
        files = distribution("BAND").files or ()
    except PackageNotFoundError:
        return current_config
    for file in files:
        if file.parts[-3:] == ("share", "band", "config.yaml"):
            path = file.locate().resolve()
            if path.is_file():
                return path
    return current_config


def _read_yaml(path):
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"The top level of the configuration must be a mapping: {path}")
    return config


def _matching_legacy_field(mapping, suffix):
    fields = [key for key in mapping if isinstance(key, str) and key.endswith(suffix)]
    return fields[0] if len(fields) == 1 else None


def _migrate_field(mapping, key, legacy_suffix):
    old_key = _matching_legacy_field(mapping, legacy_suffix)
    if old_key is not None and old_key != key:
        old_value = mapping.pop(old_key)
        mapping.setdefault(key, old_value)


def _merge(base, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path):
    """Read the selected configuration and fill missing values from the project defaults."""
    selected = Path(path).expanduser().resolve()
    defaults = default_config_path(use_working_directory=False)
    config = _read_yaml(selected)
    train = config.get("train")
    if isinstance(train, dict):
        _migrate_field(train, "noise_scale", "_alpha")
        _migrate_field(train, "risk_epsilon", "_epsilon")
        if "objective" in train and not is_auto(train["objective"]):
            train["objective"] = normalize_objective(train["objective"])
    if selected != defaults and defaults.is_file():
        return _merge(_read_yaml(defaults), config)
    return config


def defaults_section(section):
    """Return the default settings for direct calls to a module."""
    return _read_yaml(default_config_path(use_working_directory=False))[section]


def is_auto(value):
    # These escaped aliases are for files written by the previous localized release.
    return isinstance(value, str) and value.lower() in {"auto", "\u81ea\u52a8"}


def normalize_calibration_mode(value):
    if value in ("single", "\u5355\u5377"):
        return "single"
    raise ValueError(f"Calibration requires a single volume. Unsupported mode: {value!r}")


def normalize_axial_noise_model(value):
    if value in ("calibrated_ar1", "\u4e00\u9636\u8f74\u5411\u76f8\u5173"):
        return "calibrated_ar1"
    if value in ("slice_independent", "\u5404\u5207\u7247\u72ec\u7acb"):
        return "slice_independent"
    raise ValueError(f"Unknown axial noise model: {value!r}")


def normalize_objective(value):
    if value in (CONFIG_LATENT, "latent_pair", "\u6f5c\u53d8\u91cf\u914d\u5bf9"):
        return CONFIG_LATENT
    if value in (CONFIG_CORRECTED, "\u566a\u58f0\u6821\u6b63\u914d\u5bf9") or (
        isinstance(value, str) and value.endswith("2noise")
    ):
        return CONFIG_CORRECTED
    raise ValueError(f"Unknown training objective: {value!r}")


def uses_correction(inference_config):
    mode = inference_config.get("mode")
    return mode in (MODE_CORRECTED, "\u7ebf\u6027\u6821\u6b63") or (
        isinstance(mode, str) and mode.endswith("2noise_single")
    )


def checkpoint_noise_scale(checkpoint, default=None):
    if "noise_scale" in checkpoint:
        return float(checkpoint["noise_scale"])
    old_key = _matching_legacy_field(checkpoint, "_alpha")
    if old_key is not None:
        return float(checkpoint[old_key])
    if default is not None:
        return float(default)
    raise ValueError("The checkpoint is missing its noise scale")
