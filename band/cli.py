"""Run training or inference using the project configuration."""

import argparse
from pathlib import Path

import torch

from .settings import default_config_path, load_config


def _add_volume_arguments(parser):
    parser.add_argument("--config", type=Path, help="Configuration file. Defaults to the project's config.yaml.")
    parser.add_argument("--input", type=Path, help="Override the configured input directory")
    parser.add_argument("--output", type=Path, help="Override the configured output directory")
    parser.add_argument("--device", choices=("cuda", "cpu"), help="Override the configured device")


def _add_train_arguments(parser):
    _add_volume_arguments(parser)
    parser.add_argument("--init-model", type=Path, help="Override the configured 2D initialization checkpoint")


def _add_predict_arguments(parser):
    _add_volume_arguments(parser)
    parser.add_argument("--model", type=Path, help="Override the configured inference checkpoint")


def _resolve_path(cli_path, config_path, base):
    if cli_path is not None:
        return cli_path.expanduser().resolve()
    if config_path is not None:
        return (base / Path(config_path).expanduser()).resolve()
    return None


def _volume_paths(parser, args, paths, base):
    source = _resolve_path(args.input, paths["input"], base)
    output = _resolve_path(args.output, paths["output"], base)
    if source is None or not source.is_dir():
        parser.error(f"Input directory does not exist: {source}")
    if output is None:
        parser.error("Set an output directory in the configuration")
    if output == source or source in output.parents or output in source.parents:
        parser.error("The input and output directories must be separate and must not contain one another")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("Use a new or empty output directory")
    return source, output


def _existing_file(parser, path, label):
    if path is None or not path.is_file():
        parser.error(f"{label} file does not exist: {path}")
    return path


def _read_runtime(parser, args):
    path = (args.config or default_config_path()).expanduser().resolve()
    config = load_config(_existing_file(parser, path, "Configuration"))
    device = args.device or str(config["device"])
    if device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Set device to cpu in the configuration or use --device cpu.")
    threads = config["cpu_threads"]
    if type(threads) is not int or threads < 1:
        parser.error("The CPU thread count must be a positive integer")
    torch.set_num_threads(threads)
    return path, config, device


def _run_train(parser, args):
    config_path, config, device = _read_runtime(parser, args)
    paths = config["paths"]["train"]
    source, output = _volume_paths(parser, args, paths, config_path.parent)
    init_model = _resolve_path(args.init_model, paths["init_model"], config_path.parent)
    if init_model is not None:
        _existing_file(parser, init_model, "2D initialization checkpoint")

    from .train import train_model
    from .train3d import train_volume_model

    spatial = train_model(
        source, output / "stage1_2d", config_path, device_override=device, init_model=init_model
    )
    final = train_volume_model(source, output / "stage2_3d", config_path, spatial, device_override=device)
    print(f"Final checkpoint: {final}")


def _run_predict(parser, args):
    config_path, config, device = _read_runtime(parser, args)
    paths = config["paths"]["test"]
    source, output = _volume_paths(parser, args, paths, config_path.parent)
    model = _existing_file(parser, _resolve_path(args.model, paths["model"], config_path.parent), "Inference checkpoint")

    from .predict import predict

    predict(source, model, output, torch.device(device))


def train_main(argv=None):
    parser = argparse.ArgumentParser(description="Train the model on an ordered slice stack")
    _add_train_arguments(parser)
    _run_train(parser, parser.parse_args(argv))


def predict_main(argv=None):
    parser = argparse.ArgumentParser(description="Denoise an ordered slice stack with a trained checkpoint")
    _add_predict_arguments(parser)
    _run_predict(parser, parser.parse_args(argv))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="band", description=__doc__)
    commands = parser.add_subparsers(required=True)
    train = commands.add_parser("train", help="Train the model on an ordered slice stack")
    _add_train_arguments(train)
    train.set_defaults(run=_run_train)
    infer = commands.add_parser("predict", help="Denoise an ordered slice stack with a trained checkpoint")
    _add_predict_arguments(infer)
    infer.set_defaults(run=_run_predict)
    args = parser.parse_args(argv)
    args.run(parser, args)


if __name__ == "__main__":
    main()
