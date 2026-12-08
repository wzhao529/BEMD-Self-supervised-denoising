"""Record the configuration, data, and runtime environment of a run."""
from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import sys
from pathlib import Path

import torch
import yaml

from .io_utils import save_json


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def environment_info():
    versions = {}
    for name in ('torch', 'numpy', 'scipy', 'Pillow', 'PyYAML'):
        versions[name] = importlib.metadata.version(name)
    return {
        'python': sys.version, 'platform': platform.platform(), 'packages': versions,
        'torch_cuda': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
        'cudnn': torch.backends.cudnn.version(),
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
    }


def record_training(output, config, resolved, identity):
    output = Path(output)
    (output / 'config.original.yaml').write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding='utf-8'
    )
    (output / 'config.resolved.yaml').write_text(
        yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True), encoding='utf-8'
    )
    save_json(identity, output / 'dataset_manifest.json')
    save_json(environment_info(), output / 'environment.json')

