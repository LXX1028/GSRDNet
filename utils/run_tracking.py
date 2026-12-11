"""Small reproducibility records; never changes model or RNG state."""
import hashlib
import json
import math
import platform
import shutil
import sys
from pathlib import Path

import numpy as np
import torch


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def write_json(path, value):
    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.generic):
            return clean(x.item())
        if isinstance(x, float) and not math.isfinite(x):
            return None
        return x
    Path(path).write_text(json.dumps(clean(value), indent=2, allow_nan=False) + '\n', encoding='utf-8')


def source_identity(root):
    """Hash release sources without traversing data or experiment outputs."""
    root = Path(root)
    files = list(root.glob('*.py'))
    for name in ['models', 'losses', 'datasets', 'utils', 'tests']:
        files.extend((root / name).rglob('*.py'))
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(files)}


def freeze_run_state(root, output_dir, config_path, checkpoint_path=None, manifest_path=None,
                     experiment_name="run", method_name="GSRD-Net", command=None, extra_metadata=None):
    """Record the configuration and environment without consuming training RNG."""
    output = Path(output_dir)
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = Path(root) / config_path
    shutil.copyfile(config_path, output / "config_snapshot.yaml")
    metadata = dict(method=method_name, experiment=experiment_name, command=command,
                    python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                    configuration=str(config_path), configuration_sha256=sha256_file(config_path),
                    source_sha256=source_identity(root), settings=extra_metadata or {})
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (output / "command.txt").write_text((command or " ".join(sys.argv)) + "\n", encoding="utf-8")
