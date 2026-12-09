"""Run provenance and portable project I/O."""
import hashlib
import importlib.metadata
import json
import platform
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import yaml


def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    temp=Path(str(path)+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    os.replace(temp,path)


def load_config(path):
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def environment():
    versions = {}
    for name in ['torch', 'torchvision', 'numpy', 'scikit-learn', 'scikit-image', 'Pillow', 'PyYAML']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {'python': sys.version, 'platform': platform.platform(), 'packages': versions,
            'command': sys.argv, 'started_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}


def start_run(config_path, split_seed, train_seed, run_dir=None):
    cfg = load_config(config_path)
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d-%H%M%S')
    name = '{}_{}_s{}_t{}'.format(stamp, Path(config_path).stem, split_seed, train_seed)
    out = Path(run_dir or Path('experiments/runs') / name)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'config.yaml').write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=True), encoding='utf-8')
    env = environment()
    env.update(split_seed=split_seed, train_seed=train_seed, status='running')
    save_json(out / 'env.json', env)
    return cfg, out, env


def finish_run(out, env, error=None):
    env.update(ended_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), status='failed' if error else 'completed')
    save_json(Path(out) / 'env.json', env)
    if error:
        (Path(out) / 'FAILED.md').write_text(str(error) + '\n', encoding='utf-8')
