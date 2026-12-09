"""Portable cloud handoff tar, with a per-file cryptographic inventory."""
import hashlib
import io
import json
import tarfile
from pathlib import Path
from obc_lt.common import file_hash,save_json


def build_package(project_root,output):
    root=Path(project_root).resolve(); output=Path(output).resolve()
    paths=[]
    selections=['src','scripts','tests','docs','experiments/configs','data/meta',
        'data/raw/HUST-OBC.zip','data/cache/torch/hub/checkpoints/resnet18-f37072fd.pth',
        'README.md','CLAUDE.md','项目总指南.md','选题与实验方案.md','pyproject.toml',
        'requirements.txt','requirements-local-lock.txt','requirements-gpu.txt',
        'data/README.md','data/CLAUDE.md','experiments/README.md','experiments/CLAUDE.md',
        'experiments/preflight_local.json']
    for name in selections:
        path=root/name
        if not path.exists(): raise FileNotFoundError(path)
        candidates=path.rglob('*') if path.is_dir() else [path]
        for p in candidates:
            if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts and 'repro_check' not in p.parts and p.suffix!='.pyc':
                paths.append(p)
    paths=sorted(set(paths))
    inventory={p.relative_to(root).as_posix():file_hash(p) for p in paths}
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists(): raise FileExistsError(output)
    prefix='obc-lt-gpu-ready'
    with tarfile.open(output,'w') as tar:
        for p in paths: tar.add(p,arcname=prefix+'/'+p.relative_to(root).as_posix(),recursive=False)
        payload=(json.dumps(inventory,ensure_ascii=False,sort_keys=True,indent=2)+'\n').encode()
        info=tarfile.TarInfo(prefix+'/MANIFEST-SHA256.json'); info.size=len(payload)
        tar.addfile(info,io.BytesIO(payload))
    checked=verify_package(output)
    result={'archive':output.name,'bytes':output.stat().st_size,'sha256':file_hash(output),'inventory_files':len(inventory),
            'all_members_verified':checked,'includes':'source, configs, records, metadata, original ZIP, pretrained weights; no virtualenv or trained research model'}
    save_json(output.with_suffix('.json'),result)
    return result


def verify_package(archive):
    prefix='obc-lt-gpu-ready/'
    with tarfile.open(archive,'r') as tar:
        inventory=json.load(tar.extractfile(prefix+'MANIFEST-SHA256.json'))
        for name,expected in inventory.items():
            h=hashlib.sha256()
            with tar.extractfile(prefix+name) as f:
                for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
            if h.hexdigest()!=expected: raise ValueError('Package checksum mismatch: '+name)
    return True
