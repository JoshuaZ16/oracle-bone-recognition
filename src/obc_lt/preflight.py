"""Preflight checks before starting a paid GPU pilot."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from obc_lt.common import file_hash,load_config,save_json,environment
from obc_lt.data.dataset import CharacterDataset,make_loader
from obc_lt.data.splits import validate_splits
from obc_lt.models.resnet import ResNetClassifier


def preflight(config_path,split_seed,output,require_cuda=False):
    cfg=load_config(config_path)
    split=Path(cfg['split_template'].format(split_seed=split_seed))
    frame=pd.read_csv(split,dtype={'class_id':str})
    validate_splits(frame)
    summary=json.loads((split.parent/'summary.json').read_text())
    manifest=split.parent.parent.parent/'manifest.csv'
    if file_hash(manifest)!=summary['manifest_sha256']: raise ValueError('Manifest changed since split generation')
    if require_cuda and not torch.cuda.is_available(): raise RuntimeError('CUDA not available')
    missing=[p for p in frame.path if not (Path(cfg['raw_dir'])/p).is_file()]
    if missing: raise FileNotFoundError('{} missing image files'.format(len(missing)))
    train=CharacterDataset(cfg['raw_dir'],split,'train',cfg['image_size'])
    x,_,paths=next(iter(make_loader(train,2,split_seed)))
    device='cuda' if require_cuda else 'cpu'
    torch.set_num_threads(cfg.get('cpu_threads',4))
    # Preflight shape check does not require pretrained weights or model fitting.
    model=ResNetClassifier(frame.label.nunique(),cfg['architecture'],pretrained=False).to(device).eval()
    with torch.inference_mode(): z,f=model(x.to(device))
    result=environment()
    result.update(status='passed',config=config_path,split_seed=split_seed,split_sha256=file_hash(split),
        images=len(frame),classes=int(frame.label.nunique()),missing_paths=0,logits_shape=list(z.shape),features_shape=list(f.shape),
        cuda_available=torch.cuda.is_available(),gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        test_predictions_computed=False,sample_paths=list(paths))
    save_json(output,result)
    return result
