import json
import numpy as np
import pandas as pd
import torch
import yaml
from obc_lt.models.training import train,validate_output
from obc_lt.common import load_config


def test_recovery_is_exact(tmp_path):
    cfg=load_config('experiments/configs/resnet18_local_smoke.yaml')
    cfg.update(epochs=2,pretrained=False)
    path=tmp_path/'fixture.yaml'; path.write_text(yaml.safe_dump(cfg))
    direct=tmp_path/'direct'; interrupted=tmp_path/'interrupted'
    train(path,42,7,direct)
    train(path,42,7,interrupted,stop_after_epoch=1)
    train(path,42,7,interrupted,resume=True)
    a=torch.load(direct/'last.pt',weights_only=False); b=torch.load(interrupted/'last.pt',weights_only=False)
    assert a['epoch']==b['epoch']==2
    assert all(torch.equal(a['state_dict'][k],b['state_dict'][k]) for k in a['state_dict'])
    assert pd.read_csv(interrupted/'train_log.csv').epoch.tolist()==[1,2]
    for split in ('train','val','test'):
        x=np.load(direct/'outputs'/(split+'.npz')); y=np.load(interrupted/'outputs'/(split+'.npz'))
        assert all(np.array_equal(x[k],y[k]) for k in x.files)


def test_resume_rebuilds_log_from_committed_checkpoint(tmp_path):
    cfg=load_config('experiments/configs/resnet18_local_smoke.yaml')
    cfg.update(epochs=2,pretrained=False)
    path=tmp_path/'fixture.yaml';path.write_text(yaml.safe_dump(cfg))
    run=tmp_path/'run'
    train(path,42,13,run,stop_after_epoch=2)
    # Simulate a crash after atomic last.pt commit but before the CSV replacement.
    log=pd.read_csv(run/'train_log.csv')
    log.iloc[:1].to_csv(run/'train_log.csv',index=False)
    train(path,42,13,run,resume=True)
    assert pd.read_csv(run/'train_log.csv').epoch.tolist()==[1,2]


def test_log_repair_does_not_change_training_math(tmp_path):
    import importlib.util
    spec=importlib.util.spec_from_file_location('pre_log_repair_training','docs/stages/evidence/code_versions/training-43a454c3.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    cfg=load_config('experiments/configs/resnet18_local_smoke.yaml');cfg.update(epochs=2,pretrained=False)
    config=tmp_path/'fixture.yaml';config.write_text(yaml.safe_dump(cfg))
    before=tmp_path/'before';after=tmp_path/'after'
    old.train(config,42,17,before);train(config,42,17,after)
    a=torch.load(before/'last.pt',weights_only=False);b=torch.load(after/'last.pt',weights_only=False)
    assert all(torch.equal(a['state_dict'][k],b['state_dict'][k]) for k in a['state_dict'])
    for split in ('train','val','test'):
        x=np.load(before/'outputs'/(split+'.npz'));y=np.load(after/'outputs'/(split+'.npz'))
        assert all(np.array_equal(x[k],y[k]) for k in x.files)
