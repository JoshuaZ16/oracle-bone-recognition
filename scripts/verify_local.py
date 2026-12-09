"""Read-only integration verification; writes traceable evidence, no test tuning."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from obc_lt.common import save_json,file_hash
from obc_lt.data.splits import validate_splits
from obc_lt.data.dataset import CharacterDataset,make_loader
from obc_lt.models.resnet import restore_checkpoint
from obc_lt.models.training import export_outputs
from obc_lt.decision.rules import prior_correct,class_prototypes,nearest_mean,select_tau


def main():
    evidence={'splits':{},'test_research_predictions':False}
    base=Path('data/meta/splits')
    for seed in [42,43,44]:
        out=base/('split_s'+str(seed))
        frame=pd.read_csv(out/'split.csv',dtype={'class_id':str})
        validate_splits(frame)
        evidence['splits'][str(seed)]={'images':len(frame),'classes':int(frame.label.nunique()),'sha256':file_hash(out/'split.csv')}
    ref=Path('data/meta/repro_check/split_s42')
    for name in ['split.csv','groups.json','labels.json','train_counts.json','sources.csv','summary.json','summary.md','excluded.csv']:
        if (base/'split_s42'/name).read_bytes()!=(ref/name).read_bytes(): raise AssertionError('Non-reproducible: '+name)
    evidence['same_seed_byte_identical']=True
    run=sorted(Path('experiments/runs').glob('*resnet18_local_smoke*'))[-1]
    arrays={name:dict(np.load(run/'outputs'/('{}.npz'.format(name)),allow_pickle=False)) for name in ['train','val','test']}
    for name,data in arrays.items():
        assert np.isfinite(data['logits']).all() and np.isfinite(data['features']).all()
        assert len(data['paths'])==len(data['labels'])
    model,checkpoint=restore_checkpoint(run/'best.pt')
    dataset=CharacterDataset('data/raw/HUST-OBC','data/meta/smoke/split.csv','val',checkpoint['image_size'])
    torch.set_num_threads(4)
    restored=export_outputs(model,make_loader(dataset,6,0),'cpu')
    maxdiff=float(np.max(np.abs(restored['logits']-arrays['val']['logits'])))
    assert maxdiff<1e-6
    n=checkpoint['num_classes']; t=arrays['train']; v=arrays['val']
    counts=np.bincount(t['labels'],minlength=n); prior=counts/counts.sum()
    tau,search=select_tau(v['logits'],v['labels'],prior,[0,.25,.5,.75,1,1.5,2])
    scores,_=prior_correct(v['logits'],prior,tau)
    prototypes=class_prototypes(t['features'],t['labels'],n)
    nscores,_=nearest_mean(v['features'],prototypes)
    assert np.isfinite(scores).all() and np.isfinite(nscores).all()
    evidence['local_smoke']={'run':str(run),'source':'main training only','checkpoint_restore_max_abs_difference':maxdiff,
      'output_shapes':{name:{key:list(data[key].shape) for key in ['logits','features','labels','paths']} for name,data in arrays.items()},
      'cpu_decision_rules':'prior correction, validation tau search, cosine prototypes all executed; fixture only'}
    baseline=sorted(Path('experiments/runs').glob('*baseline*'))[-1]
    evidence['baseline_run']=str(baseline)
    evidence['baseline_test_evaluated']=json.loads((baseline/'metrics.json').read_text())['test_evaluated']
    assert not evidence['baseline_test_evaluated']
    save_json('docs/stages/evidence/local-verification.json',evidence)
    print(json.dumps(evidence,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
