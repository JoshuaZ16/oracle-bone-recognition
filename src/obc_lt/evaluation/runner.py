"""Offline evaluation: validation decisions persist before loading any test outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from obc_lt.common import file_hash, save_json
from obc_lt.models.training import validate_output
from obc_lt.decision.rules import class_prototypes, nearest_mean, select_tau, prior_correct, topk
from obc_lt.evaluation.metrics import classification_metrics


def write_results(out, scores, y, paths, split_path, metadata):
    out=Path(out)
    frame=pd.read_csv(split_path,dtype={'class_id':str})
    test=frame[frame.split=='test']
    if test.path.tolist()!=list(paths) or not np.array_equal(test.label,y): raise ValueError('Test alignment failed')
    nclasses=frame.label.nunique()
    if len(np.unique(y))!=nclasses: raise ValueError('Missing test class')
    groups=json.loads((Path(split_path).parent/'groups.json').read_text())
    classes=frame.groupby('label').class_id.first().to_dict()
    train=frame[frame.split=='train']
    counts=train.groupby('label').size(); ngroups=train.groupby('label').dup_group.nunique()
    groupmap={int(c):g for g in ('head','medium','tail') for c in groups[g]}
    manifest=pd.read_csv('data/meta/manifest.csv',dtype={'class_id':str}).set_index('path')
    allmetrics={}; predictions=[]; perclass=[]
    for method,score in scores.items():
        if score.shape!=(len(y),nclasses) or not np.isfinite(score).all(): raise ValueError('Invalid scores')
        top=topk(score); pred=top[:,0]
        m=classification_metrics(y,pred,nclasses,groups)
        if m['covered_classes']!=nclasses: raise ValueError('Missing class')
        allmetrics[method]=m
        for i,path in enumerate(paths):
            c=int(y[i]); pc=int(pred[i])
            predictions.append(dict(path=path,method=method,label=c,class_id=classes[c],predicted_label=pc,predicted_class_id=classes[pc],
                                    correct=bool(c==pc),top5_labels=json.dumps(top[i].tolist()),top5_scores=json.dumps(score[i,top[i]].tolist()),
                                    group=groupmap[c],dup_group=str(test.iloc[i].dup_group),source=str(manifest.loc[path,'source']),
                                    **{k:metadata[k] for k in ('run_id','split_seed','train_seed')}))
        for c in range(nclasses):
            support=int((y==c).sum()); tp=int(((y==c)&(pred==c)).sum())
            char=str(manifest.loc[train[train.label==c].iloc[0].path,'char'])
            perclass.append(dict(method=method,label=c,class_id=classes[c],char=char,train_images=int(counts[c]),train_groups=int(ngroups[c]),
                                 group=groupmap[c],test_support=support,TP=tp,FN=support-tp,recall=tp/support,**metadata))
    pd.DataFrame(predictions).to_csv(out/'predictions.csv',index=False)
    pd.DataFrame(perclass).to_csv(out/'per_class_metrics.csv',index=False)
    result=dict(metadata,methods=allmetrics,num_classes=nclasses,test_N=len(y),test_evaluated=True)
    save_json(out/'metrics.json',result)
    save_json(out/'EVAL_COMPLETE.json',{'metrics_sha256':file_hash(out/'metrics.json'),'predictions_sha256':file_hash(out/'predictions.csv')})
    return result


def evaluate(run,protocol_path,fixture=False):
    run=Path(run); protocol=json.loads(Path(protocol_path).read_text())
    env=json.loads((run/'env.json').read_text())
    split=env['split_seed']; seed=env['train_seed']
    expected_purpose='local_integration_fixture_only' if fixture else 'formal'
    if [split,seed] not in protocol['matrix'] or env['purpose']!=expected_purpose: raise ValueError('Not authorized matrix run')
    import yaml
    cfg=yaml.safe_load((run/'config.yaml').read_text())
    split_path=Path(cfg['split_template'].format(split_seed=split))
    if file_hash(split_path)!=protocol['split_hashes'][str(split)]: raise ValueError('Split hash changed')
    frame=pd.read_csv(split_path,dtype={'class_id':str}); C=frame.label.nunique()
    if not fixture and C!=1466: raise ValueError('Formal C must be 1466')
    hashes={k:file_hash(run/'outputs'/(k+'.npz')) for k in ('train','val','test')}
    binding=dict(protocol_hash=protocol['protocol_hash'],output_hashes=hashes,model_sha256=file_hash(run/'best.pt'))
    if (run/'EVAL_COMPLETE.json').exists():
        prior=json.loads((run/'decision_selection.json').read_text())
        if prior['binding']!=binding: raise ValueError('Completed evaluation inputs changed')
        return
    data={}
    for name in ('train','val'):
        with np.load(run/'outputs'/(name+'.npz'),allow_pickle=False) as f: data[name]={k:f[k] for k in f.files}
        validate_output(data[name],frame,name,C)
    train=data['train']; val=data['val']
    counts=np.bincount(train['labels'],minlength=C); prior=counts/counts.sum()
    proto=class_prototypes(train['features'],train['labels'],C)
    selection_path=run/'decision_selection.json'
    if selection_path.exists():
        selection=json.loads(selection_path.read_text())
        if selection['binding']!=binding: raise ValueError('Frozen decision input mismatch')
        tau=selection['tau']
    else:
        tau,search=select_tau(val['logits'],val['labels'],prior,protocol['tau_grid'])
        selection=dict(binding=binding,tau=tau,search=search,selection_split='val',test_used_for_selection=False,
                       prototype=protocol['prototype'],train_zero_features=int((np.linalg.norm(train['features'],axis=1)==0).sum()),
                       zero_prototypes=int((np.linalg.norm(proto,axis=1)==0).sum()))
        save_json(selection_path,selection)
    # Selection has been frozen on disk. Test arrays are opened only here.
    with np.load(run/'outputs/test.npz',allow_pickle=False) as f: test={k:f[k] for k in f.files}
    validate_output(test,frame,'test',C)
    corrected,_=prior_correct(test['logits'],prior,tau)
    ncm,_=nearest_mean(test['features'],proto)
    scores={'raw':test['logits'],'prior':corrected,'ncm':ncm}
    write_results(run,scores,test['labels'],test['paths'],split_path,
                  dict(run_id=run.name,split_seed=split,train_seed=seed,protocol_hash=protocol['protocol_hash'],tau=tau,
                       decision_selection='decision_selection.json'))
