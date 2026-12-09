"""Final evidence audit: model/output/decision/metric bindings, complete matrix and sync hashes."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from obc_lt.common import file_hash,save_json
from obc_lt.models.training import validate_output
from obc_lt.decision.rules import class_prototypes,nearest_mean,select_tau
from obc_lt.evaluation.metrics import classification_metrics


def same_metrics(stored,actual):
    for key in ['balanced_accuracy','accuracy','macro_f1']:
        if not np.isclose(stored[key],actual[key],rtol=0,atol=1e-12): raise ValueError('Metric mismatch '+key)
    if stored['covered_classes']!=actual['covered_classes'] or stored['num_images']!=actual['num_images']: raise ValueError('Metric support mismatch')
    for key in ['per_class_recall','per_class_support']:
        np.testing.assert_allclose(stored[key],actual[key],rtol=0,atol=1e-12)
    for group in ['head','medium','tail']:
        if stored['groups'][group]!=actual['groups'][group]: raise ValueError('Group metric mismatch '+group)


def audit(protocol_path,manifest_path,out_path):
    protocol=json.loads(Path(protocol_path).read_text());manifest=json.loads(Path(manifest_path).read_text())
    expected={(s,t) for s in (42,43,44) for t in (0,1,2)}
    tasks=manifest['tasks']
    if len(tasks)!=9 or {(t['split_seed'],t['train_seed']) for t in tasks}!=expected: raise ValueError('Audit requires all 9 formal tasks')
    if manifest['protocol_hash']!=protocol['protocol_hash'] or protocol['version']!='obc-main-v2': raise ValueError('Protocol mismatch')
    from obc_lt.queue import snapshot
    hashes,code_hash=snapshot()
    if hashes!=protocol['source_hashes'] or code_hash!=protocol['code_sha256']: raise ValueError('Frozen source snapshot mismatch')
    for path,digest in protocol['metadata_hashes'].items():
        if file_hash(path)!=digest: raise ValueError('Frozen metadata changed: '+path)
    root=Path(protocol_path).parent
    if file_hash(root/'source_snapshot.tar.gz')!=protocol['source_archive_sha256']: raise ValueError('Source archive mismatch')
    if file_hash('data/cache/torch/hub/checkpoints/resnet18-f37072fd.pth')!=protocol['weight_sha256']: raise ValueError('ImageNet weight changed')
    findings=[];allhashes={}
    for task in tasks:
        run=Path(task['run']);s=task['split_seed'];t=task['train_seed']
        cfg=yaml.safe_load((run/'config.yaml').read_text());env=json.loads((run/'env.json').read_text())
        if cfg!=protocol['config'] or env['protocol_hash']!=protocol['protocol_hash'] or env['source_hashes']!=hashes: raise ValueError('Run protocol/code mismatch '+str(run))
        if (env['split_seed'],env['train_seed'])!=(s,t) or env['status']!='completed' or not env['test_exported']: raise ValueError('Incomplete run '+str(run))
        if env['gpu']!='Tesla T4' or env['precision']!='FP32' or not env['classifier_updated']: raise ValueError('Unexpected hardware or no classifier update')
        split_path=Path('data/meta/splits/split_s{}/split.csv'.format(s))
        if file_hash(split_path)!=protocol['split_hashes'][str(s)]: raise ValueError('Split mismatch')
        frame=pd.read_csv(split_path,dtype={'class_id':str})
        if frame.label.nunique()!=1466 or frame.groupby('dup_group').split.nunique().max()!=1: raise ValueError('Class count or duplicate leakage')
        groups=json.loads((split_path.parent/'groups.json').read_text())
        counts=frame[frame.split=='train'].groupby('label').size()
        derived={'tail':counts[counts<=20].index.tolist(),'medium':counts[(counts>20)&(counts<80)].index.tolist(),'head':counts[counts>=80].index.tolist()}
        if any(sorted(groups[g])!=sorted(derived[g]) for g in derived): raise ValueError('Head/medium/tail not based on frozen train counts')
        logs=pd.read_csv(run/'train_log.csv')
        if logs.epoch.tolist()!=list(range(1,cfg['epochs']+1)) or not np.isfinite(logs[['train_loss','val_balanced_accuracy']]).all().all(): raise ValueError('Incomplete/nonfinite epoch history')
        best=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
        selected_epoch=int(logs.loc[logs.val_balanced_accuracy.idxmax(),'epoch'])
        if best['epoch']!=selected_epoch or best['num_classes']!=1466 or best['split_sha256']!=file_hash(split_path): raise ValueError('Wrong best checkpoint')
        class_ids=frame.groupby('label').class_id.first().astype(str).to_dict()
        if best['class_ids']!=class_ids or best['image_size']!=cfg['image_size'] or best['architecture']!='resnet18': raise ValueError('Checkpoint mapping/preprocessing mismatch')
        checkpoint_selection=json.loads((run/'selection.json').read_text())
        if checkpoint_selection['selected_epoch']!=selected_epoch or checkpoint_selection['test_used_for_selection']: raise ValueError('Checkpoint selection record mismatch')
        last=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
        if last['epoch']!=cfg['epochs'] or len(last['logs'])!=cfg['epochs'] or 'optimizer' not in last: raise ValueError('Missing recoverable final epoch')
        del best,last
        values={};output_hashes={}
        for name in ['train','val','test']:
            path=run/'outputs'/(name+'.npz')
            with np.load(path,allow_pickle=False) as f: values[name]={k:f[k] for k in f.files}
            validate_output(values[name],frame,name,1466)
            output_hashes[name]=file_hash(path)
            check=env['output_validation'][name]
            if check['sha256']!=output_hashes[name] or not check['restore_match']: raise ValueError('Export restore evidence mismatch')
            if check['zero_features']!=int((np.linalg.norm(values[name]['features'],axis=1)==0).sum()): raise ValueError('Zero-feature count mismatch')
        frozen=json.loads((run/'decision_selection.json').read_text())
        binding={'protocol_hash':protocol['protocol_hash'],'output_hashes':output_hashes,'model_sha256':file_hash(run/'best.pt')}
        if frozen['binding']!=binding or frozen['selection_split']!='val' or frozen['test_used_for_selection']: raise ValueError('Decision selection binding mismatch')
        prior=np.bincount(values['train']['labels'],minlength=1466);prior=prior/prior.sum()
        tau,search=select_tau(values['val']['logits'],values['val']['labels'],prior,protocol['tau_grid'])
        if tau!=frozen['tau'] or search!=frozen['search']: raise ValueError('Frozen tau does not match validation search')
        proto=class_prototypes(values['train']['features'],values['train']['labels'],1466)
        ncm,_=nearest_mean(values['test']['features'],proto)
        predictions={'raw':values['test']['logits'].argmax(1),'prior':(values['test']['logits']-tau*np.log(prior)).argmax(1),'ncm':ncm.argmax(1)}
        table=pd.read_csv(run/'predictions.csv',dtype={'class_id':str,'predicted_class_id':str})
        metrics=json.loads((run/'metrics.json').read_text())
        marker=json.loads((run/'EVAL_COMPLETE.json').read_text())
        if marker['metrics_sha256']!=file_hash(run/'metrics.json') or marker['predictions_sha256']!=file_hash(run/'predictions.csv'): raise ValueError('Evaluation completion hash mismatch')
        if set(metrics['methods'])!={'raw','prior','ncm'}: raise ValueError('Missing decision method')
        for method,pred in predictions.items():
            q=table[table.method==method]
            if q.path.tolist()!=values['test']['paths'].tolist() or not np.array_equal(q.predicted_label,pred): raise ValueError('Saved predictions disagree with frozen math')
            actual=classification_metrics(values['test']['labels'],pred,1466,groups)
            if actual['covered_classes']!=1466: raise ValueError('Test missing class')
            same_metrics(metrics['methods'][method],actual)
        files=[p for p in run.rglob('*') if p.is_file() and not p.name.endswith('.tmp') and not p.name.startswith('.')]
        allhashes.update({str(p):file_hash(p) for p in files})
        findings.append({'run':str(run),'epochs':len(logs),'selected_epoch':selected_epoch,'N':len(values['test']['labels']),'methods_verified':3,'tau':tau})
        del values,ncm,proto
    for s in (42,43,44):
        run=Path('experiments/runs/baseline_final_s{}'.format(s))
        m=json.loads((run/'metrics.json').read_text());frozen=json.loads((run/'decision_selection.json').read_text())
        marker=json.loads((run/'EVAL_COMPLETE.json').read_text())
        if m['protocol_hash']!=protocol['protocol_hash'] or set(m['methods'])!={'hog'}: raise ValueError('Traditional reference missing/mixed protocol')
        if file_hash(run/'baseline.joblib')!=frozen['model_sha256']: raise ValueError('Traditional model changed')
        if m['baseline_protocol_hash']!=frozen['baseline_protocol_hash'] or m['task_key']!=[frozen['baseline_protocol_hash'],s,0]: raise ValueError('Traditional task identity mismatch')
        if marker['metrics_sha256']!=file_hash(run/'metrics.json') or marker['predictions_sha256']!=file_hash(run/'predictions.csv'): raise ValueError('Traditional result hash mismatch')
        selection=json.loads((run/'selection.json').read_text())
        best=sorted(selection['search'],key=lambda x:(-x['balanced_accuracy'],x['pca_dimensions'],x['k']))[0]
        if selection['selected']!=best: raise ValueError('Traditional validation selection mismatch')
        if not json.loads((run/'validation_replay.json').read_text())['exact_predictions_match']: raise ValueError('Traditional validation replay failed')
        frame=pd.read_csv('data/meta/splits/split_s{}/split.csv'.format(s),dtype={'class_id':str});test=frame[frame.split=='test']
        groups=json.loads(Path('data/meta/splits/split_s{}/groups.json'.format(s)).read_text())
        table=pd.read_csv(run/'predictions.csv')
        if table.path.tolist()!=test.path.tolist() or not np.array_equal(table.label,test.label): raise ValueError('Traditional test path/label mismatch')
        same_metrics(m['methods']['hog'],classification_metrics(table.label.to_numpy(),table.predicted_label.to_numpy(),1466,groups))
        allhashes.update({str(p):file_hash(p) for p in run.rglob('*') if p.is_file() and not p.name.endswith('.tmp') and not p.name.startswith('.')})
        findings.append({'run':str(run),'N':len(test),'traditional_reference_verified':True})
    extra_files=[Path(protocol_path),Path(manifest_path),root/'source_snapshot.tar.gz',root/'formal.yaml',root/'pip-freeze.txt']
    result_root=Path('experiments/results/main_v2')
    extra_files.extend(p for p in result_root.rglob('*') if p.is_file() and not p.name.startswith('.') and not p.name.endswith('.tmp'))
    review_source=Path('report/experiment_analysis_notes.md')
    if review_source.exists(): extra_files.append(review_source)
    for p in extra_files:
        if p.exists(): allhashes[str(p)]=file_hash(p)
    result={'status':'models_outputs_decisions_metrics_verified','protocol_hash':protocol['protocol_hash'],'formal_runs':9,'traditional_runs':3,'findings':findings,
            'artifact_sha256':allhashes,'visual_and_analysis_review':'separate manual requirement','local_sync':'compare all artifact_sha256 on destination'}
    save_json(out_path,result)
    return result
