"""One final traditional reference per split, with validation-frozen PCA and k."""
import json
import hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import joblib
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits
from obc_lt.common import file_hash, save_json
from obc_lt.baselines.hog_pca import run_baseline, hog_image
from obc_lt.evaluation.runner import write_results
from obc_lt.evaluation.metrics import classification_metrics
from obc_lt.decision.stable_knn import stable_neighbor_indices,uniform_vote_scores,NEIGHBOR_RULE
from obc_lt.decision import stable_knn


def baseline_protocol_identity(cfg):
    basis={'version':'obc-main-v2','hog':cfg['hog'],'PCA':sorted(cfg['pca_dimensions']),'k':sorted(cfg['k_candidates']),
           'pca_seed':0,'pca_whiten':False,'selection':'val BA; ties smaller PCA then k','neighbor_rule':NEIGHBOR_RULE,
           'source_hashes':{'fit':file_hash(Path(__file__).with_name('hog_pca.py')),'decision':file_hash(stable_knn.__file__),'final':file_hash(__file__)}}
    return hashlib.sha256(json.dumps(basis,sort_keys=True).encode()).hexdigest()


def baseline_final(split,protocol_path,fixture=False):
    protocol=json.loads(Path(protocol_path).read_text())
    out=Path('experiments/runs/baseline_final_s{}'.format(split))
    if (out/'EVAL_COMPLETE.json').exists():
        frozen=json.loads((out/'decision_selection.json').read_text())
        complete=json.loads((out/'EVAL_COMPLETE.json').read_text())
        if frozen['protocol_hash']!=protocol['protocol_hash'] or frozen['model_sha256']!=file_hash(out/'baseline.joblib'): raise ValueError('Completed baseline binding changed')
        if complete['metrics_sha256']!=file_hash(out/'metrics.json') or complete['predictions_sha256']!=file_hash(out/'predictions.csv'): raise ValueError('Completed baseline results changed')
        return
    cfgpath=Path('experiments/overnight/baseline_final.yaml')
    cfg=yaml.safe_load(Path('experiments/configs/baseline_hog.yaml').read_text())
    cfg['purpose']='fixture_traditional' if fixture else 'formal_traditional'; cfgpath.write_text(yaml.safe_dump(cfg))
    if sorted(cfg['pca_dimensions'])!=protocol['baseline']['PCA'] or sorted(cfg['k_candidates'])!=protocol['baseline']['k']: raise ValueError('Baseline search protocol changed')
    if not (out/'baseline.joblib').exists() or not (out/'selection.json').exists():
        if out.exists():
            import time
            out.rename(out.with_name(out.name+'_interrupted_'+str(int(time.time()))))
        run_baseline(cfgpath,split,0,out)
    selection=json.loads((out/'selection.json').read_text())
    artifact=joblib.load(out/'baseline.joblib')
    split_path=Path(cfg['split_template'].format(split_seed=split))
    if file_hash(split_path)!=protocol['split_hashes'][str(split)]: raise ValueError('Baseline split mismatch')
    # Hash the complete train-fitted predictor and persist selection before reading test images.
    baseline_hash=baseline_protocol_identity(cfg)
    binding={'protocol_hash':protocol['protocol_hash'],'baseline_protocol_hash':baseline_hash,'task_key':[baseline_hash,split,0],'model_sha256':file_hash(out/'baseline.joblib'),'selection':selection,'split_sha256':file_hash(split_path)}
    if (out/'decision_selection.json').exists():
        if json.loads((out/'decision_selection.json').read_text())!=binding: raise ValueError('Frozen baseline decision inputs changed')
    else: save_json(out/'decision_selection.json',binding)
    frame=pd.read_csv(split_path,dtype={'class_id':str}); C=frame.label.nunique()
    if not fixture and C!=1466: raise ValueError('Formal baseline C must be 1466')
    env=json.loads((out/'env.json').read_text())
    if env['split_sha256']!=binding['split_sha256'] or env['split_seed']!=split or env['train_seed']!=0: raise ValueError('Baseline fitting provenance mismatch')
    trainrows=frame[frame.split=='train']
    if not np.array_equal(artifact['train_labels'],trainrows.label.to_numpy()): raise ValueError('Baseline neighbor labels/order mismatch')
    if artifact.get('neighbor_rule')!=NEIGHBOR_RULE or selection.get('neighbor_rule')!=NEIGHBOR_RULE: raise ValueError('Legacy unstable-neighbor predictor requires validation refit')
    if artifact['train_paths'].tolist()!=trainrows.path.tolist(): raise ValueError('Baseline neighbor paths/order mismatch')
    h=artifact['hog']; pca=artifact['pca']
    if h!=cfg['hog']: raise ValueError('Baseline HOG config changed')
    # Recheck selected validation predictions with exactly the same inference pipeline as test.
    vals=np.load(out/'outputs/val.npz',allow_pickle=False)
    def infer(features):
        indices=stable_neighbor_indices(artifact['train_features'],artifact['train_labels'],features,artifact['k'],artifact['train_paths'])
        return uniform_vote_scores(artifact['train_labels'][indices],artifact['k'],C)
    valrows=frame[frame.split=='val']
    if vals['paths'].tolist()!=valrows.path.tolist() or not np.array_equal(vals['labels'],valrows.label.to_numpy()): raise ValueError('Frozen validation paths or labels changed')
    valargs=((Path(cfg['raw_dir'])/p,h['image_size'],h['orientations'],h['pixels_per_cell'],h['cells_per_block']) for p in valrows.path)
    with ThreadPoolExecutor(max_workers=cfg.get('workers',4)) as pool: valx=np.stack(list(pool.map(hog_image,valargs)))
    with threadpool_limits(limits=cfg.get('blas_threads',4)): replay=infer(pca.transform(valx)).argmax(axis=1)
    if not np.array_equal(replay,vals['predictions']): raise ValueError('Frozen predictor does not reproduce validation predictions')
    save_json(out/'validation_replay.json',{'exact_predictions_match':True,'N':len(replay),'predictor_sha256':binding['model_sha256']})
    tests=frame[frame.split=='test']
    args=((Path(cfg['raw_dir'])/p,h['image_size'],h['orientations'],h['pixels_per_cell'],h['cells_per_block']) for p in tests.path)
    with ThreadPoolExecutor(max_workers=cfg.get('workers',4)) as pool: x=np.stack(list(pool.map(hog_image,args)))
    with threadpool_limits(limits=cfg.get('blas_threads',4)):
        z=pca.transform(x); scores=infer(z)
    np.savez_compressed(out/'outputs/test.npz',labels=tests.label.to_numpy(),paths=tests.path.to_numpy().astype(str),scores=scores,predictions=scores.argmax(1))
    save_json(out/'pca_diagnostics.json',{'explained_variance_ratio':pca.explained_variance_ratio_.tolist(),'train_projection':'fit(train); transform(train)','val_never_merged':True})
    write_results(out,{'hog':scores},tests.label.to_numpy(),tests.path.tolist(),split_path,
                  dict(run_id=out.name,split_seed=split,train_seed=0,protocol_hash=protocol['protocol_hash'],baseline_protocol_hash=baseline_hash,task_key=[baseline_hash,split,0],pca=selection['selected']['pca_dimensions'],k=artifact['k']))
