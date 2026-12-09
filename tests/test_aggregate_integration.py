import json
from pathlib import Path
import pandas as pd
import pytest
from obc_lt.evaluation.metrics import classification_metrics
from obc_lt.models.training import train
from obc_lt.common import file_hash,save_json
from obc_lt.evaluation.runner import evaluate
from obc_lt.evaluation.aggregate import aggregate


@pytest.mark.parametrize('all_correct',[False,True])
def test_fixture_end_to_end_aggregate(tmp_path,monkeypatch,all_correct):
    project=Path.cwd()
    base=tmp_path/'fixture'
    train('experiments/configs/resnet18_local_smoke.yaml',42,0,base)
    proto=tmp_path/'fixture_protocol.json'
    save_json(proto,{'matrix':[[42,0]],'split_hashes':{'42':file_hash('data/meta/smoke/split.csv')},'protocol_hash':'fixture_only',
                    'tau_grid':[0,.5,1],'prototype':'L2-mean-L2'})
    evaluate(base,proto,fixture=True)
    metadata=json.loads((base/'metrics.json').read_text())
    pred=pd.read_csv(base/'predictions.csv',dtype={'class_id':str,'predicted_class_id':str})
    pc=pd.read_csv(base/'per_class_metrics.csv',dtype={'class_id':str})
    if all_correct:
        pred['predicted_label']=pred.label;pred['predicted_class_id']=pred.class_id;pred['correct']=True
        pc['recall']=1.;pc['TP']=pc.test_support;pc['FN']=0
        for method in metadata['methods']:
            q=pred[pred.method==method]
            metadata['methods'][method]=classification_metrics(q.label.to_numpy(),q.label.to_numpy(),6,{'head':[],'medium':[],'tail':list(range(6))})
    (tmp_path/'data').symlink_to(project/'data',target_is_directory=True)
    tasks=[]
    for s in (42,43,44):
        for t in (0,1,2,'baseline'):
            name='baseline_final_s{}'.format(s) if t=='baseline' else 'main_v2_s{}_t{}'.format(s,t)
            run=tmp_path/'experiments/runs'/name;run.mkdir(parents=True)
            m=dict(metadata,split_seed=s,train_seed=0 if t=='baseline' else t,run_id=name)
            p=pred.copy();c=pc.copy()
            if t=='baseline':
                p=p[p.method=='raw'].copy();p['method']='hog';c=c[c.method=='raw'].copy();c['method']='hog';m['methods']={'hog':metadata['methods']['raw']}
            else:
                tasks.append(dict(split_seed=s,train_seed=t,run=str(run)))
                (run/'train_log.csv').write_text((base/'train_log.csv').read_text())
            for table in (p,c):
                table['run_id']=name;table['split_seed']=s;table['train_seed']=m['train_seed']
            p.to_csv(run/'predictions.csv',index=False);c.to_csv(run/'per_class_metrics.csv',index=False)
            save_json(run/'metrics.json',m);save_json(run/'EVAL_COMPLETE.json',{'fixture_only':True})
    manifest=tmp_path/'manifest.json';save_json(manifest,{'tasks':tasks,'protocol_hash':'fixture_only'})
    monkeypatch.chdir(tmp_path)
    fixture_splits=tmp_path/'fixture_splits'
    for seed in (42,43,44):
        target=fixture_splits/('split_s'+str(seed));target.mkdir(parents=True)
        (target/'split.csv').symlink_to(project/'data/meta/smoke/split.csv')
    if not all_correct:
        (tmp_path/'report').mkdir()
        (tmp_path/'report/experiment_analysis_notes.md').write_text('fixture review prose only; no scientific conclusions')
    aggregate(manifest,tmp_path/'results',context_split_root=fixture_splits)
    rows=pd.read_csv(tmp_path/'results/run_metrics.csv')
    assert len(rows)==30 and (rows.method=='hog').sum()==3
    assert len(list((tmp_path/'results').glob('*.png')))>=6
    context=pd.read_csv(tmp_path/'results/case_training_context.csv',dtype={'class_id':str})
    selected=pd.read_csv(tmp_path/'results/cases.csv')
    assert len(context)==4*len(selected)
    fixture=pd.read_csv(project/'data/meta/smoke/split.csv')
    assert set(context.reference_path).issubset(set(fixture[fixture.split=='train'].path))
    assert not set(context.reference_path).intersection(set(selected.path))
    assert (tmp_path/'results/analysis.md').is_file()
    text=(tmp_path/'results/analysis.md').read_text()
    assert ('fixture review prose only' in text)==(not all_correct)
    provenance=json.loads((tmp_path/'results/provenance.json').read_text())
    assert ('review_notes_source' in provenance)==(not all_correct)
    cases=pd.read_csv(tmp_path/'results/cases.csv')
    assert not cases.dup_group.duplicated().any()
    if all_correct: assert cases.empty
