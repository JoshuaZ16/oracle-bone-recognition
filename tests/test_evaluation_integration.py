import json
import numpy as np
import pytest
from obc_lt.common import file_hash,save_json
from obc_lt.models.training import train,validate_output
from obc_lt.evaluation.runner import evaluate
import pandas as pd


def test_fixture_training_evaluation_and_input_binding(tmp_path):
    run=tmp_path/'run'
    train('experiments/configs/resnet18_local_smoke.yaml',42,0,run)
    protocol=tmp_path/'protocol.json'
    save_json(protocol,{'matrix':[[42,0]],'split_hashes':{'42':file_hash('data/meta/smoke/split.csv')},'protocol_hash':'fixture_train_only',
                        'tau_grid':[0,.25,.5,1,2],'prototype':'L2-mean-L2'})
    evaluate(run,protocol,fixture=True)
    metrics=json.loads((run/'metrics.json').read_text())
    assert set(metrics['methods'])=={'raw','prior','ncm'}
    assert metrics['num_classes']==6
    assert not json.loads((run/'decision_selection.json').read_text())['test_used_for_selection']
    before=file_hash(run/'metrics.json');evaluate(run,protocol,fixture=True)
    assert before==file_hash(run/'metrics.json')
    values=dict(np.load(run/'outputs/test.npz'))
    values['paths'][0]='wrong'
    np.savez_compressed(run/'outputs/test.npz',**values)
    with pytest.raises(ValueError,match='inputs changed'): evaluate(run,protocol,fixture=True)


def test_export_validation_rejects_bad_paths_and_nonfinite():
    frame=pd.DataFrame({'split':['val']*2,'label':[0,1],'path':['a','b']})
    v={'paths':np.array(['b','a']),'labels':np.array([0,1]),'logits':np.zeros((2,2)),'features':np.zeros((2,512))}
    with pytest.raises(ValueError,match='path'): validate_output(v,frame,'val',2)
    v['paths']=np.array(['a','b']);v['features'][0,0]=np.nan
    with pytest.raises(ValueError,match='Nonfinite'): validate_output(v,frame,'val',2)
    v['features'][0,0]=0;v['labels']=np.array([0,0]);frame['label']=[0,0]
    with pytest.raises(ValueError,match='Missing class'): validate_output(v,frame,'val',2)
