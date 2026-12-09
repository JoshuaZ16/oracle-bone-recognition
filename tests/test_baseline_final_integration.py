import json
from pathlib import Path
import pytest
import yaml
from obc_lt.baselines.final import baseline_final
from obc_lt.common import file_hash,save_json


def test_traditional_fixture_final_and_freeze_guard(tmp_path,monkeypatch):
    project=Path.cwd()
    (tmp_path/'data').symlink_to(project/'data',target_is_directory=True)
    cfg=yaml.safe_load((project/'experiments/configs/baseline_hog.yaml').read_text())
    cfg.update(split_template='data/meta/smoke/split.csv',pca_dimensions=[2,4],k_candidates=[1,3],cache_dir=str(tmp_path/'cache'))
    configs=tmp_path/'experiments/configs';configs.mkdir(parents=True)
    (configs/'baseline_hog.yaml').write_text(yaml.safe_dump(cfg))
    (tmp_path/'experiments/overnight').mkdir()
    protocol=tmp_path/'fixture_protocol.json'
    save_json(protocol,{'protocol_hash':'fixture_baseline','split_hashes':{'42':file_hash(project/'data/meta/smoke/split.csv')},'baseline':{'PCA':[2,4],'k':[1,3]}})
    monkeypatch.chdir(tmp_path)
    baseline_final(42,protocol,fixture=True)
    run=tmp_path/'experiments/runs/baseline_final_s42'
    result=json.loads((run/'metrics.json').read_text())
    assert result['num_classes']==6 and set(result['methods'])=={'hog'}
    assert json.loads((run/'validation_replay.json').read_text())['exact_predictions_match']
    digest=file_hash(run/'metrics.json');baseline_final(42,protocol,fixture=True)
    assert digest==file_hash(run/'metrics.json')
    with open(run/'baseline.joblib','ab') as f:f.write(b'fixture_changed')
    with pytest.raises(ValueError,match='binding changed'):baseline_final(42,protocol,fixture=True)
