import copy
import pytest
from obc_lt.common import save_json
from obc_lt.evaluation.audit import audit,same_metrics
from obc_lt.evaluation.metrics import classification_metrics


def test_audit_rejects_incomplete_matrix(tmp_path):
    protocol=tmp_path/'protocol.json';manifest=tmp_path/'manifest.json'
    save_json(protocol,{'version':'obc-main-v2','protocol_hash':'fixture'})
    save_json(manifest,{'tasks':[{'split_seed':42,'train_seed':0}],'protocol_hash':'fixture'})
    with pytest.raises(ValueError,match='all 9'):audit(protocol,manifest,tmp_path/'audit.json')


def test_audit_detects_metric_support_and_group_tampering():
    actual=classification_metrics([0,0,1,2],[0,1,1,0],3,{'head':[0],'medium':[1],'tail':[2]})
    same_metrics(actual,actual)
    corrupted=copy.deepcopy(actual);corrupted['accuracy']=1
    with pytest.raises(ValueError,match='Metric mismatch'):same_metrics(corrupted,actual)
    corrupted=copy.deepcopy(actual);corrupted['groups']['tail']['num_images']=3
    with pytest.raises(ValueError,match='Group metric mismatch'):same_metrics(corrupted,actual)
