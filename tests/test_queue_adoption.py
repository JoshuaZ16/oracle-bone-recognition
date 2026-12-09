import json
from pathlib import Path
import subprocess
import sys
import pytest
from obc_lt.queue import call_train


@pytest.mark.skipif(not Path('/proc/self/cmdline').exists(),reason='Linux process adoption check')
def test_scheduler_adopts_surviving_child(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    out=Path('experiments/runs/adoption_fixture');out.mkdir(parents=True)
    (out/'TRAIN_COMPLETE.json').write_text('{}')
    p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(.3)','scripts/train.py','--run-dir',str(out)])
    try:
        call_train('unused.yaml',out,42,0)
        events=[json.loads(s) for s in Path('experiments/overnight/events.jsonl').read_text().splitlines()]
        assert any(e['event']=='adopt_live_training' and e['child_pid']==p.pid for e in events)
        assert not any(e['event']=='start_training' for e in events)
    finally:p.wait(timeout=10)
