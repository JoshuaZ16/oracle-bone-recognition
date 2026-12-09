#!/usr/bin/env bash
set -euo pipefail
cd /opt/obc-lt
exec 8>/opt/obc-bootstrap.lock
flock -n 8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export TORCH_HOME="$PWD/data/cache/torch"
export PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple
export PIP_DEFAULT_TIMEOUT=90
export PIP_NO_CACHE_DIR=1
install_pid=$(cat /opt/obc-verified-install.pid)
while kill -0 "$install_pid" 2>/dev/null; do sleep 5; done
test -f /opt/obc-cuda-install.SUCCESS
/opt/obc-venv/bin/python -c 'import torch,torchvision; assert torch.cuda.is_available(); print(torch.__version__,torchvision.__version__,torch.cuda.get_device_name(0),flush=True)'
/opt/obc-venv/bin/pip install numpy==1.26.4 pandas==2.3.3 scikit-learn==1.6.1 scikit-image==0.24.0 Pillow==11.3.0 imagehash==4.3.2 PyYAML==6.0.3 matplotlib==3.9.4 tqdm==4.70.1 pytest==8.4.2
/opt/obc-venv/bin/pip install --no-deps -e .
/opt/obc-venv/bin/pip freeze > experiments/overnight/pip-freeze.txt
while [ ! -f experiments/DEPLOYMENT_READY ]; do sleep 5; done
/opt/obc-venv/bin/python - <<'PY'
import json
from obc_lt.common import file_hash
for path,digest in json.load(open('experiments/deployment_inputs.json')).items():
    assert file_hash(path)==digest,path
print('DEPLOYMENT_INPUT_HASHES_OK',flush=True)
PY
/opt/obc-venv/bin/python -I scripts/prepare_data.py
/opt/obc-venv/bin/python - <<'PY'
import hashlib,json
from pathlib import Path
import pandas as pd
from obc_lt.common import save_json
frame=pd.read_csv('data/meta/manifest.csv')
for r in frame.itertuples():
    p=Path('data/raw/HUST-OBC')/r.path
    assert hashlib.sha1(p.read_bytes()).hexdigest()==r.sha1,str(p)
save_json('experiments/overnight/data_verified.json',{'images_verified':len(frame),'all_sha1_match':True})
print('ALL_IMAGE_SHA1_OK',len(frame),flush=True)
PY
/opt/obc-venv/bin/python -I -m pytest tests -q
/opt/obc-venv/bin/python -I scripts/preflight.py --require-cuda --output experiments/preflight_gpu.json
exec /opt/obc-venv/bin/python -u -I scripts/run_queue.py
