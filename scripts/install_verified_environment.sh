#!/usr/bin/env bash
set -euo pipefail
cd /opt/obc-lt
export PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple
export PIP_DEFAULT_TIMEOUT=90
export PIP_NO_CACHE_DIR=1
test -f /opt/obc-wheels/VERIFIED
/opt/obc-venv/bin/pip install --no-deps /opt/obc-wheels/*.whl
/opt/obc-venv/bin/pip install filelock 'typing-extensions>=4.10' 'sympy>=1.13.3' networkx jinja2 fsspec numpy==1.26.4 pandas==2.3.3 scikit-learn==1.6.1 scikit-image==0.24.0 Pillow==11.3.0 imagehash==4.3.2 PyYAML==6.0.3 matplotlib==3.9.4 tqdm==4.70.1 pytest==8.4.2
/opt/obc-venv/bin/pip check
/opt/obc-venv/bin/python - <<'PY'
import torch,torchvision
assert torch.cuda.is_available()
x=torch.randn(16,32,device='cuda');m=torch.nn.Linear(32,4).cuda();o=torch.optim.AdamW(m.parameters())
before=m.weight.detach().clone();loss=m(x).square().mean();loss.backward();o.step();torch.cuda.synchronize()
assert torch.isfinite(loss) and not torch.equal(before,m.weight)
print('CUDA_FORWARD_BACKWARD_UPDATE_OK',torch.__version__,torchvision.__version__,torch.cuda.get_device_name(0),float(loss),flush=True)
PY
touch /opt/obc-cuda-install.SUCCESS
