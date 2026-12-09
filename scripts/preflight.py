import argparse
from obc_lt.preflight import preflight
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--config',default='experiments/configs/resnet18_pilot.yaml'); p.add_argument('--split-seed',type=int,default=42)
    p.add_argument('--output',default='experiments/preflight_local.json'); p.add_argument('--require-cuda',action='store_true')
    a=p.parse_args(); print(preflight(a.config,a.split_seed,a.output,a.require_cuda))
