"""Audit withdrawn obc-ext-v1 results using train/val only."""
import argparse
from obc_lt.analysis.result_audit import run_audit

if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='.')
    p.add_argument('--output',default='experiments/results/feature_analysis')
    p.add_argument('--seed',type=int,default=1234)
    a=p.parse_args()
    run_audit(a.root,a.output,a.seed)
