"""Offline train-only PCA/scatter entry point (validation evaluation)."""
import argparse
from obc_lt.analysis.features import analyze

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default='.')
    p.add_argument('--output', default='experiments/results/feature_analysis')
    p.add_argument('--seed', type=int, default=1234)
    args = p.parse_args()
    analyze(args.root, args.output, args.seed)
