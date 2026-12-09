"""Validation-only smoke selection; no test evaluation entry point."""
import argparse
from obc_lt.decision.binned_prior import run_val_only

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='experiments/runs/main_v2_s42_t0')
    parser.add_argument('--output', default='experiments/results/binned_prior_val_only.tmp.json')
    args = parser.parse_args()
    result = run_val_only(args.run, args.output)
    print({key: result[key] for key in ('tau', 'balanced_accuracy', 'rounds', 'converged', 'test_read')})
