"""V1--V5 extended15 probe only; main frozen7 tau remains unchanged."""
import argparse
from obc_lt.analysis.prior_sensitivity import run, assert_no_label_input

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',default='.')
    p.add_argument('--output',default='experiments/results/prior_sensitivity')
    p.add_argument('--seed',type=int,default=1234)
    a=p.parse_args()
    run(a.root,a.output,a.seed)

assert_no_label_input()
