import argparse
from obc_lt.baselines.final import baseline_final
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--split-seed',type=int,required=True); p.add_argument('--protocol',required=True)
    a=p.parse_args(); baseline_final(a.split_seed,a.protocol)
