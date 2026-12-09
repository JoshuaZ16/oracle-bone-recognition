import argparse
from obc_lt.baselines.hog_pca import run_baseline

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--split-seed',type=int,required=True)
    p.add_argument('--train-seed',type=int,default=0)
    p.add_argument('--run-dir')
    a=p.parse_args()
    run_baseline(a.config,a.split_seed,a.train_seed,a.run_dir)
