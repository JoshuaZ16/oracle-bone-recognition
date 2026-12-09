import argparse
from obc_lt.models.training import train

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--split-seed',type=int,required=True)
    p.add_argument('--train-seed',type=int,required=True)
    p.add_argument('--run-dir')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--stop-after-epoch',type=int)
    a=p.parse_args()
    train(a.config,a.split_seed,a.train_seed,a.run_dir,a.resume,a.stop_after_epoch)
