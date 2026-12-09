import argparse
from obc_lt.data.splits import make_splits

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',default='data/meta/manifest.csv')
    p.add_argument('--out-dir',required=True)
    p.add_argument('--split-seed',type=int,required=True)
    p.add_argument('--ratios',type=float,nargs=3,default=[.7,.15,.15])
    p.add_argument('--tail-max',type=int)
    p.add_argument('--head-min',type=int)
    a=p.parse_args()
    print(make_splits(a.manifest,a.out_dir,a.split_seed,a.ratios,a.tail_max,a.head_min))
