import argparse
from obc_lt.models.smoke import prepare_smoke
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--split',default='data/meta/splits/split_s42/split.csv'); p.add_argument('--out',default='data/meta/smoke')
    a=p.parse_args(); print(prepare_smoke(a.split,a.out))
