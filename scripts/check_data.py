import argparse
from obc_lt.data.audit import audit

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--raw-dir', default='data/raw/HUST-OBC')
    p.add_argument('--out-dir', default='data/meta')
    p.add_argument('--phash-threshold', type=int, default=4)
    p.add_argument('--rmse-threshold', type=float, default=.06)
    p.add_argument('--workers', type=int, default=4)
    a = p.parse_args()
    print(audit(a.raw_dir,a.out_dir,a.phash_threshold,a.rmse_threshold,a.workers))
