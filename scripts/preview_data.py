import argparse
from obc_lt.data.preview import review_sheets
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--raw-dir',default='data/raw/HUST-OBC'); p.add_argument('--meta-dir',default='data/meta')
    a=p.parse_args(); review_sheets(a.raw_dir,a.meta_dir)
