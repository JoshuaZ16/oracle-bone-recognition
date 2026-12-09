import argparse
from obc_lt.evaluation.aggregate import aggregate
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();aggregate(a.manifest,a.out)
