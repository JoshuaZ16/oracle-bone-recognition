import argparse
from obc_lt.data.upstream import statistics
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--meta-dir',default='data/meta')
    a=p.parse_args(); print(statistics(a.meta_dir))
