import argparse
from obc_lt.packaging import build_package,verify_package
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',default='.'); p.add_argument('--output',default='exports/obc-lt-gpu-ready.tar'); p.add_argument('--verify',action='store_true')
    a=p.parse_args(); print(verify_package(a.output) if a.verify else build_package(a.root,a.output))
