import argparse
from obc_lt.evaluation.audit import audit
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--protocol',required=True);p.add_argument('--manifest',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();audit(a.protocol,a.manifest,a.out)
