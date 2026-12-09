import argparse
from obc_lt.evaluation.runner import evaluate
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run',required=True); p.add_argument('--protocol',required=True)
    a=p.parse_args(); evaluate(a.run,a.protocol)
