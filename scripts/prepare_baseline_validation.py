"""Finite preparation of three train/val references. Never opens test images."""
from pathlib import Path
from obc_lt.baselines.hog_pca import run_baseline
if __name__=='__main__':
    for split in (42,43,44):
        out=Path('experiments/runs/baseline_final_s{}'.format(split))
        if (out/'selection.json').exists() and (out/'baseline.joblib').exists(): continue
        run_baseline('experiments/configs/baseline_hog.yaml',split,0,out)
