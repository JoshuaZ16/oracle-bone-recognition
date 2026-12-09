"""Common inputs, provenance and validation metrics for direction 2."""
import hashlib
import json
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from obc_lt.common import file_hash, load_config, save_json

RECIPE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("OBC_BASE", RECIPE.parents[2]))
OUT = Path(os.environ.get("OBC_OUTPUT", BASE / "experiments/results/improvement_02"))
CFG_PATH = BASE / "experiments/configs/resnet18_main_v2.yaml"
CFG = load_config(CFG_PATH)
MATRIX = [(split, seed) for split in (42, 43, 44) for seed in (0, 1, 2)]
C = 1466
GRID = (0, .25, .5, .75, 1, 1.25, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8)
NETWORKS = ("cosine_ce", "frequency", "difficulty", "joint")
HEADS = ("constant_tau", "image_tau", "balanced_head", "difficulty_head")
REFERENCES = ("raw", "weak", "formal", "gate_budget", "gate_formal")
GROUPS = ("head", "medium", "tail")
HISTORICAL = BASE / "experiments/results/long_tail_step3/freeze.json"
PLAN = BASE / "report/实验方案/02-按图像证据与识别难度校正.md"
WEIGHTS = BASE / "data/cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
SOURCES = tuple(RECIPE.glob("*.py")) + tuple(RECIPE.glob("*.sh")) + tuple(
    BASE / item for item in (
        "src/obc_lt/common.py", "src/obc_lt/data/dataset.py",
        "src/obc_lt/models/resnet.py", "src/obc_lt/models/training.py",
    )
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def freeze(path, payload):
    if path.exists():
        require(read(path) == payload, f"Existing record differs: {path}")
    else:
        save_json(path, payload)


def key(split, seed):
    return f"s{split}_t{seed}"


def base_run(split, seed):
    return BASE / "experiments/runs" / f"main_v2_{key(split, seed)}"


def run_path(method, split, seed):
    return OUT / "runs" / f"{method}_{key(split, seed)}"


def protocol_payload():
    meta = BASE / "data/meta"
    record = read(HISTORICAL)["runs"]
    return {
        "approved_scope": "Direction 2, all three branches and all nine split/seed pairs",
        "plan_sha256": file_hash(PLAN),
        "source_sha256": {str(path.relative_to(BASE)): file_hash(path) for path in sorted(SOURCES)},
        "mainline_config_sha256": file_hash(CFG_PATH),
        "pretrained_sha256": file_hash(WEIGHTS),
        "manifest_sha256": file_hash(meta / "manifest.csv"),
        "metadata_sha256": {
            str(path.relative_to(BASE)): file_hash(path)
            for split in (42, 43, 44)
            for name in ("split.csv", "labels.json", "train_counts.json", "groups.json")
            for path in (meta / f"splits/split_s{split}" / name,)
        },
        "historical_freeze_sha256": file_hash(HISTORICAL),
        "historical_predictions_sha256": file_hash(HISTORICAL.with_name("predictions.csv")),
        "pairs": [list(pair) for pair in MATRIX],
        "network": {
            **CFG, "export_test": False, "scale": 30, "purpose": "improvement_02",
            "margins": dict(zip(NETWORKS, ("0", "0.5*Q_y", "D*Q_bar", "D*Q_y"))),
            "Q": "1 / ln(1+n_y/min(n))", "D": "(1-cos_y.detach())/2",
            "Q_bar": "sum(n_y*Q_y) / sum(n_y)",
            "initialization": "ImageNet backbone plus shared seeded bias-free Linear initialization",
            "sampler": "natural shuffle; identical epoch seed, order and augmentation across methods",
        },
        "frozen_features": {
            "epochs": 20, "batch_size": 512, "weight_decay": .0001,
            "tau_learning_rate": .001, "head_learning_rate": .0003,
            "tau": "2*sigmoid(w*standardize(h)+b); train population SD, zeros replaced by one",
            "tau_initial": 1, "difficulty_weight": "(2-p_y)/train_class_mean(2-p_y)",
            "sampler": "weighted multinomial 1/n_y, replacement, N ordered draws per epoch",
            "historical_equal_head": "reuse seed 0 only after validating hashes, records and predictions",
        },
        "selection": "highest validation BA, earliest epoch with ties",
        "inference": "cosine heads predict from unscaled cosine scores without labels",
        "reference": {
            "base": "paired mainline linear logits; all global and gate comparisons use this source",
            "weak_tau": .75, "gate_budget_tau": 1.0,
            "gate_margins": {name: record["42"]["rules"][name]["margin"]
                             for name in ("gate_budget", "gate_formal")},
            "gate_formal_tau": "historical validation choice for the actual run",
            "grid": list(GRID), "validation_match": "tail >= candidate, maximize correct, then smaller tau",
            "unmatched": "nearest validation tail recall, then smaller tau; show gap",
            "historical_budget_pp": .20, "test_grid_sweep": False,
        },
        "metrics": {
            "groups": "head >=80, medium 21-79, tail <=20; per-split train counts",
            "tail_precision": "macro, zero for a class without predictions",
            "summary": "three seed means within each split, then equal mean across splits",
            "rank": "rank of true label in mainline raw logits; ties by class index",
            "tau_gap": "raw score gap between raw top 1 and each tau method's top 1",
            "tau_gap_edges": [0, .5, 1, 2, 4, 8],
        },
    }


def split_data(split):
    directory = BASE / f"data/meta/splits/split_s{split}"
    frame = pd.read_csv(directory / "split.csv", dtype={"class_id": str})
    require(frame.groupby("dup_group").split.nunique().max() == 1, "Near duplicate crosses partitions")
    labels = read(directory / "labels.json")
    mapping = {str(int(i)): v for i, v in frame.groupby("label").class_id.first().items()}
    require(len(mapping) == C and len(set(mapping.values())) == C and mapping == labels
            and frame.groupby("label").class_id.nunique().max() == 1, f"Invalid label mapping {split}")
    counts = np.bincount(frame.loc[frame.split == "train", "label"], minlength=C)
    require(len(counts) == C and counts.min() > 0, f"Missing train class {split}")
    for part in ("val", "test"):
        require(frame.loc[frame.split == part, "label"].nunique() == C, f"Missing {part} class")
    group = np.where(counts >= 80, "head", np.where(counts <= 20, "tail", "medium"))
    return directory / "split.csv", frame, counts, group


def baseline_binding(split, seed, split_path):
    run = base_run(split, seed)
    done = read(run / "TRAIN_COMPLETE.json")
    env = read(run / "env.json")
    decision_path = run / "decision_selection.json"
    decision = read(decision_path)
    require(env["split_sha256"] == file_hash(split_path)
            and (env["split_seed"], env["train_seed"]) == (split, seed), f"Wrong baseline {run}")
    require(file_hash(run / "best.pt") == done["best_sha256"], f"Baseline weight changed {run}")
    require(decision["selection_split"] == "val" and not decision["test_used_for_selection"],
            f"Invalid historical selection {run}")
    hashes = {part: done["outputs"][part]["sha256"] for part in ("train", "val", "test")}
    require(all(decision["binding"]["output_hashes"][part] == hashes[part] for part in ("val", "test")),
            f"Invalid historical output binding {run}")
    return dict(best_sha256=done["best_sha256"], outputs=hashes, tau=decision["tau"],
                decision_sha256=file_hash(decision_path))


def read_partition(path, expected, digest):
    require(file_hash(path) == digest, f"Output changed: {path}")
    with np.load(path, allow_pickle=False) as arrays:
        h, z, y, p = (arrays[name] for name in ("features", "logits", "labels", "paths"))
    require(np.array_equal(y, expected.label) and np.array_equal(p, expected.path), f"Wrong rows: {path}")
    require(h.shape == (len(expected), 512) and z.shape == (len(expected), C)
            and np.isfinite(h).all() and np.isfinite(z).all(), f"Invalid arrays: {path}")
    return torch.from_numpy(h), torch.from_numpy(z), torch.from_numpy(y).long()


def state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def save_npz(path, **arrays):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temp, path)


def counts_for(y, pred):
    return np.bincount(y, minlength=C), np.bincount(y[y == pred], minlength=C)


def bal_accuracy(y, pred):
    support, correct = counts_for(y, pred)
    return float((correct / support).mean())


def match_stats(y, pred, tail):
    support, correct = counts_for(y, pred)
    total = sum((Fraction(int(correct[i]), int(support[i])) for i in tail), Fraction())
    return int(correct.sum()), total / len(tail)
