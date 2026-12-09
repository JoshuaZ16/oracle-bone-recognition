"""Screen long-tail decisions on the held-out validation images of s42/t0."""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from obc_lt.analysis.prior_sensitivity import GRID, recalls
from obc_lt.analysis.validation_diagnostics import (
    GROUPS, OUTCOMES, RANK_BANDS, outcome_codes, rank_band, read_json, split_metadata,
)
from obc_lt.common import file_hash, save_json
from obc_lt.evaluation.metrics import classification_metrics


BASELINE = "main_v2_s42_t0"
TRAIN_RUNS = {f"train_prior_{s}": f"extension_s2_train_prior{s}_s42_t0" for s in ("05", "10")}
OUT = Path("experiments/results/long_tail_step2")
BUDGET_DENOMINATOR = 500  # 0.20 percentage points as a fraction of images.


def checked_val(folder, val, class_count):
    path = folder / "outputs/val.npz"
    completed = read_json(folder / "TRAIN_COMPLETE.json")
    digest = file_hash(path)
    if completed["outputs"]["val"]["sha256"] != digest:
        raise ValueError(f"Validation data hash disagrees in {folder}")
    with np.load(path, allow_pickle=False) as arrays:
        logits, paths, labels = (arrays[name] for name in ("logits", "paths", "labels"))
    if (logits.shape != (len(val), class_count) or not np.isfinite(logits).all()
            or not np.array_equal(paths, val.path) or not np.array_equal(labels, val.label)):
        raise ValueError(f"Validation images or logits disagree in {folder}")
    return logits, digest


def score_predictions(pred, labels, support, groups, tail_units):
    correct = pred == labels
    recall = recalls(labels, pred, len(support))
    return dict(
        n_correct=int(correct.sum()),
        tail_units=int(tail_units[correct].sum()),
        balanced_accuracy=float(recall.mean()),
        **{f"{g}_recall": float(recall[groups == g].mean()) for g in GROUPS},
    )


def scan_gate(tau, raw, candidate, logit_gap, labels, support, groups, tail_units, base):
    """Enumerate all distinct decisions for gap <= threshold on this validation set."""
    changed = np.flatnonzero(candidate != raw)
    order = changed[np.argsort(logit_gap[changed], kind="stable")]
    gap = logit_gap[order]
    gain = (candidate[order] == labels[order]).astype(int) - (raw[order] == labels[order])
    # A single cutoff must keep every flip at the same gap together.
    at = np.flatnonzero(np.r_[gap[1:] != gap[:-1], True]) if len(gap) else np.array([], dtype=int)
    take = np.r_[-1, at]
    data = dict(
        method="gate", tau=tau, margin=np.r_[-np.inf, gap[at]], flips=take + 1,
        n_correct=base["n_correct"] + np.r_[0, np.cumsum(gain)][take + 1],
        tail_units=base["tail_units"] + np.r_[0, np.cumsum(gain * tail_units[order])][take + 1],
    )
    for g in (*GROUPS, "balanced_accuracy"):
        selected = np.ones(len(support), dtype=bool) if g == "balanced_accuracy" else groups == g
        key = g if g == "balanced_accuracy" else f"{g}_recall"
        weights = selected[labels[order]] / support[labels[order]] / selected.sum()
        data[key] = base[key] + np.r_[0, np.cumsum(gain * weights)][take + 1]
    return pd.DataFrame(data)


def pick(pool, target, raw_correct, count):
    if target == "budget":
        feasible = pool[(raw_correct - pool.n_correct) * BUDGET_DENOMINATOR <= count]
        order = ["tail_units", "n_correct", "tau", "margin"]
    else:
        feasible = pool[pool.tail_units >= target]
        order = ["n_correct", "tail_units", "tau", "margin"]
    if feasible.empty:
        return None
    return feasible.sort_values(order, ascending=[False, False, True, True]).iloc[0]


def candidate_from(row, logits, raw, log_prior):
    scores = logits - row.tau * log_prior
    prior = scores.argmax(axis=1)
    if row.method == "global":
        return prior, scores
    rows = np.arange(len(raw))
    gap = logits[rows, raw].astype(float) - logits[rows, prior]
    return np.where((raw != prior) & (gap <= row.margin), prior, raw), None


def diagnostics(method, pred, labels, support, groups, raw, raw_band, scores=None):
    flow = np.asarray(OUTCOMES)[outcome_codes(labels, raw, pred)]
    band = None if scores is None else rank_band(scores, labels)
    rows = []
    for g in ("all", *GROUPS):
        mask = np.ones(len(labels), dtype=bool) if g == "all" else groups[labels] == g
        metrics = dict(method=method, true_group=g, n_images=int(mask.sum()))
        metrics.update({name: int(np.count_nonzero(mask & (flow == name))) for name in OUTCOMES})
        metrics["corrected_raw_rank_2_to_5"] = int(np.count_nonzero(
            mask & (flow == "corrected") & (raw_band == 1)))
        metrics["corrected_raw_rank_gt_5"] = int(np.count_nonzero(
            mask & (flow == "corrected") & (raw_band == 2)))
        if band is not None:
            metrics.update({name: int(np.count_nonzero(mask & (band == i)))
                            for i, name in enumerate(RANK_BANDS)})
        rows.append(metrics)
    return rows


def crosscheck(row, pred, labels, support, groups, tail_units):
    independent = classification_metrics(labels, pred, len(support))
    assert independent["accuracy"] == row.n_correct / len(labels)
    assert abs(independent["balanced_accuracy"] - row.balanced_accuracy) < 1e-12
    assert tail_units[pred == labels].sum() == row.tail_units
    for group in GROUPS:
        assert abs(np.mean(np.array(independent["per_class_recall"])[groups == group])
                   - row[f"{group}_recall"]) < 1e-12


def write_table(path, table, raw, n):
    table = pd.DataFrame(table).copy()
    table["accuracy"] = table.n_correct / n
    for metric in ["accuracy", "balanced_accuracy", *(f"{g}_recall" for g in GROUPS)]:
        before = raw["n_correct"] / n if metric == "accuracy" else raw[metric]
        table[f"delta_{metric}_pp"] = 100 * (table[metric] - before)
    table["within_budget"] = (raw["n_correct"] - table.n_correct) * BUDGET_DENOMINATOR <= n
    table.to_csv(path, index=False)


def run(root, output, with_train):
    output.mkdir(parents=True, exist_ok=True)
    meta = root / "data/meta/manifest.csv"
    manifest = pd.read_csv(meta, dtype={"class_id": str},
                           usecols=["path", "class_id", "char", "source", "dup_group"]).set_index("path")
    frame, val, counts, support, groups, hashes = split_metadata(root, 42, manifest)
    labels = val.label.to_numpy()
    n = len(labels)
    folders = root / "experiments/runs"
    baseline = folders / BASELINE
    logits, val_hash = checked_val(baseline, val, len(counts))
    selection = read_json(baseline / "decision_selection.json")
    assert selection["binding"]["output_hashes"]["val"] == val_hash
    assert selection["selection_split"] == "val" and not selection["test_used_for_selection"]
    formal_tau = selection["tau"]
    log_prior = np.log(counts / counts.sum())
    raw = logits.argmax(axis=1)
    raw_band = rank_band(logits, labels)
    # Integer units keep the macro-tail comparisons and their ties exact.
    tail = groups == "tail"
    lcm = math.lcm(*support[tail].tolist())
    if lcm * tail.sum() > np.iinfo(np.int64).max:
        raise ValueError("Tail support exceeds exact int64 scoring capacity")
    units_by_class = np.zeros(len(counts), dtype=np.int64)
    units_by_class[tail] = lcm // support[tail]
    tail_units = units_by_class[labels]
    base = score_predictions(raw, labels, support, groups, tail_units)
    global_rows, gate_rows = [], []
    for tau in sorted(set(GRID) | {formal_tau}):
        candidate = (logits - tau * log_prior).argmax(axis=1)
        gap = logits[np.arange(n), raw].astype(float) - logits[np.arange(n), candidate]
        row = dict(method="global", tau=tau, margin=np.inf, flips=int((candidate != raw).sum()),
                   **score_predictions(candidate, labels, support, groups, tail_units))
        gates = scan_gate(tau, raw, candidate, gap, labels, support, groups, tail_units, base)
        for key in ("n_correct", "tail_units"):
            assert row[key] == gates.iloc[-1][key]
        for key in ("balanced_accuracy", *(f"{g}_recall" for g in GROUPS)):
            assert abs(row[key] - gates.iloc[-1][key]) < 1e-12
        global_rows.append(row)
        gate_rows.append(gates)
    grid = pd.DataFrame(global_rows)
    gate = pd.concat(gate_rows, ignore_index=True)
    # Exclude the ungated endpoint when selecting a genuinely restricted gate.
    restricted = gate[gate.flips < gate.tau.map(grid.set_index("tau").flips)]
    formal = grid[grid.tau.eq(formal_tau)].iloc[0]
    for point in selection["search"]:
        assert abs(grid[grid.tau.eq(point["tau"])].iloc[0].balanced_accuracy
                   - point["balanced_accuracy"]) < 1e-12
    selected = {
        "raw": grid.iloc[0], "global_weak_075": grid[grid.tau.eq(.75)].iloc[0],
        "global_formal": formal,
        "global_budget": pick(grid, "budget", base["n_correct"], n),
        "gate_budget": pick(restricted, "budget", base["n_correct"], n),
        "gate_budget_main_range": pick(restricted[restricted.tau.le(2)], "budget", base["n_correct"], n),
        "global_formal_tail": pick(grid, formal.tail_units, base["n_correct"], n),
        "gate_formal_tail": pick(restricted, formal.tail_units, base["n_correct"], n),
    }
    logs = [
        dict(method=method, requested_comparison=f"at_least_{target}_tail_recall")
        for method, target in (("gate_formal_tail", "formal"),) if selected[method] is None
    ]
    selected = {name: row for name, row in selected.items() if row is not None}
    selected["global_match_gate_budget_tail"] = pick(
        grid, selected["gate_budget"].tail_units, base["n_correct"], n)
    verified = []
    flows = []
    model_hashes = {BASELINE: val_hash}
    initials = []
    details = val[["path", "class_id", "source", "dup_group", "label"]].copy()
    details = details.assign(true_group=groups[labels], raw_rank=np.asarray(RANK_BANDS)[raw_band])
    for name, row in list(selected.items()):
        pred, scores = candidate_from(row, logits, raw, log_prior)
        crosscheck(row, pred, labels, support, groups, tail_units)
        verified.append(name)
        details[name] = pred
        flows.extend(diagnostics(name, pred, labels, support, groups, raw, raw_band, scores))

    if with_train:
        for name, folder in TRAIN_RUNS.items():
            folder = folders / folder
            data, digest = checked_val(folder, val, len(counts))
            model_hashes[folder.name] = digest
            env = read_json(folder / "env.json")
            base_env = read_json(baseline / "env.json")
            picked = read_json(folder / "selection.json")
            completed = read_json(folder / "TRAIN_COMPLETE.json")
            epochs = pd.read_csv(folder / "train_log.csv")
            expected = .5 if name.endswith("05") else 1.
            base_config = yaml.safe_load((baseline / "config.yaml").read_text())
            config = yaml.safe_load((folder / "config.yaml").read_text())
            assert config == dict(base_config, purpose="development", export_test=False, train_logit_tau=expected)
            assert env["train_logit_tau"] == expected and env["train_prior_counts"] == counts.tolist()
            for key in ("gpu", "torch_version", "cuda_version", "CUBLAS_WORKSPACE_CONFIG",
                        "split_sha256", "weight_sha256", "split_seed", "train_seed", "precision"):
                assert env[key] == base_env[key], key
            assert env["status"] == "completed" and not env["test_exported"] and not picked["test_used_for_selection"]
            assert set(completed["outputs"]) == {"val"} and completed["epochs"] == 60
            assert completed["best_sha256"] == file_hash(folder / "best.pt")
            assert epochs.epoch.tolist() == list(range(1, 61))
            assert picked["selected_epoch"] == epochs.loc[epochs.val_balanced_accuracy.idxmax(), "epoch"]
            initials.append(env["initial_state_sha256"])
            pred = data.argmax(axis=1)
            metrics = score_predictions(pred, labels, support, groups, tail_units)
            assert abs(picked["validation_balanced_accuracy"] - metrics["balanced_accuracy"]) < 1e-12
            row = pd.Series(dict(method="train_prior", tau=expected, margin=np.nan,
                                 epoch=picked["selected_epoch"], flips=int((pred != raw).sum()), **metrics))
            crosscheck(row, pred, labels, support, groups, tail_units)
            verified.append(name)
            selected[name] = row
            matched = pick(grid, row.tail_units, base["n_correct"], n)
            if matched is None:
                logs.append(dict(method=f"global_match_{name}_tail", requested_comparison="at_least_train_tail_recall"))
            else:
                selected[f"global_match_{name}_tail"] = matched
            details[name] = pred
            flows.extend(diagnostics(name, pred, labels, support, groups, raw, raw_band, data))
        assert len(set(initials)) == 1

    write_table(output / "global_grid.csv", grid, base, n)
    write_table(output / "margin_grid.csv", gate, base, n)
    rows = [dict(point=name, **row.to_dict()) for name, row in selected.items() if row is not None]
    write_table(output / "comparison.csv", rows, base, n)
    pd.DataFrame(flows).to_csv(output / "error_flows.csv", index=False)
    details.to_csv(output / "validation_predictions.csv", index=False)
    save_json(output / "verification.json", dict(
        split_seed=42, train_seed=0, n_val=n, n_train=int(counts.sum()), n_classes=len(support),
        selection_split="val", test_used_for_selection=False, validation_sha256=model_hashes,
        metadata_sha256={**hashes, "data/meta/manifest.csv": file_hash(meta)}, formal_tau=formal_tau,
        tail_units_per_perfect_recall=int(lcm * tail.sum()), gate_candidates=len(gate),
        accuracy_loss_budget_pp=.20, max_net_losses=n // BUDGET_DENOMINATOR,
        full_grid=list(GRID), stable_argmax_ties="lower class index",
        budget_ties=["tail recall descending", "accuracy descending", "tau ascending", "margin ascending"],
        target_ties=["accuracy descending", "tail recall descending", "tau ascending", "margin ascending"],
        impossible_comparisons=logs, independent_metric_checks=verified,
        paired_initial_state_sha256=initials[0] if initials else None,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--with-train", action="store_true")
    args = parser.parse_args()
    run(args.root.resolve(), args.output.resolve(), args.with_train)
