"""Run validation, freeze all configurations, then replay the paired test comparison."""
import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import linear

from experiments.extensions.step2.analyze import pick, score_predictions
from experiments.extensions.step2.retrain_head import load_features, run as refit
from obc_lt.analysis.validation_diagnostics import GROUPS, read_json, split_metadata
from obc_lt.common import file_hash, save_json
from obc_lt.evaluation.metrics import classification_metrics

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "experiments/results/long_tail_step3"
S2 = ROOT / "experiments/results/long_tail_step2"
PROTOCOL = Path(__file__).with_name("protocol.json")
P = read_json(PROTOCOL)
SEED = P["train_seed"]
DEV = P["development_split"]
REPS = P["replication_splits"]
SPLITS = [DEV, *REPS]
GATES = ["gate_budget", "gate_formal"]
CANDIDATES = [*GATES, "balanced_head"]


def folder(split):
    return ROOT / f"experiments/runs/main_v2_s{split}_t{SEED}"


def metadata(split):
    manifest = pd.read_csv(ROOT / "data/meta/manifest.csv", dtype={"class_id": str},
                           usecols=["path", "class_id", "char", "source", "dup_group"]).set_index("path")
    frame, val, counts, _, groups, hashes = split_metadata(ROOT, split, manifest)
    decision = read_json(folder(split) / "decision_selection.json")
    assert decision["selection_split"] == "val" and not decision["test_used_for_selection"]
    return frame, val, counts, groups, hashes, decision, manifest


def score_context(frame, counts, groups):
    labels = frame.label.to_numpy()
    support = np.bincount(labels, minlength=len(counts))
    assert np.all(support > 0)
    tail = groups == "tail"
    lcm = math.lcm(*support[tail].tolist())
    assert lcm * int(tail.sum()) <= np.iinfo(np.int64).max
    unit = np.zeros(len(counts), dtype=np.int64)
    unit[tail] = lcm // support[tail]
    return labels, support, groups, unit[labels]


def global_config(tau):
    return {"kind": "global", "tau": float(tau)}


def decision_pred(cfg, logits, features, prior):
    if cfg["kind"] == "head":
        path = ROOT / cfg["path"]
        assert file_hash(path) == cfg["sha256"]
        with np.load(path, allow_pickle=False) as weights, torch.inference_mode():
            return linear(torch.from_numpy(features), torch.from_numpy(weights["weight"]),
                          torch.from_numpy(weights["bias"])).argmax(1).numpy()
    pred = (logits - cfg["tau"] * prior).argmax(1)
    if cfg["kind"] == "gate":
        raw = logits.argmax(1)
        rows = np.arange(len(raw))
        gap = logits[rows, raw].astype(float) - logits[rows, pred]
        pred = np.where(gap <= cfg["margin"], pred, raw)
    return pred


def load_dev_gates(formal_tau):
    # Replay the development search from the saved endpoints, retaining every binary digit.
    grid = pd.read_csv(S2 / "global_grid.csv", float_precision="round_trip")
    rows = pd.read_csv(S2 / "margin_grid.csv", float_precision="round_trip")
    restricted = rows[(rows.tau <= P["gate_max_tau"]) &
                      (rows.flips < rows.tau.map(grid.set_index("tau").flips))]
    raw = grid[grid.tau.eq(0)].iloc[0]
    target = int(grid[grid.tau.eq(formal_tau)].iloc[0].tail_units)
    n = int(read_json(folder(DEV) / "TRAIN_COMPLETE.json")["outputs"]["val"]["N"])
    chosen = [pick(restricted, "budget", raw.n_correct, n),
              pick(restricted[restricted.tau.eq(formal_tau)], target, raw.n_correct, n)]
    return {name: dict(kind="gate", tau=float(row.tau), margin=float(row.margin))
            for name, row in zip(GATES, chosen)}


def head_config(split):
    dest = S2 / "frozen_head" if split == DEV else OUT / f"head_s{split}"
    if split != DEV:
        refit(ROOT, dest, 6, split_seed=split, refit_distillation=False)
    p = dest / "balanced_head.npz"
    record = pd.read_csv(dest / "comparison.csv").set_index("method").loc["balanced_head"]
    provenance = read_json(dest / "provenance.json")
    expected = read_json(folder(split) / "TRAIN_COMPLETE.json")["outputs"]
    assert all(provenance[f"{s}_sha256"] == expected[s]["sha256"] for s in ("train", "val"))
    return dict(kind="head", path=str(p.relative_to(ROOT)), sha256=file_hash(p), epoch=int(record.epoch))


def measure(pred, ctx):
    return score_predictions(pred, *ctx)


def passes(row, budget, target, best_target, raw, n):
    within = (raw["n_correct"] - row["n_correct"]) * 500 <= n
    budget_win = within and (row["tail_units"], row["n_correct"]) > (budget.tail_units, budget.n_correct)
    target_win = row["tail_units"] >= target and row["n_correct"] > best_target.n_correct
    return dict(budget=bool(budget_win), formal=bool(target_win))


def validate():
    assert P["accuracy_budget_pp"] == 0.2
    outcomes, runs, grids, scores, states = {}, {}, [], [], {}
    gates = load_dev_gates(read_json(folder(DEV) / "decision_selection.json")["tau"])
    for split in SPLITS:
        frame, val, counts, groups, hashes, decision, _ = metadata(split)
        features, logits, _, digest = load_features(folder(split), val, "val")
        assert digest == decision["binding"]["output_hashes"]["val"]
        ctx = score_context(val, counts, groups)
        prior = np.log(counts / counts.sum())
        global_rows = []
        for tau in P["global_tau_grid"]:
            pred = decision_pred(global_config(tau), logits, features, prior)
            global_rows.append(dict(tau=tau, margin=np.inf, **measure(pred, ctx)))
        grid = pd.DataFrame(global_rows)
        grids.append(grid.assign(split_seed=split, n_images=len(val)))
        for row in decision["search"]:
            np.testing.assert_allclose(grid.loc[grid.tau.eq(row["tau"]), "balanced_accuracy"],
                                       row["balanced_accuracy"], atol=1e-12, rtol=0)
        raw = global_rows[0]
        target = int(grid[grid.tau.eq(decision["tau"])].iloc[0].tail_units)
        budget = pick(grid, "budget", raw["n_correct"], len(val))
        best_target = pick(grid, target, raw["n_correct"], len(val))
        rules = dict(raw=global_config(0), weak=global_config(P["weak_tau"]),
                     formal=global_config(decision["tau"]), global_budget=global_config(budget.tau),
                     global_formal_target=global_config(best_target.tau))
        rules.update({k: dict(v) for k, v in gates.items() if split == DEV or
                      any(outcomes[DEV][k].values())})
        if "gate_formal" in rules:
            rules["gate_formal"]["tau"] = decision["tau"]
        runs[split] = dict(rules=rules, metadata_sha256=hashes, val_sha256=digest,
                           decision_sha256=file_hash(folder(split) / "decision_selection.json"))
        outcomes[split] = {}
        states[split] = (features, logits, prior, ctx, grid, raw, target, budget, best_target)
        if split == DEV:
            rules["balanced_head"] = head_config(split)
        for name in CANDIDATES:
            if name in rules:
                pred = decision_pred(rules[name], logits, features, prior)
                m = measure(pred, ctx)
                outcomes[split][name] = passes(m, budget, target, best_target, raw, len(val))

    gate_repeats = any(all(outcomes[s].get(g, {}).get(goal, False) for s in SPLITS)
                       for g in GATES for goal in ("budget", "formal"))
    head_advances = any(outcomes[DEV]["balanced_head"].values())
    secondary = any(any(outcomes[DEV][g].values()) for g in GATES) and not gate_repeats
    for split in SPLITS:
        features, logits, prior, ctx, grid, raw, target, budget, best_target = states[split]
        rules = runs[split]["rules"]
        if split != DEV and (secondary or head_advances):
            rules["balanced_head"] = head_config(split)
        for name in CANDIDATES:
            if name not in rules:
                continue
            pred = decision_pred(rules[name], logits, features, prior)
            if name == "balanced_head":
                with np.load(ROOT / rules[name]["path"]) as f:
                    np.testing.assert_array_equal(pred, f["prediction"])
            m = measure(pred, ctx)
            outcomes[split][name] = passes(m, budget, target, best_target, raw, len(pred))
            match = pick(grid, m["tail_units"], raw["n_correct"], len(pred))
            if match is not None:
                rules[f"match_{name}"] = global_config(match.tau)
            else:
                runs[split].setdefault("unmatched_tail_gap_pp", {})[name] = 100 * (m["tail_recall"] - grid.tail_recall.max())
        for name, cfg in rules.items():
            row = measure(decision_pred(cfg, logits, features, prior), ctx)
            scores.append(dict(split_seed=split, method=name, n_images=len(logits), **row))
        if split == DEV:
            # A development-only rule that did not advance is never tested.
            runs[split]["test_methods"] = [k for k in rules if
                (k.removeprefix("match_") != "balanced_head" or secondary or head_advances)
                and (k.removeprefix("match_") not in GATES or any(outcomes[DEV][k.removeprefix("match_")].values()))]
        else:
            runs[split]["test_methods"] = list(rules)
    pd.concat(grids).to_csv(OUT / "validation_global_grid.csv", index=False)
    pd.DataFrame(scores).to_csv(OUT / "validation_selection_metrics.csv", index=False)
    save_json(OUT / "freeze.json", dict(protocol_sha256=file_hash(PROTOCOL),
              selection_split="val", test_used_for_selection=False, gate_repeated=gate_repeats,
              head_advanced=head_advances, secondary_triggered=secondary, criteria=outcomes, runs=runs))
    print("Frozen validation results:", outcomes, "secondary:", secondary)


def evaluate():
    freeze = read_json(OUT / "freeze.json")
    assert freeze["protocol_sha256"] == file_hash(PROTOCOL) and not freeze["test_used_for_selection"]
    metrics, classes, images, pairs, flows, checked = [], [], [], [], [], {}
    for split in SPLITS:
        locked = freeze["runs"][str(split)]
        frame, val, counts, groups, hashes, decision, manifest = metadata(split)
        base = folder(split)
        assert hashes == locked["metadata_sha256"] and file_hash(base / "decision_selection.json") == locked["decision_sha256"]
        splitfile = ROOT / f"data/meta/splits/split_s{split}/split.csv"
        test = pd.read_csv(splitfile, dtype={"class_id": str}).query("split == 'test'").join(
            manifest[["source", "char", "dup_group", "class_id"]], on="path", rsuffix="_meta", validate="one_to_one")
        assert test.class_id.eq(test.class_id_meta).all() and test.dup_group.eq(test.dup_group_meta).all()
        assert not set(test.dup_group).intersection(frame.dup_group)
        info = frame.query("split == 'train'").groupby("label").agg(
            class_id=("class_id", "first"), char=("char", "first"), train_groups=("dup_group", "nunique"))
        info["train_images"], info["group"] = counts, groups
        for part, rows in [("val", val), ("test", test)]:
            features, logits, y, digest = load_features(base, rows, part)
            assert digest == decision["binding"]["output_hashes"][part]
            ctx = score_context(rows, counts, groups)
            methods = locked["test_methods"] if part == "test" else locked["rules"]
            pred = {name: decision_pred(locked["rules"][name], logits, features, np.log(counts / counts.sum()))
                    for name in methods}
            checked[f"{split}_{part}"] = digest
            if part == "test":
                archive = base / "predictions.csv"
                assert file_hash(archive) == read_json(base / "EVAL_COMPLETE.json")["predictions_sha256"]
                old = pd.read_csv(archive, usecols=["method", "path", "predicted_label"])
                for name, legacy in [("raw", "raw"), ("formal", "prior")]:
                    previous = old[old.method.eq(legacy)]
                    np.testing.assert_array_equal(previous.path, rows.path)
                    np.testing.assert_array_equal(previous.predicted_label, pred[name])
            im = rows[["path", "source", "dup_group", "class_id", "char", "label"]].copy()
            im["group"] = groups[y]
            for name, result in pred.items():
                im[name] = result
            images.append(im.assign(split_seed=split, partition=part))
            ms = {}
            raw_correct = int((pred["raw"] == y).sum())
            for name, result in pred.items():
                m = measure(result, ctx)
                ref = classification_metrics(y, result, len(counts))
                assert m["balanced_accuracy"] == ref["balanced_accuracy"] and m["n_correct"]/len(y) == ref["accuracy"]
                tp = np.bincount(y[y == result], minlength=len(counts))
                positives = np.bincount(result, minlength=len(counts))
                precision = np.divide(tp, positives, out=np.zeros(len(counts)), where=positives > 0)
                classes.append(info.assign(split_seed=split, partition=part, method=name, support=ctx[1],
                                           true_positive=tp, predicted_count=positives, recall=tp/ctx[1],
                                           precision=precision).reset_index())
                m.update(accuracy=ref["accuracy"], tail_precision=precision[groups == "tail"].mean())
                ms[name] = m
                metrics.append(dict(split_seed=split, partition=part, method=name, n_images=len(y),
                                    **m, within_budget=(raw_correct - m["n_correct"])*500 <= len(y)))
            for name in pred:
                refs = ["raw"] if name not in CANDIDATES else ["raw", "formal", "global_budget", "global_formal_target", f"match_{name}"]
                for ref in refs:
                    if ref not in pred or name == ref:
                        continue
                    before, after = pred[ref] == y, pred[name] == y
                    gain, loss = ~before & after, before & ~after
                    net = int(gain.sum()) - int(loss.sum())
                    assert net == ms[name]["n_correct"] - ms[ref]["n_correct"]
                    keys = ["accuracy", "balanced_accuracy", *(g+"_recall" for g in GROUPS), "tail_precision"]
                    pairs.append(dict(split_seed=split, partition=part, method=name, reference=ref,
                        reference_tau=locked["rules"][ref]["tau"], corrected=gain.sum(), harmed=loss.sum(),
                        net_correct=net, **{f"delta_{k}_pp":100*(ms[name][k]-ms[ref][k]) for k in keys}))
                    for g in GROUPS:
                        mask = groups[y] == g
                        flows.append(dict(split_seed=split, partition=part, method=name, reference=ref, true_group=g,
                                          corrected=(gain & mask).sum(), harmed=(loss & mask).sum(),
                                          changed_wrong=((pred[name] != pred[ref]) & ~after & ~before & mask).sum()))
    tables = dict(metrics=pd.DataFrame(metrics), per_class=pd.concat(classes), predictions=pd.concat(images),
                  paired_results=pd.DataFrame(pairs), error_flows=pd.DataFrame(flows))
    val_saved = pd.read_csv(OUT / "validation_selection_metrics.csv").set_index(["split_seed", "method"]).sort_index()
    replay = tables["metrics"].query("partition == 'val'").set_index(["split_seed", "method"]).sort_index()
    pd.testing.assert_frame_equal(val_saved[["tail_units", "n_correct"]], replay[["tail_units", "n_correct"]])
    for name, table in tables.items():
        table.to_csv(OUT / f"{name}.csv", index=False)
    save_json(OUT / "verification.json", dict(freeze_sha256=file_hash(OUT / "freeze.json"), input_hashes=checked,
             historical_test_predictions_replayed=["raw", "prior"], metrics_crosschecked=True,
             classes=1466, paired_rows=len(pairs), validation_decisions_replayed=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["validate", "evaluate"])
    args = parser.parse_args()
    torch.set_num_threads(6)
    OUT.mkdir(parents=True, exist_ok=True)
    (validate if args.phase == "validate" else evaluate)()
