"""Freeze comparisons using validation only, then publish paired test evidence."""
import itertools

import numpy as np
import pandas as pd
import torch

import frozen_heads
import network
from obc_lt.common import file_hash, save_json
from obc_lt.models.training import seed_everything
from shared import (
    BASE, C, GRID, GROUPS, HEADS, HISTORICAL, MATRIX, NETWORKS, OUT, REFERENCES,
    base_run, counts_for, freeze, key, match_stats, read, read_partition, require, run_path,
)

CANDIDATES = HEADS + NETWORKS
PRIMARY_PAIRS = (
    ("image_tau", "constant_tau"), ("difficulty_head", "balanced_head"),
    ("joint", "frequency"), ("joint", "difficulty"),
    *((method, "cosine_ce") for method in NETWORKS[1:]), ("cosine_ce", "raw"),
)
METRICS = ("accuracy", "balanced_accuracy", "tail_recall", "tail_precision", "head_recall", "medium_recall")


def archived_predictions_path():
    return HISTORICAL.with_name("predictions.csv")


def prior_prediction(z, prior, tau):
    return (z - float(tau) * prior).argmax(1)


def reference_predictions(z, log_prior, tau, config):
    raw = z.argmax(1)
    predictions = {"raw": raw, "weak": prior_prediction(z, log_prior, config["weak_tau"]),
                   "formal": prior_prediction(z, log_prior, tau)}
    idx = np.arange(len(raw))
    for name, strength in (("gate_budget", config["gate_budget_tau"]), ("gate_formal", tau)):
        candidate = prior_prediction(z, log_prior, strength)
        gap = z[idx, raw].astype(float) - z[idx, candidate]
        predictions[name] = np.where(gap <= config["gate_margins"][name], candidate, raw)
    return predictions


def bind_run(method, split, seed, digest):
    folder = run_path(method, split, seed)
    seal_path = folder / "TRAIN_COMPLETE.json"
    seal = read(seal_path)
    require(seal["epochs"] == (60 if method in NETWORKS else 20)
            and seal["protocol_sha256"] == digest, f"Incomplete or mismatched run {folder.name}")
    for name, attr in (("best.pt", "checkpoint_sha256"), ("val.npz", "val_sha256")):
        require(file_hash(folder / name) == seal[attr], f"Changed artifact: {folder / name}")
    return dict(seal, seal_sha256=file_hash(seal_path),
                configuration_sha256=file_hash(folder / "configuration.json"))


def load_val(method, split, seed):
    path = run_path(method, split, seed) / "val.npz"
    with np.load(path, allow_pickle=False) as values:
        return values["pred"]


def match(grid, goal):
    eligible = [row for row in grid if row[2] >= goal]
    selected = min(eligible, key=lambda row: (-row[1], row[0])) if eligible else min(
        grid, key=lambda row: (abs(row[2] - goal), row[0]))
    return dict(matched=bool(eligible), tau=selected[0], n_correct=selected[1],
                reference_recall=float(selected[2]), candidate_recall=float(goal),
                validation_gap_pp=100 * float(selected[2] - goal))


def summary_point(y, pred, group):
    support, correct = counts_for(y, pred)
    predicted = np.bincount(pred, minlength=C)
    recall = correct / support
    precision = np.divide(correct, predicted, out=np.zeros(C), where=predicted > 0)
    scores = dict(n=len(y), n_correct=int(correct.sum()), accuracy=correct.sum() / len(y),
                  balanced_accuracy=recall.mean(), tail_precision=precision[group == "tail"].mean())
    scores.update({f"{g}_recall": recall[group == g].mean() for g in GROUPS})
    return scores, (support, correct, predicted, recall, precision)


def freeze_comparisons(protocol, digest, partitions, baseline):
    grid_rows, evaluations = [], []
    for split, seed in MATRIX:
        run = key(split, seed)
        _, frame, counts, groups = partitions[split]
        expected = frame.loc[frame.split == "val"]
        source = baseline[run]
        _, z, y = read_partition(base_run(split, seed) / "outputs/val.npz",
                                 expected, source["outputs"]["val"])
        prior = np.log(counts / counts.sum())
        z, y = z.numpy(), y.numpy()
        tail = np.flatnonzero(groups == "tail")
        grid = [(tau, *match_stats(y, prior_prediction(z, prior, tau), tail)) for tau in GRID]
        grid_rows.extend(dict(split=split, seed=seed, tau=tau, accuracy=n/len(y), tail_recall=float(t))
                         for tau, n, t in grid)
        refs = reference_predictions(z, prior, source["tau"], protocol["reference"])
        candidate_runs = {method: bind_run(method, split, seed, digest) for method in CANDIDATES}
        val = {method: load_val(method, split, seed) for method in CANDIDATES}
        comparisons = {method: match(grid, match_stats(y, pred, tail)[1]) for method, pred in val.items()}
        raw_count = grid[0][1]
        budget = min((row for row in grid if (raw_count - row[1]) * 500 <= len(y)),
                     key=lambda row: (-row[2], -row[1], row[0]))
        _, target = match_stats(y, refs["formal"], tail)
        evaluations.append(dict(split=split, seed=seed, source=source, candidates=candidate_runs,
                                matches=comparisons, validation_budget_tau=budget[0],
                                formal_target=match(grid, target), validation_baseline={
                                    name: summary_point(y, pred, groups)[0] for name, pred in refs.items()
                                }))
        print("validation comparisons prepared", run, flush=True)
    frozen = dict(protocol_sha256=digest, validation_only=True, rows=evaluations,
                  validation_grid=grid_rows, comparison_pairs=[list(pair) for pair in PRIMARY_PAIRS])
    freeze(OUT / "comparison_frozen.json", frozen)
    return frozen


def validate_historical(archived, frame, predictions, split, seed):
    if seed != 0:
        return
    expected = archived.loc[archived.split_seed == split].set_index("path").loc[frame.path]
    require(np.array_equal(expected.label, frame.label), f"Historical labels differ: {split}")
    for method in (*REFERENCES, "balanced_head"):
        np.testing.assert_array_equal(predictions[method], expected[method].to_numpy(),
                                      err_msg=f"Historical {method} differs on split {split}")


def raw_rank(z, candidates):
    columns = np.arange(z.shape[1])
    ranks = []
    for scores, indices in zip(np.array_split(z, 30), np.array_split(candidates, 30)):
        values = scores[np.arange(len(scores)), indices][:, None]
        ranks.append(1 + ((scores > values) | ((scores == values) & (columns < indices[:, None]))).sum(1))
    return np.concatenate(ranks)


def tau_diagnostics(y, scores, pred, tau, phase, method, groups, edges):
    raw = scores.argmax(1)
    rows = np.arange(len(raw))
    gap = np.maximum(0, scores[rows, raw] - scores[rows, pred])
    bins = np.searchsorted(edges, gap, side="right") - 1
    raw_ok, new_ok = raw == y, pred == y
    for g in ("all", *GROUPS):
        group_mask = np.ones(len(y), dtype=bool) if g == "all" else groups[y] == g
        for b in range(len(edges)):
            mask = group_mask & (bins == b)
            if not mask.any():
                continue
            a = np.quantile(tau[mask], [.1, .5, .9])
            yield dict(partition=phase, method=method, group=g, lo=edges[b],
                       hi=edges[b+1] if b + 1 < len(edges) else np.inf, n=int(mask.sum()),
                       tau_mean=tau[mask].mean(), tau_std=tau[mask].std(),
                       tau_p10=a[0], tau_p50=a[1], tau_p90=a[2], gap_mean=gap[mask].mean(),
                       raw_errors=int((mask & ~raw_ok).sum()), raw_correct=int((mask & raw_ok).sum()),
                       corrected=int((mask & ~raw_ok & new_ok).sum()), harmed=int((mask & raw_ok & ~new_ok).sum()))


def transitions(y, old, new):
    old_ok = y == old
    new_ok = y == new
    return np.select([old_ok & new_ok, ~old_ok & new_ok, old_ok & ~new_ok, old != new],
                     ["kept_correct", "corrected", "harmed", "changed_error"], default="kept_error")


def check_seal(path, freeze_hash):
    seal = read(path)
    require(seal["comparison_sha256"] == freeze_hash, f"Frozen comparison changed for {path}")
    for name, digest in seal["artifacts"].items():
        require(file_hash(path.parent / name) == digest, f"Artifact changed: {path.parent / name}")


def evaluate_pair(pair, config, digest, partitions, chars, archived):
    split, seed, source = (pair[name] for name in ("split", "seed", "source"))
    data = partitions[split]
    split_path, frame, counts, groups = data
    folder = OUT / "test_tables/pairs" / key(split, seed)
    folder.mkdir(parents=True, exist_ok=True)
    seal_path = folder / "TEST_COMPLETE.json"
    if seal_path.exists():
        check_seal(seal_path, digest)
        return
    require(file_hash(OUT / "comparison_frozen.json") == digest, "No bound validation freeze")
    expected = frame.loc[frame.split == "test"]
    h, z, y = read_partition(base_run(split, seed) / "outputs/test.npz", expected, source["outputs"]["test"])
    score, labels = z.numpy(), y.numpy()
    prior = np.log(counts / counts.sum())
    log_prior = torch.log(torch.as_tensor(counts / counts.sum(), dtype=z.dtype))
    preds = reference_predictions(score, prior, source["tau"], config["reference"])
    taus, compares = {}, []
    for method in CANDIDATES:
        out = run_path(method, split, seed)
        bound = pair["candidates"][method]
        require(file_hash(out / "best.pt") == bound["checkpoint_sha256"]
                and file_hash(out / "TRAIN_COMPLETE.json") == bound["seal_sha256"], f"Unfrozen {out}")
        if method in NETWORKS:
            preds[method] = network.predict_checkpoint(out / "best.pt", split_path, frame, "test", seed, "cuda")
        else:
            preds[method], tau = frozen_heads.predict_checkpoint(out, method, h, z, log_prior)
            if tau is not None:
                taus[method] = tau
    validate_historical(archived, expected, preds, split, seed)
    extra = {"budget_global": pair["validation_budget_tau"]}
    if pair["formal_target"]["matched"]:
        extra["formal_target_global"] = pair["formal_target"]["tau"]
    for method, result in pair["matches"].items():
        label = f"matched_{method}" if result["matched"] else f"nearest_{method}"
        extra[label] = result["tau"]
        if result["matched"]:
            compares.append((method, label, "matched_tail"))
    preds.update({name: prior_prediction(score, prior, tau) for name, tau in extra.items()})
    compares.extend((method, reference, "primary") for method, reference in PRIMARY_PAIRS)
    compares.extend((method, ref, "reference") for method in CANDIDATES + ("gate_budget", "gate_formal")
                    for ref in ("raw", "weak", "formal", "budget_global", "formal_target_global") if ref in preds)
    id_context = dict(split=split, seed=seed)
    raw = preds["raw"]
    images = expected[["path", "label", "dup_group"]].copy()
    images["true_char"] = chars[labels]
    images["true_group"] = groups[labels]
    images["true_raw_rank"] = raw_rank(score, labels)
    image_fields, metrics, classes, flow = {}, {}, [], []
    for method, pred in preds.items():
        scores, arrays = summary_point(labels, pred, groups)
        metrics[method] = scores
        support, correct, predicted, rec, pre = arrays
        classes.append(pd.DataFrame(dict(**id_context, method=method, label=np.arange(C), char=chars,
                                         group=groups, support=support, correct=correct,
                                         predicted=predicted, recall=rec, precision=pre)))
        outcomes = transitions(labels, raw, pred)
        image_fields.update({f"{method}_label": pred, f"{method}_char": chars[pred],
                             f"{method}_group": groups[pred], f"{method}_raw_rank": raw_rank(score, pred),
                             f"{method}_outcome": outcomes})
        if method in taus:
            image_fields[f"{method}_tau"] = taus[method]
        flow.append(pd.DataFrame(dict(true_group=groups[labels], raw_group=groups[raw],
                                      predicted_group=groups[pred], outcome=outcomes)).value_counts().rename("count")
                    .reset_index().assign(**id_context, method=method))
    images = pd.concat([images.reset_index(drop=True), pd.DataFrame(image_fields)], axis=1).assign(**id_context)
    images.to_csv(folder / "predictions.csv.gz", index=False)
    pd.concat(classes).to_csv(folder / "per_class.csv.gz", index=False)
    pd.concat(flow).to_csv(folder / "error_flows.csv", index=False)
    pd.DataFrame([dict(**id_context, method=name, **row) for name, row in metrics.items()]).to_csv(
        folder / "metrics.csv", index=False)
    rows = []
    for method, ref, category in compares:
        outcomes = transitions(labels, preds[ref], preds[method])
        rows.append(dict(**id_context, method=method, reference=ref, comparator=category,
                         corrected=int((outcomes == "corrected").sum()), harmed=int((outcomes == "harmed").sum()),
                         changed_error=int((outcomes == "changed_error").sum()),
                         **{field: 100 * (metrics[method][field] - metrics[ref][field]) for field in METRICS},
                         accuracy_budget_met=(metrics["raw"]["n_correct"] - metrics[method]["n_correct"]) * 500 <= len(labels),
                         formal_tail_met=match_stats(labels, preds[method], np.flatnonzero(groups == "tail"))[1]
                         >= match_stats(labels, preds["formal"], np.flatnonzero(groups == "tail"))[1]))
    pd.DataFrame(rows).to_csv(folder / "paired_deltas_pp.csv", index=False)
    pd.DataFrame([dict(**id_context, method=method, **matched)
                  for method, matched in pair["matches"].items()]).to_csv(folder / "match_gaps.csv", index=False)
    tau_rows = []
    edges = config["metrics"]["tau_gap_edges"]
    for method in taus:
        tau_rows.extend(tau_diagnostics(labels, score, preds[method], taus[method], "test", method, groups, edges))
    del h, z, y, score
    for part in ("train", "val"):
        frame_part = frame.loc[frame.split == part]
        h, z, y = read_partition(base_run(split, seed) / "outputs" / f"{part}.npz",
                                 frame_part, source["outputs"][part])
        for method in taus:
            out = run_path(method, split, seed) / ("train_diagnostics.npz" if part == "train" else "val.npz")
            with np.load(out, allow_pickle=False) as arrays:
                tau_rows.extend(tau_diagnostics(y.numpy(), z.numpy(), arrays["pred"], arrays["tau"],
                                                part, method, groups, edges))
        del h, z, y
    tau_table = pd.DataFrame(tau_rows).assign(**id_context)
    tau_table["correction_rate"] = tau_table.corrected / tau_table.raw_errors.replace(0, np.nan)
    tau_table["harm_rate"] = tau_table.harmed / tau_table.raw_correct.replace(0, np.nan)
    tau_table.to_csv(folder / "tau_diagnostics.csv", index=False)
    save_json(seal_path, dict(comparison_sha256=digest,
                              artifacts={p.name: file_hash(p) for p in sorted(folder.glob("*.csv*"))}))
    print("test pair complete", key(split, seed), flush=True)


def equal_split(frame, index, cols):
    split_means = frame.groupby([*index, "split"], dropna=False)[cols].agg(["mean", "std", "count"])
    across = frame.groupby([*index, "split"], dropna=False)[cols].mean().groupby(level=index).agg(["mean", "std", "count"])
    for table in (split_means, across):
        table.columns = [f"{name}_{summary}" for name, summary in table.columns]
    return split_means, across


def summarize(frozen, partitions):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = OUT / "test_tables"
    artifacts = {}
    for name in ("metrics.csv", "paired_deltas_pp.csv", "error_flows.csv", "match_gaps.csv", "tau_diagnostics.csv"):
        table = pd.concat([pd.read_csv(root / "pairs" / key(s, t) / name) for s, t in MATRIX], ignore_index=True)
        table.to_csv(root / name, index=False)
        artifacts[name] = table
    metrics = artifacts["metrics.csv"]
    deltas = artifacts["paired_deltas_pp.csv"]
    for table, index, prefix in ((metrics, ["method"], "metrics"), (deltas, ["method", "reference", "comparator"], "paired")):
        split, overall = equal_split(table, index, list(METRICS))
        split.to_csv(root / f"{prefix}_by_split.csv")
        overall.to_csv(root / f"{prefix}_equal_split.csv")
    deltas.assign(both_up=(deltas.accuracy > 0) & (deltas.tail_recall > 0),
                  accuracy_up_tail_down=(deltas.accuracy > 0) & (deltas.tail_recall < 0),
                  tail_up_accuracy_down=(deltas.accuracy < 0) & (deltas.tail_recall > 0)).groupby(
         ["method", "reference", "comparator"])[["both_up", "accuracy_up_tail_down", "tail_up_accuracy_down"]].agg(
         ["sum", "count"]).to_csv(root / "tradeoff_run_counts.csv")
    deltas.loc[deltas.reference.isin(["budget_global", "formal", "formal_target_global"])].to_csv(
        root / "historical_budget_and_formal_target.csv", index=False)
    paths = {s: set(data[1].loc[data[1].split == "test", "path"]) for s, data in partitions.items()}
    pd.DataFrame([dict(split_a=a, split_b=b, common=len(paths[a] & paths[b]), n_a=len(paths[a]), n_b=len(paths[b]))
                  for a, b in itertools.combinations(paths, 2)]).to_csv(root / "split_overlap.csv", index=False)
    points = pd.DataFrame(frozen["validation_grid"])
    points.to_csv(root / "validation_tradeoff.csv", index=False)
    means = points.groupby(["tau", "split"])[["accuracy", "tail_recall"]].mean().groupby("tau").mean()
    fig, ax = plt.subplots(figsize=(7.2, 4.6), layout="constrained")
    ax.plot(100 * means.tail_recall, 100 * means.accuracy, color="#255C91", marker="o", markersize=4)
    for tau in (0, .75, 1.5, 3, 5, 8):
        row = means.loc[tau]
        ax.annotate(f"τ={tau:g}", (100 * row.tail_recall, 100 * row.accuracy),
                    xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set(xlabel="Tail macro recall (%)", ylabel="Overall accuracy (%)", title="Validation trade-off on paired mainline logits")
    ax.grid(alpha=.2)
    fig.savefig(root / "validation_tradeoff.png", dpi=160)
    plt.close(fig)
    save_json(root / "EVAL_COMPLETE.json", dict(
        comparison_sha256=file_hash(OUT / "comparison_frozen.json"), pairs=len(MATRIX),
        note="Nine paired runs, with repeated test images across splits. The validation curve uses mainline logits.",
        artifacts={p.name: file_hash(p) for p in sorted(root.iterdir()) if p.is_file() and p.name != "EVAL_COMPLETE.json"},
        pair_seals={key(s, t): file_hash(root / "pairs" / key(s, t) / "TEST_COMPLETE.json") for s, t in MATRIX},
    ))


def evaluate(protocol, digest, partitions, baseline):
    torch.set_num_threads(6)
    seed_everything(0)
    frozen = freeze_comparisons(protocol, digest, partitions, baseline)
    freeze_hash = file_hash(OUT / "comparison_frozen.json")
    archive_path = archived_predictions_path()
    require(file_hash(archive_path) == protocol["historical_predictions_sha256"], "Historical replay changed")
    archived = pd.read_csv(archive_path)[lambda df: df.partition == "test"]
    manifest = pd.read_csv(BASE / "data/meta/manifest.csv", dtype={"class_id": str}).drop_duplicates("class_id")
    class_chars = manifest.set_index("class_id").char
    chars_per_split = {split: class_chars.loc[data[1].groupby("label").class_id.first().to_numpy()].to_numpy()
                       for split, data in partitions.items()}
    for pair in frozen["rows"]:
        evaluate_pair(pair, protocol, freeze_hash, partitions, chars_per_split[pair["split"]], archived)
    summarize(frozen, partitions)


def check_match():
    from fractions import Fraction
    grid = [(0, 50, Fraction(1, 2)), (.5, 48, Fraction(3, 5)), (1, 48, Fraction(7, 10))]
    require(match(grid, Fraction(3, 5))["tau"] == .5, "Matched comparison tie break differs")
    require(not match(grid, Fraction(8, 10))["matched"], "Out-of-grid target was marked matched")
    np.testing.assert_array_equal(transitions(np.array([1, 1, 1, 1, 1]), np.array([1, 2, 1, 2, 2]),
                                              np.array([1, 1, 2, 3, 2])),
                                  ["kept_correct", "corrected", "harmed", "changed_error", "kept_error"])
