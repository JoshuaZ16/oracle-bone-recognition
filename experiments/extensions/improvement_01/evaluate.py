"""Freeze the validation comparisons, then produce the test audit tables."""
from fractions import Fraction
import gzip
import os

import numpy as np
import pandas as pd
import torch

from run import (
    BASE, OUT, RECIPE, MATRIX, C, GRID, TRAIN_STRENGTHS, read, require, freeze, relative,
    split_data, load_output, persist_ledger, predict, file_hash, save_json,
)
from obc_lt.data.dataset import CharacterDataset, make_loader
from obc_lt.models.resnet import restore_checkpoint
from obc_lt.models.training import export_outputs, validate_output


GROUPS = ("head", "medium", "tail")


def group_map(counts):
    return np.where(counts >= 80, "head", np.where(counts <= 20, "tail", "medium"))


def configure():
    protocol = read(OUT / "protocol.json")
    require(tuple(protocol["grid"]) == GRID and tuple(protocol["strengths"]) == TRAIN_STRENGTHS,
            "Frozen grid differs")
    require(file_hash(BASE / "data/meta/manifest.csv") == protocol["manifest_sha256"],
            "Image manifest changed")
    data = {s: split_data(protocol["config"], s) for s in (42, 43, 44)}
    for s, d in data.items():
        require(file_hash(d[0]) == protocol["split_hashes"][str(s)], f"Frozen split changed: {s}")
    return protocol, data


def subset(rows, split, seed):
    matches = sorted((r for r in rows if (r["split_seed"], r["train_seed"]) == (split, seed)),
                     key=lambda row: row["tau"])
    require(tuple(r["tau"] for r in matches) == TRAIN_STRENGTHS, f"Incomplete pair {split}/{seed}")
    return matches


def bound_output(binding, frame, partition):
    path = BASE / binding["run"] / "outputs" / f"{partition}.npz"
    require(file_hash(path) == binding[f"{partition}_sha256"], f"Output changed: {path}")
    return load_output(path, frame, partition)


def validation_point(y, pred, tail, support):
    correct = np.bincount(y[y == pred], minlength=C)
    tail_score = sum((Fraction(int(correct[c]), int(support[c])) for c in tail), Fraction()) / len(tail)
    return int(correct.sum()), tail_score


def choose_match(grid, goal):
    eligible = [(tau, correct, recall) for tau, correct, recall in grid if recall >= goal]
    candidate = min(eligible, key=lambda point: (-point[1], point[0])) if eligible else min(
        grid, key=lambda point: (abs(point[2] - goal), point[0]))
    return bool(eligible), candidate


def freeze_comparisons(protocol, data, rows, baseline_refs):
    pairs = []
    for split, seed in MATRIX:
        key = f"s{split}_t{seed}"
        _, frame, counts, _ = data[split]
        pair_rows = subset(rows, split, seed)
        base = baseline_refs[key]
        outputs = bound_output(base, frame, "val")
        y, z = outputs["labels"], outputs["logits"]
        support = np.bincount(y, minlength=C)
        prior = counts / counts.sum()
        tail = np.flatnonzero(group_map(counts) == "tail")
        grid = [(tau, *validation_point(y, predict(z, prior, tau), tail, support)) for tau in GRID]
        methods = []
        for row in pair_rows:
            selected = {k: row[k] for k in ("tau", "run", "best_sha256", "val_sha256",
                                           "selected_epoch", "configuration_sha256", "run_id")}
            pred = bound_output(selected, frame, "val")["logits"].argmax(1)
            correct, goal = validation_point(y, pred, tail, support)
            matched, (tau, other_correct, other_recall) = choose_match(grid, goal)
            methods.append(dict(selected, validation_n_correct=correct, validation_tail_recall=float(goal),
                                matched=matched, matched_tau=tau if matched else None,
                                nearest_tau=tau if not matched else None,
                                reference_validation_n_correct=other_correct,
                                reference_validation_tail_recall=float(other_recall),
                                reference_minus_train_validation_tail_pp=100 * float(other_recall - goal)))
        decision = read(BASE / base["run"] / "decision_selection.json")
        require(file_hash(BASE / base["run"] / "decision_selection.json") ==
                base["historic_decision_sha256"], f"Official selection changed: {key}")
        pairs.append(dict(split_seed=split, train_seed=seed, baseline=dict(base,
                          test_sha256=decision["binding"]["output_hashes"]["test"]),
                          posthoc_grid=[dict(tau=tau, n_correct=correct, n=len(y), tail_recall=float(recall))
                                       for tau, correct, recall in grid], training=methods))
    values = dict(protocol_sha256=file_hash(OUT / "protocol.json"),
                  evaluation_code_sha256=file_hash(RECIPE / "evaluate.py"),
                  validation_only=True, checkpoint_selection=protocol["checkpoint_selection"],
                  matching_rule=protocol["prior_match"], test_sweep=protocol["test_sweep"],
                  unmatched_rule=protocol["unmatched"], pairings=pairs)
    freeze(OUT / "comparison_frozen.json", values)
    return values


def export_test(binding, data, cfg, seed, frozen_digest):
    split_path, frame, _, _ = data
    run = BASE / binding["run"]
    best_path = run / "best.pt"
    require(file_hash(best_path) == binding["best_sha256"], f"Best checkpoint changed: {run.name}")
    path = run / "outputs" / "test.npz"
    seal = run / "TEST_COMPLETE.json"
    if seal.exists():
        merged = read(seal)
        require(merged["comparison_sha256"] == frozen_digest and
                merged["best_sha256"] == binding["best_sha256"] and
                merged["test_sha256"] == file_hash(path), f"Test binding changed: {run.name}")
        return load_output(path, frame, "test"), merged["test_sha256"]
    ds = CharacterDataset(cfg["raw_dir"], split_path, "test", cfg["image_size"])
    model, _ = restore_checkpoint(best_path, cfg["device"])
    loader = make_loader(ds, cfg["batch_size"], seed, False, cfg["workers"])
    result = export_outputs(model, loader, cfg["device"])
    validate_output(result, frame, "test", C)
    temp = path.with_suffix(".npz.tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **result)
    os.replace(temp, path)
    digest = file_hash(path)
    save_json(seal, dict(test_sha256=digest, best_sha256=binding["best_sha256"],
                        comparison_sha256=frozen_digest, n=len(result["labels"])))
    return result, digest


def test_metrics(y, pred, groups, support):
    predicted = np.bincount(pred, minlength=C)
    correct = np.bincount(y[y == pred], minlength=C)
    recall = correct / support
    precision = np.divide(correct, predicted, out=np.zeros(C), where=predicted > 0)
    tail = groups == "tail"
    metrics = dict(n=len(y), n_correct=int(correct.sum()), accuracy=correct.sum() / len(y),
                   balanced_accuracy=recall.mean(), tail_precision=precision[tail].mean(),
                   **{f"{g}_recall": recall[groups == g].mean() for g in GROUPS})
    return metrics, correct, predicted, recall, precision


def append_csv(stream, frame):
    frame.to_csv(stream, index=False, header=stream.tell() == 0)


def finish_tables(work, metric_rows, flow_rows, overlaps, pairs):
    metrics = pd.DataFrame(metric_rows)
    pd.DataFrame(flow_rows).to_csv(work / "error_flows.csv", index=False)
    pd.DataFrame(overlaps).to_csv(work / "matched_error_overlap.csv", index=False)
    metrics.to_csv(work / "run_metrics.csv", index=False)
    deltas = pd.DataFrame(pairs)
    deltas.to_csv(work / "paired_deltas.csv", index=False)
    delta_columns = [name for name in deltas if name.endswith("_pp") and name.startswith("delta_")]
    by_split = deltas.groupby(["train_tau", "reference", "split_seed"])[delta_columns].agg(
        ["count", "mean", "std"]).reset_index()
    by_split.columns = ["_".join(filter(None, name)) for name in by_split.columns]
    by_split.to_csv(work / "paired_by_split.csv", index=False)
    average_columns = [f"{key}_mean" for key in delta_columns]
    across = by_split.groupby(["train_tau", "reference"])[average_columns].agg(["mean", "count"]).reset_index()
    across.columns = ["_".join(filter(None, name)) for name in across.columns]
    across.to_csv(work / "paired_equal_split.csv", index=False)
    curve_metrics = ["accuracy", "tail_recall", "balanced_accuracy", "head_recall", "medium_recall", "tail_precision"]
    by_tau = metrics[metrics.method != "posthoc_historic"]
    curve = (by_tau.groupby(["method", "tau", "split_seed"])[curve_metrics].mean()
             .groupby(["method", "tau"]).mean().reset_index())
    historical = metrics[metrics.method == "posthoc_historic"]
    historic_mean = historical.groupby("split_seed")[curve_metrics].mean().mean()
    curve = pd.concat([curve, historic_mean.to_frame().T.assign(method="posthoc_historic")],
                      ignore_index=True)
    curve.to_csv(work / "tradeoff.csv", index=False)
    plot_tradeoff(curve, work)


def plot_tradeoff(curve, work):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    post = curve[curve.method == "posthoc_grid"].sort_values("tau")
    training = curve[curve.method == "train_prior"].sort_values("tau")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for ax, subset, title in ((axes[0], post, "Full prediction-time grid"),
                               (axes[1], post[post.tau <= 1.5], "Prediction-time strengths 0–1.5")):
        ax.plot(100 * subset.tail_recall, 100 * subset.accuracy, "o-", label="Prediction-time")
        ax.plot(100 * training.tail_recall, 100 * training.accuracy, "s", label="Training-time")
        historic = curve[curve.method == "posthoc_historic"]
        if not historic.empty:
            ax.scatter(100 * historic.tail_recall, 100 * historic.accuracy, marker="D",
                       label="Historical setting")
        for _, row in training.iterrows():
            ax.annotate(f"{row.tau:g}", (100 * row.tail_recall, 100 * row.accuracy),
                        xytext=(3, 5), textcoords="offset points", fontsize=8)
        ax.set(title=title, xlabel="Tail recall (%)", ylabel="Top-1 accuracy (%)")
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    fig.savefig(work / "tradeoff.png", dpi=180)
    fig.savefig(work / "tradeoff.pdf")
    plt.close(fig)


def evaluate():
    require((OUT / "TRAINING_COMPLETE.json").exists(), "Training has not finished")
    protocol, datasets = configure()
    rows = read(OUT / "ledger.json")
    base = read(OUT / "baseline_references.json")
    require(len(rows) == 36 and all(row["validation_verified"] for row in rows),
            "Training matrix has missing validation verification")
    frozen = freeze_comparisons(protocol, datasets, rows, base)
    frozen_digest = file_hash(OUT / "comparison_frozen.json")
    work = OUT / "test_tables.in_progress"
    work.mkdir(exist_ok=True)
    if (OUT / "test_tables").exists():
        sealed = read(OUT / "test_tables" / "EVAL_COMPLETE.json")
        require(sealed["comparison_sha256"] == frozen_digest and
                all(file_hash(OUT / "test_tables" / name) == digest for name, digest in sealed["artifacts"].items()),
                "Completed test evaluation changed")
        return
    torch.set_num_threads(protocol["config"]["cpu_threads"])
    labels = pd.read_csv(BASE / "data/meta/manifest.csv", dtype=str).set_index("class_id")
    chars_by_id = labels.char[~labels.index.duplicated()].to_dict()
    metrics, flows, overlap, deltas = [], [], [], []
    with gzip.open(work / "predictions.csv.gz", "wt", encoding="utf-8", newline="") as predictions, \
            gzip.open(work / "per_class.csv.gz", "wt", encoding="utf-8", newline="") as per_class, \
            gzip.open(work / "matched_error_images.csv.gz", "wt", encoding="utf-8", newline="") as error_images:
        for pair in frozen["pairings"]:
            split, seed = pair["split_seed"], pair["train_seed"]
            context = dict(split_seed=split, train_seed=seed)
            data = datasets[split]
            _, frame, counts, mapping = data
            group = group_map(counts)
            classes = np.array([mapping[i] for i in range(C)])
            chars = np.array([chars_by_id[class_id] for class_id in classes], dtype=object)
            test = frame[frame.split == "test"]
            arrays = bound_output(pair["baseline"], frame, "test")
            y, logits = arrays["labels"], arrays["logits"]
            raw = logits.argmax(1)
            original_correct = raw == y
            support = np.bincount(y, minlength=C)
            prior = counts / counts.sum()
            post = {tau: predict(logits, prior, tau) for tau in GRID}
            truth = pd.DataFrame(dict(path=arrays["paths"], dup_group=test.dup_group.to_numpy(),
                                      true_label=y, true_class_id=classes[y], true_char=chars[y],
                                      raw_prediction=raw, raw_class_id=classes[raw], raw_char=chars[raw],
                                      group=group[y], **context))

            def record(method, tau, pred, emit_predictions=True):
                scores, correct, predicted, rec, prec = test_metrics(y, pred, group, support)
                identity = dict(method=method, tau=tau, **context)
                metrics.append(dict(identity, **scores))
                harmful = original_correct & (pred != y)
                helpful = ~original_correct & (pred == y)
                for name in (*GROUPS, "head_medium", "all"):
                    mask = (np.ones(len(y), dtype=bool) if name == "all" else
                            group[y] != "tail" if name == "head_medium" else group[y] == name)
                    n_original = int((original_correct & mask).sum())
                    count_bad = int((harmful & mask).sum())
                    flows.append(dict(identity, group=name, original_correct=n_original,
                                      harmful=count_bad, helpful=int((helpful & mask).sum()),
                                      harmful_rate=count_bad / n_original if n_original else None))
                if emit_predictions:
                    append_csv(predictions, truth.assign(method=method, tau=tau,
                              predicted_label=pred, predicted_class_id=classes[pred], predicted_char=chars[pred]))
                    append_csv(per_class, pd.DataFrame(dict(identity, label=np.arange(C), class_id=classes,
                              char=chars, group=group, train_images=counts, support=support, predicted=predicted,
                              true_positive=correct, recall=rec, precision=prec)))
                return scores, harmful

            raw_result = record("raw", 0, raw)
            post_results = {tau: record("posthoc_grid", tau, pred) for tau, pred in post.items()}
            official = pair["baseline"]["historic_tau"]
            official_result = record("posthoc_historic", official, post[official],
                                     emit_predictions=False)
            for selected, ledger_row in zip(pair["training"], subset(rows, split, seed)):
                tau = selected["tau"]
                outputs, digest = export_test(selected, data, protocol["config"], seed, frozen_digest)
                pred = outputs["logits"].argmax(1)
                trained, training_errors = record("train_prior", tau, pred)
                match_tau = selected["matched_tau"]
                refs = {"raw": (0, raw_result), "fixed_075": (0.75, post_results[0.75]),
                        "historical": (official, official_result)}
                if match_tau is not None:
                    refs["matched"] = (match_tau, post_results[match_tau])
                for name, (ref_tau, (reference, reference_errors)) in refs.items():
                    delta = dict(train_tau=tau, reference=name, reference_tau=ref_tau, **context)
                    for metric in ("accuracy", "balanced_accuracy", "tail_recall", "head_recall",
                                   "medium_recall", "tail_precision"):
                        delta[f"delta_{metric}_pp"] = 100 * (trained[metric] - reference[metric])
                    relevant = group[y] != "tail"
                    n = int((original_correct & relevant).sum())
                    a, b = int((training_errors & relevant).sum()), int((reference_errors & relevant).sum())
                    delta.update(delta_head_medium_harmful_rate_pp=100 * (a - b) / n if n else None,
                                 train_head_medium_harmful=a, reference_head_medium_harmful=b,
                                 within_historical_020pp_accuracy_budget=
                                 trained["n_correct"] >= raw_result[0]["n_correct"] - len(y) // 500)
                    if name == "matched":
                        delta.update(posthoc_minus_train_test_tail_pp=100 * (reference["tail_recall"] -
                                     trained["tail_recall"]),
                                     posthoc_minus_train_validation_tail_pp=
                                     selected["reference_minus_train_validation_tail_pp"])
                    deltas.append(delta)
                if match_tau is not None:
                    ref_errors = post_results[match_tau][1]
                    for kind, flagged in (("shared", training_errors & ref_errors),
                                          ("training_only", training_errors & ~ref_errors),
                                          ("posthoc_only", ref_errors & ~training_errors)):
                        overlap.extend(dict(context, train_tau=tau, matched_tau=match_tau, kind=kind, group=g,
                                            count=int((flagged & (group[y] == g)).sum())) for g in GROUPS)
                        append_csv(error_images, truth[flagged].assign(
                            train_tau=tau, matched_tau=match_tau, kind=kind,
                            training_predicted_class_id=classes[pred[flagged]],
                            posthoc_predicted_class_id=classes[post[match_tau][flagged]]))
                ledger_row.update(test_verified=True, test_sha256=digest, status="test_verified")
                persist_ledger(rows)
            print(f"Test verified s{split}_t{seed}", flush=True)
    finish_tables(work, metrics, flows, overlap, deltas)
    save_json(work / "EVAL_COMPLETE.json", dict(comparison_sha256=frozen_digest, model_count=36,
              artifacts={p.name: file_hash(p) for p in sorted(work.iterdir()) if p.name != "EVAL_COMPLETE.json"}))
    work.rename(OUT / "test_tables")


if __name__ == "__main__":
    evaluate()
