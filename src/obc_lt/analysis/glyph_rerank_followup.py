"""Freeze and execute the owner-specified validation and test follow-up."""
import json
import resource
import shutil
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from obc_lt.analysis.glyph_rerank import (
    BASELINE_CONFIG, METHODS, PILOT, cases, count_results, feature_layout, hog_cache,
    load_baseline, paired_results, partition_candidates, prediction_table, reorder, score_glyphs,
    split_inputs, templates,
)
from obc_lt.analysis.validation_diagnostics import MATRIX, outcome_codes, read_json
from obc_lt.common import environment, file_hash, load_config, save_json

CONFIG = Path("experiments/configs/glyph_rerank_followup.yaml")
MAIN_PROTOCOL = Path("experiments/overnight/protocol.json")
MANIFEST = Path("data/meta/manifest.csv")
PILOT_PREDICTIONS = "diagnostic_main_v2_s42_t0_predictions.csv.gz"
CODE = (
    "scripts/run_glyph_rerank.py",
    "src/obc_lt/analysis/glyph_rerank_followup.py",
    "src/obc_lt/analysis/glyph_rerank.py",
    "src/obc_lt/analysis/validation_diagnostics.py",
    "src/obc_lt/baselines/hog_pca.py",
    "src/obc_lt/decision/rules.py",
    "src/obc_lt/common.py",
)


def run_name(split, seed):
    return f"main_v2_s{split}_t{seed}"


def signatures(base, paths):
    return {str(path): file_hash(base / path) for path in paths}


def package_versions():
    return {name: version(name) for name in ("numpy", "pandas", "Pillow", "scikit-image")}


def freeze(root, output):
    lock_path = output / "followup_lock.json"
    if lock_path.exists():
        raise FileExistsError(f"Follow-up is already frozen: {lock_path}")
    config = load_config(root / CONFIG)
    grid = config["matrix"]
    matrix = [(s, t) for s in grid["split_seeds"] for t in grid["training_seeds"]]
    weight = config["fixed_followup_weight"]
    pilot = read_json(output / "pilot/selection.json")
    verification = read_json(output / "pilot/verification.json")
    pilot_files = ("selection.json", "metrics.csv", PILOT_PREDICTIONS)
    pilot_digests = signatures(output / "pilot", (*pilot_files, "verification.json"))
    if (matrix != MATRIX or not np.isfinite(weight) or weight <= 0
            or config["methods"]["A"]["weight"] != 0
            or any(config["methods"][m]["weight"] != weight for m in METHODS)
            or config["evaluation"]["validation_performance_gate"] is not False
            or pilot["selected_weight"] != config["pilot_selected_weight"]
            or pilot["nonzero_diagnostic_weight"] != weight
            or any(pilot_digests[p] != verification["evidence_sha256"][p] for p in pilot_files)):
        raise ValueError("The named follow-up, coverage, or archived pilot evidence is inconsistent")
    historical = read_json(root / MAIN_PROTOCOL)
    metadata = [MANIFEST, CONFIG, BASELINE_CONFIG, MAIN_PROTOCOL]
    for split in grid["split_seeds"]:
        folder = Path("data/meta/splits") / f"split_s{split}"
        metadata.extend(folder / p for p in ("split.csv", "labels.json", "train_counts.json", "groups.json"))
        if file_hash(root / folder / "split.csv") != historical["split_hashes"][str(split)]:
            raise ValueError(f"Mismatch with main-study split {split}")

    declared = {}
    for split, seed in matrix:
        name = run_name(split, seed)
        folder = Path("experiments/runs") / name
        selection_path = folder / "decision_selection.json"
        marker_path = folder / "EVAL_COMPLETE.json"
        selection = read_json(root / selection_path)
        marker = read_json(root / marker_path)
        binding = selection["binding"]
        if (selection["selection_split"] != "val" or selection["test_used_for_selection"]
                or binding["protocol_hash"] != historical["protocol_hash"]):
            raise ValueError(f"Main-study validation decision is not bound: {name}")
        metadata.extend((selection_path, marker_path))
        # Expected hashes come from frozen main-study records. No test artifact is opened here.
        declared[name] = dict(
            tau=selection["tau"],
            val_npz={"path": str(folder / "outputs/val.npz"), "sha256": binding["output_hashes"]["val"]},
            test_npz={"path": str(folder / "outputs/test.npz"), "sha256": binding["output_hashes"]["test"]},
            test_history={"path": str(folder / "predictions.csv"), "sha256": marker["predictions_sha256"]},
        )
    env = environment()
    save_json(lock_path, dict(
        frozen_at=env["started_at"], environment=env, package_versions=package_versions(),
        matrix=matrix, config=config, code_sha256=signatures(root, CODE),
        metadata_sha256=signatures(root, metadata), pilot_sha256=pilot_digests,
        declared_runs=declared, data_access="test bytes first read at locked test evaluation",
        hog=load_config(root / BASELINE_CONFIG)["hog"],
    ))
    print(f"Fixed weight {weight:g} and input bindings before test access: {lock_path}", flush=True)


def load_lock(root, output):
    lock = read_json(output / "followup_lock.json")
    for base, key in ((root, "code_sha256"), (root, "metadata_sha256"), (output / "pilot", "pilot_sha256")):
        if signatures(base, lock[key]) != lock[key]:
            raise ValueError(f"Frozen files changed: {key}")
    if package_versions() != lock["package_versions"]:
        raise ValueError("Frozen evaluation package versions differ")
    return lock


def check_historical_prior(path, part, candidates, scores, class_ids, groups, atol, meta):
    table = pd.read_csv(path, dtype={"class_id": str, "predicted_class_id": str})
    saved = table[table.method.eq("prior")]
    labels = part.label.to_numpy()
    expected = dict(path=part.path, label=labels, class_id=part.class_id, dup_group=part.dup_group,
                    source=part.source, group=groups[labels], predicted_label=candidates[:, 0],
                    predicted_class_id=class_ids[candidates[:, 0]], correct=candidates[:, 0] == labels,
                    **{key: np.repeat(value, len(part)) for key, value in meta.items()})
    for col, values in expected.items():
        if not np.array_equal(saved[col], values):
            raise ValueError(f"Historical A column {col} differs: {path}")
    prior_candidates = np.asarray(saved.top5_labels.map(json.loads).tolist())
    prior_scores = np.asarray(saved.top5_scores.map(json.loads).tolist())
    if (not np.array_equal(prior_candidates, candidates)
            or not np.allclose(prior_scores, scores, atol=atol, rtol=0)):
        raise ValueError(f"Historical A top-five ranking or score differs: {path}")
    return float(np.max(np.abs(prior_scores - scores)))


def fixed_rankings(candidates, scores, glyph, reasons, weight):
    order, effective = {}, {}
    for method in METHODS:
        order[method], effective[method] = reorder(scores, glyph[method], reasons[method], weight)
        ranked = np.take_along_axis(candidates, order[method], axis=1)
        if not np.array_equal(np.sort(ranked, axis=1), np.sort(candidates, axis=1)):
            raise ValueError(f"{method} changed the candidate set")
    return order, effective


def measurements(meta, candidates, orders, labels, groups, support, weight):
    predictions = {"A": candidates[:, 0], **{m: candidates[np.arange(len(labels)), orders[m][:, 0]]
                                             for m in METHODS}}
    metrics, flows = [], []
    for method, predicted in predictions.items():
        outcome = outcome_codes(labels, predictions["A"], predicted)
        result, by_group, tail = count_results(labels, groups, support, candidates, predicted, outcome)
        if method == "A":
            baseline, baseline_tail = result, tail
        net = by_group[0]["net_corrected"]
        if result["n_correct"] - baseline["n_correct"] != net or result["top5_accuracy"] != baseline["top5_accuracy"]:
            raise ValueError(f"Invalid counts for {meta['run_id']}/{method}")
        method_meta = dict(**meta, method=method, weight=0. if method == "A" else weight)
        metrics.append(dict(**method_meta, **result, **{k: by_group[0][k] for k in (
            "n_images", "corrected", "harmed", "wrong_to_wrong", "net_corrected")},
            delta_accuracy_pp=100 * net / len(labels), delta_tail_recall_pp=float(100 * (tail - baseline_tail))))
        flows.extend(dict(**method_meta, **row) for row in by_group)
    return metrics, flows


def write_summary(metrics, flows, weight, out):
    frame = pd.DataFrame(metrics)
    frame.to_csv(out / "metrics.csv", index=False)
    paired_results(frame, weight, out)
    events = pd.DataFrame(flows)
    events.to_csv(out / "error_flows.csv", index=False)
    fields = ["n_images", "initial_correct", "initial_rank_2_to_5", "initial_outside_top5",
              "corrected", "harmed", "wrong_to_wrong", "net_corrected"]
    for keys, filename in ((["method", "group"], "pooled_error_flows.csv"),
                           (["split_seed", "method", "group"], "split_error_flows.csv")):
        totals = events.groupby(keys, sort=False)[fields].sum().reset_index()
        totals["rescue_rate"] = totals.corrected / totals.initial_rank_2_to_5.replace(0, np.nan)
        totals["harm_rate"] = totals.harmed / totals.initial_correct.replace(0, np.nan)
        totals.to_csv(out / filename, index=False)


def evaluate(root, output, cache, stage):
    began = time.perf_counter()
    lock = load_lock(root, output)
    test = stage == "test"
    partition = "test" if test else "val"
    stage_dir = output / stage
    stage_dir.mkdir(parents=True, exist_ok=False)
    lock_sha = file_hash(output / "followup_lock.json")
    matrix = [tuple(pair) for pair in lock["matrix"]]
    weight = lock["config"]["fixed_followup_weight"]
    env = environment()
    manifest = pd.read_csv(root / MANIFEST, dtype={"class_id": str},
                           usecols=["path", "class_id", "source", "sha1", "dup_group"]).set_index("path")
    cfg = load_config(root / BASELINE_CONFIG)
    hog = lock["hog"]
    raw = root / cfg["raw_dir"]
    layout = feature_layout(hog)
    split_context = {split: split_inputs(root, split, manifest) for split in sorted({s for s, _ in matrix})}
    requested = {}
    for frame, *_ in split_context.values():
        requested.update(frame[frame.split.isin(["train", partition])].set_index("path").sha1)
    previous = [cache / "pilot"]
    if test:
        previous.append(cache / "cross-validation")
    feature_index, cache_stats = hog_cache(
        raw, requested, cache / stage, hog,
        {"hog": hog, "versions": {p: lock["package_versions"][p] for p in ("numpy", "scikit-image", "Pillow")},
         "hog_image_sha256": lock["code_sha256"]["src/obc_lt/baselines/hog_pca.py"]}, previous)

    all_metrics, all_flows, coverage, audit, tables = [], [], [], [], []
    train_references = {}
    for split, (frame, counts, groups, class_ids, _) in split_context.items():
        train = frame[frame.split.eq("train")]
        part = frame[frame.split.eq(partition)].reset_index(drop=True)
        support = np.bincount(part.label.to_numpy(), minlength=len(counts))
        if np.any(support == 0):
            raise ValueError(f"Missing {partition} class in split {split}")
        references = templates(train, feature_index, layout, len(counts))
        train_references[split] = train.groupby("class_id").path.min().to_dict()
        for _, seed in [pair for pair in matrix if pair[0] == split]:
            name = run_name(split, seed)
            print(f"Evaluating {name}: {len(part):,} {partition} images, A / B / C", flush=True)
            meta = dict(run_id=name, split_seed=split, train_seed=seed)
            inputs = lock["declared_runs"][name]
            archived = inputs[f"{partition}_npz"]
            historical_rows = 0
            score_diff = None
            if test:
                candidates, scores = partition_candidates(root / archived["path"], part, counts,
                                                           inputs["tau"], archived["sha256"])
                history = inputs["test_history"]
                path = root / history["path"]
                if file_hash(path) != history["sha256"]:
                    raise ValueError(f"Historical predictions changed for {name}")
                score_diff = check_historical_prior(path, part, candidates, scores, class_ids, groups,
                                                    lock["config"]["evaluation"]["historical_A_score_atol"], meta)
                historical_rows = len(part)
            else:
                folder = root / "experiments/runs" / name
                candidates, scores, original = load_baseline(folder, part, counts, support)
                if original["val_sha256"] != archived["sha256"] or original["tau"] != inputs["tau"]:
                    raise ValueError(f"Validation replay differs from lock: {name}")

            glyph, reasons, facts = score_glyphs(name, candidates, scores, part, feature_index, references, layout)
            orders, effective = fixed_rankings(candidates, scores, glyph, reasons, weight)
            metrics, flows = measurements(meta, candidates, orders, part.label.to_numpy(), groups, support, weight)
            table = prediction_table(part, class_ids, candidates, scores, glyph, reasons, orders, effective, meta, weight)
            prediction_file = f"{name}_predictions.csv.gz"
            prediction_path = stage_dir / prediction_file
            verified_pilot = not test and (split, seed) == PILOT
            if verified_pilot:
                pilot_path = output / "pilot" / PILOT_PREDICTIONS
                old = pd.read_csv(pilot_path, keep_default_na=False, dtype={"class_id": str})
                pd.testing.assert_frame_equal(table.reset_index(drop=True), old, check_dtype=False, check_exact=True)
                shutil.copyfile(pilot_path, prediction_path)
            else:
                table.to_csv(prediction_path, index=False, compression={"method": "gzip", "mtime": 0})
            for row in metrics:
                method = row["method"]
                method_file = f"evaluations/{name}_{method}.json"
                rows = [entry for entry in flows if entry["method"] == method]
                save_json(stage_dir / method_file, dict(
                    partition=partition, locked_config_sha256=lock_sha, **row,
                    groups=rows, predictions=prediction_file,
                ))
                coverage.append(dict(partition=partition, **meta, method=method, weight=row["weight"],
                                     n_images=len(part), n_classes=len(counts),
                                     source="pilot_8_verified_and_reused" if verified_pilot else "evaluated",
                                     predictions=prediction_file, evaluation=method_file,
                                     source_array_sha256=archived["sha256"],
                                     historical_A_rows_matched=historical_rows,
                                     candidate_sets_matched=True))
            audit.append(dict(**meta, **facts, tau=inputs["tau"], train_images=len(train),
                              source_array_sha256=archived["sha256"], historical_A_rows=historical_rows,
                              historical_A_max_score_difference=score_diff,
                              pilot_exact_table_match=verified_pilot, prediction_sha256=file_hash(prediction_path)))
            all_metrics.extend(metrics)
            all_flows.extend(flows)
            tables.append(table)

    pd.DataFrame(coverage).to_csv(stage_dir / "coverage.csv", index=False)
    write_summary(all_metrics, all_flows, weight, stage_dir)
    cases(tables, train_references, raw, stage_dir, "", partition="test" if test else "validation")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    save_json(stage_dir / "provenance.json", dict(
        partition=partition, locked_config_sha256=lock_sha, fixed_weight=weight, environment=env,
        matrix=matrix, evaluation_count=len(coverage), test_outputs_accessed=test, runs=audit,
        cache=cache_stats, wall_seconds=time.perf_counter() - began,
        peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
    ))
    print(f"Completed {len(matrix)} {partition} runs and {len(coverage)} evaluations: {stage_dir}", flush=True)
