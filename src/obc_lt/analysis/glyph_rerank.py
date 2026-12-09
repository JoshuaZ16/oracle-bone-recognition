"""Evaluate HOG evidence within the main study's frozen top five."""
import hashlib
import io
import json
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from obc_lt.analysis.validation_diagnostics import GROUPS, read_json, outcome_codes
from obc_lt.baselines.hog_pca import hog_image
from obc_lt.common import environment, file_hash, load_config, save_json
from obc_lt.decision.rules import prior_correct, topk

PILOT = (42, 0)
WEIGHTS = (0., .5, 1., 2., 4., 8.)
METHODS = ("B", "C")
BATCH = 512
CASE_OUTCOMES = ("corrected", "harmed")
BASELINE_CONFIG = Path("experiments/configs/baseline_hog.yaml")


def split_inputs(root, split, manifest):
    folder = root / "data/meta/splits" / f"split_s{split}"
    files = [folder / name for name in ("split.csv", "labels.json", "train_counts.json", "groups.json")]
    frame = pd.read_csv(files[0], dtype={"class_id": str})
    mapping, train_counts, frozen_groups = map(read_json, files[1:])
    class_ids = np.array([mapping[str(i)] for i in range(len(mapping))])
    checked = frame.join(manifest, on="path", validate="one_to_one", rsuffix="_manifest")
    if (len(class_ids) != 1466 or len(set(class_ids)) != len(class_ids)
            or set(frame.split) != {"train", "val", "test"}
            or frame.dup_group.isna().any() or checked.sha1.isna().any()
            or not frame.class_id.eq(frame.label.astype(str).map(mapping)).all()
            or not checked.class_id.eq(checked.class_id_manifest).all()
            or not checked.dup_group.eq(checked.dup_group_manifest).all()
            or frame.groupby("dup_group").split.nunique().gt(1).any()):
        raise ValueError(f"Class, path, or duplicate-group mismatch in split {split}")
    counts = np.bincount(frame.loc[frame.split.eq("train"), "label"], minlength=len(class_ids))
    groups = np.select([counts >= 80, counts >= 21], GROUPS[:2], default="tail")
    if (np.any(counts == 0)
            or not np.array_equal(counts, [train_counts[str(i)] for i in range(len(class_ids))])
            or not all(np.array_equal(np.flatnonzero(groups == group), frozen_groups[group])
                       for group in GROUPS)):
        raise ValueError(f"Frozen training counts/groups disagree in split {split}")
    hashes = {str(path.relative_to(root)): file_hash(path) for path in files}
    return checked, counts, groups, class_ids, hashes


def batches(size):
    for start in range(0, size, BATCH):
        yield slice(start, start + BATCH)


def feature_layout(hog):
    cells = hog["cells_per_block"]
    blocks = hog["image_size"] // hog["pixels_per_cell"] - cells + 1
    return (blocks, blocks, cells, cells, hog["orientations"])


def image_hog(raw, path, sha1, params):
    data = (raw / path).read_bytes()
    if hashlib.sha1(data).hexdigest() != sha1:
        raise ValueError(f"Image hash disagrees with manifest: {path}")
    features = hog_image((io.BytesIO(data), *params))
    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite HOG: {path}")
    return features


def hog_cache(raw, requested, cache_dir, hog, extractor, previous=()):
    """Use only the requested paths. A later stage can reuse prior per-image HOG."""
    started = time.perf_counter()
    cache_dir.mkdir(parents=True, exist_ok=True)
    index = {}
    facts = []
    sources = [*previous, cache_dir]
    pending = requested
    extracted_seconds = 0.
    for directory in sources:
        features_path = directory / "features.npy"
        index_path = directory / "index.json"
        new_count = 0
        if index_path.exists():
            spec = read_json(index_path)
            if spec["extractor"] != extractor or file_hash(features_path) != spec["features_sha256"]:
                raise ValueError(f"Invalid or incompatible HOG cache: {directory}")
        elif directory == cache_dir and pending:
            print(f"Extracting HOG from {len(pending):,} manifest-verified images", flush=True)
            began = time.perf_counter()
            dim = int(np.prod(feature_layout(hog)))
            temp_path = directory / "features.tmp.npy"
            dest = np.lib.format.open_memmap(
                temp_path, mode="w+", dtype=np.float32, shape=(len(pending), dim))
            ordered = list(pending.items())
            params = tuple(hog[key] for key in ("image_size", "orientations", "pixels_per_cell",
                                                "cells_per_block"))

            def extract(entry):
                return image_hog(raw, *entry, params)

            with ThreadPoolExecutor(max_workers=4) as pool:
                for section in batches(len(ordered)):
                    dest[section] = list(pool.map(extract, ordered[section]))
            dest.flush()
            del dest
            extracted_seconds = time.perf_counter() - began
            temp_path.replace(features_path)
            spec = dict(extractor=extractor, paths=ordered, features_sha256=file_hash(features_path))
            save_json(index_path, spec)
            new_count = len(pending)
        else:
            continue
        features = np.load(features_path, mmap_mode="r", allow_pickle=False)
        if (features.dtype != np.float32
                or features.shape != (len(spec["paths"]), int(np.prod(feature_layout(hog))))):
            raise ValueError(f"HOG cache shape differs: {directory}")
        for i, (path, sha1) in enumerate(spec["paths"]):
            if path in pending and pending[path] == sha1:
                index[path] = (features, i)
        matched = len(pending)
        pending = {p: h for p, h in pending.items() if p not in index}
        facts.append(dict(directory=str(directory), feature_bytes=features_path.stat().st_size,
                          cache_bytes=features_path.stat().st_size + index_path.stat().st_size,
                          matched_images=matched - len(pending), extracted_images=new_count,
                          features_sha256=spec["features_sha256"], index_sha256=file_hash(index_path)))
    if pending:
        raise ValueError(f"HOG missing for {len(pending)} images, first: {next(iter(pending))}")
    return index, dict(sources=facts, requested_images=len(requested),
                       seconds=time.perf_counter() - started, extracted_seconds=extracted_seconds)


def unit_rows(values):
    norm = np.linalg.norm(values, axis=1, keepdims=True)
    return np.divide(values, norm, out=np.zeros_like(values), where=norm != 0)


def descriptors(index, paths, layout):
    values = np.stack([arr[row] for arr, row in (index[p] for p in paths)]).astype(np.float64)
    directions = values.reshape(-1, *layout).mean(axis=(1, 2, 3, 4))
    return unit_rows(values), unit_rows(directions)


def templates(train, index, layout, nclasses):
    sums = [np.zeros((nclasses, dim)) for dim in (int(np.prod(layout)), layout[-1])]
    # Every image contributes 1 / group size, then each group contributes equally to its class.
    weights = 1. / train.groupby(["label", "dup_group"]).path.transform("size").to_numpy()
    group_counts = train.groupby("label").dup_group.nunique().reindex(range(nclasses)).to_numpy()
    paths, labels = train.path.to_numpy(), train.label.to_numpy()
    for section in batches(len(train)):
        for total, features in zip(sums, descriptors(index, paths[section], layout)):
            np.add.at(total, labels[section], features * weights[section, None])
    return [unit_rows(total / group_counts[:, None]) for total in sums]


def similarities(index, paths, candidates, references, layout):
    glyph = {method: np.empty(candidates.shape) for method in METHODS}
    reasons = {method: np.empty(len(paths), dtype="U40") for method in METHODS}
    for section in batches(len(paths)):
        for method, query, template in zip(METHODS, descriptors(index, paths[section], layout), references):
            target = template[candidates[section]]
            glyph[method][section] = np.einsum("ij,ikj->ik", query, target)
            zero_query = ~query.any(axis=1)
            zero_template = (~target.any(axis=2)).any(axis=1)
            reasons[method][section] = np.select(
                [zero_query & zero_template, zero_query, zero_template],
                ["zero_query_and_candidate_template", "zero_query", "zero_candidate_template"],
                default="")
    return glyph, reasons


def reorder(scores, glyph, reasons, weight):
    fused = scores + weight * glyph
    fused[reasons != ""] = scores[reasons != ""]
    return topk(fused), fused


def partition_candidates(path, part, counts, tau, expected_sha):
    sha = file_hash(path)
    if sha != expected_sha:
        raise ValueError(f"Saved scores hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as data:
        logits, paths, labels = data["logits"], data["paths"], data["labels"]
    if (logits.shape != (len(part), len(counts)) or not np.isfinite(logits).all()
            or not np.array_equal(paths, part.path) or not np.array_equal(labels, part.label)):
        raise ValueError(f"Array alignment mismatch: {path}")
    scores, candidates = prior_correct(logits, counts / counts.sum(), tau)
    return candidates, np.take_along_axis(scores, candidates, axis=1)


def load_baseline(folder, part, counts, support):
    selection_path = folder / "decision_selection.json"
    selection = read_json(selection_path)
    path = folder / "outputs/val.npz"
    sha = selection["binding"]["output_hashes"]["val"]
    if selection["selection_split"] != "val" or selection["test_used_for_selection"]:
        raise ValueError(f"Wrong validation binding: {folder.name}")
    tau = selection["tau"]
    candidates, scores = partition_candidates(path, part, counts, tau, sha)
    labels = part.label.to_numpy()
    search = sorted(selection["search"], key=lambda record: record["tau"])
    frozen_best = max(search, key=lambda record: record["balanced_accuracy"])
    tp = np.bincount(labels[candidates[:, 0] == labels], minlength=len(counts))
    if tau != frozen_best["tau"] or abs((tp / support).mean() - frozen_best["balanced_accuracy"]) > 1e-12:
        raise ValueError(f"Frozen validation BA mismatch: {folder.name}")
    return candidates, scores, {
        "tau": tau, "val_sha256": sha, "decision_sha256": file_hash(selection_path),
        "frozen_val_balanced_accuracy_replayed": True,
    }


def count_results(labels, group, support, candidates, prediction, outcome):
    correct = labels == prediction
    hits = (labels[:, None] == candidates).any(axis=1)
    eligible = hits & (candidates[:, 0] != labels)
    if (correct & ~hits).any():
        raise ValueError("An out-of-candidate class became correct")
    tp = np.bincount(labels[correct], minlength=len(support))
    recall = tp / support
    total = {"n_correct": int(correct.sum()), "accuracy": float(correct.mean()),
             "balanced_accuracy": float(recall.mean()), "top5_accuracy": float(hits.mean())}
    flows = []
    for name in ("all", *GROUPS):
        mask = np.ones(len(labels), dtype=bool) if name == "all" else group[labels] == name
        class_mask = np.ones(len(group), dtype=bool) if name == "all" else group == name
        corrected, harmed, wrong_to_wrong = (int(np.count_nonzero(mask & (outcome == i))) for i in range(3))
        rank_2_to_5 = int(np.count_nonzero(mask & eligible))
        initially_correct = int(np.count_nonzero(mask & (candidates[:, 0] == labels)))
        n = int(mask.sum())
        flows.append(dict(group=name, n_images=n, initial_correct=initially_correct,
                          initial_rank_2_to_5=rank_2_to_5, initial_outside_top5=n - initially_correct - rank_2_to_5,
                          corrected=corrected, harmed=harmed, wrong_to_wrong=wrong_to_wrong,
                          net_corrected=corrected - harmed,
                          rescue_rate=corrected / rank_2_to_5 if rank_2_to_5 else None,
                          harm_rate=harmed / initially_correct if initially_correct else None))
        if name != "all":
            total[f"{name}_recall"] = float(recall[class_mask].mean())
    tail = group == "tail"
    exact_tail = sum(Fraction(int(t), int(s)) for t, s in zip(tp[tail], support[tail])) / int(tail.sum())
    return total, flows, exact_tail


def score_glyphs(name, candidates, scores, part, index, references, layout):
    began = time.perf_counter()
    glyph, reasons = similarities(index, part.path.to_numpy(), candidates, references, layout)
    audit = dict(glyph_scoring_seconds=time.perf_counter() - began, n_images=len(part))
    audit["zero_query_or_template"] = {
        method: {reason: int(n) for reason, n in
                 pd.Series(reasons[method][reasons[method] != ""]).value_counts().items()}
        for method in METHODS
    }
    original = np.broadcast_to(np.arange(5), candidates.shape)
    for method in METHODS:
        order, _ = reorder(scores, glyph[method], reasons[method], 0.)
        if not np.array_equal(order, original):
            raise ValueError(f"Zero weight changed ranking for {name}/{method}")
    audit["zero_weight_full_order_equal"] = True
    return glyph, reasons, audit


def json_rows(array):
    return [json.dumps(row, separators=(",", ":")) for row in array.tolist()]


def prediction_table(part, class_ids, candidates, scores, glyph, reasons, orders, fused, metadata, weight):
    table = part[["path", "dup_group", "label", "class_id", "source"]].copy()
    table = table.assign(**metadata, weight=weight, original_candidates=json_rows(candidates),
                         original_class_ids=json_rows(class_ids[candidates]), original_scores=json_rows(scores),
                         original_rank=np.where((candidates == part.label.to_numpy()[:, None]).any(axis=1),
                                                (candidates == part.label.to_numpy()[:, None]).argmax(axis=1) + 1, 0),
                         A_top1_class_id=class_ids[candidates[:, 0]])
    for method in METHODS:
        new = np.take_along_axis(candidates, orders[method], axis=1)
        table[f"{method}_glyph_scores"] = json_rows(glyph[method])
        table[f"{method}_fused_scores"] = json_rows(fused[method])
        table[f"{method}_new_candidates"] = json_rows(new)
        table[f"{method}_new_class_ids"] = json_rows(class_ids[new])
        table[f"{method}_top1_class_id"] = class_ids[new[:, 0]]
        table[f"{method}_fallback_reason"] = reasons[method]
        codes = outcome_codes(part.label.to_numpy(), candidates[:, 0], new[:, 0])
        outcomes = (*CASE_OUTCOMES, "wrong_to_wrong", "unchanged_correct", "unchanged_wrong")
        table[f"{method}_outcome"] = np.asarray(outcomes)[codes]
    return table


def cases(predictions, train_by_split, raw, output, stem, partition="validation"):
    pool = pd.concat(predictions, ignore_index=True)
    cases = []
    counts = []
    visuals = []
    for method in METHODS:
        for outcome in CASE_OUTCOMES:
            rows = pool[pool[f"{method}_outcome"].eq(outcome)].copy()
            counts.append(dict(method=method, outcome=outcome, run_image_events=len(rows),
                               unique_groups=rows.dup_group.nunique()))
            if rows.empty:
                continue
            rows["wrong_class_id"] = rows["A_top1_class_id" if outcome == "corrected" else f"{method}_top1_class_id"]
            pair_counts = rows.groupby(["class_id", "wrong_class_id"]).dup_group.nunique().reset_index()
            pair = pair_counts.sort_values(["dup_group", "class_id", "wrong_class_id"],
                                           ascending=[False, True, True]).iloc[0]
            same_pair = rows[rows.class_id.eq(pair.class_id) & rows.wrong_class_id.eq(pair.wrong_class_id)]
            case = same_pair.sort_values(["path", "split_seed", "train_seed"]).iloc[0].to_dict()
            train = train_by_split[case["split_seed"]]
            before, after = case["A_top1_class_id"], case[f"{method}_top1_class_id"]
            case.update(method=method, outcome=outcome, pair_groups=int(pair.dup_group),
                        A_train_reference=train[before], new_train_reference=train[after])
            cases.append(case)
            labels = json.loads(case["original_class_ids"])
            scores = json.loads(case["original_scores"])
            glyph = json.loads(case[f"{method}_glyph_scores"])
            fused = json.loads(case[f"{method}_fused_scores"])
            score_text = "\n".join(f"{c}    {scores[i]:+.6f} / {glyph[i]:.6f} / {fused[i]:+.6f}"
                                   for c in (before, after) for i in (labels.index(c),))
            visuals.append((case, score_text))

    columns = [*pool.columns, "wrong_class_id", "method", "outcome", "pair_groups",
               "A_train_reference", "new_train_reference"]
    pd.DataFrame(cases, columns=columns).to_csv(output / f"{stem}cases.csv", index=False)
    pd.DataFrame(counts).to_csv(output / f"{stem}case_counts.csv", index=False)
    if not visuals:
        return
    image = Image.new("RGB", (1040, 58 + 188 * len(visuals)), "#ffffff")
    draw = ImageDraw.Draw(image)
    body = ImageFont.load_default(size=16)
    title = ImageFont.load_default(size=22)
    draw.text((24, 18), f"Glyph reranking | {len(visuals)} {partition} examples",
              fill="#1c313c", font=title)
    for i, (case, score_text) in enumerate(visuals):
        y = 58 + i * 188
        draw.line((24, y, 1016, y), fill="#ccd7dd")
        draw.text((24, y + 14), f"{case['method']} | {case['outcome'].capitalize()}", fill="#1c313c", font=title)
        meta = f"s{case['split_seed']} t{case['train_seed']} | weight {case['weight']:g} | true {case['class_id']}"
        draw.text((24, y + 47), meta, fill="#324b58", font=body)
        draw.text((24, y + 75), "Class    Original / HOG / Fused", fill="#324b58", font=body)
        draw.multiline_text((24, y + 99), score_text, fill="#1c313c", font=body, spacing=7)
        tiles = [("path", f"{partition.capitalize()} image"), ("A_train_reference", "Original class train image"),
                 ("new_train_reference", "Reranked class train image")]
        for j, (key, label) in enumerate(tiles):
            x = 363 + j * 220
            with Image.open(raw / case[key]) as source:
                pic = ImageOps.contain(source.convert("RGB"), (174, 122), Image.Resampling.LANCZOS)
            image.paste(pic, (x + (174 - pic.width) // 2, y + 12))
            width = draw.textlength(label, font=body)
            draw.text((x + (174 - width) / 2, y + 142), label, font=body, fill="#324b58")
    image.save(output / f"{stem}cases.png")


def paired_results(metrics, selected, output):
    fields = ["n_correct", "accuracy", "head_recall", "medium_recall", "tail_recall"]
    metrics = metrics[(metrics.method.eq("A")) | (metrics.weight.eq(selected))]
    paired = []
    for (split, seed), frame in metrics.groupby(["split_seed", "train_seed"]):
        indexed = frame.set_index("method")[fields]
        for method, ref in (("B", "A"), ("C", "A"), ("B", "C")):
            delta = indexed.loc[method] - indexed.loc[ref]
            paired.append(dict(split_seed=split, train_seed=seed, comparison=f"{method}-{ref}",
                               net_corrected=int(delta.n_correct),
                               **{f"delta_{field}_pp": 100 * delta[field] for field in fields[1:]}))
    frame = pd.DataFrame(paired)
    frame.to_csv(output / "paired_runs.csv", index=False)
    by_split = frame.drop(columns="train_seed")
    errors = [col for col in by_split if col not in ("split_seed", "comparison")]
    grouped = by_split.groupby(["split_seed", "comparison"])[errors]
    means = grouped.mean()
    means.join(grouped.std().add_suffix("_sd_across_seeds")).to_csv(output / "paired_split_means.csv")
    grouped = means.reset_index().groupby("comparison")[errors]
    across_splits = grouped.mean().join(grouped.std().add_suffix("_sd_across_splits"))
    across_splits["splits_positive_net"] = means.net_corrected.gt(0).groupby("comparison").sum()
    across_splits["splits_higher_tail_recall"] = means.delta_tail_recall_pp.gt(0).groupby("comparison").sum()
    across_splits.to_csv(output / "paired_split_equal_means.csv")
    return means


def weight_choice(points):
    base, base_tail = points["A", 0.]
    positive = [w for w in WEIGHTS if w > 0]

    def priority(weight):
        row, tail = points["B", weight]
        return tail, row["n_correct"], -weight

    eligible = [w for w in positive if points["B", w][0]["n_correct"] >= base["n_correct"]
                and points["B", w][1] > base_tail]
    tradeoff = max(positive, key=lambda w: (
        points["B", w][0]["n_correct"], points["B", w][1], -w))
    return max(eligible, key=priority, default=0.), eligible, tradeoff


def run_pilot(root, output, cache):
    root, output, cache = (Path(p).resolve() for p in (root, output, cache))
    began = time.perf_counter()
    stage = "pilot"
    matrix = [PILOT]
    stage_dir = output / stage
    command_file = root / "scripts/run_glyph_rerank.py"
    code = {str(p.relative_to(root)): file_hash(p) for p in (
        Path(__file__).resolve(), command_file, root / "src/obc_lt/baselines/hog_pca.py",
        root / "src/obc_lt/decision/rules.py", root / "src/obc_lt/analysis/validation_diagnostics.py",
    )}
    env = environment()
    versions = {p: env["packages"][p] for p in ("numpy", "scikit-image", "Pillow")}
    stage_dir.mkdir(parents=True, exist_ok=False)
    manifest_path = root / "data/meta/manifest.csv"
    manifest = pd.read_csv(manifest_path, dtype={"class_id": str},
                           usecols=["path", "class_id", "source", "sha1", "dup_group"]).set_index("path")
    cfg = load_config(root / BASELINE_CONFIG)
    hog = cfg["hog"]
    layout = feature_layout(hog)
    raw = root / cfg["raw_dir"]
    context = {split: split_inputs(root, split, manifest) for split in sorted({s for s, _ in matrix})}
    parts, supports, baselines = {}, {}, {}
    for split, seed in matrix:
        frame, counts, *_ = context[split]
        part = frame[frame.split.eq("val")].reset_index(drop=True)
        support = np.bincount(part.label.to_numpy(), minlength=len(counts))
        if np.any(support == 0):
            raise ValueError(f"Incomplete validation class coverage: split {split}")
        folder = root / "experiments/runs" / f"main_v2_s{split}_t{seed}"
        baselines[split, seed] = load_baseline(folder, part, counts, support)
        parts[split], supports[split] = part, support
    print(f"Checked manifest, group isolation and frozen validation scores in {len(matrix)} run(s)", flush=True)
    requested = {}
    for frame, *_ in context.values():
        requested.update(frame[frame.split.isin(["train", "val"])].set_index("path").sha1)
    feature_index, cache_stats = hog_cache(
        raw, requested, cache / stage, hog, {"hog": hog, "versions": versions,
        "hog_image_sha256": code["src/obc_lt/baselines/hog_pca.py"]})

    audits, metric_rows, flow_rows, predictions, diagnostics, train_paths = [], [], [], [], [], {}
    pilot_changes = []
    template_seconds = 0.
    for split, (frame, counts, group, class_ids, hashes) in context.items():
        train = frame[frame.split.eq("train")]
        part, support = parts[split], supports[split]
        template_start = time.perf_counter()
        references = templates(train, feature_index, layout, len(counts))
        template_seconds += time.perf_counter() - template_start
        train_paths[split] = train.groupby("class_id").path.min().to_dict()
        for _, seed in [pair for pair in matrix if pair[0] == split]:
            name = f"main_v2_s{split}_t{seed}"
            print(f"Evaluating all {len(part):,} validation images: {name}", flush=True)
            metadata = dict(run_id=name, split_seed=split, train_seed=seed)
            candidates, scores, baseline_audit = baselines[split, seed]
            glyph, reasons, audit = score_glyphs(name, candidates, scores, part, feature_index, references, layout)
            labels = part.label.to_numpy()
            options = [(0., "A")] + [(w, m) for w in WEIGHTS for m in METHODS]
            points, rankings = {}, {}
            audits.append(dict(**metadata, **baseline_audit, **audit, train_images=len(train), classes=len(counts),
                               split_metadata_sha256=hashes, stable_candidate_set_all_methods=True))
            for weight, method in options:
                order, fused = reorder(scores, glyph[method], reasons[method], weight) if method != "A" else (
                    np.broadcast_to(np.arange(5), candidates.shape), scores)
                ranked = np.take_along_axis(candidates, order, axis=1)
                if not np.array_equal(np.sort(ranked, axis=1), np.sort(candidates, axis=1)):
                    raise ValueError(f"Candidate set changed in {name}/{method}")
                outcome = outcome_codes(labels, candidates[:, 0], ranked[:, 0])
                metrics, flow, tail = count_results(labels, group, support, candidates, ranked[:, 0], outcome)
                points[method, weight] = (metrics, tail)
                rankings[method, weight] = (order, fused)
                metrics = dict(metrics, **{key: flow[0][key] for key in (
                    "n_images", "corrected", "harmed", "wrong_to_wrong", "net_corrected")})
                base = points["A", 0.][0]
                if metrics["n_correct"] - base["n_correct"] != metrics["net_corrected"]:
                    raise ValueError(f"Net correction mismatch in {name}/{method}")
                if metrics["top5_accuracy"] != base["top5_accuracy"]:
                    raise ValueError(f"Top-five hit rate changed in {name}/{method}")
                metric_rows.append(dict(**metadata, method=method, weight=weight, **metrics,
                                        delta_accuracy_pp=100 * metrics["net_corrected"] / len(part),
                                        delta_tail_recall_pp=float(100 * (tail - points["A", 0.][1]))))
                flow_rows.extend(dict(**metadata, method=method, weight=weight, **row) for row in flow)
                if weight > 0:
                    changed = ranked[:, 0] != candidates[:, 0]
                    changes = part.loc[changed, ["path", "dup_group", "label", "class_id", "source"]].copy()
                    pilot_changes.append(changes.assign(
                        **metadata, method=method, weight=weight, true_group=group[labels[changed]],
                        original_candidates=json_rows(candidates[changed]),
                        original_class_ids=json_rows(class_ids[candidates[changed]]),
                        original_scores=json_rows(scores[changed]),
                        glyph_scores=json_rows(glyph[method][changed]),
                        fused_scores=json_rows(fused[changed]),
                        new_candidates=json_rows(ranked[changed]),
                        new_class_ids=json_rows(class_ids[ranked[changed]]),
                        outcome=np.asarray((*CASE_OUTCOMES, "wrong_to_wrong"))[outcome[changed]],
                    ))
            selected, eligible, diagnostic = weight_choice(points)
            save_json(stage_dir / "selection.json", {
                "selected_weight": selected, "eligible_positive_weights": eligible,
                "nonzero_diagnostic_weight": diagnostic if selected == 0 else None,
                "nonzero_diagnostic_rule": ["more correct images", "higher exact tail macro recall",
                                            "smaller weight"],
                "weight_grid": WEIGHTS, "selection_run": name, "selection_partition": "val",
                "minimum_correct_count": points["A", 0.][0]["n_correct"],
                "tail_recall_must_exceed": float(points["A", 0.][1]), "code_sha256": code,
                "selection_order": ["higher exact tail macro recall", "more correct images", "smaller weight"],
            })
            for weight, frames, prefix in [(selected, predictions, ""), *(
                    [(diagnostic, diagnostics, "diagnostic_")] if selected == 0 else [])]:
                order, effective = zip(*(rankings[method, weight] for method in METHODS))
                table = prediction_table(part, class_ids, candidates, scores, glyph, reasons,
                                         dict(zip(METHODS, order)), dict(zip(METHODS, effective)), metadata, weight)
                table.to_csv(stage_dir / f"{prefix}{name}_predictions.csv.gz", index=False,
                             compression={"method": "gzip", "mtime": 0})
                frames.append(table)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(stage_dir / "metrics.csv", index=False)
    pd.DataFrame(flow_rows).to_csv(stage_dir / "error_flows.csv", index=False)
    paired_results(metrics, selected, stage_dir)
    pd.concat(pilot_changes, ignore_index=True).to_csv(stage_dir / "all_weight_changes.csv", index=False)
    cases(predictions, train_paths, raw, stage_dir, "")
    if diagnostics:
        cases(diagnostics, train_paths, raw, stage_dir, "diagnostic_")

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    save_json(stage_dir / "provenance.json", dict(
        stage=stage, matrix=matrix, selected_weight=selected, test_outputs_accessed=False,
        code_sha256=code, environment=env, hog=hog, feature_layout=layout,
        manifest_sha256=file_hash(manifest_path), hog_config_sha256=file_hash(root / BASELINE_CONFIG),
        cache=cache_stats, template_seconds=template_seconds,
        wall_seconds=time.perf_counter() - began, peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        runs=audits, case_tiebreak="directional true/wrong class ID, then path/split/seed",
        train_reference="first sorted path from the corresponding class and split's train set",
    ))
    print(f"{stage} complete. Selected weight {selected:g}. Results: {stage_dir}", flush=True)
