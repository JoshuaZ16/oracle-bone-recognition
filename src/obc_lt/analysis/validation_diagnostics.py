"""Step-one diagnostics for the saved main-matrix validation outputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from obc_lt.analysis.prior_sensitivity import GRID, recalls
from obc_lt.common import file_hash, save_json


MATRIX = [(split, seed) for split in (42, 43, 44) for seed in (0, 1, 2)]
GROUPS = ("head", "medium", "tail")
RANK_BANDS = ("rank_1", "rank_2_to_5", "rank_gt_5")
OUTCOMES = ("corrected", "harmed", "wrong_to_wrong", "unchanged_correct", "unchanged_wrong")
METRICS = ("accuracy", "balanced_accuracy", "head_recall", "medium_recall", "tail_recall")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def split_metadata(root, split, manifest):
    folder = root / "data/meta/splits" / f"split_s{split}"
    files = [folder / name for name in ("split.csv", "labels.json", "train_counts.json", "groups.json")]
    frame = pd.read_csv(files[0], dtype={"class_id": str})
    frame = frame[frame.split.isin(["train", "val"])].copy()
    frame = frame.join(manifest, on="path", validate="one_to_one", rsuffix="_manifest")
    labels, train_counts, frozen_groups = (read_json(path) for path in files[1:])
    nclasses = len(labels)
    if (nclasses != 1466 or frame[["char", "source"]].isna().any().any()
            or not frame.class_id.eq(frame.class_id_manifest).all()
            or not frame.dup_group.eq(frame.dup_group_manifest).all()
            or not frame.class_id.eq(frame.label.astype(str).map(labels)).all()):
        raise ValueError(f"Invalid metadata for split {split}")
    train = frame[frame.split.eq("train")]
    val = frame[frame.split.eq("val")].reset_index(drop=True)
    counts = np.bincount(train.label, minlength=nclasses)
    support = np.bincount(val.label, minlength=nclasses)
    groups = np.select([counts >= 80, counts >= 21], GROUPS[:2], default="tail")
    if (not np.array_equal(counts, [train_counts[str(i)] for i in range(nclasses)])
            or not all(np.array_equal(np.flatnonzero(groups == group), frozen_groups[group])
                       for group in GROUPS)
            or np.any(counts == 0) or np.any(support == 0)
            or set(train.dup_group) & set(val.dup_group)):
        raise ValueError(f"Frozen train counts, bins or groups disagree for split {split}")
    frame["frequency_group"] = groups[frame.label]
    frame.insert(0, "split_seed", split)
    return frame, val, counts, support, groups, {str(p.relative_to(root)): file_hash(p) for p in files}


def rank_band(scores, labels, block_size=512):
    """Rank the true class, breaking score ties in ascending class-index order."""
    classes = np.arange(scores.shape[1])[None, :]
    bands = np.empty(len(labels), dtype=np.int8)
    for start in range(0, len(labels), block_size):
        stop = start + block_size
        block = scores[start:stop]
        y = labels[start:stop]
        target = block[np.arange(len(y)), y, None]
        better = (block > target) | ((block == target) & (classes < y[:, None]))
        ahead = np.count_nonzero(better, axis=1)
        bands[start:stop] = np.where(ahead == 0, 0, np.where(ahead < 5, 1, 2))
    return bands


def outcome_codes(labels, raw, pred):
    raw_correct, correct = raw == labels, pred == labels
    return np.select(
        [~raw_correct & correct, raw_correct & ~correct, raw != pred, raw_correct],
        [0, 1, 2, 3],
        default=4,
    )


def sweep(split, seed, folder, val, counts, support, groups):
    path = folder / "outputs/val.npz"
    selection_path = folder / "decision_selection.json"
    selection = read_json(selection_path)
    val_sha = file_hash(path)
    if (selection["selection_split"] != "val" or selection["test_used_for_selection"]
            or selection["binding"]["output_hashes"]["val"] != val_sha):
        raise ValueError(f"Invalid frozen decision binding for {folder.name}")
    with np.load(path, allow_pickle=False) as inputs:
        logits, labels, paths = (inputs[name] for name in ("logits", "labels", "paths"))
    if (not np.array_equal(paths, val.path) or not np.array_equal(labels, val.label)
            or logits.shape != (len(labels), len(counts)) or not np.isfinite(logits).all()):
        raise ValueError(f"Validation array mismatch for {folder.name}")

    run = dict(run_id=folder.name, split_seed=split, train_seed=seed)
    frozen_tau = selection["tau"]
    frozen_curve = {row["tau"]: row["balanced_accuracy"] for row in selection["search"]}
    log_prior = np.log(counts / counts.sum())
    scores = np.empty(logits.shape, dtype=np.float64)
    rows = np.arange(len(labels))
    raw = logits.argmax(axis=1)
    raw_bands = rank_band(logits, labels)
    class_ids = val.groupby("label").class_id.first().to_numpy()
    group_masks = {"all": np.ones(len(labels), dtype=bool),
                   **{group: groups[labels] == group for group in GROUPS}}
    metrics, flows, ranks, class_recall, flips = [], [], [], [], []
    formal_pred = None
    for tau in sorted(set(GRID) | {frozen_tau}):
        np.subtract(logits, tau * log_prior, out=scores)
        pred = scores.argmax(axis=1)
        outcome = outcome_codes(labels, raw, pred)
        recall = recalls(labels, pred, len(counts))
        by_group = {f"{group}_recall": recall[groups == group].mean() for group in GROUPS}
        totals = np.bincount(outcome, minlength=len(OUTCOMES))
        row = dict(**run, tau=tau, is_formal=tau == frozen_tau, n_images=len(labels),
                   accuracy=(pred == labels).mean(), balanced_accuracy=recall.mean(), **by_group,
                   **dict(zip(OUTCOMES, totals)), flips=int(totals[:3].sum()))
        if tau in frozen_curve and abs(row["balanced_accuracy"] - frozen_curve[tau]) > 1e-12:
            raise ValueError(f"Frozen validation BA mismatch for {folder.name}, tau={tau}")
        if not metrics:
            baseline = row
        metrics.append(dict(row, **{f"delta_{key}_pp": 100 * (row[key] - baseline[key])
                                    for key in METRICS}))

        for actual_group in GROUPS:
            mask = group_masks[actual_group]
            cross = pd.DataFrame({
                "raw_group": groups[raw[mask]], "prior_group": groups[pred[mask]],
                "outcome": np.asarray(OUTCOMES)[outcome[mask]],
            }).value_counts().rename("count").reset_index()
            flows.append(cross.assign(**run, tau=tau, true_group=actual_group))

        methods = [name for name, value in (("raw", 0), ("weak_0.5", .5), ("weak_1.0", 1),
                                            ("formal", frozen_tau)) if tau == value]
        if not methods:
            continue
        bands = raw_bands if tau == 0 else rank_band(scores, labels)
        if not np.array_equal(bands == 0, pred == labels):
            raise ValueError(f"Rank-1 and argmax disagree for {folder.name}")
        if "formal" in methods:
            formal_pred = pred.copy()
        for method in methods:
            for group, mask in group_masks.items():
                transitions = 3 * raw_bands[mask] + bands[mask]
                count = np.bincount(transitions, minlength=9)
                class_count = len(np.unique(labels[mask]))
                macro = np.bincount(transitions, weights=1 / support[labels[mask]], minlength=9)
                for i, (n_images, weight) in enumerate(zip(count, macro)):
                    ranks.append(dict(**run, method=method, tau=tau, true_group=group,
                                      raw_rank=RANK_BANDS[i // 3], rank=RANK_BANDS[i % 3],
                                      count=n_images, class_weighted_share=weight / class_count))
            class_recall.append(pd.DataFrame({
                **run, "method": method, "tau": tau, "class_id": val.class_id.groupby(val.label).first(),
                "group": groups, "val_images": support, "recall": recall,
            }))
            changed = rows[raw != pred]
            if len(changed):
                flip = val.loc[changed, ["path", "class_id", "source", "dup_group"]].copy()
                flip = flip.assign(
                    **run, method=method, tau=tau, true_group=groups[labels[changed]],
                    raw_group=groups[raw[changed]], prior_group=groups[pred[changed]],
                    outcome=np.asarray(OUTCOMES)[outcome[changed]],
                    raw_label=raw[changed], prior_label=pred[changed],
                    raw_class_id=class_ids[raw[changed]], prior_class_id=class_ids[pred[changed]],
                    raw_rank=np.asarray(RANK_BANDS)[raw_bands[changed]],
                    prior_rank=np.asarray(RANK_BANDS)[bands[changed]],
                    raw_top1_logit=logits[changed, raw[changed]],
                    candidate_raw_logit=logits[changed, pred[changed]],
                    raw_logit_gap=(logits[changed, raw[changed]].astype(float)
                                   - logits[changed, pred[changed]]),
                )
                flips.append(flip)

    frozen_best = max(sorted(frozen_curve), key=frozen_curve.get)
    if frozen_best != frozen_tau or formal_pred is None:
        raise ValueError(f"Frozen tau selection disagrees for {folder.name}")
    examples = val[["path", "class_id", "char", "source", "dup_group", "label"]].copy()
    examples = examples.assign(
        **run, true_group=groups[labels], raw_class_id=class_ids[raw],
        formal_class_id=class_ids[formal_pred], true_train_images=counts[labels],
        raw_train_images=counts[raw], formal_train_images=counts[formal_pred],
    )
    provenance = dict(**run, val_npz=str(path.relative_to(folder.parents[2])),
                      val_sha256=val_sha, decision_sha256=file_hash(selection_path),
                      formal_tau=frozen_tau, frozen_ba_points_replayed=len(frozen_curve),
                      n_images=len(labels), n_classes=len(counts))
    return metrics, flows, ranks, class_recall, flips, examples, provenance


def coverage(frame, counts):
    keys = ["split_seed", "class_id", "label", "char", "frequency_group"]
    tables = {}
    for name, by in (("class_coverage", keys), ("class_source_coverage", keys + ["source"])):
        table = frame.groupby(by + ["split"]).agg(
            images=("path", "size"), dup_groups=("dup_group", "nunique"),
        ).unstack(fill_value=0)
        table.columns = [f"{part}_{metric}" for metric, part in table.columns]
        tables[name] = table.reset_index()
    tables["source_coverage"] = frame.groupby(["split_seed", "split", "source"]).agg(
        images=("path", "size"), classes=("class_id", "nunique"), dup_groups=("dup_group", "nunique"),
    ).reset_index()
    tables["dup_group_coverage"] = frame.groupby(
        ["split_seed", "split", "dup_group", "class_id"], sort=True,
    ).agg(images=("path", "size"), sources=("source", lambda x: ",".join(sorted(set(x))))).reset_index()
    if tables["class_coverage"].train_images.sum() != counts.sum():
        raise ValueError("Class coverage does not sum to training count")
    return tables


def margin_summary(flip_table):
    grouped = ["split_seed", "train_seed", "method", "tau", "true_group"]
    slices = pd.concat([flip_table, flip_table.assign(true_group="all")], ignore_index=True)
    quantiles, separation = [], []
    for key, part in slices.groupby(grouped, sort=True):
        context = dict(zip(grouped, key))
        for outcome, gap in part.groupby("outcome").raw_logit_gap:
            q10, q25, median, q75, q90 = gap.quantile([.1, .25, .5, .75, .9])
            quantiles.append(dict(**context, outcome=outcome, flips=len(gap),
                                  p10=q10, p25=q25, median=median, p75=q75, p90=q90))
        pair = part[part.outcome.isin(["corrected", "harmed"])]
        useful = pair.outcome.eq("corrected")
        auc = roc_auc_score(useful, -pair.raw_logit_gap) if useful.nunique() == 2 else None
        separation.append(dict(**context, corrected=int(useful.sum()), harmed=int((~useful).sum()),
                               wrong_to_wrong=int(part.outcome.eq("wrong_to_wrong").sum()),
                               smaller_gap_auc_corrected_vs_harmed=auc))
    return pd.DataFrame(quantiles), pd.DataFrame(separation)


def confusion_screen(examples):
    data = examples.copy()
    wrong_views = []
    for method in ("raw", "formal"):
        wrong = data[data.class_id.ne(data[f"{method}_class_id"])].copy()
        wrong_views.append(wrong.assign(
            method=method, wrong_class_id=wrong[f"{method}_class_id"],
            wrong_train_images=wrong[f"{method}_train_images"],
        ))
    mistakes = pd.concat(wrong_views, ignore_index=True)
    ratio = mistakes.true_train_images / mistakes.wrong_train_images
    mistakes["frequency_ratio"] = np.maximum(ratio, 1 / ratio)
    mistakes["frequency_relation"] = np.select(
        [mistakes.frequency_ratio.le(2), mistakes.frequency_ratio.ge(4)],
        ["similar_le_2x", "large_ge_4x"],
        default="middle",
    )
    keys = ["split_seed", "class_id", "wrong_class_id", "true_train_images",
            "wrong_train_images", "frequency_relation", "method"]
    counts = mistakes.groupby(keys).agg(
        run_image_errors=("path", "size"), unique_images=("path", "nunique"),
        unique_groups=("dup_group", "nunique"), training_seeds=("train_seed", "nunique"),
    ).unstack(fill_value=0)
    counts.columns = [f"{method}_{metric}" for metric, method in counts.columns]
    counts = counts.reset_index()

    # Rank persistent pairs within a split and show distinct near-duplicate groups.
    raw = mistakes[mistakes.method.eq("raw")]
    persistent = raw[raw.wrong_class_id.eq(raw.formal_class_id)]
    pair_key = ["split_seed", "class_id", "wrong_class_id", "frequency_relation"]
    pairs = persistent.groupby(pair_key).agg(
        groups=("dup_group", "nunique"), run_errors=("path", "size"),
    ).reset_index().sort_values(["groups", "run_errors", *pair_key], ascending=[False, False, True, True, True, True])
    picked = []
    seen = set()
    for relation in ("similar_le_2x", "large_ge_4x"):
        for pair in pairs[pairs.frequency_relation.eq(relation)].itertuples(index=False):
            pair_id = (pair.class_id, pair.wrong_class_id)
            if pair_id in seen or pair.groups < 2:
                continue
            seen.add(pair_id)
            rows = persistent[
                persistent.split_seed.eq(pair.split_seed) & persistent.class_id.eq(pair.class_id)
                & persistent.wrong_class_id.eq(pair.wrong_class_id)
            ].sort_values(["dup_group", "path", "train_seed"]).drop_duplicates("dup_group").head(3)
            picked.append(rows.assign(case_pair=len(picked) + 1, persistent_groups=pair.groups,
                                      persistent_run_errors=pair.run_errors))
            if sum(part.frequency_relation.iloc[0] == relation for part in picked) == 2:
                break
    cases = pd.concat(picked, ignore_index=True) if picked else persistent.iloc[:0]
    return counts, cases


def tradeoff_table(metrics):
    named = pd.concat(
        [metrics.assign(point=metrics.tau.map(lambda value: f"{value:g}")),
         metrics[metrics.is_formal].assign(point="formal")],
        ignore_index=True,
    )
    columns = [*METRICS, *(f"delta_{key}_pp" for key in METRICS)]
    summary = named.groupby("point", sort=False).agg(
        runs=("run_id", "size"),
        **{key: (key, "mean") for key in columns},
        **{f"{key}_sd": (key, "std") for key in columns},
    )
    return summary.reindex([*(f"{tau:g}" for tau in GRID), "formal"]).reset_index()


def render_tradeoff(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    grid = summary[summary.point.ne("formal")].set_index("point")
    formal = summary[summary.point.eq("formal")].iloc[0]
    x, y = "delta_accuracy_pp", "delta_tail_recall_pp"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    panels = [(axes[0], grid, "Full 15-point grid", ("0", "2", "4", "5", "6", "8")),
              (axes[1], grid.loc[["0", "0.25", "0.5", "0.75", "1", "1.25", "1.5", "2"]],
               "Weak adjustment and frozen reference", ("0", "0.5", "1", "1.5", "2"))]
    for ax, values, title, labels in panels:
        ax.plot(values[x], values[y], color="#176879", marker="o", markersize=4, linewidth=1.6,
                label="Fixed τ across runs")
        ax.scatter(formal[x], formal[y], marker="D", s=38, color="#a54327", zorder=3,
                   label="Frozen main-study τ per run")
        for point in labels:
            row = values.loc[point]
            offset = (-12, -12) if point == "0" else (5, -12)
            if point in ("1", "1.5", "2", "4"):
                offset = (4, 7)
            ax.annotate(point, (row[x], row[y]), textcoords="offset points", xytext=offset, fontsize=9)
        ax.set(title=title, xlabel="Overall accuracy change (pp)", ylabel="Tail recall change (pp)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.18)
        ax.margins(.09, .12)
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    fig.suptitle("Validation trade-off relative to the raw head", fontsize=15, fontweight="semibold")
    fig.savefig(output / "tradeoff.png", dpi=200)
    fig.savefig(output / "tradeoff.pdf")
    plt.close(fig)


def render_cases(cases, root, output):
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    if cases.empty:
        return
    pairs = list(cases.groupby("case_pair"))
    image = Image.new("RGB", (1120, 74 + len(pairs) * 162), "white")
    draw = ImageDraw.Draw(image)
    body = ImageFont.load_default(size=17)
    title = ImageFont.load_default(size=22)
    draw.text((20, 10), "Persistent validation confusions across distinct near-duplicate groups",
              fill="#20333b", font=title)
    draw.text((337, 44), "Validation images of the true class", fill="#415560", font=body)
    draw.text((916, 44), "Predicted class reference", fill="#415560", font=body)
    raw = root / "data/raw/HUST-OBC"
    for index, (_, rows) in enumerate(pairs):
        row = rows.iloc[0]
        y = 74 + index * 162
        draw.line((20, y, 1100, y), fill="#d3dde0")
        draw.text((20, y + 19), f"{row.class_id}  >  {row.wrong_class_id}", fill="#20333b", font=title)
        detail = (f"s{row.split_seed}  |  train {row.true_train_images} vs {row.wrong_train_images}\n"
                  f"{row.persistent_groups} persistent groups in this split")
        draw.multiline_text((20, y + 60), detail, fill="#415560", font=body, spacing=7)
        tiles = [(entry.path, f"{entry.source}  |  {entry.dup_group}")
                 for entry in rows.itertuples(index=False)]
        tiles += [(None, "")] * (3 - len(tiles))
        tiles.append((row.reference_path, f"Train  |  {row.wrong_class_id}"))
        for col, (path, caption) in enumerate(tiles):
            if path is None:
                continue
            x = 338 + col * 194
            with Image.open(raw / path) as glyph:
                rendered = ImageOps.contain(glyph.convert("RGB"), (162, 112), Image.Resampling.LANCZOS)
            image.paste(rendered, (x + (162 - rendered.width) // 2, y + 12))
            draw.text((x, y + 130), caption, fill="#415560", font=body)
    image.save(output / "confusion_cases.png")


def run(root, output, matrix=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    matrix = MATRIX if matrix is None else matrix
    meta = root / "data/meta/manifest.csv"
    manifest = pd.read_csv(meta, dtype={"class_id": str},
                           usecols=["path", "class_id", "char", "source", "dup_group"]).set_index("path")
    metrics, flows, ranks, classes, flips, examples, audits = [], [], [], [], [], [], []
    coverage_tables, references = {}, []
    hashes = {"data/meta/manifest.csv": file_hash(meta)}
    for split in sorted({split for split, _ in matrix}):
        frame, val, counts, support, groups, inputs = split_metadata(root, split, manifest)
        hashes.update(inputs)
        references.append(frame[frame.split.eq("train")].groupby(
            ["split_seed", "class_id"], as_index=False,
        ).path.min().rename(columns={"class_id": "wrong_class_id", "path": "reference_path"}))
        for name, table in coverage(frame, counts).items():
            coverage_tables.setdefault(name, []).append(table)
        for _, seed in [pair for pair in matrix if pair[0] == split]:
            folder = root / "experiments/runs" / f"main_v2_s{split}_t{seed}"
            print(f"Validating {folder.name}", flush=True)
            m, f, r, c, g, e, a = sweep(split, seed, folder, val, counts, support, groups)
            metrics.extend(m)
            flows.extend(f)
            ranks.extend(r)
            classes.extend(c)
            flips.extend(g)
            examples.append(e)
            audits.append(a)

    run_metrics = pd.DataFrame(metrics)
    tradeoff = tradeoff_table(run_metrics)
    flip_table = pd.concat(flips, ignore_index=True)
    margin, auc = margin_summary(flip_table)
    confusions, cases = confusion_screen(pd.concat(examples, ignore_index=True))
    cases = cases.merge(pd.concat(references, ignore_index=True),
                        on=["split_seed", "wrong_class_id"], validate="many_to_one")
    tables = dict(
        run_metrics=run_metrics, tradeoff_summary=tradeoff, error_flows=pd.concat(flows, ignore_index=True),
        rank_transitions=pd.DataFrame(ranks), class_recall=pd.concat(classes, ignore_index=True),
        validation_flips=flip_table, margin_quantiles=margin, margin_separation=auc,
        confusion_pairs=confusions, confusion_cases=cases,
        **{name: pd.concat(tables, ignore_index=True) for name, tables in coverage_tables.items()},
    )
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    render_tradeoff(tradeoff, output)
    render_cases(cases, root, output)
    save_json(output / "provenance.json", {
        "scope": "saved validation outputs, training counts and train/val metadata",
        "matrix": matrix, "tau_grid": GRID, "rank_methods": ["raw", "weak_0.5", "weak_1.0", "formal"],
        "input_sha256": hashes, "runs": audits, "score_ties": "ascending class index",
        "confusion_frequency_ratios": {"similar_max": 2, "large_min": 4},
        "reference_rule": "lexicographically first train path of the predicted class in the case split",
        "analysis_module_sha256": file_hash(Path(__file__)),
        "output_rows": {name: len(table) for name, table in tables.items()},
    })
