"""Assess support for shape, diversity and source analyses using train/val metadata."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

from obc_lt.analysis.validation_diagnostics import split_metadata
from obc_lt.common import file_hash, save_json


SPLITS = (42, 43, 44)
MIN_ERROR_GROUPS = 2


def shape_support(root, output, frame, counts, predictions):
    ids = frame.groupby("label").class_id.first().to_dict()
    train = frame[frame.split.eq("train")]
    errors = []
    audit = []
    panels = []
    for method in ("raw", "global_formal"):
        rows = predictions[predictions.label.ne(predictions[method])].copy()
        rows["candidate"] = rows[method]
        rows["candidate_class_id"] = rows.candidate.map(ids)
        rows["frequency_ratio"] = counts[rows.label] / counts[rows.candidate]
        gap = np.maximum(rows.frequency_ratio, 1 / rows.frequency_ratio)
        rows["frequency_band"] = np.select([gap.le(2), gap.ge(4)], ["within_2x", "at_least_4x"], default="other")
        keys = ["class_id", "source", "candidate_class_id", "frequency_band"]
        candidates = rows.groupby(keys, as_index=False).agg(
            unique_groups=("dup_group", "nunique"), errors=("path", "size"),
            actual_label=("label", "first"), candidate_label=("candidate", "first"),
            frequency_ratio=("frequency_ratio", "first"),
        )
        for minimum in (1, MIN_ERROR_GROUPS):
            eligible = candidates[candidates.unique_groups.ge(minimum)]
            support = (eligible.groupby(["class_id", "source"]).frequency_band
                       .agg(lambda values: {"within_2x", "at_least_4x"}.issubset(values)))
            audit.append(dict(method=method, minimum_groups_per_pair=minimum,
                              matched_class_source_strata=int(support.sum()),
                              matched_classes=int(support[support].reset_index().class_id.nunique())))
            if minimum != MIN_ERROR_GROUPS:
                continue
            for class_id, source in support[support].index:
                pool = eligible[eligible.class_id.eq(class_id) & eligible.source.eq(source)]
                for band in ("within_2x", "at_least_4x"):
                    pair = (pool[pool.frequency_band.eq(band)]
                            .sort_values(["unique_groups", "errors", "candidate_class_id"],
                                         ascending=[False, False, True]).iloc[0])
                    exact = rows[rows.class_id.eq(class_id) & rows.source.eq(source)
                                 & rows.candidate_class_id.eq(pair.candidate_class_id)]
                    mistakes = exact.sort_values("path").drop_duplicates("dup_group").head(2)
                    reference = train[train.class_id.eq(pair.candidate_class_id)].copy()
                    reference["matches_source"] = reference.source.eq(source)
                    reference = (reference.sort_values(["matches_source", "path"], ascending=[False, True])
                                 .drop_duplicates("dup_group").head(2))
                    panels.append(dict(method=method, class_id=class_id, candidate_class_id=pair.candidate_class_id,
                                       band=band, source=source, true_train=int(counts[pair.actual_label]),
                                       candidate_train=int(counts[pair.candidate_label]),
                                       images=[("val", r.path, r.source, r.dup_group) for r in mistakes.itertuples()]
                                       + [("train", r.path, r.source, r.dup_group) for r in reference.itertuples()]))
        errors.append(candidates.assign(method=method))
    pd.concat(errors, ignore_index=True).to_csv(output / "shape_pair_support.csv", index=False)
    pd.DataFrame(audit).to_csv(output / "shape_match_summary.csv", index=False)
    if panels:
        size = 152
        canvas = Image.new("RGB", (920, 93 + 168 * len(panels)), "white")
        draw = ImageDraw.Draw(canvas)
        title = ImageFont.load_default(size=21)
        font = ImageFont.load_default(size=15)
        dark = "#20343d"
        muted = "#4d626b"
        draw.text((18, 12), "Matched validation confusions across frequency bands", fill=dark, font=title)
        draw.text((18, 42), "Same true class and source. Each row shows distinct near-duplicate groups.",
                  fill=muted, font=font)
        draw.text((245, 71), "Validation errors", fill=dark, font=font)
        draw.text((565, 71), "Predicted class training references", fill=dark, font=font)
        records = []
        for row, panel in enumerate(panels):
            y = 93 + row * 168
            draw.line((18, y, 902, y), fill="#c8d3db")
            draw.text((18, y + 18), f"{panel['class_id']} > {panel['candidate_class_id']}", fill=dark, font=title)
            draw.text((18, y + 54), f"Train images {panel['true_train']} vs {panel['candidate_train']}",
                      fill=muted, font=font)
            draw.text((18, y + 78), f"Validation source {panel['source']}", fill=muted, font=font)
            for col, (part, path, source, dup) in enumerate(panel["images"]):
                x = 230 + col * size + (16 if col >= 2 else 0)
                with Image.open(root / "data/raw/HUST-OBC" / path) as raw:
                    glyph = ImageOps.contain(raw.convert("RGB"), (135, 112), Image.Resampling.LANCZOS)
                canvas.paste(glyph, (x + (size - glyph.width) // 2, y + 12))
                draw.text((x + 12, y + 133), f"{source}  |  {dup}", fill=muted, font=font)
                records.append(dict(**{k: v for k, v in panel.items() if k != "images"},
                                    split=part, reference_source=source, dup_group=dup, path=path))
        canvas.save(output / "shape_match.png")
        pd.DataFrame(records).to_csv(output / "shape_match_images.csv", index=False)


def diversity_support(frame, prior_recalls):
    keys = ["split_seed", "class_id"]
    train = frame[frame.split.eq("train")]
    val = frame[frame.split.eq("val")]
    info = train.groupby(keys, as_index=False).agg(
        train_images=("path", "size"), train_groups=("dup_group", "nunique"),
        train_source_count=("source", "nunique"), frequency_group=("frequency_group", "first"),
    )
    source_count = (train.groupby(keys + ["source"]).size().rename("images").reset_index()
                    .sort_values(keys + ["images", "source"], ascending=[True, True, False, True]))
    dominant = source_count.drop_duplicates(keys)
    info = info.merge(dominant[keys + ["source"]].rename(columns={"source": "dominant_train_source"}),
                      on=keys, validate="one_to_one")
    val_info = val.groupby(keys, as_index=False).agg(val_images=("path", "size"), val_groups=("dup_group", "nunique"))
    info = info.merge(val_info, on=keys, validate="one_to_one")
    info = info[info.frequency_group.eq("tail")].copy()
    info["has_repeated_groups"] = info.train_groups.lt(info.train_images)
    summary = prior_recalls.groupby(keys + ["method"], as_index=False).recall.mean()
    summary = summary.pivot(index=keys, columns="method", values="recall").reset_index()
    info = info.merge(summary, on=keys, validate="one_to_one")
    if info[["raw", "formal"]].isna().any().any():
        raise ValueError("Missing tail class in prior recall diagnostics")
    info["prior_gain"] = info.formal - info.raw
    return info


def diversity_strata(info, extra_keys):
    keys = ["split_seed", "train_images", *extra_keys]
    records = []
    for context, rows in info.groupby(keys):
        repeated = rows[rows.has_repeated_groups]
        distinct = rows[~rows.has_repeated_groups]
        if repeated.empty or distinct.empty:
            continue
        record = dict(zip(keys, context))
        record.update(repeated_classes=len(repeated), distinct_classes=len(distinct),
                      enough_for_description=min(len(repeated), len(distinct)) >= 5)
        for key in ("train_groups", "val_images", "val_groups", "train_source_count", "raw", "formal", "prior_gain"):
            record[f"repeated_{key}"] = repeated[key].mean()
            record[f"distinct_{key}"] = distinct[key].mean()
            record[f"delta_{key}"] = record[f"distinct_{key}"] - record[f"repeated_{key}"]
        records.append(record)
    return pd.DataFrame(records)


def matched_diversity_summary(strata):
    """Weight each matched cell by the smaller arm to limit one-sided cells."""
    records = []
    for split, rows in strata.groupby("split_seed"):
        overlap = rows[["repeated_classes", "distinct_classes"]].min(axis=1)
        for minimum in (1, 2, 5):
            eligible = rows[overlap >= minimum]
            weights = overlap.loc[eligible.index]
            if eligible.empty:
                continue
            record = dict(split_seed=split, minimum_classes_per_arm=minimum,
                          strata=len(eligible), smaller_arm_weight_sum=int(weights.sum()),
                          repeated_classes=int(eligible.repeated_classes.sum()),
                          distinct_classes=int(eligible.distinct_classes.sum()))
            for metric in ("raw", "formal", "prior_gain"):
                record[f"delta_{metric}_pp"] = 100 * np.average(eligible[f"delta_{metric}"], weights=weights)
            records.append(record)
    return pd.DataFrame(records)


def source_support(frame):
    records = []
    val = frame[frame.split.eq("val")]
    train = frame[frame.split.eq("train")]
    edges = ["split_seed", "class_id", "frequency_group"]
    for source in sorted(frame.source.unique()):
        target = val[val.source.eq(source)]
        # Exclude every group touching the target source in either available partition.
        target_groups = frame.loc[frame.source.eq(source), ["split_seed", "dup_group"]].drop_duplicates()
        target_index = pd.MultiIndex.from_frame(target_groups)
        train_index = pd.MultiIndex.from_frame(train[["split_seed", "dup_group"]])
        eligible = train[train.source.ne(source) & ~train_index.isin(target_index)]
        counts = (target.groupby(edges, as_index=False)
                  .agg(target_val_images=("path", "size"), target_val_groups=("dup_group", "nunique"))
                  .merge(eligible.groupby(edges, as_index=False)
                         .agg(other_train_images=("path", "size"), other_train_groups=("dup_group", "nunique")),
                         on=edges, how="left", validate="one_to_one").fillna(0))
        records.append(counts.assign(target_source=source))
    per_class = pd.concat(records, ignore_index=True)
    report = []
    for context, rows in per_class.groupby(["split_seed", "target_source", "frequency_group"]):
        summary = dict(zip(("split_seed", "target_source", "frequency_group"), context))
        summary["target_val_classes"] = len(rows)
        for threshold in (1, 2, 5, 10):
            summary[f"classes_with_at_least_{threshold}_groups_both_sides"] = int(
                ((rows.target_val_groups >= threshold) & (rows.other_train_groups >= threshold)).sum())
        report.append(summary)
    return per_class, pd.DataFrame(report)


def run(root, output):
    meta = root / "data/meta/manifest.csv"
    manifest = pd.read_csv(meta, dtype={"class_id": str},
                           usecols=["path", "class_id", "char", "source", "dup_group"]).set_index("path")
    frames = []
    test_support = []
    hashes = {}
    prediction_file = output / "validation_predictions.csv"
    predictions = pd.read_csv(prediction_file, dtype={"class_id": str})
    for split in SPLITS:
        frame, val, counts, _, _, inputs = split_metadata(root, split, manifest)
        hashes.update(inputs)
        frames.append(frame)
        split_path = root / "data/meta/splits" / f"split_s{split}" / "split.csv"
        split_rows = pd.read_csv(split_path, dtype={"class_id": str},
                                 usecols=["split", "class_id", "dup_group"])
        support = (split_rows[split_rows.split.eq("test")].groupby("class_id", as_index=False)
                   .agg(test_images=("dup_group", "size"), test_groups=("dup_group", "nunique")))
        test_support.append(support.assign(split_seed=split))
        if split == 42:
            assert np.array_equal(predictions.path, val.path)
            assert np.array_equal(predictions.label, val.label)
            shape_support(root, output, frame, counts, predictions)
    frame = pd.concat(frames, ignore_index=True)
    coverage_source = root / "experiments/results/validation_diagnostics/class_recall.csv"
    prior = pd.read_csv(coverage_source, dtype={"class_id": str})
    info = diversity_support(frame, prior[prior.method.isin(["raw", "formal"])])
    info = info.merge(pd.concat(test_support, ignore_index=True), on=["split_seed", "class_id"],
                      how="left", validate="one_to_one")
    if info[["test_images", "test_groups"]].isna().any().any():
        raise ValueError("Missing test support metadata")
    info.to_csv(output / "tail_diversity_classes.csv", index=False)
    diversity_strata(info, []).to_csv(output / "tail_diversity_strata.csv", index=False)
    matched = diversity_strata(info, ["dominant_train_source", "val_images"])
    matched.to_csv(output / "tail_diversity_matched.csv", index=False)
    matched_diversity_summary(matched).to_csv(output / "tail_diversity_matched_summary.csv", index=False)

    tail_val = predictions[predictions.true_group.eq("tail")].copy()
    tail_val = tail_val.merge(info[info.split_seed.eq(42)][["class_id", "train_images", "has_repeated_groups"]],
                              on="class_id", validate="many_to_one")
    groups = (frames[0].groupby("label").frequency_group.first()).to_numpy()
    errors = []
    for method in ("raw", "global_formal", "global_budget", "gate_budget"):
        wrong = tail_val[tail_val.label.ne(tail_val[method])].copy()
        wrong["pred_group"] = groups[wrong[method]]
        rows = (wrong.groupby(["train_images", "has_repeated_groups", "pred_group"]).size()
                .rename("error_images").reset_index().assign(method=method))
        errors.append(rows)
    pd.concat(errors, ignore_index=True).to_csv(output / "tail_diversity_error_flow.csv", index=False)

    classes, summary = source_support(frame)
    classes.to_csv(output / "source_support_classes.csv", index=False)
    summary.to_csv(output / "source_support_summary.csv", index=False)
    save_json(output / "coverage_provenance.json", dict(
        shape_split_seed=42, shape_train_seed=0, cls_recall_file=str(coverage_source.relative_to(root)),
        cls_recall_sha256=file_hash(coverage_source), manifest_sha256=file_hash(meta),
        split_metadata_sha256=hashes, minimum_error_groups=MIN_ERROR_GROUPS,
        prior_splits=list(SPLITS), min_classes_per_diversity_arm=5,
        diversity_tie_source="source code ascending for equal train counts",
        source_holdout_run=False, test_predictions_used=False, test_support_metadata_only=True,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("experiments/results/long_tail_step2"))
    args = parser.parse_args()
    run(args.root.resolve(), args.output.resolve())
