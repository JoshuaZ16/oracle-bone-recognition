"""Describe matched tail classes and reproducible examples in the frozen test runs."""
from itertools import combinations

import numpy as np
import pandas as pd

from .replicate import CANDIDATES, OUT, S2, SPLITS, ROOT


def diversity(classes):
    keys = ["split_seed", "class_id"]
    cols = [*keys, "train_images", "train_groups", "dominant_train_source", "val_images",
            "has_repeated_groups", "test_images", "test_groups"]
    design = pd.read_csv(S2 / "tail_diversity_classes.csv", usecols=cols, dtype={"class_id": str})
    data = classes[classes.group.eq("tail")].merge(design, on=keys, validate="many_to_one", suffixes=("", "_s2"))
    assert data.train_images.eq(data.train_images_s2).all() and data.train_groups.eq(data.train_groups_s2).all()
    assert data.support.eq(np.where(data.partition.eq("val"), data.val_images, data.test_images)).all()
    rows = []
    for group, cell in data.groupby(["split_seed","partition","method","train_images","dominant_train_source","val_images"]):
        rep = cell[cell.has_repeated_groups]
        dist = cell[~cell.has_repeated_groups]
        if min(len(rep), len(dist)) < 2:
            continue
        rows.append(dict(zip(["split_seed","partition","method","train_images","dominant_train_source","val_images"],group),
                         repeated_classes=len(rep), distinct_classes=len(dist), repeated_images=rep.support.sum(),
                         distinct_images=dist.support.sum(), repeated_recall=rep.recall.mean(), distinct_recall=dist.recall.mean(),
                         diff_pp=100*(dist.recall.mean()-rep.recall.mean())))
    cells = pd.DataFrame(rows)
    cells.to_csv(OUT / "diversity_strata.csv", index=False)
    rows = []
    for (split, part, method), section in cells.groupby(["split_seed","partition","method"]):
        for cutoff in (2,5):
            used = section[section[["repeated_classes","distinct_classes"]].min(axis=1) >= cutoff]
            weights = used[["repeated_classes","distinct_classes"]].min(axis=1)
            rows.append(dict(split_seed=split, partition=part, method=method, minimum_classes_per_arm=cutoff,
                             strata=len(used), repeated_classes=used.repeated_classes.sum(), distinct_classes=used.distinct_classes.sum(),
                             repeated_images=used.repeated_images.sum(), distinct_images=used.distinct_images.sum(),
                             diff_recall_pp=np.average(used.diff_pp, weights=weights)))
    summary = pd.DataFrame(rows)
    key = ["split_seed","partition","minimum_classes_per_arm"]
    raw = summary[summary.method.eq("raw")].set_index(key)
    summary = summary.join(raw.diff_recall_pp.rename("raw_diff_pp"), on=key)
    summary["diff_gain_pp"] = summary.diff_recall_pp-summary.raw_diff_pp
    summary.to_csv(OUT / "diversity_summary.csv", index=False)


def examples(test, classes):
    chars = classes.set_index("label").char.to_dict()
    cases = []
    for method in CANDIDATES:
        reference = {"gate_formal":"formal", "gate_budget":"global_budget", "balanced_head":"raw"}[method]
        if method not in test:
            continue
        available = test[test[method].notna() & test[reference].notna()]
        for outcome in ("corrected","harmed"):
            wrong, right = (reference, method) if outcome == "corrected" else (method, reference)
            flips = available[(available[wrong] != available.label) & (available[right] == available.label)]
            for group, subset in flips.groupby("group"):
                pairs = (subset.groupby(["label",wrong], as_index=False).agg(
                    groups=("dup_group","nunique"), splits=("split_seed","nunique"), images=("path","nunique"))
                    .sort_values(["groups","splits","images","label",wrong], ascending=[False,False,False,True,True]))
                top = pairs.iloc[0]
                sample = subset[subset.label.eq(top.label) & subset[wrong].eq(top[wrong])].sort_values(["path","split_seed"]).iloc[0]
                assert (ROOT / "data/raw/HUST-OBC" / sample.path).is_file()
                cases.append(dict(method=method, reference=reference, outcome=outcome, true_group=group,
                                  true_char=chars[sample.label], before_char=chars[sample[reference]], after_char=chars[sample[method]],
                                  true_label=sample.label, before_label=sample[reference], after_label=sample[method],
                                  pair_groups=top.groups, pair_splits=top.splits, pair_images=top.images,
                                  example_split=sample.split_seed, path=sample.path, source=sample.source, dup_group=sample.dup_group))
    pd.DataFrame(cases).to_csv(OUT / "error_cases.csv", index=False)


def main():
    classes = pd.read_csv(OUT / "per_class.csv", dtype={"class_id": str})
    images = pd.read_csv(OUT / "predictions.csv", dtype={"class_id": str})
    include = ["raw","formal","weak","global_budget",*CANDIDATES]
    diversity(classes[classes.method.isin(include)])
    test = images[images.partition.eq("test")]
    examples(test, classes)
    overlaps = []
    for a,b in combinations(SPLITS,2):
        first, second = test[test.split_seed.eq(a)], test[test.split_seed.eq(b)]
        overlaps.append(dict(split_a=a, split_b=b, shared_images=len(set(first.path)&set(second.path)),
                             shared_groups=len(set(first.dup_group)&set(second.dup_group))))
    pd.DataFrame(overlaps).to_csv(OUT / "test_overlap.csv", index=False)


if __name__ == "__main__":
    main()
