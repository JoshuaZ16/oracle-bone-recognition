"""Paired class-balanced head refits with and without teacher distillation."""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from obc_lt.common import file_hash, save_json
from obc_lt.analysis.validation_diagnostics import GROUPS, read_json
from obc_lt.analysis.prior_sensitivity import recalls


EPOCHS = 20
BATCH = 512
ALPHA = .5
TEMPERATURE = 2.
SEED = 0


def load_features(folder, frame, split):
    path = folder / "outputs" / f"{split}.npz"
    expected_hash = read_json(folder / "TRAIN_COMPLETE.json")["outputs"][split]["sha256"]
    if file_hash(path) != expected_hash:
        raise ValueError(f"Unexpected hash for {path}")
    with np.load(path, allow_pickle=False) as arrays:
        y, image_paths = arrays["labels"], arrays["paths"]
        if not np.array_equal(y, frame.label) or not np.array_equal(image_paths, frame.path):
            raise ValueError(f"Unexpected image order for {path}")
        feats, logits = arrays["features"], arrays["logits"]
    if not np.isfinite(feats).all() or not np.isfinite(logits).all():
        raise ValueError(f"Nonfinite features or logits in {path}")
    return feats, logits, y, expected_hash


def training_loss(logits, label, teacher, alpha):
    loss = F.cross_entropy(logits, label)
    if alpha:
        teacher_probs = F.softmax(teacher / TEMPERATURE, dim=1)
        soft_loss = F.kl_div(F.log_softmax(logits / TEMPERATURE, dim=1), teacher_probs,
                             reduction="batchmean")
        loss = (1 - alpha) * loss + alpha * TEMPERATURE ** 2 * soft_loss
    return loss


def run(root, output, threads, split_seed=42, refit_distillation=True):
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    split = root / f"data/meta/splits/split_s{split_seed}/split.csv"
    frame = pd.read_csv(split)
    base = root / f"experiments/runs/main_v2_s{split_seed}_t0"
    train = frame[frame.split.eq("train")]
    val = frame[frame.split.eq("val")]
    features, teacher, y, train_hash = load_features(base, train, "train")
    val_features, val_logits, val_y, val_hash = load_features(base, val, "val")
    classes = teacher.shape[1]
    counts = np.bincount(y, minlength=classes)
    if (classes != 1466 or np.any(counts == 0)
            or np.any(np.bincount(val_y, minlength=classes) == 0)):
        raise ValueError("Missing train or validation class")
    groups = np.select([counts >= 80, counts >= 21], GROUPS[:2], default="tail")

    def metrics(pred):
        recall = recalls(val_y, pred, classes)
        correct = pred == val_y
        raw_correct = val_logits.argmax(axis=1) == val_y
        return dict(accuracy=float(correct.mean()), balanced_accuracy=float(recall.mean()),
                    **{f"{g}_recall": float(recall[groups == g].mean()) for g in GROUPS},
                    **{f"{g}_harmed": int((raw_correct & ~correct & (groups[val_y] == g)).sum())
                       for g in GROUPS})

    x = torch.from_numpy(features)
    vx = torch.from_numpy(val_features)
    y = torch.from_numpy(y).long()
    teacher = torch.from_numpy(teacher)
    generator = torch.Generator().manual_seed(SEED)
    # One epoch has the same number of draws as the original training set.
    weights = torch.as_tensor(1 / counts[y], dtype=torch.float64)
    batches = [torch.multinomial(weights, len(x), replacement=True, generator=generator)
               for _ in range(EPOCHS)]
    torch.manual_seed(SEED)
    initial_state = torch.nn.Linear(x.shape[1], classes).state_dict()

    results = [dict(method="original_head", epoch=None, **metrics(val_logits.argmax(axis=1)))]
    history = []
    fits = [("balanced_head", 0.)]
    if refit_distillation:
        fits.append(("balanced_head_kd", ALPHA))
    for name, alpha in fits:
        model = torch.nn.Linear(x.shape[1], classes)
        model.load_state_dict(initial_state)
        assert all(torch.equal(value, initial_state[key]) for key, value in model.state_dict().items())
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.0001)
        selected = None
        for epoch, indices in enumerate(batches, 1):
            model.train()
            sum_loss = 0.
            for rows in indices.split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = training_loss(model(x[rows]), y[rows], teacher[rows] if alpha else None, alpha)
                loss.backward()
                optimizer.step()
                sum_loss += loss.item() * len(rows)
            with torch.inference_mode():
                model.eval()
                pred = model(vx).argmax(dim=1).numpy()
            current = dict(method=name, epoch=epoch, **metrics(pred))
            history.append(dict(**current, train_loss=sum_loss / len(x)))
            if selected is None or current["balanced_accuracy"] > selected["balanced_accuracy"]:
                selected = current
                checkpoint = {k: v.detach().clone() for k, v in model.state_dict().items()}
                best_pred = pred.copy()
            print(f"{name} epoch {epoch}/{EPOCHS} val_BA={current['balanced_accuracy']:.6f}", flush=True)
        model.load_state_dict(checkpoint)
        with torch.inference_mode():
            np.testing.assert_array_equal(model(vx).argmax(dim=1).numpy(), best_pred)
        results.append(selected)
        np.savez_compressed(output / f"{name}.npz", prediction=best_pred,
                            **{k: v.numpy() for k, v in checkpoint.items()})
    pd.DataFrame(history).to_csv(output / "epochs.csv", index=False)
    pd.DataFrame(results).to_csv(output / "comparison.csv", index=False)
    save_json(output / "provenance.json", dict(
        source_run=base.name, split_seed=split_seed, train_seed=SEED, epochs=EPOCHS, batch_size=BATCH,
        val_sha256=val_hash, train_sha256=train_hash, split_sha256=file_hash(split),
        sampling="per-image weights 1/n_class, replacement; identical ordered draws across fits",
        optimizer="AdamW(lr=0.0003, weight_decay=0.0001)", l2_normalized_features=False,
        distillation_alpha=ALPHA if refit_distillation else 0.,
        temperature=TEMPERATURE if refit_distillation else None,
        teacher="original head train logits" if refit_distillation else None,
        checkpoint_rule="Max validation BA, earliest at tie",
        train_samples_per_epoch=len(x), num_workers=threads, device="CPU",
        elapsed_seconds=time.perf_counter() - started, test_used_for_selection=False,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("experiments/results/long_tail_step2/frozen_head"))
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    run(args.root.resolve(), args.output.resolve(), args.threads)
