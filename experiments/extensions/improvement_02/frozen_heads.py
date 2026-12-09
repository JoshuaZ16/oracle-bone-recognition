"""Fit input-dependent calibration and difficulty-weighted heads on frozen features."""
import hashlib
import shutil
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from obc_lt.common import file_hash, save_json
from obc_lt.models.training import atomic_torch, write_train_log
from shared import BASE, C, HEADS, HISTORICAL, bal_accuracy, base_run, freeze, read, read_partition, require, run_path, save_npz, state_hash

BATCH = 512
EPOCHS = 20
TAU_METHODS = ("constant_tau", "image_tau")


class Tau(nn.Module):
    def __init__(self, per_image, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width)) if per_image else None
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, h):
        value = h @ self.weight + self.bias if self.weight is not None else self.bias.expand(len(h))
        return 2 * value.sigmoid()


def get_model(method, width):
    if method in TAU_METHODS:
        return Tau(method == "image_tau", width)
    return nn.Linear(width, C)


def standardize(train):
    mean = train.mean(0)
    scale = train.std(0, unbiased=False)
    return mean, torch.where(scale == 0, torch.ones_like(scale), scale)


def difficulty_weights(logits, y, counts):
    teacher_p = torch.cat([z.softmax(1).gather(1, labels[:, None]).ravel()
                           for z, labels in zip(logits.split(BATCH), y.split(BATCH))])
    base = 2 - teacher_p
    mean = torch.bincount(y, weights=base.double(), minlength=C) / torch.from_numpy(counts)
    weights = (base / mean[y]).float()
    np.testing.assert_allclose(np.bincount(y.numpy(), weights=weights.numpy()) / counts, 1., atol=1e-6)
    return weights


def draw_plan(counts, y, seed):
    generator = torch.Generator().manual_seed(seed)
    weights = torch.as_tensor(1 / counts[y], dtype=torch.float64)
    draws = [torch.multinomial(weights, len(y), replacement=True, generator=generator) for _ in range(EPOCHS)]
    return draws, [hashlib.sha256(i.numpy().tobytes()).hexdigest() for i in draws]


@torch.inference_mode()
def predict(model, method, h, z, log_prior, norm):
    if method not in TAU_METHODS:
        return model(h).argmax(1).numpy(), None
    require(norm is not None, "Missing training-only feature normalization")
    std_h = (h - norm["mean"]) / norm["scale"]
    tau = model(std_h)
    pred = torch.cat([(scores - t[:, None] * log_prior).argmax(1)
                      for scores, t in zip(z.split(BATCH), tau.split(BATCH))])
    return pred.numpy(), tau.numpy()


def predict_checkpoint(out, method, h, z, log_prior):
    state = torch.load(out / "best.pt", weights_only=True, map_location="cpu")
    model = get_model(method, h.shape[1])
    model.load_state_dict(state["model"])
    return predict(model.eval(), method, h, z, log_prior, state.get("norm"))


def coverage(out, train, weights, draws, counts):
    labels = train.label.to_numpy()
    w = weights.numpy()
    group_index = train.groupby(["label", "dup_group"], sort=False).ngroup().to_numpy()
    selected = np.unique(np.concatenate([rows.numpy() for rows in draws]))
    total_draws = np.bincount(np.concatenate([labels[rows] for rows in draws]), minlength=C)
    records = []
    for epoch, rows in enumerate(draws, 1):
        idx = rows.numpy()
        _, first = np.unique(group_index[idx], return_index=True)
        covered = np.bincount(labels[idx[first]], minlength=C)
        records.append(pd.DataFrame(dict(epoch=epoch, label=np.arange(C), covered_groups=covered)))
    pd.concat(records, ignore_index=True).to_csv(out / "coverage_by_epoch.csv.gz", index=False)
    for label in range(C):
        mask = labels == label
        values = w[mask]
        covered_indices = selected[labels[selected] == label]
        covered_groups = int(len(np.unique(group_index[covered_indices])))
        support_groups = int(len(np.unique(group_index[mask])))
        quantiles = np.quantile(values, [0., .1, .25, .5, .75, .9, 1.])
        yield dict(label=label, count=int(counts[label]),
                   weight_min=quantiles[0], weight_p10=quantiles[1], weight_p25=quantiles[2],
                   weight_p50=quantiles[3], weight_p75=quantiles[4], weight_p90=quantiles[5],
                   weight_max=quantiles[6], effective_sample_size=float(values.sum()**2 / (values @ values)),
                   support_groups=support_groups, covered_groups=covered_groups,
                   total_draws=int(total_draws[label]))


def historical_head(split, binding, data, model, h, val_z, val_y):
    info = read(HISTORICAL)["runs"][str(split)]["rules"]["balanced_head"]
    path = BASE / info["path"]
    provenance = read(path.with_name("provenance.json"))
    expected = {
        "split_seed": split, "train_seed": 0, "source_run": f"main_v2_s{split}_t0",
        "split_sha256": file_hash(data[0]), "train_sha256": binding["outputs"]["train"],
        "val_sha256": binding["outputs"]["val"], "epochs": EPOCHS, "batch_size": BATCH,
        "optimizer": "AdamW(lr=0.0003, weight_decay=0.0001)",
        "l2_normalized_features": False, "test_used_for_selection": False,
        "train_samples_per_epoch": int(data[2].sum()), "checkpoint_rule": "Max validation BA, earliest at tie",
    }
    require(all(provenance[k] == v for k, v in expected.items())
            and provenance["sampling"].startswith("per-image weights 1/n_class, replacement;"),
            f"Historical equal head protocol differs: {path}")
    require(file_hash(path) == info["sha256"], f"Historical head hash differs: {path}")
    history = pd.read_csv(path.with_name("epochs.csv")).query("method == 'balanced_head'")
    require(history["epoch"].tolist() == list(range(1, EPOCHS + 1))
            and int(history.loc[history.balanced_accuracy.idxmax(), "epoch"]) == info["epoch"],
            f"Historical epoch selection differs: {path}")
    with np.load(path, allow_pickle=False) as arrays:
        model.load_state_dict({name: torch.from_numpy(arrays[name]) for name in ("weight", "bias")})
        pred = predict(model, "balanced_head", h, val_z, None, None)[0]
        np.testing.assert_array_equal(pred, arrays["prediction"])
    return history, info


def fit(out, method, split, seed, data, binding, protocol, batches, batch_hashes, train_arrays, val_arrays,
        log_prior, weights, norm, short=False):
    out.mkdir(parents=True, exist_ok=True)
    seal = out / "TRAIN_COMPLETE.json"
    last = out / "last.pt"
    if seal.exists():
        done = read(seal)
        require(done["protocol_sha256"] == protocol and file_hash(out / "best.pt") == done["checkpoint_sha256"]
                and file_hash(out / "val.npz") == done["val_sha256"], f"Completed run changed: {out}")
        last.unlink(missing_ok=True)
        return done
    started = time.perf_counter()
    torch.manual_seed(seed)
    h, z, y = train_arrays
    val_h, val_z, val_y = val_arrays
    model = get_model(method, h.shape[1])
    initial = state_hash(model.state_dict())
    parameters = norm if method in TAU_METHODS else None
    rate = .001 if parameters is not None else .0003
    epoch_count = 2 if short else EPOCHS
    config = dict(method=method, split=split, seed=seed, initial_sha256=initial, protocol_sha256=protocol,
                  draw_sha256=batch_hashes[:epoch_count], base=binding, learning_rate=rate,
                  torch=str(torch.__version__), batch_size=BATCH, epochs=epoch_count)
    freeze(out / "configuration.json", config)
    if method == "balanced_head" and seed == 0 and not short:
        history, source = historical_head(split, binding, data, model, val_h, val_z, val_y)
        best_epoch = source["epoch"]
        best_state = model.state_dict()
        shutil.copyfile((BASE / source["path"]).with_name("provenance.json"), out / "historical_provenance.json")
        history.to_csv(out / "train_log.csv", index=False)
    else:
        source = None
        optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.0001)
        logs, best, best_epoch, best_state = [], -1., None, None
        if last.exists():
            checkpoint = torch.load(last, weights_only=True, map_location="cpu")
            model.load_state_dict(checkpoint["current"])
            optimizer.load_state_dict(checkpoint["optimizer"])
            logs, best, best_epoch, best_state = (checkpoint[k] for k in ("logs", "best", "best_epoch", "best_state"))
            write_train_log(out, logs)
        for epoch, indices in enumerate(batches[:epoch_count], 1):
            if epoch <= len(logs):
                continue
            sums = 0.
            for index in indices.split(BATCH)[:2] if short else indices.split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                if parameters is None:
                    loss = F.cross_entropy(model(h[index]), y[index],
                                           reduction="none" if method == "difficulty_head" else "mean")
                    if method == "difficulty_head":
                        loss = (loss * weights[index]).mean()
                else:
                    tau = model((h[index] - norm["mean"]) / norm["scale"])
                    loss = F.cross_entropy(z[index] - tau[:, None] * log_prior, y[index])
                require(bool(torch.isfinite(loss)), "Nonfinite head loss")
                loss.backward()
                optimizer.step()
                sums += float(loss.detach()) * len(index)
            pred = predict(model, method, val_h, val_z, log_prior, parameters)[0]
            val_ba = bal_accuracy(val_y.numpy(), pred)
            logs.append(dict(epoch=epoch, train_loss=sums / (min(len(indices), 2*BATCH) if short else len(indices)),
                             val_balanced_accuracy=val_ba))
            if val_ba > best:
                best, best_epoch = val_ba, epoch
                best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            atomic_torch(dict(current=model.state_dict(), optimizer=optimizer.state_dict(), logs=logs,
                              best=best, best_epoch=best_epoch, best_state=best_state), last)
            write_train_log(out, logs)
            print(out.name, epoch, val_ba, flush=True)
    atomic_torch(dict(model=best_state, norm=parameters), out / "best.pt")
    pred, tau = predict_checkpoint(out, method, val_h, val_z, log_prior)
    val_ba_final = bal_accuracy(val_y.numpy(), pred)
    if source is None:
        require(val_ba_final == best, f"Restored validation BA differs: {out}")
    save_npz(out / "val.npz", pred=pred, **({"tau": tau} if tau is not None else {}))
    if method in TAU_METHODS:
        pred, tau = predict_checkpoint(out, method, h, z, log_prior)
        save_npz(out / "train_diagnostics.npz", pred=pred, tau=tau)
    if method == "difficulty_head" and not short:
        rows = list(coverage(out, data[1].loc[data[1].split == "train"], weights, batches, data[2]))
        pd.DataFrame(rows).to_csv(out / "difficulty_by_class.csv", index=False)
    done = dict(protocol_sha256=protocol, val_sha256=file_hash(out / "val.npz"),
                checkpoint_sha256=file_hash(out / "best.pt"), selected_epoch=best_epoch,
                epochs=epoch_count, initial_sha256=initial, draw_sha256=batch_hashes[:epoch_count],
                validation_ba=val_ba_final,
                source=source, elapsed_seconds=time.perf_counter() - started)
    save_json(seal, done)
    last.unlink(missing_ok=True)
    return done


def run_pair(split, seed, data, binding, protocol, smoke_dir=None):
    torch.set_num_threads(6)
    torch.use_deterministic_algorithms(True)
    folder = base_run(split, seed) / "outputs"
    train, val = [read_partition(folder / f"{part}.npz", data[1].loc[data[1].split == part],
                                 binding["outputs"][part]) for part in ("train", "val")]
    counts = data[2]
    h, z, y = train
    mean, scale = standardize(h)
    norm = {"mean": mean, "scale": scale}
    log_prior = torch.log(torch.as_tensor(counts / counts.sum(), dtype=z.dtype))
    weights = difficulty_weights(z, y, counts)
    batches, hashes = draw_plan(counts, y.numpy(), seed)
    for method in TAU_METHODS:
        torch.testing.assert_close(get_model(method, h.shape[1])(h[:3]), torch.ones(3))
    done = {}
    for method in HEADS:
        path = smoke_dir / method if smoke_dir else run_path(method, split, seed)
        done[method] = fit(path, method, split, seed, data, binding, protocol, batches, hashes,
                           train, val, log_prior, weights, norm, short=smoke_dir is not None)
    require(done["balanced_head"]["initial_sha256"] == done["difficulty_head"]["initial_sha256"],
            f"Head initializations differ {split}/{seed}")
    require(all(record["draw_sha256"] == done["balanced_head"]["draw_sha256"] for record in done.values()),
            f"Ordered class-balanced draws differ {split}/{seed}")
    return done
