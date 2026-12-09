"""Paired full-network ALA training with epoch recovery."""
import hashlib
import os
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from obc_lt.common import environment, file_hash, save_json
from obc_lt.data.dataset import CharacterDataset, make_loader
from obc_lt.models.resnet import ResNetClassifier
from obc_lt.models.training import atomic_torch, seed_everything, write_train_log
from shared import BASE, C, CFG, GROUPS, NETWORKS, WEIGHTS, bal_accuracy, freeze, read, require, save_npz, state_hash

SCALE = 30
MARGIN_BINS = np.linspace(0, 1 / np.log(2) + 1e-6, 41)


class CosineHead(nn.Linear):
    def forward(self, features):
        return F.linear(F.normalize(features), F.normalize(self.weight))


def make_model(pretrained, device):
    model = ResNetClassifier(C, CFG["architecture"], pretrained)
    model.classifier = CosineHead(model.classifier.in_features, C, bias=False)
    return model.to(device)


def factors(counts, device):
    quantity = 1 / np.log1p(counts / counts.min())
    return torch.as_tensor(quantity, dtype=torch.float32, device=device), float(np.average(quantity, weights=counts))


def ala_loss(cosine, y, method, q, q_bar):
    target = cosine.gather(1, y[:, None]).squeeze(1)
    d = (1 - target.detach().clamp(-1, 1)) / 2
    if method == "cosine_ce":
        margin = torch.zeros_like(d)
    elif method == "frequency":
        margin = .5 * q[y]
    elif method == "difficulty":
        margin = d * q_bar
    elif method == "joint":
        margin = d * q[y]
    else:
        raise ValueError(f"Unknown margin {method}")
    logits = cosine.scatter(1, y[:, None], (target - margin)[:, None]) * SCALE
    return F.cross_entropy(logits, y), margin


def dataset(split_path, part):
    return CharacterDataset(BASE / CFG["raw_dir"], split_path, part, CFG["image_size"], augment=part == "train")


@torch.inference_mode()
def predict(model, loader, expected, device):
    model.eval()
    preds, labels, paths = [], [], []
    for x, y, names in loader:
        cosine, _ = model(x.to(device))
        require(bool(torch.isfinite(cosine).all()), "Nonfinite cosine predictions")
        preds.append(cosine.argmax(1).cpu().numpy())
        labels.append(y.numpy())
        paths.extend(names)
    require(paths == expected.path.tolist() and np.array_equal(np.concatenate(labels), expected.label),
            "Prediction row order differs")
    return np.concatenate(preds)


def predict_checkpoint(path, split_path, frame, part, seed, device):
    model = make_model(False, device)
    model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
    loader = make_loader(dataset(split_path, part), CFG["batch_size"], seed, False, CFG["workers"])
    return predict(model, loader, frame.loc[frame.split == part], device)


def margin_summary(groups, labels, margins):
    by_image = groups[labels]
    return {
        g: {"count": int(len(values)), "sum": float(values.sum(dtype=np.float64)),
            "histogram": np.histogram(values, bins=MARGIN_BINS)[0].tolist()}
        for g in GROUPS
        for values in (margins[by_image == g],)
    }


def train(out, method, split, seed, data, protocol, *, limit=None, pause_after=None):
    device = CFG["device"]
    require(torch.cuda.is_available(), "CUDA unavailable")
    torch.set_num_threads(CFG["cpu_threads"])
    split_path, frame, counts, groups = data
    out.mkdir(parents=True, exist_ok=True)
    seal = out / "TRAIN_COMPLETE.json"
    if seal.exists():
        done = read(seal)
        require(done["protocol_sha256"] == protocol and file_hash(out / "best.pt") == done["checkpoint_sha256"]
                and file_hash(out / "val.npz") == done["val_sha256"], f"Completed run changed {out}")
        (out / "last.pt").unlink(missing_ok=True)
        for path in out.glob("best_epoch*.pt"):
            path.unlink()
        return done
    seed_everything(seed)
    model = make_model(True, device)
    q, q_bar = factors(counts, device)
    initial = state_hash(model.state_dict())
    config = {
        "method": method, "split": split, "seed": seed, "protocol_sha256": protocol,
        "split_sha256": file_hash(split_path), "pretrained_sha256": file_hash(WEIGHTS),
        "initial_sha256": initial, "q_bar": q_bar, "margin_histogram_edges": MARGIN_BINS.tolist(),
        "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "cublas_workspace": os.getenv("CUBLAS_WORKSPACE_CONFIG"), "limit_batches": limit,
    }
    freeze(out / "configuration.json", config)
    if not (out / "environment.json").exists():
        save_json(out / "environment.json", environment())
    optimizer = torch.optim.AdamW(model.parameters(), lr=CFG["learning_rate"], weight_decay=CFG["weight_decay"])
    last = out / "last.pt"
    logs, summaries, best_epoch, best = [], [], 0, -1.
    (out / "best.pt").unlink(missing_ok=True)
    if last.exists():
        state = torch.load(last, weights_only=True, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        logs, summaries, best_epoch, best = (state[k] for k in ("logs", "summaries", "best_epoch", "best"))
        require((out / f"best_epoch{best_epoch:02d}.pt").is_file(), "Resume checkpoint incomplete")
        write_train_log(out, logs)
        save_json(out / "recovery.json", {"restored_epoch": len(logs), "best_epoch": best_epoch})
        del state
    trainset, valset = dataset(split_path, "train"), dataset(split_path, "val")
    valloader = make_loader(valset, CFG["batch_size"], seed, False, CFG["workers"])
    y_val = valset.frame.label.to_numpy()
    epoch_limit = 2 if limit else CFG["epochs"]
    for epoch in range(len(logs) + 1, epoch_limit + 1):
        epoch_seed = seed * 100003 + epoch
        seed_everything(epoch_seed)
        loader = make_loader(trainset, CFG["batch_size"], epoch_seed, True, CFG["workers"])
        clock = time.perf_counter()
        model.train()
        losses, margins, targets = [], [], []
        order = hashlib.sha256()
        for batch, (x, y, paths) in enumerate(loader, 1):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            cosine, _ = model(x)
            loss, margin = ala_loss(cosine, y, method, q, q_bar)
            require(bool(torch.isfinite(loss)), "Nonfinite training loss")
            loss.backward()
            optimizer.step()
            losses.append(loss.detach() * len(y))
            margins.append(margin)
            targets.append(y)
            order.update(("\n".join(paths) + "\n").encode())
            if batch == 1 or batch % 50 == 0:
                save_json(out / "progress.json", dict(epoch=epoch, batch=batch, batches=len(loader),
                                                    pid=os.getpid(), time=time.time()))
            if limit and batch >= limit:
                break
        pred = predict(model, valloader, valset.frame, device)
        val_ba = bal_accuracy(y_val, pred)
        labels = torch.cat(targets).cpu().numpy()
        values = torch.cat(margins).cpu().numpy()
        logs.append(dict(epoch=epoch, train_loss=float(torch.stack(losses).sum()) / len(labels),
                         val_balanced_accuracy=val_ba, epoch_seconds=time.perf_counter() - clock,
                         order_sha256=order.hexdigest()))
        summaries.append(margin_summary(groups, labels, values))
        if val_ba > best:
            best, best_epoch = val_ba, epoch
            atomic_torch(model.state_dict(), out / f"best_epoch{epoch:02d}.pt")
        atomic_torch(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), logs=logs,
                          summaries=summaries, best_epoch=best_epoch, best=best), last)
        for path in out.glob("best_epoch*.pt"):
            if path.name != f"best_epoch{best_epoch:02d}.pt":
                path.unlink()
        write_train_log(out, logs)
        print(out.name, logs[-1], flush=True)
        if pause_after == epoch:
            return None
    best_path = out / "best.pt"
    os.link(out / f"best_epoch{best_epoch:02d}.pt", best_path)
    val_pred = predict_checkpoint(best_path, split_path, frame, "val", seed, device)
    require(bal_accuracy(y_val, val_pred) == best, "Restored validation BA differs")
    save_npz(out / "val.npz", pred=val_pred)
    save_json(out / "margin_by_epoch.json", summaries)
    done = dict(protocol_sha256=protocol, checkpoint_sha256=file_hash(best_path),
                val_sha256=file_hash(out / "val.npz"), selected_epoch=best_epoch, validation_ba=best,
                epochs=len(logs), initial_sha256=initial, epoch_order_sha256=[row["order_sha256"] for row in logs])
    save_json(seal, done)
    last.unlink(missing_ok=True)
    (out / f"best_epoch{best_epoch:02d}.pt").unlink(missing_ok=True)
    return done


def check_loss():
    q, q_bar = factors(np.array([1, 2, 8]), "cpu")
    cosine = torch.tensor([[-1., .25, 1.], [.3, 1., -.1], [.1, -.2, 0.]], requires_grad=True)
    y = torch.arange(3)
    d = torch.tensor([1., 0., .5])
    require(bool(torch.all(q[:-1] > q[1:])), "Q must decrease with class size")
    for method, expected in zip(NETWORKS, (torch.zeros(3), .5*q, d*q_bar, d*q)):
        loss, margin = ala_loss(cosine, y, method, q, q_bar)
        torch.testing.assert_close(margin, expected)
        require(not margin.requires_grad, "Difficulty unexpectedly differentiable")
        adjusted = cosine - torch.diag(expected)
        torch.testing.assert_close(loss, F.cross_entropy(SCALE * adjusted, y))
        torch.testing.assert_close(torch.autograd.grad(loss, cosine)[0],
                                   torch.autograd.grad(F.cross_entropy(SCALE * adjusted, y), cosine)[0])
    head = CosineHead(2, 3, bias=False)
    x = torch.tensor([[1., 2.], [3., -2.]])
    torch.testing.assert_close(head(x), head(4*x))
