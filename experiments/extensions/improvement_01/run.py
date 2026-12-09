"""Launch and resume the 36-cell training matrix using isolated mainline code."""
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone
import traceback

import numpy as np
import pandas as pd
import torch
import yaml

from obc_lt.analysis.prior_sensitivity import GRID, predict
from obc_lt.common import file_hash, save_json
from obc_lt.data.dataset import CharacterDataset, make_loader
from obc_lt.models.resnet import ResNetClassifier, restore_checkpoint
from obc_lt.models.training import (
    TRAIN_STRENGTHS, export_outputs, prior_loss, seed_everything, train, validate_output,
)

BASE = Path(os.environ["OBC_BASE"])
OUT = Path(os.environ["OBC_RESULTS"])
RECIPE = Path(__file__).resolve().parent
MATRIX = [(split, seed) for split in (42, 43, 44) for seed in (0, 1, 2)]
C = 1466
ENV_KEYS = ("gpu", "torch_version", "cuda_version", "CUBLAS_WORKSPACE_CONFIG",
            "split_sha256", "weight_sha256", "split_seed", "train_seed", "precision")
REUSE = {0.5: "extension_s2_train_prior05_s42_t0", 1.0: "extension_s2_train_prior10_s42_t0"}


def read(path):
    return json.loads(path.read_text())


def require(condition, context):
    if not condition:
        raise ValueError(context)


def freeze(path, value):
    if path.exists():
        require(read(path) == value, f"Immutable record differs: {path}")
    else:
        save_json(path, value)


def read_config(path):
    return yaml.safe_load(path.read_text())


def relative(path):
    return str(path.relative_to(BASE))


def split_data(config, split):
    path = Path(config["split_template"].format(split_seed=split))
    frame = pd.read_csv(path, dtype={"class_id": str})
    counts = np.bincount(frame.loc[frame.split == "train", "label"], minlength=C)
    require(len(counts) == C and counts.min() > 0, f"Missing training class: {split}")
    require(frame.groupby("dup_group").split.nunique().max() == 1,
            f"Near-duplicate group crosses partitions: {split}")
    mapping = {int(i): s for i, s in frame.groupby("label").class_id.first().items()}
    require(frame.groupby("label").class_id.nunique().max() == 1 and len(set(mapping.values())) == C,
            f"Invalid class mapping: {split}")
    return path, frame, counts, mapping


def load_output(path, frame, partition):
    with np.load(path, allow_pickle=False) as data:
        values = {key: data[key] for key in ("labels", "logits", "features", "paths")}
    validate_output(values, frame, partition, C)
    return values


def validation(run, config, split, seed, data):
    split_path, frame, _, mapping = data
    actual = read_config(run / "config.yaml")
    require(actual == config, f"Configuration mismatch: {run.name}")
    done = read(run / "TRAIN_COMPLETE.json")
    selected = read(run / "selection.json")
    env = read(run / "env.json")
    logs = pd.read_csv(run / "train_log.csv")
    require(done["epochs"] == 60 and logs.epoch.tolist() == list(range(1, 61))
            and env["status"] == "completed", f"Training incomplete: {run.name}")
    require(env["split_seed"] == split and env["train_seed"] == seed
            and env["split_sha256"] == file_hash(split_path), f"Split/seed mismatch: {run.name}")
    require(not selected["test_used_for_selection"]
            and selected["selected_epoch"] == int(logs.loc[logs.val_balanced_accuracy.idxmax(), "epoch"]),
            f"Checkpoint selection mismatch: {run.name}")
    checkpoint_path = run / "best.pt"
    val_path = run / "outputs" / "val.npz"
    require(file_hash(checkpoint_path) == done["best_sha256"]
            and file_hash(val_path) == done["outputs"]["val"]["sha256"], f"Hash mismatch: {run.name}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    require((ckpt["epoch"], ckpt["split_seed"], ckpt["train_seed"], ckpt["num_classes"],
             ckpt["split_sha256"], ckpt["class_ids"]) ==
            (selected["selected_epoch"], split, seed, C, env["split_sha256"], mapping),
            f"Checkpoint metadata mismatch: {run.name}")
    output = load_output(val_path, frame, "val")
    y, pred = output["labels"], output["logits"].argmax(1)
    ba = (np.bincount(y[pred == y], minlength=C) / np.bincount(y, minlength=C)).mean()
    require(abs(ba - selected["validation_balanced_accuracy"]) < 1e-12,
            f"Validation BA mismatch: {run.name}")
    binding = dict(run=relative(run), split_sha256=env["split_sha256"],
                   trainer_sha256=env["source_hashes"]["src/obc_lt/models/training.py"],
                   configuration_sha256=file_hash(run / "config.yaml"),
                   best_sha256=done["best_sha256"], val_sha256=done["outputs"]["val"]["sha256"],
                   selected_epoch=selected["selected_epoch"])
    return binding, env, output


def state_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def smoke(config, split, data):
    seed_everything(0)
    torch.set_num_threads(config["cpu_threads"])
    x, y, _ = next(iter(make_loader(CharacterDataset(config["raw_dir"], data[0], "train",
                 config["image_size"], augment=True), config["batch_size"], 1, True, config["workers"])))
    model = ResNetClassifier(C, config["architecture"], pretrained=True).cuda().eval()
    z, _ = model(x.cuda())
    y = y.cuda()
    prior = data[2] / data[2].sum()
    log_prior = torch.as_tensor(np.log(prior), device="cuda", dtype=torch.float32)
    ce = torch.nn.functional.cross_entropy(z, y)
    zero = prior_loss(z, y, 0 * log_prior)
    gradients = torch.autograd.grad(ce, tuple(model.parameters()), retain_graph=True)
    zero_gradients = torch.autograd.grad(zero, tuple(model.parameters()))
    require(torch.equal(ce, zero) and all(torch.equal(a, b) for a, b in zip(gradients, zero_gradients)),
            "Zero strength loss or parameter gradients differ")
    require(np.array_equal(z.detach().cpu().numpy().argmax(1),
                           predict(z.detach().cpu().numpy(), prior, 0)), "Zero strength prediction differs")
    # Equal raw logits: training adds log-prior and favors the frequent target;
    # prediction subtracts log-prior and favors the rare candidate.
    pair = torch.zeros((1, 2), device="cuda")
    target = torch.tensor([0], device="cuda")
    pair_prior = np.array([0.8, 0.2])
    shift = torch.as_tensor(np.log(pair_prior), device="cuda", dtype=torch.float32)
    require(prior_loss(pair, target, shift) < torch.nn.functional.cross_entropy(pair, target)
            and predict(pair.cpu().numpy(), pair_prior, 1).item() == 1, "Prior sign verification failed")
    save_json(OUT / "smoke.json", dict(split_seed=split, batch=len(y), zero_loss_identical=True,
              parameters_with_identical_gradients=len(gradients), zero_predictions_identical=True,
              training_addition_and_prediction_subtraction_verified=True,
              gpu=torch.cuda.get_device_name(0)))


def verify_prior(run, config, split, seed, data, baseline_env, initial, replay=False):
    binding, env, saved = validation(run, config, split, seed, data)
    require(env["train_logit_tau"] == config["train_logit_tau"]
            and env["train_prior_counts"] == data[2].tolist()
            and env["initial_state_sha256"] == initial
            and all(env[k] == baseline_env[k] for k in ENV_KEYS)
            and not env["test_exported"], f"Prior or reproducibility mismatch: {run.name}")
    if replay:
        require(binding["trainer_sha256"] == (RECIPE / "historic_trainer.sha256").read_text().strip(),
                f"Historical trainer differs: {run.name}")
        model, _ = restore_checkpoint(run / "best.pt", "cuda")
        ds = CharacterDataset(config["raw_dir"], data[0], "val", config["image_size"])
        values = export_outputs(model, make_loader(ds, config["batch_size"], seed, False,
                                                  config["workers"]), "cuda")
        validate_output(values, data[1], "val", C)
        require(np.array_equal(saved["logits"].argmax(1), values["logits"].argmax(1)),
                f"Full validation replay Top-1 differs: {run.name}")
        np.testing.assert_allclose(values["logits"], saved["logits"], rtol=1e-5, atol=5e-5)
        binding["full_replayed_validation_images"] = len(values["labels"])
    return dict(binding, initial_state_sha256=initial)


def persist_ledger(rows):
    save_json(OUT / "ledger.json", rows)
    temp = OUT / "ledger.csv.tmp"
    pd.DataFrame(rows).to_csv(temp, index=False)
    os.replace(temp, OUT / "ledger.csv")


def new_rows():
    return [dict(method="train_prior", split_seed=split, train_seed=seed, tau=tau,
                 run_id=f"prior{round(tau * 100):03d}_s{split}_t{seed}", status="planned",
                 trained=False, validation_verified=False, test_verified=False)
            for split, seed in MATRIX for tau in TRAIN_STRENGTHS]


def update(row, rows, **changes):
    row.update(changes)
    persist_ledger(rows)


def main():
    formal = read(BASE / "experiments/overnight/protocol.json")
    config = formal["config"]
    config_prior = dict(config, purpose="development", export_test=False)
    data_by_split = {split: split_data(config, split) for split in (42, 43, 44)}
    protocol = dict(strengths=list(TRAIN_STRENGTHS), grid=list(GRID), matrix=[list(x) for x in MATRIX],
                    baseline_protocol_sha256=formal["protocol_hash"], split_hashes=formal["split_hashes"],
                    manifest_sha256=file_hash(BASE / "data/meta/manifest.csv"),
                    code_sha256={name: file_hash(RECIPE / name) for name in
                                 ("run.py", "launch.sh", "train_prior.patch", "training_inputs.sha256",
                                  "prior_sensitivity.sha256", "historic_trainer.sha256")},
                    isolated_trainer_sha256=file_hash(Path("src/obc_lt/models/training.py")),
                    config=config_prior, class_groups={"head_min": 80, "tail_max": 20},
                    checkpoint_selection="validation BA descending, epoch ascending",
                    prior_match="validation tail recall >= target, image accuracy descending, tau ascending",
                    unmatched="display nearest recall (tau ascending for ties) without treating it as matched",
                    reference=["original head", "post-hoc fixed 0.75", "historical official tau"],
                    test_sweep="all frozen grid points, descriptive; no reselection on test",
                    tail_precision="macro over tail classes; zero if no predictions for class")
    freeze(OUT / "protocol.json", protocol)
    rows = read(OUT / "ledger.json") if (OUT / "ledger.json").exists() else new_rows()
    persist_ledger(rows)
    for split, data in data_by_split.items():
        require(file_hash(data[0]) == formal["split_hashes"][str(split)], f"Frozen split differs: {split}")
    smoke(config_prior, 42, data_by_split[42])

    baseline = {}
    baseline_env = {}
    for split, seed in MATRIX:
        run = BASE / "experiments/runs" / f"main_v2_s{split}_t{seed}"
        binding, env, _ = validation(run, config, split, seed, data_by_split[split])
        historic = read(run / "decision_selection.json")
        require(historic["binding"]["model_sha256"] == binding["best_sha256"]
                and historic["binding"]["output_hashes"]["val"] == binding["val_sha256"]
                and historic["binding"]["protocol_hash"] == formal["protocol_hash"]
                and historic["selection_split"] == "val" and not historic["test_used_for_selection"],
                f"Historical decision binding mismatch: {run.name}")
        baseline_env[split, seed] = env
        baseline[f"s{split}_t{seed}"] = dict(binding, historic_tau=historic["tau"],
                historic_decision_sha256=file_hash(run / "decision_selection.json"))
    freeze(OUT / "baseline_references.json", baseline)

    initial = {}
    for seed in (0, 1, 2):
        seed_everything(seed)
        model = ResNetClassifier(C, config["architecture"], pretrained=True).cuda()
        initial[seed] = state_hash(model)
        del model
    freeze(OUT / "initial_states.json", {str(k): v for k, v in initial.items()})
    for row in rows:
        if row["validation_verified"] or row.get("reuse_failure"):
            continue
        split, seed, tau = (row[k] for k in ("split_seed", "train_seed", "tau"))
        if (split, seed) != (42, 0) or tau not in REUSE:
            continue
        reuse_path = OUT / "reuse" / REUSE[tau]
        expected = dict(config_prior, train_logit_tau=tau)
        try:
            binding = verify_prior(reuse_path, expected, split, seed, data_by_split[split],
                                   baseline_env[split, seed], initial[seed], replay=True)
        except Exception as exc:
            update(row, rows, reuse_failure=str(exc), decision="Retrain same matrix cell")
            print(f"Reuse failed {row['run_id']}: {exc}", flush=True)
        else:
            update(row, rows, source="reused", status="validation_verified", trained=True,
                   validation_verified=True, **binding)
            print(f"Reuse verified {row['run_id']}: {binding['full_replayed_validation_images']} validation images",
                  flush=True)

    (OUT / "configs").mkdir(exist_ok=True)
    (OUT / "attempts").mkdir(exist_ok=True)
    (OUT / "runs").mkdir(exist_ok=True)
    for row in rows:
        if row["validation_verified"]:
            continue
        split, seed, tau = (row[k] for k in ("split_seed", "train_seed", "tau"))
        run_id = row["run_id"]
        run = OUT / "runs" / run_id
        expected = dict(config_prior, train_logit_tau=tau)
        config_path = OUT / "configs" / f"tau{round(tau * 100):03d}.yaml"
        if config_path.exists():
            require(read_config(config_path) == expected, f"Prior config changed: {config_path}")
        else:
            config_path.write_text(yaml.safe_dump(expected, sort_keys=True))
        for _attempt in range(2):
            attempt = row.get("attempt", 0) + 1
            stamp = datetime.now(timezone.utc).isoformat()
            attempt_log = OUT / "attempts" / f"{run_id}_{attempt:02d}.log"
            resume = (run / "config.yaml").exists() and (run / "env.json").exists()
            if run.exists() and not resume:
                run.rename(run.with_name(f"{run_id}_partial_{attempt:02d}"))
            update(row, rows, attempt=attempt, status="training", source="new", started_at=stamp,
                   run=relative(run), split_sha256=file_hash(data_by_split[split][0]),
                   trainer_sha256=protocol["isolated_trainer_sha256"], attempt_log=relative(attempt_log))
            print(f"Train {run_id}, attempt {attempt}, resume={resume}", flush=True)
            from contextlib import redirect_stdout, redirect_stderr
            try:
                with attempt_log.open("x", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
                    try:
                        train(config_path, split, seed, run, resume=resume)
                        binding = verify_prior(run, expected, split, seed, data_by_split[split],
                                               baseline_env[split, seed], initial[seed])
                    except Exception:
                        traceback.print_exc()
                        raise
            except Exception as exc:
                update(row, rows, status="failed", failure=str(exc))
                print(f"Failed {run_id}: {exc}", flush=True)
                if (run / "TRAIN_COMPLETE.json").exists():
                    break
            else:
                update(row, rows, status="validation_verified", trained=True,
                       validation_verified=True, failure=None, **binding)
                break
    require(all(r["validation_verified"] for r in rows), "One or more matrix cells need recovery")
    save_json(OUT / "TRAINING_COMPLETE.json", dict(matrix_cells=len(rows),
              new_runs=sum(row["source"] == "new" for row in rows),
              ledger_sha256=file_hash(OUT / "ledger.json")))


if __name__ == "__main__":
    main()
