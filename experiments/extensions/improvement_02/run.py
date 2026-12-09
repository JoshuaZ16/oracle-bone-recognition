"""Supervise all direction 2 cells, with restartable workers and a validation-only freeze."""
import argparse
import csv
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import torch

import evaluate
import frozen_heads
import network
from obc_lt.common import file_hash, save_json
from shared import (
    BASE, HEADS, MATRIX, NETWORKS, OUT, RECIPE, baseline_binding, freeze,
    key, protocol_payload, read, require, run_path, split_data, state_hash,
)

LOCK = threading.Lock()
PROTOCOL = OUT / "protocol.json"


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def context():
    value = protocol_payload()
    freeze(PROTOCOL, value)
    digest = file_hash(PROTOCOL)
    partitions = {split: split_data(split) for split in (42, 43, 44)}
    baseline = {key(split, seed): baseline_binding(split, seed, partitions[split][0])
                for split, seed in MATRIX}
    freeze(OUT / "baseline_references.json", baseline)
    return value, digest, partitions, baseline


def ledger():
    rows = []
    for split, seed in MATRIX:
        test = (OUT / "test_tables/pairs" / key(split, seed) / "TEST_COMPLETE.json").is_file()
        for method in HEADS + NETWORKS:
            path = run_path(method, split, seed)
            stem = key(split, seed) if method in HEADS else path.name
            attempt_dir = OUT / "attempts" / ("heads" if method in HEADS else "network") / stem
            records = sorted(attempt_dir.glob("*.json"))
            attempt = read(records[-1]) if records else {}
            done_path = path / "TRAIN_COMPLETE.json"
            done = read(done_path) if done_path.exists() else {}
            config_path = path / "configuration.json"
            configuration = read(config_path) if config_path.exists() else {}
            phase = ("reused" if done.get("source") else "trained") if done else attempt.get("status", "queued")
            if phase == "succeeded":
                phase = "incomplete"
            rows.append(dict(method=method, split=split, seed=seed, training_status=phase,
                             test_status="complete" if test else "pending",
                             selected_epoch=done.get("selected_epoch"), validation_ba=done.get("validation_ba"),
                             checkpoint_sha256=done.get("checkpoint_sha256"), val_sha256=done.get("val_sha256"),
                             configuration_sha256=file_hash(config_path) if configuration else None,
                             split_sha256=configuration.get("split_sha256") or read(OUT / "protocol.json")[
                                 "metadata_sha256"][f"data/meta/splits/split_s{split}/split.csv"],
                             protocol_sha256=done.get("protocol_sha256") or configuration.get("protocol_sha256"),
                             source=(done.get("source") or {}).get("path") or (
                                 f"main_v2_{key(split, seed)}" if method in HEADS else "new network"),
                             attempt=attempt.get("attempt"),
                             attempt_log=attempt.get("log"), failure=attempt.get("error"),
                             run=str(path.relative_to(BASE))))
    save_json(OUT / "ledger.json", rows)
    temp = OUT / "ledger.csv.tmp"
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(OUT / "ledger.csv")
    return rows


def run_worker(kind, split, seed, *, method=None, smoke=False, pause=False):
    print(f"worker {kind} {method or ''} {split}/{seed}", flush=True)
    argv = [sys.executable, "-B", "-u", str(RECIPE / "run.py"), "worker",
            kind, str(split), str(seed)]
    if method:
        argv += ["--method", method]
    if smoke:
        argv.append("--smoke")
    if pause:
        argv.append("--pause")
    return argv


def smoke(digest, *, gpu=True, cpu=True):
    root = OUT / "smoke"
    root.mkdir(exist_ok=True)
    network.check_loss()
    evaluate.check_match()
    if cpu:
        subprocess.run(run_worker("heads", 42, 0, smoke=True), check=True)
    if gpu:
        resumed = root / "joint"
        if not (resumed / "TRAIN_COMPLETE.json").exists():
            subprocess.run(run_worker("network", 42, 0, method="joint", smoke=True, pause=True), check=True)
            require((resumed / "last.pt").exists(), "Smoke pause did not commit")
        subprocess.run(run_worker("network", 42, 0, method="joint", smoke=True), check=True)
        require(read(resumed / "recovery.json")["restored_epoch"] == 1, "Resume did not restore epoch 1")
        subprocess.run(run_worker("network", 42, 0, method="joint_control", smoke=True), check=True)
        control = root / "joint_control"
        state = [state_hash(torch.load(out / "best.pt", weights_only=True, map_location="cpu"))
                 for out in (resumed, control)]
        require(state[0] == state[1], "Resumed best state differs from uninterrupted run")
        with np.load(resumed / "val.npz", allow_pickle=False) as interrupted, \
             np.load(control / "val.npz", allow_pickle=False) as uninterrupted:
            np.testing.assert_array_equal(interrupted["pred"], uninterrupted["pred"])
        for method in NETWORKS[:-1]:
            subprocess.run(run_worker("network", 42, 0, method=method, smoke=True), check=True)
        records = [read(root / method / "TRAIN_COMPLETE.json") for method in NETWORKS]
        require(len({record["initial_sha256"] for record in records}) == 1
                and len({tuple(record["epoch_order_sha256"]) for record in records}) == 1,
                "Smoke pair initialization or draw order differs")
    save_json(root / ("SMOKE_COMPLETE.json" if cpu and gpu else "CPU_SMOKE_COMPLETE.json"), dict(
        protocol_sha256=digest, cpu=cpu, gpu=gpu, equations_checked=True, test_used=False,
        resume_matches_uninterrupted=gpu, checked_at=now()))


def queue_cell(kind, split, seed, digest, method=None):
    stem = run_path(method, split, seed).name if method else key(split, seed)
    methods = (method,) if method else HEADS
    if all((run_path(m, split, seed) / "TRAIN_COMPLETE.json").is_file() for m in methods):
        for m in methods:
            evaluate.bind_run(m, split, seed, digest)
        return True
    folder = OUT / "attempts" / kind / stem
    folder.mkdir(parents=True, exist_ok=True)
    existing = sorted(folder.glob("*.json"))
    first = int(existing[-1].stem) + 1 if existing else 1
    for number in range(first, first + 2):
        record = folder / f"{number:03d}.json"
        log = record.with_suffix(".log")
        status = dict(attempt=number, started_at=now(), status="running", log=str(log.relative_to(BASE)))
        save_json(record, status)
        with LOCK:
            ledger()
        with log.open("w") as stream:
            value = subprocess.run(run_worker(kind, split, seed, method=method), stdout=stream, stderr=subprocess.STDOUT)
        status.update(status="succeeded" if value.returncode == 0 else "failed",
                      exit_code=value.returncode, ended_at=now())
        if value.returncode:
            status["error"] = "\n".join(log.read_text(errors="replace").splitlines()[-6:])
            print(stem, status["error"], flush=True)
        save_json(record, status)
        with LOCK:
            ledger()
        if value.returncode == 0:
            return True
    return False


def check_training_matrix(digest):
    for split, seed in MATRIX:
        model = [evaluate.bind_run(method, split, seed, digest) for method in NETWORKS]
        require(len({row["initial_sha256"] for row in model}) == 1
                and len({tuple(row["epoch_order_sha256"]) for row in model}) == 1,
                f"Four network arms are not paired: {split}/{seed}")
        fixed = {method: evaluate.bind_run(method, split, seed, digest) for method in HEADS}
        require(fixed["balanced_head"]["initial_sha256"] == fixed["difficulty_head"]["initial_sha256"]
                and len({tuple(row["draw_sha256"]) for row in fixed.values()}) == 1,
                f"Frozen fits are not paired: {split}/{seed}")


def execute(protocol, digest, partitions, baseline):
    ledger()
    marker = OUT / "smoke/SMOKE_COMPLETE.json"
    if not marker.exists():
        save_json(OUT / "queue_status.json", dict(phase="smoke", protocol_sha256=digest, updated_at=now()))
        smoke(digest)
    require(read(marker)["protocol_sha256"] == digest, "Smoke belongs to a different protocol")
    save_json(OUT / "queue_status.json", dict(phase="training", protocol_sha256=digest, updated_at=now()))

    def train_heads():
        return [queue_cell("heads", s, t, digest) for s, t in MATRIX]

    def train_networks():
        return [queue_cell("network", s, t, digest, m) for s, t in MATRIX for m in NETWORKS]

    with ThreadPoolExecutor(2) as pool:
        heads = pool.submit(train_heads)
        networks = pool.submit(train_networks)
        failures = (heads.result().count(False), networks.result().count(False))
    require(failures == (0, 0), f"Independent runs completed; failed pairs/cells {failures}. See attempts and ledger.")
    check_training_matrix(digest)
    save_json(OUT / "TRAINING_COMPLETE.json", dict(protocol_sha256=digest, network_cells=36,
                                                   frozen_fits=33, reused_heads=3,
                                                   finished_at=now()))
    save_json(OUT / "queue_status.json", dict(phase="freeze_and_evaluate", protocol_sha256=digest, updated_at=now()))
    evaluate.evaluate(protocol, digest, partitions, baseline)
    ledger()
    save_json(OUT / "queue_status.json", dict(phase="complete", protocol_sha256=digest, updated_at=now()))


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    sub.add_parser("execute")
    sub.add_parser("cpu-smoke")
    worker = sub.add_parser("worker")
    worker.add_argument("kind", choices=("heads", "network"))
    worker.add_argument("split", type=int)
    worker.add_argument("seed", type=int)
    worker.add_argument("--method", choices=NETWORKS + ("joint_control",))
    worker.add_argument("--smoke", action="store_true")
    worker.add_argument("--pause", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "worker":
        digest = file_hash(PROTOCOL)
        data = split_data(args.split)
        base = read(OUT / "baseline_references.json")[key(args.split, args.seed)]
        if args.kind == "heads":
            frozen_heads.run_pair(args.split, args.seed, data, base, digest, OUT / "smoke/heads" if args.smoke else None)
        else:
            path = OUT / "smoke" / args.method if args.smoke else run_path(args.method, args.split, args.seed)
            if args.pause and (path / "TRAIN_COMPLETE.json").exists():
                return
            method = "joint" if args.method == "joint_control" else args.method
            network.train(path, method, args.split, args.seed, data, digest, limit=2 if args.smoke else None,
                          pause_after=1 if args.pause else None)
        return
    if args.mode == "cpu-smoke":
        _, digest, _, _ = context()
        smoke(digest, gpu=False)
        return
    try:
        execute(*context())
    except BaseException as error:
        save_json(OUT / "queue_status.json", dict(phase="failed", error=str(error), updated_at=now()))
        raise


if __name__ == "__main__":
    cli()
