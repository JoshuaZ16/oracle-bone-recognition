"""WITHDRAWN: candidate-class binned correction, retained as negative evidence.

Not a main method. The tail=4 candidate-class hypothesis loses to raw/global
prior; true-label-dependent tau leaks labels and is invalid. Preserve the
original selector and historical trace. A smaller selected tau may improve on
raw but does not establish an advantage over frozen global prior.
"""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import json
import numpy as np
from obc_lt.common import file_hash, save_json

TAU_GRID = (0, .25, .5, .75, 1, 1.25, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8)
BIN_ORDER = ('head', 'medium', 'tail')
TOLERANCE = 1e-12
METHOD_STATUS = "withdrawn_negative_result"


def frequency_bins(counts):
    counts = np.asarray(counts)
    if counts.ndim != 1 or not np.isfinite(counts).all() or np.any(counts <= 0) or np.any(counts != np.floor(counts)):
        raise ValueError('Positive integer training image counts required')
    return np.where(counts >= 80, 0, np.where(counts >= 21, 1, 2))


def binned_scores(logits, counts, tau):
    """Tau order is head, medium, tail. Original-image counts include duplicates."""
    z = np.asarray(logits, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.float64)
    bins = frequency_bins(counts)
    tau = np.asarray(tau, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != len(counts) or not np.isfinite(z).all():
        raise ValueError('Finite N by C logits required')
    if tau.shape != (3,) or not np.isfinite(tau).all() or np.any(tau < 0):
        raise ValueError('Three finite nonnegative taus required')
    return z - tau[bins][None, :] * np.log(counts / counts.sum())[None, :]


def select_binned_tau(val_logits, val_labels, counts, candidates=TAU_GRID, max_rounds=12):
    """Coordinate ascent on ALL covered validation classes, with incumbent ties.

    Cache each bin's maximum score and smallest winning class ID per candidate;
    combining these maxima is exactly the full class argmax, including ties.
    """
    z = binned_scores(val_logits, counts, (0, 0, 0))
    y = np.asarray(val_labels)
    if y.shape != (len(z),) or not np.issubdtype(y.dtype, np.integer) or not len(y) or y.min() < 0 or y.max() >= z.shape[1]:
        raise ValueError('Aligned nonempty integer validation labels required')
    grid = tuple(sorted(set(float(v) for v in candidates)))
    if not grid or grid[0] != 0 or not np.isfinite(grid).all() or max_rounds < 1 or max_rounds > 12:
        raise ValueError('Finite nonnegative grid containing zero and 1..12 rounds required')
    bins = frequency_bins(counts)
    logprior = np.log(np.asarray(counts, dtype=float) / np.sum(counts))
    score_cache = np.full((3, len(grid), len(y)), -np.inf)
    id_cache = np.full((3, len(grid), len(y)), z.shape[1], dtype=np.int64)
    for g in range(3):
        ids = np.flatnonzero(bins == g)
        if not len(ids):
            continue
        for j, t in enumerate(grid):
            scores = z[:, ids] - t * logprior[ids]
            ix = scores.argmax(axis=1)
            score_cache[g, j] = scores[np.arange(len(y)), ix]
            id_cache[g, j] = ids[ix]
    support = np.bincount(y, minlength=z.shape[1])
    weights = 1.0 / (support[y] * np.count_nonzero(support))

    def evaluate(indices):
        scores = score_cache[np.arange(3), indices]
        ids = id_cache[np.arange(3), indices]
        pred = np.where(scores == scores.max(axis=0), ids, z.shape[1]).min(axis=0)
        return float(weights[pred == y].sum()), pred

    current = [0, 0, 0]
    best, pred = evaluate(current)
    assert np.array_equal(pred, np.asarray(val_logits).argmax(axis=1))
    initial = best
    trace = []
    converged = False
    for round_index in range(1, max_rounds + 1):
        changed = False
        for g, name in enumerate(BIN_ORDER):
            before = list(current)
            incumbent = best
            winner = current[g]
            records = []
            for j, t in enumerate(grid):
                proposal = list(current)
                proposal[g] = j
                ba, _ = evaluate(proposal)
                records.append({'tau': t, 'balanced_accuracy': ba})
                if ba > incumbent + TOLERANCE:
                    incumbent, winner = ba, j
            current[g] = winner
            best = incumbent
            changed |= before != current
            trace.append({'round': round_index, 'coordinate': name,
                          'tau_before': [grid[j] for j in before],
                          'candidates': records, 'tau_after': [grid[j] for j in current],
                          'balanced_accuracy': best})
        if not changed:
            converged = True
            break
    tau = [grid[j] for j in current]
    direct_pred = binned_scores(z, counts, tau).argmax(axis=1)
    assert np.array_equal(evaluate(current)[1], direct_pred)
    return {'tau': tau, 'bin_order': list(BIN_ORDER), 'grid': list(grid),
            'initial_balanced_accuracy': initial, 'balanced_accuracy': best,
            'rounds': round_index, 'max_rounds': max_rounds, 'converged': converged,
            'tolerance': TOLERANCE, 'tie_rule': 'strict improvement > incumbent + 1e-12; retain incumbent on ties',
            'trace': trace, 'zero_tau_argmax_identical': True}


def run_val_only(run, output):
    """Open train labels and val logits/labels only; never hash or open test."""
    run = Path(run)
    output = Path(output)
    if output.name != 'binned_prior_val_only.tmp.json':
        raise ValueError('Use a distinct temporary val-only result filename')
    with np.load(run / 'outputs/train.npz', allow_pickle=False) as a:
        train_labels = a['labels']
    with np.load(run / 'outputs/val.npz', allow_pickle=False) as a:
        z, y = a['logits'], a['labels']
    counts = np.bincount(train_labels, minlength=z.shape[1])
    if len(np.unique(y)) != len(counts):
        raise ValueError('Formal validation requires all classes')
    # Match the frozen metadata without reading any test rows or results.
    env = json.loads((run / 'env.json').read_text())
    group_path = Path('data/meta/splits') / ('split_s%d' % env['split_seed']) / 'groups.json'
    groups = json.loads(group_path.read_text())
    bins = frequency_bins(counts)
    for g, name in enumerate(BIN_ORDER):
        if sorted(groups[name]) != np.flatnonzero(bins == g).tolist():
            raise ValueError('Training image counts disagree with frozen groups')
    result = select_binned_tau(z, y, counts)
    result.update(method_status=METHOD_STATUS, run=str(run), selection_split='val', test_read=False,
                  created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  prior_source='bincount(train.npz labels); original images including within-group duplicates',
                  train_images=int(counts.sum()), validation_images=len(y), num_classes=len(counts),
                  probe_expectation={'head_near_zero': result['tau'][0] == 0, 'tail_at_least_two': result['tau'][2] >= 2},
                  input_sha256={name: file_hash(run / 'outputs' / (name + '.npz')) for name in ('train', 'val')},
                  groups_sha256=file_hash(group_path),
                  disclosure='Exploratory tau scans previously exposed test performance shapes; this selection uses validation only.')
    save_json(output, result)
    return result
