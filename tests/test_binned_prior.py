import itertools
import numpy as np
import pytest
from obc_lt.decision.binned_prior import binned_scores, frequency_bins, select_binned_tau


def test_zero_and_boundaries():
    counts = np.array([1, 20, 21, 79, 80, 300])
    assert frequency_bins(counts).tolist() == [2, 2, 1, 1, 0, 0]
    z = np.random.default_rng(1234).normal(size=(100, 6)).astype(np.float32)
    z[0] = 0  # exact ties preserve smallest class ID
    np.testing.assert_array_equal(binned_scores(z, counts, (0, 0, 0)).argmax(1), z.argmax(1))


def test_hand_calculated_scores():
    counts = np.array([80, 30, 10])
    z = np.array([[2., 3., 4.], [-1., 0., 1.]])
    expected = z + np.array([0., 2 * np.log(4), 3 * np.log(12)])
    np.testing.assert_allclose(binned_scores(z, counts, (0, 2, 3)), expected)


def test_known_optimum_and_full_class_objective():
    counts = [80, 30, 10]
    z = np.array([[2., 0., -3.], [0., 1., -3.], [0., 1., 0.]])
    y = np.arange(3)
    grid = [0, .25, .5, 1]
    r = select_binned_tau(z, y, counts, grid)
    assert r['tau'] == [0., 0., .5]
    assert r['balanced_accuracy'] == 1 and r['converged'] and r['rounds'] == 2
    assert max(np.mean(binned_scores(z, counts, tau).argmax(1) == y)
               for tau in itertools.product(grid, repeat=3)) == r['balanced_accuracy']
    # Audit every cached candidate against the direct full-class calculation.
    for step in r['trace']:
        g = r['bin_order'].index(step['coordinate'])
        for candidate in step['candidates']:
            tau = list(step['tau_before'])
            tau[g] = candidate['tau']
            expected = np.mean(binned_scores(z, counts, tau).argmax(1) == y)
            assert candidate['balanced_accuracy'] == pytest.approx(expected)


def test_ties_and_round_cap():
    z = np.array([[2., 0., -3.], [0., 1., -3.], [0., 1., 0.]])
    r = select_binned_tau(z, np.arange(3), [80, 30, 10], [0, .5, 1], max_rounds=1)
    assert not r['converged'] and r['rounds'] == 1
    assert r['tau'] == [0, 0, .5]  # equal optimum at 1 retains first improving .5
    tied = select_binned_tau([[100, 0, 0]], np.array([0]), [80, 30, 10])
    assert tied['tau'] == [0, 0, 0] and tied['rounds'] == 1


@pytest.mark.parametrize('counts', [[0, 1, 2], [1, -1, 2], [1, 1.5, 2]])
def test_invalid_counts(counts):
    with pytest.raises(ValueError):
        binned_scores([[0, 0, 0]], counts, (0, 0, 0))


def test_val_runner_never_opens_or_hashes_test(tmp_path, monkeypatch):
    import json
    from pathlib import Path
    from obc_lt.decision.binned_prior import run_val_only
    monkeypatch.chdir(tmp_path)
    run = Path('experiments/runs/main_v2_s42_t0')
    (run / 'outputs').mkdir(parents=True)
    np.savez(run / 'outputs/train.npz', labels=np.repeat(np.arange(3), [80, 30, 10]))
    np.savez(run / 'outputs/val.npz', logits=np.eye(3) * 100, labels=np.arange(3))
    (run / 'env.json').write_text(json.dumps({'split_seed': 42}))
    groups = Path('data/meta/splits/split_s42/groups.json')
    groups.parent.mkdir(parents=True)
    groups.write_text(json.dumps({'head': [0], 'medium': [1], 'tail': [2]}))
    # test.npz deliberately does not exist; reject even attempted access by name.
    original_open = Path.open
    def guarded_open(path, *args, **kwargs):
        assert 'test' not in path.name
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guarded_open)
    result = run_val_only(run, Path('binned_prior_val_only.tmp.json'))
    assert not result['test_read'] and result['tau'] == [0, 0, 0]
    assert set(result['input_sha256']) == {'train', 'val'}


def test_balanced_accuracy_uses_equal_class_weights():
    y = np.array([0] * 10 + [1, 2])
    z = np.array([[10., 0., 0.]] * 10 + [[10., 0., 0.], [10., 0., 0.]])
    result = select_binned_tau(z, y, [80, 30, 10], [0])
    assert result['balanced_accuracy'] == pytest.approx(1 / 3)
