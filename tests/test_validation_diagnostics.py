import numpy as np

from obc_lt.analysis.validation_diagnostics import outcome_codes, rank_band


def test_rank_band_matches_stable_order_at_cutoffs_and_ties():
    scores = np.array([
        [3, 3, 2, 2, 2, 2, 1],
        [3, 3, 2, 2, 2, 2, 1],
        [3, 3, 2, 2, 2, 2, 1],
        [3, 3, 2, 2, 2, 2, 1],
        [1, 2, 3, 4, 5, 6, 7],
    ])
    labels = np.array([0, 1, 4, 5, 0])
    np.testing.assert_array_equal(rank_band(scores, labels, block_size=2), [0, 1, 1, 2, 2])


def test_outcomes_include_both_kinds_of_persistent_errors():
    labels = [0, 0, 0, 0, 0]
    raw = np.array([1, 0, 1, 0, 1])
    adjusted = np.array([0, 1, 2, 0, 1])
    np.testing.assert_array_equal(outcome_codes(labels, raw, adjusted), np.arange(5))
