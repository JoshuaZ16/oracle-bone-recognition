from fractions import Fraction

import numpy as np
import pandas as pd

from obc_lt.analysis.glyph_rerank import WEIGHTS, reorder, similarities, templates, weight_choice


def test_templates_weight_duplicate_groups_equally_and_pool_raw_directions():
    values = np.array([[3., 0., 0., 4.], [3., 0., 0., 4.], [0., 0., 2., 0.], [0., 0., 0., 0.]])
    train = pd.DataFrame({
        "label": [0, 0, 0, 1],
        "dup_group": ["g1", "g1", "g2", "g3"],
        "path": ["a", "b", "c", "d"],
    })
    index = {path: (values, i) for i, path in enumerate(train.path)}
    local, pooled = templates(train, index, (1, 1, 1, 2, 2), 2)
    np.testing.assert_allclose(local, [[.6 / np.sqrt(2), 0., 1. / np.sqrt(2), .8 / np.sqrt(2)],
                                       [0., 0., 0., 0.]])
    np.testing.assert_allclose(pooled, [[1.6 / np.sqrt(3.2), .8 / np.sqrt(3.2)], [0., 0.]])


def test_ties_keep_baseline_order_and_any_zero_vector_keeps_full_ranking():
    values = np.array([[0., 1.], [0., 0.]])
    index = {"nonzero": (values, 0), "zero": (values, 1)}
    paths = ["nonzero", "zero", "nonzero", "zero"]
    candidates = np.array([[0, 1], [0, 1], [2, 1], [2, 1]])
    template = np.array([[1., 0.], [0., 1.], [0., 0.]])
    glyph, reasons = similarities(index, paths, candidates, [template, template], (1, 1, 1, 1, 2))
    scores = np.tile([2., 1.], (len(paths), 1))
    original = np.tile([0, 1], (len(paths), 1))
    for method in ("B", "C"):
        assert reasons[method].tolist() == [
            "", "zero_query", "zero_candidate_template", "zero_query_and_candidate_template"]
        np.testing.assert_array_equal(reorder(scores, glyph[method], reasons[method], 0.)[0], original)
        np.testing.assert_array_equal(reorder(scores, glyph[method], reasons[method], 1.)[0], original)
        order, effective = reorder(scores, glyph[method], reasons[method], 2.)
        np.testing.assert_array_equal(order, [[1, 0], [0, 1], [0, 1], [0, 1]])
        np.testing.assert_array_equal(effective[1:], scores[1:])


def test_weight_selection_requires_both_objectives_and_breaks_ties_in_order():
    def result(correct, tail):
        return {"n_correct": correct}, tail

    points = {("B", w): result(9, Fraction(2, 3)) for w in WEIGHTS}
    points["A", 0.] = result(10, Fraction(1, 2))
    assert weight_choice(points) == (0., [], .5)
    points["B", .5] = result(10, Fraction(1, 2))
    points["B", 1.] = result(10, Fraction(3, 5))
    points["B", 2.] = result(11, Fraction(3, 5))
    points["B", 4.] = result(11, Fraction(3, 5))
    points["B", 8.] = result(12, Fraction(11, 20))
    assert weight_choice(points)[:2] == (2., [1., 2., 4., 8.])
