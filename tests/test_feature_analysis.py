"""Mathematical invariants for offline analysis (no saved data needed)."""
import numpy as np
from obc_lt.analysis.features import normalize, pca_and_head, scatter_stats


def test_recovered_affine_head_and_pca_reconstruction():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(30, 5)) + 3
    w, b = rng.normal(size=(5, 3)), rng.normal(size=3)
    z = x @ w + b
    mean, s, vt, zmean, wp = pca_and_head(x, z)
    query = rng.normal(size=(10, 5))
    reduced = (query - mean) @ vt.T
    np.testing.assert_allclose(reduced @ wp + zmean, query @ w + b, atol=1e-12)
    for k in (1, 3):
        reconstruction = reduced[:, :k] @ vt[:k] + mean
        np.testing.assert_allclose(reduced[:, :k] @ wp[:k] + zmean,
                                   reconstruction @ w + b, atol=1e-12)
    np.testing.assert_allclose((s*s).sum(), ((x-x.mean(0))**2).sum())


def test_scatter_bias_and_singleton():
    mean, raw, corrected = scatter_stats(np.array([[0., 0.], [2., 0.]]))
    np.testing.assert_allclose(mean, [1.,0.])
    assert raw == 1 and corrected == 2
    _, raw, corrected = scatter_stats(np.array([[3.,4.]]))
    assert raw == 0 and np.isnan(corrected)
    np.testing.assert_allclose(normalize(np.array([[3.,4.], [0.,0.]])), [[.6,.8],[0.,0.]])


def test_between_correction_equals_pairwise_u_statistic():
    from obc_lt.analysis.result_audit import between_scatter
    rng=np.random.default_rng(2026)
    x=rng.normal(size=(8,4)); ref=np.array([.1,.2,.3,.4]); w=.12
    raw, corrected=between_scatter(x,ref,w)
    shifted=x-ref
    off_diagonal=sum(float(shifted[i]@shifted[j]) for i in range(8) for j in range(8) if i!=j)/56
    np.testing.assert_allclose(corrected,(1-w)**2*off_diagonal,atol=1e-15)
    np.testing.assert_allclose(raw,(1-w)**2*np.square(x.mean(0)-ref).sum())
    # The reference excludes the whole source class; a full-class mean gives the original S_b.
    grand=w*x.mean(0)+(1-w)*ref
    np.testing.assert_allclose(raw,np.square(x.mean(0)-grand).sum())


def test_between_correction_preserves_negative_and_singleton():
    from obc_lt.analysis.result_audit import between_scatter
    raw, corrected=between_scatter(np.array([[-1.],[1.]]),np.array([0.]),.1)
    assert raw==0 and corrected<0
    _, corrected=between_scatter(np.array([[1.]]),np.array([0.]),.1)
    assert np.isnan(corrected)
