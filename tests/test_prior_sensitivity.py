"""Statistics and leakage invariants for the descriptive V1--V5 workflow."""
import inspect
import numpy as np
from obc_lt.analysis.prior_sensitivity import (predict, assert_no_label_input, ols,
    hierarchical_bootstrap, ci_overlap, cv, load_arrays)


def test_weighted_class_slope_equals_sample_slope_but_r2_differs():
    x=np.array([-3.,-2.,-1.]); values=[np.array([1.,3.]),np.array([4.,6.,8.]),np.array([8.,10.])]
    means=np.array([v.mean() for v in values]);counts=np.array([len(v) for v in values])
    a,b,r2=ols(x,means,counts)
    sa,sb,sr2=ols(np.repeat(x,counts),np.concatenate(values))
    np.testing.assert_allclose([a,b],[sa,sb],atol=1e-14)
    assert sr2<r2


def test_bootstrap_linear_identity_reproducible():
    x=np.arange(20,dtype=float)
    values=[np.full(3,2+3*v) for v in x]
    ci,draws=hierarchical_bootstrap(x,values,1234,40)
    ci2,draws2=hierarchical_bootstrap(x,values,1234,40)
    np.testing.assert_allclose(draws,3.)
    np.testing.assert_array_equal(draws,draws2)
    np.testing.assert_array_equal(ci,ci2)


def test_predefined_ci_decision_including_touch():
    assert ci_overlap([(0,2),(1,3),(2,4)])
    assert not ci_overlap([(0,1),(1.1,2),(0,4)])


def test_predict_has_no_labels_and_uses_candidate_axis():
    assert_no_label_input()
    assert 'y' not in inspect.signature(predict).parameters
    z=np.array([[2.,1.,0.],[0.,2.,1.]])
    p=np.array([.8,.15,.05]);t=np.array([0.,.5,1.])
    np.testing.assert_array_equal(predict(z,p,t),(z-t*np.log(p)).argmax(1))
    np.testing.assert_array_equal(predict(z,p,0),z.argmax(1))


def test_temperature_scaling_and_common_logit_shift():
    rng=np.random.default_rng(13);z=rng.normal(size=(50,3));p=np.array([.8,.15,.05])
    t=1.7;T=2.8
    np.testing.assert_array_equal(predict(z/T,p,t/T),predict(z,p,t))
    np.testing.assert_array_equal(predict(z+rng.normal(size=(50,1)),p,t),predict(z,p,t))


def test_array_loader_restricts_splits(tmp_path):
    import pytest
    with pytest.raises(AssertionError):
        load_arrays(tmp_path,'held_out')
    assert cv([1,2,3])==.5
