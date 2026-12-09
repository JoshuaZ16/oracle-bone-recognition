import numpy as np
import pytest
from obc_lt.evaluation.metrics import classification_metrics
from obc_lt.decision.rules import prior_correct,raw_head,class_prototypes,nearest_mean,select_tau,knn


def test_hand_computed_metrics():
    # recalls [1/2, 1, 0], F1 [1/2, 2/3, 0]
    groups={'head':[0],'medium':[1],'tail':[2]}
    m=classification_metrics([0,0,1,2],[0,1,1,0],3,groups)
    assert m['balanced_accuracy']==pytest.approx(.5)
    assert m['accuracy']==pytest.approx(.5)
    assert m['macro_f1']==pytest.approx(7/18)
    assert m['groups']['tail']['balanced_accuracy']==0
    assert m['groups']['tail']['num_images']==1


def test_missing_class_explicit():
    m=classification_metrics([0],[0],2,{'head':[0],'medium':[],'tail':[1]})
    assert m['covered_classes']==1
    assert m['groups']['tail']['balanced_accuracy'] is None


def test_prior_direction_and_ties():
    z=np.array([[2.,1.5]])
    prior=np.array([.9,.1])
    assert np.array_equal(prior_correct(z,prior,0)[1],raw_head(z))
    assert prior_correct(z,prior,1)[1][0,0]==1
    assert select_tau(z,[0],prior,[0,.1])[0]==0


def test_prototypes_training_only():
    features=np.array([[1.,0.],[.9,.1],[0.,1.]])
    prototypes=class_prototypes(features,[0,0,1],2)
    _,r=nearest_mean([[0,1],[1,0]],prototypes)
    assert r[:,0].tolist()==[1,0]
    with pytest.raises(ValueError): class_prototypes(features,[0,0,0],2)
    assert knn(features,[0,0,1],[[0,1]],1,2)[1][0,0]==1
