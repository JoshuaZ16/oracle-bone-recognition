import numpy as np
import pytest
from obc_lt.decision.stable_knn import stable_neighbor_indices,uniform_vote_scores


def test_exact_neighbor_ties_do_not_depend_on_k_batch_or_training_order():
    x=np.array([[1,0],[-1,0],[0,1],[0,-1],[1,0],[2,0]],dtype=np.float32)
    y=np.array([2,1,0,0,1,2]);paths=np.array(['z','y','z','a','a','p'])
    q=np.array([[0,0],[10,0]],dtype=np.float32)
    ranked=stable_neighbor_indices(x,y,q,5,paths,batch_size=2)
    assert ranked[0].tolist()==[3,2,4,1,0]
    assert np.array_equal(ranked,stable_neighbor_indices(x,y,q,5,paths,batch_size=1))
    for k in [1,2,3,4,5]: assert np.array_equal(ranked[:,:k],stable_neighbor_indices(x,y,q,k,paths))
    permutation=np.array([5,4,3,2,1,0])
    reordered=stable_neighbor_indices(x[permutation],y[permutation],q,5,paths[permutation])
    assert np.array_equal(permutation[reordered],ranked)
    scores=uniform_vote_scores(y[ranked],5,3)
    assert scores[0].tolist()==[.4,.4,.2] and scores[0].argmax()==0


def test_close_but_unequal_distances_are_not_treated_as_ties():
    x=np.array([[1+1e-10,0],[1.,0]])
    ranked=stable_neighbor_indices(x,[0,1],[[0,0]],1,['a','b'])
    assert ranked[0,0]==1
    with pytest.raises(ValueError,match='Nonfinite'): stable_neighbor_indices(x,[0,1],[[np.nan,0]],1)
    with pytest.raises(ValueError,match='Invalid'): stable_neighbor_indices(x,[0,1],[[0,0]],3)
