"""Euclidean neighbors with explicit, batch-independent exact-distance tie ordering."""
import numpy as np
from scipy.spatial.distance import cdist

NEIGHBOR_RULE='float64 squared Euclidean; exact distance ties by label then training path; uniform vote ties by smaller label'


def stable_neighbor_indices(train_features,train_labels,query,k,train_paths=None,batch_size=128):
    x=np.asarray(train_features,dtype=np.float64);q=np.asarray(query,dtype=np.float64)
    labels=np.asarray(train_labels)
    if x.ndim!=2 or q.ndim!=2 or x.shape[1]!=q.shape[1] or len(labels)!=len(x): raise ValueError('Unaligned neighbor inputs')
    if not np.isfinite(x).all() or not np.isfinite(q).all(): raise ValueError('Nonfinite neighbor inputs')
    if int(k)!=k or k<1 or k>len(x) or batch_size<1: raise ValueError('Invalid neighbor count/batch size')
    paths=np.arange(len(x)) if train_paths is None else np.asarray(train_paths,dtype=str)
    if len(paths)!=len(x): raise ValueError('Training paths not aligned')
    order=np.lexsort((paths,labels));ordered=x[order]
    result=np.empty((len(q),k),dtype=np.int64)
    for start in range(0,len(q),batch_size):
        distances=cdist(q[start:start+batch_size],ordered,metric='sqeuclidean')
        if not np.isfinite(distances).all(): raise ValueError('Nonfinite neighbor distances')
        partial=np.argpartition(distances,k-1,axis=1)[:,:k]
        cutoffs=np.take_along_axis(distances,partial,axis=1).max(axis=1)
        for row,d in enumerate(distances):
            closer=np.flatnonzero(d<cutoffs[row]);tied=np.flatnonzero(d==cutoffs[row])
            chosen=np.concatenate([closer,tied[:k-len(closer)]])
            ranked=chosen[np.lexsort((chosen,d[chosen]))]
            result[start+row]=order[ranked]
    return result


def uniform_vote_scores(neighbor_labels,k,num_classes):
    neighbors=np.asarray(neighbor_labels,dtype=int)[:,:k]
    if neighbors.ndim!=2 or neighbors.shape[1]!=k or k<1: raise ValueError('Invalid vote neighborhood')
    if neighbors.size and (neighbors.min()<0 or neighbors.max()>=num_classes): raise ValueError('Neighbor label outside mapping')
    scores=np.zeros((len(neighbors),num_classes),dtype=np.float64)
    for i,row in enumerate(neighbors): scores[i]=np.bincount(row,minlength=num_classes)/k
    return scores
