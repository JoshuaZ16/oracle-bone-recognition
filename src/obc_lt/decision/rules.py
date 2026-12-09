"""CPU-only decision rules; inputs must come from the training/validation protocol."""
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from obc_lt.evaluation.metrics import classification_metrics


def topk(scores,k=5):
    return np.argsort(-np.asarray(scores),axis=1,kind='stable')[:,:min(k,scores.shape[1])]


def raw_head(logits):
    return topk(logits)


def prior_correct(logits,prior,tau):
    prior=np.asarray(prior)
    if tau<0 or np.any(prior<=0) or not np.isclose(prior.sum(),1): raise ValueError('Invalid prior/tau')
    scores=np.asarray(logits)-tau*np.log(prior)[None,:]
    return scores,topk(scores)


def class_prototypes(features,labels,num_classes,normalize=True):
    x=np.asarray(features,dtype=float)
    if normalize: x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    labels=np.asarray(labels)
    if any(not np.any(labels==c) for c in range(num_classes)): raise ValueError('Missing training class')
    prototypes=np.stack([x[labels==c].mean(axis=0) for c in range(num_classes)])
    if normalize: prototypes/=np.maximum(np.linalg.norm(prototypes,axis=1,keepdims=True),1e-12)
    return prototypes


def nearest_mean(query,prototypes,normalize=True):
    query=np.asarray(query,dtype=float)
    if normalize:
        query=query/np.maximum(np.linalg.norm(query,axis=1,keepdims=True),1e-12)
        scores=query@prototypes.T
    else:
        scores=2*query@prototypes.T-(prototypes**2).sum(axis=1)[None,:]-(query**2).sum(axis=1)[:,None]
    return scores,topk(scores)


def knn(train_features,train_labels,query,k,num_classes):
    clf=KNeighborsClassifier(n_neighbors=k,n_jobs=1).fit(train_features,train_labels)
    probabilities=clf.predict_proba(query)
    scores=np.zeros((len(query),num_classes))
    scores[:,clf.classes_]=probabilities
    return scores,topk(scores)


def select_tau(val_logits,val_labels,prior,candidates):
    records=[]
    for tau in sorted(candidates):
        scores,_=prior_correct(val_logits,prior,tau)
        m=classification_metrics(val_labels,scores.argmax(axis=1),len(prior))
        records.append({'tau':float(tau),'balanced_accuracy':m['balanced_accuracy']})
    if not records: raise ValueError('Empty tau search')
    best=max(records,key=lambda r:r['balanced_accuracy']) # ties prefer smaller tau
    return best['tau'],records
