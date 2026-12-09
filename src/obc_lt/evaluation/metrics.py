"""Fixed-label metrics, including explicit missing-class behavior."""
import numpy as np
from sklearn.metrics import confusion_matrix


def classification_metrics(labels, predictions, num_classes, groups=None):
    labels,predictions=np.asarray(labels,dtype=int),np.asarray(predictions,dtype=int)
    if labels.shape!=predictions.shape or labels.ndim!=1 or len(labels)==0:
        raise ValueError('Non-empty aligned label vectors required')
    if min(labels.min(),predictions.min())<0 or max(labels.max(),predictions.max())>=num_classes:
        raise ValueError('Label outside fixed class mapping')
    cm=confusion_matrix(labels,predictions,labels=np.arange(num_classes))
    support=cm.sum(axis=1)
    tp=cm.diagonal().astype(float)
    recall=np.divide(tp,support,out=np.zeros(num_classes),where=support>0)
    denom=support+cm.sum(axis=0)
    f1=np.divide(2*tp,denom,out=np.zeros(num_classes),where=denom>0)
    present=support>0
    result={'balanced_accuracy':float(recall[present].mean()),'accuracy':float(tp.sum()/len(labels)),
            'macro_f1':float(f1.mean()),'num_classes':num_classes,'covered_classes':int(present.sum()),
            'num_images':len(labels),'per_class_recall':recall.tolist(),'per_class_support':support.tolist()}
    if groups:
        result['groups']={}
        for name in ['head','medium','tail']:
            ids=np.asarray(groups[name],dtype=int)
            supported=ids[support[ids]>0]
            result['groups'][name]={'balanced_accuracy':float(recall[supported].mean()) if len(supported) else None,
                                    'num_classes':len(ids),'covered_classes':len(supported),'num_images':int(support[ids].sum())}
    return result
