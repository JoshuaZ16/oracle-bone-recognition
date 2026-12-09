"""HOG/PCA/kNN baseline: all fitting uses train, selection only val."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog
from sklearn.decomposition import PCA
from obc_lt.decision.stable_knn import stable_neighbor_indices,NEIGHBOR_RULE
from threadpoolctl import threadpool_limits
from tqdm import tqdm
from obc_lt.common import file_hash, save_json, start_run, finish_run
from obc_lt.evaluation.metrics import classification_metrics


def hog_image(args):
    path,size,orientations,pixels,cells=args
    with Image.open(path) as image:
        gray=np.asarray(image.convert('L').resize((size,size),Image.Resampling.LANCZOS),dtype=np.float32)/255
    return hog(gray,orientations=orientations,pixels_per_cell=(pixels,pixels),cells_per_block=(cells,cells),block_norm='L2-Hys').astype(np.float32)


def run_baseline(config_path,split_seed,train_seed=0,run_dir=None):
    cfg,out,env=start_run(config_path,split_seed,train_seed,run_dir)
    try:
        split_path=Path(cfg['split_template'].format(split_seed=split_seed))
        frame=pd.read_csv(split_path,dtype={'class_id':str})
        # Do not even extract test features before formal settings are locked.
        frame=frame[frame.split.isin(['train','val'])].reset_index(drop=True)
        nclasses=frame.label.nunique()
        groups=json.loads((split_path.parent/'groups.json').read_text())
        env['split_sha256']=file_hash(split_path)
        h=cfg['hog']
        cache=Path(cfg.get('cache_dir','data/cache'))
        cache.mkdir(parents=True,exist_ok=True)
        signature=__import__('hashlib').sha256((env['split_sha256']+json.dumps(h,sort_keys=True)).encode()).hexdigest()[:16]
        feature_path=cache/('hog_train_val_'+signature+'.npy')
        began=time.perf_counter()
        if feature_path.exists(): x=np.load(feature_path,mmap_mode='r')
        else:
            args=((Path(cfg['raw_dir'])/p,h['image_size'],h['orientations'],h['pixels_per_cell'],h['cells_per_block']) for p in frame.path)
            with ThreadPoolExecutor(max_workers=cfg.get('workers',4)) as pool:
                x=np.stack(list(tqdm(pool.map(hog_image,args),total=len(frame),desc='HOG train/val')))
            np.save(feature_path,x)
        if not np.isfinite(x).all(): raise ValueError('Non-finite HOG features')
        feature_seconds=time.perf_counter()-began
        train=frame.split.to_numpy()=='train'
        val=~train
        ytrain=frame.label.to_numpy()[train]
        yval=frame.label.to_numpy()[val]
        records=[]
        best=None
        (out/'outputs').mkdir()
        with threadpool_limits(limits=cfg.get('blas_threads',4)):
            for dimensions in sorted(cfg['pca_dimensions']):
                if dimensions>=min(int(train.sum()),x.shape[1]): raise ValueError('PCA dimension too large')
                began=time.perf_counter()
                pca=PCA(n_components=dimensions,svd_solver='randomized',random_state=train_seed,whiten=False)
                pca.fit(x[train])
                ztrain=pca.transform(x[train])
                zval=pca.transform(x[val])
                if not np.isfinite(ztrain).all() or not np.isfinite(zval).all(): raise ValueError('Non-finite PCA output')
                train_paths=frame.path.to_numpy()[train].astype(str)
                indices=stable_neighbor_indices(ztrain,ytrain,zval,max(cfg['k_candidates']),train_paths)
                for k in sorted(cfg['k_candidates']):
                    neighbors=ytrain[indices[:,:k]]
                    # Uniform vote; ties choose the smallest fixed class label.
                    prediction=np.array([np.bincount(row,minlength=nclasses).argmax() for row in neighbors])
                    metrics=classification_metrics(yval,prediction,nclasses,groups)
                    record={'pca_dimensions':dimensions,'k':k,'balanced_accuracy':metrics['balanced_accuracy'],
                            'accuracy':metrics['accuracy'],'macro_f1':metrics['macro_f1']}
                    records.append(record)
                    if best is None or record['balanced_accuracy']>best['selection']['balanced_accuracy']:
                        best={'selection':record.copy(),'metrics':metrics}
                        joblib.dump({'pca':pca,'train_features':ztrain,'train_labels':ytrain,'k':k,'hog':h,'train_paths':train_paths,'neighbor_rule':NEIGHBOR_RULE},out/'baseline.joblib')
                        np.savez_compressed(out/'outputs/val.npz',labels=yval,predictions=prediction,paths=frame.path.to_numpy()[val].astype(str))
                print('PCA {} and kNN: {:.2f}s'.format(dimensions,time.perf_counter()-began),flush=True)
        save_json(out/'selection.json',{'selected':best['selection'],'search':records,'selection_split':'val',
                  'tie_break':'ascending PCA dimensions, then ascending k','neighbor_rule':NEIGHBOR_RULE,'test_evaluated':False})
        save_json(out/'metrics.json',{'phase':'validation_reference','test_evaluated':False,'validation':best['metrics']})
        env.update(neighbor_rule=NEIGHBOR_RULE,feature_seconds=feature_seconds,feature_shape=list(x.shape),fit_split='train',selection_split='val',gpu=None)
        finish_run(out,env)
        print(out,flush=True)
        return out
    except BaseException as e:
        finish_run(out,env,e)
        raise
