"""Deterministic class-stratified splitting of indivisible duplicate groups."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from obc_lt.common import file_hash, save_json


def make_splits(manifest, out_dir, split_seed, ratios=(.7,.15,.15), tail_max=None, head_min=None):
    if len(ratios)!=3 or min(ratios)<=0 or not np.isclose(sum(ratios),1):
        raise ValueError('Three positive ratios summing to one required')
    out = Path(out_dir)
    out.mkdir(parents=True,exist_ok=True)
    df = pd.read_csv(manifest, dtype={'class_id':str}, keep_default_na=False)
    valid = df[df.ok.astype(int)==1].copy()
    count = valid.groupby('class_id').dup_group.nunique()
    classes = sorted(count[count>=3].index)
    cross = set(valid.groupby('dup_group').class_id.nunique().loc[lambda s:s>1].index)
    # Solve only shared-group assignments jointly so scarce classes retain
    # train/val/test coverage. Images and conflicting original labels are kept.
    shared_assignment = assign_shared_groups(valid, classes, cross, split_seed)
    rng = np.random.default_rng(split_seed)
    rows = []
    for label, cid in enumerate(classes):
        part = valid[valid.class_id == cid]
        groups = sorted(set(part.dup_group))
        shared = sorted(set(groups)&cross)
        free = np.array(sorted(set(groups)-cross),dtype=object)
        rng.shuffle(free)
        nv = max(1, int(np.floor(len(groups)*ratios[1]+.5)))
        nt = max(1, int(np.floor(len(groups)*ratios[2]+.5)))
        while nv+nt > len(groups)-1:
            if nv>=nt and nv>1: nv-=1
            elif nt>1: nt-=1
            else: raise ValueError('Cannot satisfy per-class coverage')
        target = {'train': len(groups)-nv-nt, 'val':nv, 'test':nt}
        assignment = {g:shared_assignment[g] for g in shared}
        used = {name:sum(v==name for v in assignment.values()) for name in target}
        pos = 0
        for name in ['train','val','test']:
            if used[name]==0:
                if pos>=len(free): raise ValueError('Shared-group coloring missed coverage')
                assignment[str(free[pos])] = name; used[name]+=1; pos+=1
        for group in free[pos:]:
            name = max(['train','val','test'],key=lambda n:target[n]-used[n])
            assignment[str(group)] = name; used[name]+=1
        for row in part.to_dict('records'):
            rows.append({k:row[k] for k in ['path','class_id','dup_group']})
            rows[-1].update(label=label, split=assignment[row['dup_group']])
    result = pd.DataFrame(rows,columns=['path','class_id','label','split','dup_group']).sort_values('path').reset_index(drop=True)
    validate_splits(result)
    result.to_csv(out/'split.csv',index=False,lineterminator='\n')
    train_counts = result[result.split=='train'].groupby('label').size().reindex(range(len(classes)))
    save_json(out/'train_counts.json',{str(k):int(v) for k,v in train_counts.items()})
    save_json(out/'labels.json',{str(i):cid for i,cid in enumerate(classes)})
    groups = None
    if tail_max is not None and head_min is not None:
        if tail_max>=head_min: raise ValueError('tail_max must be below head_min')
        groups = {'thresholds':{'tail_max':tail_max,'head_min':head_min},'based_on':'training images only',
                  'tail':train_counts[train_counts<=tail_max].index.tolist(),
                  'medium':train_counts[(train_counts>tail_max)&(train_counts<head_min)].index.tolist(),
                  'head':train_counts[train_counts>=head_min].index.tolist()}
        save_json(out/'groups.json',groups)
    valid['split'] = valid.path.map(result.set_index('path').split).fillna('excluded')
    source_table = pd.crosstab(valid['split'],valid.source)
    source_table.to_csv(out/'sources.csv')
    excluded = valid[~valid.class_id.isin(classes)]
    excluded.to_csv(out/'excluded.csv',index=False)
    summary = {'split_seed':split_seed,'target_group_ratios':list(ratios),'manifest_sha256':file_hash(manifest),
               'classes':len(classes),'images':len(result),'split_images':{str(k):int(v) for k,v in result.split.value_counts().sort_index().items()},
               'split_groups':{str(k):int(v) for k,v in result.groupby('split').dup_group.nunique().items()},
               'excluded_classes':int(excluded.class_id.nunique()),'excluded_images':len(excluded),
               'excluded_1_group_classes':int((count==1).sum()),'excluded_2_group_classes':int((count==2).sum()),
               'cross_class_groups':len(cross),'cross_class_group_splits':{n:sum(v==n for v in shared_assignment.values()) for n in ['train','val','test']},'train_count_quantiles':train_counts.quantile([0,.25,.5,.75,.9,1]).to_dict()}
    if groups:
        summary['class_groups']={g:len(groups[g]) for g in ['tail','medium','head']}
    save_json(out/'summary.json',summary)
    (out/'summary.md').write_text('# 划分核对（实测）\n\n'+'\n'.join('- {}: {}'.format(k,v) for k,v in summary.items())+
        '\n\n比例按独立图像组分配，四舍五入后确保各集合至少一组；少组类别实际比例不同。重复原图保留。跨类别重复组通过全局整数约束统一分配，优先放训练集但保证稀少类别三集合覆盖；不删除或改标签；类内独立组不足 3 的类别不参与主实验。\n同组无跨集合、所有类别三集合覆盖已断言。测试集未用于调参。\n',encoding='utf-8')
    return summary


def validate_splits(df):
    if df.empty or df.path.duplicated().any(): raise ValueError('Empty split or repeated path')
    if df.groupby('dup_group').split.nunique().max()!=1: raise ValueError('Duplicate leakage')
    coverage=df.groupby('label').split.agg(set)
    if not all(s=={'train','val','test'} for s in coverage): raise ValueError('Missing class coverage')
    if sorted(df.label.unique())!=list(range(df.label.nunique())): raise ValueError('Labels not contiguous')


def assign_shared_groups(valid, classes, cross, seed):
    if not cross: return {}
    from scipy.optimize import milp, Bounds, LinearConstraint
    ids=sorted(cross); lookup={g:i for i,g in enumerate(ids)}
    constraints=[]; lows=[]; highs=[]
    scarce=[]
    for cid,part in valid[valid.class_id.isin(classes)].groupby('class_id'):
        groups=set(part.dup_group); shared=groups&cross; free=len(groups-cross)
        if free<3: scarce.append((shared,free))
    width=3*len(ids)+3*len(scarce)
    for g in ids:
        row=np.zeros(width); row[3*lookup[g]:3*lookup[g]+3]=1
        constraints.append(row); lows.append(1); highs.append(1)
    for ci,(shared,free) in enumerate(scarce):
        for si in range(3):
            row=np.zeros(width)
            for g in shared: row[3*lookup[g]+si]=1
            row[3*len(ids)+ci*3+si]=1
            constraints.append(row); lows.append(1); highs.append(np.inf)
        row=np.zeros(width); row[3*len(ids)+ci*3:3*len(ids)+ci*3+3]=1
        constraints.append(row); lows.append(0); highs.append(free)
    objective=np.zeros(width)
    for i in range(len(ids)): objective[3*i:3*i+3]=[0,1,1.001]
    result=milp(objective,integrality=np.ones(width),bounds=Bounds(0,1),
        constraints=LinearConstraint(np.stack(constraints),lows,highs),options={'time_limit':30})
    if not result.success: raise ValueError('Cannot jointly split cross-class duplicates: '+result.message)
    names=['train','val','test']
    return {g:names[int(np.argmax(result.x[3*i:3*i+3]))] for i,g in enumerate(ids)}
