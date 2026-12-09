import numpy as np
import pandas as pd
from obc_lt.evaluation.aggregate import hierarchical_summary,correction_counts,select_cases,METRICS


def test_hierarchical_summary_and_not_replicating_baseline():
    rows=[]
    for s in range(3):
        for t in range(3):
            rows.append(dict(split_seed=s,train_seed=t,method='raw',**{k:s*10+t for k in METRICS}))
        rows.append(dict(split_seed=s,train_seed=0,method='hog',**{k:s*10 for k in METRICS}))
    by,main=hierarchical_summary(pd.DataFrame(rows))
    assert by.balanced_accuracy_std.tolist()==[1.,1.,1.]
    m=main.set_index('method')
    assert m.loc['raw','balanced_accuracy_mean']==11
    assert m.loc['raw','balanced_accuracy_std']==10
    assert m.loc['hog','balanced_accuracy_mean']==10
    assert m.loc['hog','balanced_accuracy_std']==10


def test_correction_sets_and_empty():
    raw=np.array([False,False,False,True]);a=np.array([True,True,False,False]);b=np.array([False,True,True,True])
    c=correction_counts(raw,a,b)
    assert c['prior_only']==c['ncm_only']==c['both_corrected']==1
    assert c['union']==3 and c['jaccard']==1/3
    assert c['prior_new_errors']==1 and c['ncm_new_errors']==0
    assert correction_counts(np.ones(3,bool),np.ones(3,bool),np.ones(3,bool))['jaccard'] is None


def test_case_group_coverage_and_dedup():
    df=pd.DataFrame([dict(split_seed=42,train_seed=0,path=str(i),group=g,dup_group=str(i//2)) for i,g in enumerate(['head','head','tail','medium','medium','tail','head','tail','medium'])])
    chosen=select_cases(df)
    assert {r['group'] for r in chosen}=={'head','medium','tail'}
    assert len({r['dup_group'] for r in chosen})==len(chosen)
    assert chosen==select_cases(df.sample(frac=1,random_state=2))


def test_case_selection_respects_global_exclusions():
    q=pd.DataFrame([dict(split_seed=42,train_seed=0,path=str(i),group="tail",dup_group=str(i)) for i in range(8)])
    selected=select_cases(q,excluded_groups={"0","1","2"})
    assert {r["dup_group"] for r in selected}=={"3","4","5","6","7"}


def test_hierarchical_tables_preserve_split_group_counts_and_ranges():
    rows=[]
    for seed in range(3):
        for train_seed in range(3):
            row=dict(split_seed=seed,train_seed=train_seed,method='raw',**{k:float(seed+train_seed) for k in METRICS})
            row.update({g+'_'+suffix:(seed+4 if suffix=='C' else 10+2*seed) for g in ['head','medium','tail'] for suffix in ['C','N']})
            rows.append(row)
    by,main=hierarchical_summary(pd.DataFrame(rows))
    assert by.tail_C.tolist()==[4,5,6]
    assert by.tail_N.tolist()==[10,12,14]
    assert main.iloc[0].tail_C_min==4 and main.iloc[0].tail_C_max==6
    assert main.iloc[0].tail_N_min==10 and main.iloc[0].tail_N_max==14
    rows[1]['tail_N']=999
    with __import__('pytest').raises(ValueError,match='C/N differs'):hierarchical_summary(pd.DataFrame(rows))
