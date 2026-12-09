from pathlib import Path
import pandas as pd
import pytest
from obc_lt.data.splits import make_splits,validate_splits


def test_grouped_repeatable_coverage(tmp_path):
    rows=[]
    for c,n in [('1',6),('10',3),('2',2),('3',1)]:
        for i in range(n):
            for copy in range(2 if i==0 else 1):
                rows.append(dict(path=f'{c}/{i}_{copy}.png',class_id=c,dup_group=f'{c}_{i}',ok=1,source='X'))
    manifest=tmp_path/'manifest.csv'; pd.DataFrame(rows).to_csv(manifest,index=False)
    a,b=tmp_path/'a',tmp_path/'b'
    summary=make_splits(manifest,a,42,tail_max=2,head_min=5)
    make_splits(manifest,b,42,tail_max=2,head_min=5)
    for name in ['split.csv','groups.json','summary.json','summary.md']:
        assert (a/name).read_bytes()==(b/name).read_bytes()
    df=pd.read_csv(a/'split.csv'); validate_splits(df)
    assert summary['excluded_classes']==2
    assert df.groupby('dup_group').split.nunique().max()==1


def test_cross_class_kept_together(tmp_path):
    rows=[]
    for c in ['1','2']:
        for i in range(4):
            rows.append(dict(path=f'{c}/{i}.png',class_id=c,dup_group='shared' if i==0 else f'{c}_{i}',ok=1,source='X'))
    path=tmp_path/'m.csv'; pd.DataFrame(rows).to_csv(path,index=False)
    make_splits(path,tmp_path/'out',17)
    df=pd.read_csv(tmp_path/'out/split.csv')
    assert set(df[df.dup_group=='shared'].split)=={'train'}


def test_leakage_rejected():
    with pytest.raises(ValueError):
        validate_splits(pd.DataFrame({'path':['a','b'],'label':[0,0],'dup_group':['x','x'],'split':['train','test']}))


def test_scarce_shared_class_can_cover_all_splits(tmp_path):
    rows=[]
    for c,groups in [('1',['a','b','c']),('2',['a','d','e','f']),('3',['b','g','h','i'])]:
        for i,g in enumerate(groups): rows.append(dict(path=f'{c}/{i}.png',class_id=c,dup_group=g,ok=1,source='X'))
    path=tmp_path/'m.csv'; pd.DataFrame(rows).to_csv(path,index=False)
    make_splits(path,tmp_path/'out',42)
    df=pd.read_csv(tmp_path/'out/split.csv'); validate_splits(df)
    assert df.groupby('dup_group').split.nunique().max()==1
