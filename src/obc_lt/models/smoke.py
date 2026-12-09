"""Build a disposable integration fixture using only main training images."""
from pathlib import Path
import pandas as pd
from obc_lt.common import save_json


def prepare_smoke(split_file,out_dir,num_classes=6):
    frame=pd.read_csv(split_file,dtype={'class_id':str})
    training=frame[frame.split=='train']
    selected=[]
    for cid,part in training.groupby('class_id',sort=True):
        unique=part.drop_duplicates('dup_group').sort_values('path')
        if len(unique)>=4: selected.append((cid,unique.head(4)))
        if len(selected)==num_classes: break
    rows=[]
    for label,(cid,part) in enumerate(selected):
        for i,row in enumerate(part.to_dict('records')):
            row.update(label=label,split=['train','train','val','test'][i]); rows.append(row)
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'split.csv',index=False)
    save_json(out/'provenance.json',{'purpose':'integration_fixture_only','source':'main training partition only',
              'main_test_accessed':False,'images':len(rows),'classes':len(selected)})
    return out/'split.csv'
