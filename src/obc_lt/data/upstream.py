"""Independently verify earlier quoted official split counts without predictions."""
import json
from collections import Counter
from pathlib import Path
import pandas as pd
from obc_lt.common import file_hash,save_json


def statistics(meta_dir, raw_dir='data/raw/HUST-OBC', archive='data/raw/HUST-OBC.zip'):
    meta=Path(meta_dir); up=meta/'upstream'
    frame=pd.read_csv(meta/'manifest.csv',dtype={'class_id':str})
    observed=Counter(frame.class_id)
    actual=sorted(observed)
    official={}
    unmapped={}
    for name in ['train','val','test']:
        data=json.loads((up/('Validation_'+name+'.json')).read_text())
        counts=Counter()
        absent=[]
        known=set(frame.path)
        def decoded(path):
            try: return path.encode('cp437').decode('gbk')
            except (UnicodeEncodeError, UnicodeDecodeError): return path
        canonical={decoded(path) for path in known}
        import zipfile
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                normalized=member.replace('\\','/')
                if '/deciphered/' in normalized:
                    decoded_name=decoded(member)
                    canonical.add('deciphered/'+decoded_name.split('/deciphered/',1)[1])
        for row in data:
            path=row['path'].replace('\\','/')
            if '/deciphered/' not in path: raise ValueError('Unexpected official path')
            relative='deciphered/'+path.split('/deciphered/',1)[1]
            cid=relative.split('/')[1]
            counts[cid]+=1
            if relative not in known and relative not in canonical: absent.append(relative)
        official[name]=counts
        unmapped[name]=len(absent)
    low=[cid for cid in actual if official['train'][cid]<=20]
    result={'images':len(frame),'actual_classes':len(actual),'single_image_classes':sum(n==1 for n in observed.values()),
      'classes_ge3_images':sum(n>=3 for n in observed.values()),'images_ge3_images':sum(n for n in observed.values() if n>=3),
      'mapping_entries':len(json.loads((Path(raw_dir)/'deciphered/ID_to_chinese.json').read_text())),
      'official_images':{k:sum(v.values()) for k,v in official.items()},
      'official_test_absent_classes':sum(official['test'][cid]==0 for cid in actual),
      'official_train_le20_classes':len(low),'official_train_le20_test_covered':sum(official['test'][cid]>0 for cid in low),
      'official_paths_not_found':unmapped,
      'upstream_files_sha256':{p.name:file_hash(p) for p in sorted(up.glob('*.json'))}}
    save_json(meta/'upstream_statistics.json',result)
    return result
