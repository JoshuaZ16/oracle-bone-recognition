import json
import zipfile
import numpy as np
from PIL import Image
from obc_lt.data.audit import audit
from obc_lt.data.acquire import extract_deciphered
import pytest


def test_bad_archive_path(tmp_path):
    archive=tmp_path/'bad.zip'
    with zipfile.ZipFile(archive,'w') as z: z.writestr('../bad','bad')
    with pytest.raises(ValueError): extract_deciphered(archive,tmp_path/'out')


def test_decode_corruption_and_global_exact(tmp_path):
    raw=tmp_path/'raw'; (raw/'deciphered/1').mkdir(parents=True); (raw/'deciphered/2').mkdir()
    (raw/'deciphered/ID_to_chinese.json').write_text(json.dumps({'1':'一','2':'二'}))
    image=np.full((40,40),255,dtype=np.uint8); image[8:32,18:22]=0
    Image.fromarray(image).save(raw/'deciphered/1/X_1_a.png')
    Image.fromarray(image).save(raw/'deciphered/2/L_2_a.bmp')
    (raw/'deciphered/1/X_1_bad.png').write_bytes(b'broken')
    stats=audit(raw,tmp_path/'meta',workers=1)
    assert stats['images']==3 and stats['corrupt']==1
    assert stats['cross_class_groups']==1 and stats['independent_groups']==1


def test_nested_merged_class_uses_top_level(tmp_path):
    raw=tmp_path/'raw'; (raw/'deciphered/0001_0002/0001').mkdir(parents=True)
    (raw/'deciphered/ID_to_chinese.json').write_text(json.dumps({'0001':'一','0002':'二'}))
    Image.new('L',(30,30),255).save(raw/'deciphered/0001_0002/0001/X_0001_a.png')
    stats=audit(raw,tmp_path/'meta',workers=1)
    import pandas as pd
    frame=pd.read_csv(tmp_path/'meta/manifest.csv',dtype={'class_id':str})
    assert stats['images']==1 and frame.class_id.iloc[0]=='0001_0002'
    assert frame.char.iloc[0]=='一 / 二'
