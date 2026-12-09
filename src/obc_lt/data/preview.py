"""Contact sheets for documented manual review of duplicate grouping."""
from pathlib import Path
import pandas as pd
from PIL import Image,ImageOps,ImageDraw,ImageFont


def review_sheets(raw_dir,meta_dir):
    raw,meta=Path(raw_dir),Path(meta_dir)
    frame=pd.read_csv(meta/'manifest.csv',dtype={'class_id':str},keep_default_na=False)
    pairs=pd.read_csv(meta/'duplicate_pairs.csv',dtype={'class_a':str,'class_b':str})
    near=pairs[pairs.reason=='phash_rmse']
    # Sort across the threshold boundary and sample deterministically, not by recognition outcome.
    chosen=pd.concat([pairs[pairs.class_a!=pairs.class_b].head(8),near.sort_values('rmse',ascending=False).head(8),
                      pairs[pairs.reason!='phash_rmse'].head(8)]).drop_duplicates().head(24)
    chosen.to_csv(meta/'duplicate_review_selection.csv',index=False)
    font=ImageFont.load_default(size=16)
    sheet=Image.new('RGB',(1050,max(1,len(chosen))*128+60),'#edf0f3'); draw=ImageDraw.Draw(sheet)
    draw.text((20,15),'Duplicate review: original pair / reason / distance / normalized RMSE',fill='black',font=font)
    for n,row in enumerate(chosen.itertuples()):
        y=60+n*128
        for x,path in [(20,row.path_a),(150,row.path_b)]:
            with Image.open(raw/path) as image:
                thumb=ImageOps.contain(image.convert('RGB'),(112,112))
                sheet.paste(thumb,(x,y))
        text='class {} / {} | {} | d={} | RMSE={:.5f}\n{}\n{}'.format(row.class_a,row.class_b,row.reason,row.phash_distance,row.rmse,row.path_a,row.path_b)
        draw.multiline_text((285,y+12),text,fill='black',font=font,spacing=7)
    sheet.save(meta/'duplicate_review.png')
    # A separate original sample sheet verifies decoding, labels, and source variety.
    sample=frame[frame.ok==1].groupby('source',group_keys=False).head(5).head(25)
    sheet=Image.new('RGB',(1000,((len(sample)+4)//5)*180+50),'#edf0f3'); draw=ImageDraw.Draw(sheet)
    draw.text((20,15),'Raw image samples: source / class ID / dimensions',fill='black',font=font)
    for n,row in enumerate(sample.itertuples()):
        x=(n%5)*200+20; y=(n//5)*180+55
        with Image.open(raw/row.path) as image: sheet.paste(ImageOps.contain(image.convert('RGB'),(150,125)),(x,y))
        draw.text((x,y+130),'{} / {} / {}x{}'.format(row.source,row.class_id,row.width,row.height),fill='black',font=font)
    sheet.save(meta/'raw_samples.png')
