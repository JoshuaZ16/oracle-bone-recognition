"""Display fixed selected cases with deterministic training references, without fitting."""
from pathlib import Path
import pandas as pd
from PIL import Image,ImageDraw,ImageFont,ImageOps


def render_case_context(cases,out,raw_dir='data/raw/HUST-OBC',split_root='data/meta/splits'):
    out=Path(out);raw=Path(raw_dir).resolve()
    columns=['case_index','case_type','split_seed','train_seed','query_path','role','class_id','train_images','reference_path','rule']
    records=[];frames={}
    for index,row in enumerate(cases.to_dict('records')):
        seed=int(row['split_seed'])
        if seed not in frames:
            f=pd.read_csv(Path(split_root)/('split_s{}'.format(seed))/'split.csv',dtype={'class_id':str})
            frames[seed]=f[f.split=='train']
        train=frames[seed]
        for role,col in [('true','class_id'),('raw','raw_prediction'),('prior','prior_prediction'),('ncm','ncm_prediction')]:
            class_id=str(row[col]);matches=train[train.class_id==class_id].sort_values('path')
            if matches.empty: raise ValueError('No training reference for case class '+class_id)
            records.append(dict(case_index=index,case_type=row['case_type'],split_seed=seed,train_seed=int(row['train_seed']),query_path=row['path'],
                                role=role,class_id=class_id,train_images=len(matches),reference_path=matches.iloc[0].path,
                                rule='first lexicographic path within the train class; independent of query similarity'))
    table=pd.DataFrame(records,columns=columns)
    table.to_csv(out/'case_training_context.csv',index=False)
    font=ImageFont.load_default(size=15)
    for category in ['corrected','new_error','common_failure']:
        indexes=[i for i,r in enumerate(cases.to_dict('records')) if r['case_type']==category]
        if not indexes: continue
        canvas=Image.new('RGB',(1200,250*len(indexes)+65),'white');draw=ImageDraw.Draw(canvas)
        draw.text((15,8),category+' | training references use the first sorted path, not a selected best match',fill='black',font=font)
        for j,index in enumerate(indexes):
            row=cases.iloc[index];entries=[dict(role='query',class_id=str(row['class_id']),reference_path=row['path'],train_images=None)]
            entries+=table[table.case_index==index].to_dict('records')
            for col,entry in enumerate(entries):
                x=col*240;y=j*250+40
                imagepath=(raw/entry['reference_path']).resolve()
                if raw not in imagepath.parents: raise ValueError('Context image outside raw root')
                with Image.open(imagepath) as im: thumb=ImageOps.contain(im.convert('RGB'),(215,170))
                canvas.paste(thumb,(x,y))
                draw.text((x,y+174),'{}: ID {}'.format(entry['role'],entry['class_id']),fill='black',font=font)
                caption='s{} t{} / case {}'.format(row.split_seed,row.train_seed,index) if col==0 else 'training images: {}'.format(entry['train_images'])
                draw.text((x,y+194),caption,fill='black',font=font)
        canvas.save(out/('case_context_'+category+'.png'))
    return table
