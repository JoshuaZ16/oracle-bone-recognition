"""One shared image transform for training, export and future demo."""
import json
from pathlib import Path
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class CharacterDataset(Dataset):
    def __init__(self,raw_dir,split_file,split,image_size=96,augment=False):
        self.raw_dir=Path(raw_dir).resolve()
        frame=pd.read_csv(split_file,dtype={'class_id':str})
        self.frame=frame[frame.split==split].reset_index(drop=True)
        if self.frame.empty: raise ValueError('Requested split is empty')
        ops=[transforms.Resize((image_size,image_size))]
        if augment: ops.append(transforms.RandomAffine(degrees=8,translate=(.04,.04),fill=255))
        ops.extend([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
        self.transform=transforms.Compose(ops)

    def __len__(self): return len(self.frame)

    def __getitem__(self,index):
        row=self.frame.iloc[index]
        path=(self.raw_dir/row.path).resolve()
        if self.raw_dir not in path.parents: raise ValueError('Image path outside raw root')
        with Image.open(path) as im:
            value=self.transform(im.convert('RGB'))
        return value,int(row.label),row.path


def make_loader(dataset,batch_size,seed,shuffle=False,workers=0):
    generator=torch.Generator().manual_seed(seed)
    return DataLoader(dataset,batch_size=batch_size,shuffle=shuffle,num_workers=workers,generator=generator)
