import numpy as np
import torch
from obc_lt.models.resnet import ResNetClassifier,restore_checkpoint
from obc_lt.models.training import export_outputs


def test_resnet_checkpoint_and_shapes(tmp_path):
    torch.set_num_threads(2)
    model=ResNetClassifier(3,pretrained=False).eval()
    x=torch.ones((2,3,32,32))
    with torch.no_grad(): z,f=model(x)
    assert z.shape==(2,3) and f.shape==(2,512)
    target=tmp_path/'model.pt'
    torch.save({'state_dict':model.state_dict(),'architecture':'resnet18','num_classes':3},target)
    restored,_=restore_checkpoint(target)
    with torch.no_grad(): zr,fr=restored(x)
    assert torch.equal(z,zr) and torch.equal(f,fr)
    outputs=export_outputs(restored,[(x,torch.tensor([0,1]),['a','b'])],'cpu')
    assert outputs['paths'].tolist()==['a','b']
    assert outputs['features'].shape==(2,512)
