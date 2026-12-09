"""ResNet returns both classifier logits and penultimate features."""
import torch
from torch import nn
from torchvision import models


class ResNetClassifier(nn.Module):
    def __init__(self,num_classes,architecture='resnet18',pretrained=True):
        super().__init__()
        if architecture not in ['resnet18','resnet34','resnet50']: raise ValueError('Unsupported ResNet')
        weights={'resnet18':models.ResNet18_Weights.DEFAULT,'resnet34':models.ResNet34_Weights.DEFAULT,
                 'resnet50':models.ResNet50_Weights.DEFAULT}[architecture] if pretrained else None
        self.backbone=getattr(models,architecture)(weights=weights)
        width=self.backbone.fc.in_features
        self.backbone.fc=nn.Identity()
        self.classifier=nn.Linear(width,num_classes)

    def forward(self,x):
        features=self.backbone(x)
        return self.classifier(features),features


def restore_checkpoint(path,device='cpu'):
    checkpoint=torch.load(path,map_location=device,weights_only=True)
    model=ResNetClassifier(checkpoint['num_classes'],checkpoint['architecture'],pretrained=False)
    model.load_state_dict(checkpoint['state_dict'])
    return model.to(device).eval(),checkpoint
