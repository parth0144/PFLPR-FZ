"""
Mixed client architectures for head-only sharing (--hetero_models 1).

Four feature extractors that all end in 512 features, so the shared
classifier head has the same shape on every client. Client k gets
architecture k mod 4: the paper's 2-conv CNN, a 3-conv CNN, ResNet-10
and ResNet-18.
"""
import torch
import torch.nn as nn
import torchvision
from flcore.trainmodel.models import FedAvgCNN
from flcore.trainmodel.resnet import resnet10


class CNN3(nn.Module):
    def __init__(self, in_features=3):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.convs = nn.Sequential(block(in_features, 32), block(32, 64), block(64, 128))
        self.fc1 = nn.Sequential(nn.Linear(128 * 4 * 4, 512), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.fc1(torch.flatten(self.convs(x), 1))


def build_bases(num_classes, device):
    """The four feature extractors, for 3x32x32 images."""
    cnn2 = FedAvgCNN(in_features=3, num_classes=num_classes, dim=1600)
    res10 = resnet10(num_classes=num_classes)
    res18 = torchvision.models.resnet18(weights=None, num_classes=num_classes)
    for m in (cnn2, res10, res18):
        m.fc = nn.Identity()
    return [m.to(device) for m in (cnn2, CNN3(), res10, res18)]
