"""ResNet-18 teacher, MobileNetV3-Small student and attention maps."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import (
    MobileNet_V3_Small_Weights, ResNet18_Weights, mobilenet_v3_small, resnet18,
)

from pet_data import CLASSES

OFFICIAL_WEIGHTS = {
    "teacher": (ResNet18_Weights.IMAGENET1K_V1, "resnet18-f37072fd.pth"),
    "student": (MobileNet_V3_Small_Weights.IMAGENET1K_V1, "mobilenet_v3_small-047dcff4.pth"),
}


class Teacher(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.net.fc = nn.Linear(self.net.fc.in_features, len(CLASSES))

    def forward(self, x, features=False):
        net = self.net
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        x = net.layer2(net.layer1(x))
        attention_features = net.layer3(x)
        logits = net.fc(net.avgpool(net.layer4(attention_features)).flatten(1))
        return (logits, attention_features) if features else logits

    def head(self):
        return self.net.fc.parameters()


class Student(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        layer = self.net.classifier[-1]
        self.net.classifier[-1] = nn.Linear(layer.in_features, len(CLASSES))

    def forward(self, x, features=False):
        for i, layer in enumerate(self.net.features):
            x = layer(x)
            if i == 8:
                attention_features = x
        logits = self.net.classifier(self.net.avgpool(x).flatten(1))
        return (logits, attention_features) if features else logits

    def head(self):
        return self.net.classifier[-1].parameters()


def model_for(role, pretrained=False, weights_dir=None):
    weights, filename = OFFICIAL_WEIGHTS[role]
    builder, wrapper = ((resnet18, Teacher) if role == "teacher" else
                        (mobilenet_v3_small, Student))
    net = builder(weights=weights if pretrained and weights_dir is None else None)
    if pretrained and weights_dir is not None:
        state = torch.load(Path(weights_dir) / filename, map_location="cpu", weights_only=True)
        net.load_state_dict(state)
    return wrapper(net)


def load_checkpoint(role, path, device="cpu"):
    model = model_for(role)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device, memory_format=torch.channels_last).eval()


def attention_map(features):
    energy = features.float().square().mean(1).flatten(1)
    return F.normalize(energy, p=2, dim=1)
