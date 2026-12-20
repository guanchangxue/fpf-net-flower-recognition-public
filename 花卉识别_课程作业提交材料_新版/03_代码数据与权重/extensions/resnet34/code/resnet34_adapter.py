"""Restricted reproduction adapter; original trained sources are in source_snapshot."""
from pathlib import Path
import copy

import timm
import torch
from torch import nn
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("resnet34",)
SPECS = {"resnet34": {
    "display": "ResNet-34", "year": 2016, "family": "CNN",
    "recipe": "timm/resnet34.a1_in1k", "local": "resnet34_a1_in1k.safetensors",
    "cut": "layer4 trainable; prefix through layer3",
}}


def weight_path(name):
    if name != "resnet34":
        raise ValueError("Only ResNet-34 is included in this submission extension")
    path = ROOT / "weights" / SPECS[name]["local"]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_native(name):
    model = timm.create_model(name, pretrained=False)
    model.load_state_dict(load_file(str(weight_path(name))), strict=True)
    model.reset_classifier(0)
    return model.eval()


def split_backbone(name):
    base = load_native(name)
    prefix = nn.Sequential(base.conv1, base.bn1, base.act1, base.maxpool,
                           base.layer1, base.layer2, base.layer3)
    tail = nn.Sequential(base.layer4, base.global_pool)
    return prefix.requires_grad_(False).eval(), tail.eval(), 512


class WarmClassifier(nn.Module):
    def __init__(self, tail, state, train_features=None, detail=False):
        super().__init__()
        if detail:
            raise ValueError("Detail branches are not included in baseline models")
        self.detail = None
        self.tail = copy.deepcopy(tail).requires_grad_(True)
        for layer in self.tail.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                layer.requires_grad_(False)
        self.head = nn.Linear(state["weight"].shape[1], state["weight"].shape[0])
        self.head.load_state_dict(state)

    def train(self, mode=True):
        super().train(mode)
        for layer in self.tail.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                layer.eval()
        return self

    def forward(self, features):
        return self.head(self.tail(features))
