"""Local, strictly loaded pretrained backbones with explicit fine-tuning cuts."""

from __future__ import annotations

import copy
from pathlib import Path

import timm
import torch
from safetensors.torch import load_file
from torch import nn
from timm.models.convnext import checkpoint_filter_fn as convnext_filter
from timm.models.fastvit import checkpoint_filter_fn as fastvit_filter

ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    "resnet18", "deit_tiny_patch16_224",
    "convnextv2_atto", "fastvit_t8",
)
SPECS = {
    "resnet18": {
        "display": "ResNet18", "year": 2016,
        "recipe": "timm/resnet18.a1_in1k",
        "local": "resnet18_a1_in1k.safetensors",
        "hf": "models--timm--resnet18.a1_in1k",
        "cut": "layer4 trainable; prefix through layer3",
    },
    "deit_tiny_patch16_224": {
        "display": "DeiT-Tiny", "year": 2021,
        "recipe": "timm/deit_tiny_patch16_224.fb_in1k",
        "local": "deit_tiny_patch16_224_fb_in1k.safetensors",
        "hf": "models--timm--deit_tiny_patch16_224.fb_in1k",
        "cut": "last two transformer blocks and final norms trainable",
    },
    "convnextv2_atto": {
        "display": "ConvNeXt V2-Atto", "year": 2023,
        "recipe": "local ConvNeXt V2 ImageNet checkpoint; no new pretraining",
        "local": "convnextv2_atto.pt",
        "cut": "stage[3], final norms and pretrained pre-logit head trainable",
    },
    "fastvit_t8": {
        "display": "FastViT-T8", "year": 2023,
        "recipe": "local FastViT-T8 ImageNet checkpoint",
        "local": "fastvit_t8.pth.tar",
        "cut": "stage[3] and final_conv trainable",
    },
}


def weight_path(name):
    spec = SPECS[name]
    for path in (
        ROOT / "weights" / "baseline_comparison" / spec["local"],
        ROOT / "weights" / spec["local"],
    ):
        if path.is_file():
            return path
    if "hf" in spec:
        cache = Path.home() / ".cache" / "huggingface" / "hub" / spec["hf"]
        revision = (cache / "refs" / "main").read_text("utf-8").strip()
        path = cache / "snapshots" / revision / "model.safetensors"
        if path.is_file():
            return path
    raise FileNotFoundError(f"No verified local weight file for {name}")


def load_native(name):
    path = weight_path(name)
    model = timm.create_model(name, pretrained=False)
    if path.suffix == ".safetensors":
        state = load_file(str(path))
    else:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if name == "convnextv2_atto":
            state = convnext_filter(saved["model"], model)
        elif name == "fastvit_t8":
            state = fastvit_filter(saved["state_dict"], model)
        else:
            raise ValueError(f"Unsupported final baseline: {name}")
    model.load_state_dict(state, strict=True)
    model.reset_classifier(0)
    model.eval()
    return model


class DeiTPrefix(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.patch_embed = base.patch_embed
        self.cls_token = nn.Parameter(base.cls_token.detach().clone())
        self.pos_embed = nn.Parameter(base.pos_embed.detach().clone())
        self.pos_drop = base.pos_drop
        self.patch_drop = base.patch_drop
        self.norm_pre = base.norm_pre
        self.blocks = nn.Sequential(*list(base.blocks[:10]))

    def forward(self, images):
        x = self.patch_embed(images)
        x = torch.cat((self.cls_token.expand(len(x), -1, -1), x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        return self.blocks(self.norm_pre(self.patch_drop(x)))


class DeiTTail(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.blocks = nn.Sequential(*list(base.blocks[10:]))
        self.norm = base.norm
        self.fc_norm = base.fc_norm
        self.head_drop = base.head_drop

    def forward(self, features):
        x = self.norm(self.blocks(features))
        return self.head_drop(self.fc_norm(x[:, 0]))


def split_backbone(name):
    base = load_native(name)
    if name == "resnet18":
        prefix = nn.Sequential(
            base.conv1, base.bn1, base.act1, base.maxpool,
            base.layer1, base.layer2, base.layer3,
        )
        tail = nn.Sequential(base.layer4, base.global_pool)
        channels = 512
    elif name == "deit_tiny_patch16_224":
        prefix, tail, channels = DeiTPrefix(base), DeiTTail(base), 192
    elif name == "convnextv2_atto":
        prefix = nn.Sequential(base.stem, *list(base.stages[:3]))
        tail = nn.Sequential(base.stages[3], base.norm_pre, base.head)
        channels = 320
    elif name == "fastvit_t8":
        prefix = nn.Sequential(base.stem, *list(base.stages[:3]))
        tail = nn.Sequential(base.stages[3], base.final_conv, base.head)
        channels = 768
    else:
        raise ValueError(f"Unsupported final baseline: {name}")
    return prefix.requires_grad_(False).eval(), tail.eval(), channels


@torch.no_grad()
def native_descriptor(model, name, images):
    return model.forward_head(model.forward_features(images), pre_logits=True)


class WarmClassifier(nn.Module):
    """Warm-start classifier with a frozen prefix and trainable final stage."""

    def __init__(self, tail, state, train_features=None, detail=False):
        super().__init__()
        self.detail = None
        if detail:
            raise ValueError("This final comparison archive excludes RepViT-specific detail branches")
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

