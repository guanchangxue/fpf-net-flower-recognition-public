"""Strict local ImageNet backbones and explicit terminal-stage fine-tuning cuts."""

from __future__ import annotations

import copy
from collections import OrderedDict
from pathlib import Path

import timm
import torch
from safetensors.torch import load_file
from torch import nn
from timm.models.convnext import checkpoint_filter_fn as convnext_filter
from timm.models.fastvit import checkpoint_filter_fn as fastvit_filter

ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    "resnet18", "deit_tiny_patch16_224", "convnextv2_atto", "fastvit_t8",
    "resnet34", "densenet121", "mobilenetv3_large_100", "efficientformer_l1", "efficientformerv2_s0",
)
SPECS = {
    "resnet18": {
        "display": "ResNet18", "year": 2016, "family": "CNN",
        "recipe": "timm/resnet18.a1_in1k",
        "local": "resnet18_a1_in1k.safetensors",
        "hf": "models--timm--resnet18.a1_in1k",
        "cut": "layer4 trainable; prefix through layer3",
    },
    "deit_tiny_patch16_224": {
        "display": "DeiT-Tiny", "year": 2021, "family": "Transformer",
        "recipe": "timm/deit_tiny_patch16_224.fb_in1k",
        "local": "deit_tiny_patch16_224_fb_in1k.safetensors",
        "hf": "models--timm--deit_tiny_patch16_224.fb_in1k",
        "cut": "last two transformer blocks and final norms trainable",
    },
    "convnextv2_atto": {
        "display": "ConvNeXt V2-Atto", "year": 2023, "family": "CNN",
        "recipe": "local ConvNeXt V2 ImageNet checkpoint; no new pretraining",
        "local": "convnextv2_atto.pt",
        "cut": "stage[3], final norms and pretrained pre-logit head trainable",
    },
    "fastvit_t8": {
        "display": "FastViT-T8", "year": 2023, "family": "Hybrid",
        "recipe": "local FastViT-T8 ImageNet checkpoint",
        "local": "fastvit_t8.pth.tar",
        "cut": "stage[3] and final_conv trainable",
    },
    "resnet34": {
        "display": "ResNet-34", "year": 2016, "family": "CNN",
        "recipe": "timm/resnet34.a1_in1k",
        "local": "resnet34_a1_in1k.safetensors",
        "cut": "layer4 trainable; prefix through layer3",
    },
    "densenet121": {
        "display": "DenseNet-121", "year": 2017, "family": "CNN",
        "recipe": "timm/densenet121.ra_in1k",
        "local": "densenet121_ra_in1k.safetensors",
        "cut": "denseblock4 and norm5 trainable; prefix through transition3",
    },
    "mobilenetv3_large_100": {
        "display": "MobileNetV3-Large", "year": 2019, "family": "CNN",
        "recipe": "timm/mobilenetv3_large_100.ra_in1k",
        "local": "mobilenetv3_large_100_ra_in1k.safetensors",
        "cut": "final stride-32 semantic stage blocks[5:7] and pre-logit head trainable; prefix through blocks[4]",
    },
    "efficientformer_l1": {
        "display": "EfficientFormer-L1", "year": 2022, "family": "Hybrid Transformer",
        "recipe": "timm/efficientformer_l1.snap_dist_in1k",
        "local": "efficientformer_l1_snap_dist_in1k.safetensors",
        "cut": "stage[3] and final LayerNorm trainable; prefix through stage[2]",
        "pretraining_note": "Official ImageNet-1k distilled recipe; both pretrained classifier heads discarded before the common three-class linear head",
    },
    "efficientformerv2_s0": {
        "display": "EfficientFormerV2-S0", "year": 2023, "family": "Hybrid Transformer",
        "recipe": "timm/efficientformerv2_s0.snap_dist_in1k",
        "local": "efficientformerv2_s0_snap_dist_in1k.safetensors",
        "cut": "stage[3] and final norm trainable; prefix through stage[2]",
        "pretraining_note": "Official ImageNet-1k distilled recipe; both pretrained classifier heads discarded before the common three-class linear head",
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
        if (cache / "refs" / "main").is_file():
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
            raise ValueError(f"Unsupported local checkpoint format for {name}")
    model.load_state_dict(state, strict=True)
    model.reset_classifier(0)
    return model.eval()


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


class TokenAverage(nn.Module):
    def forward(self, features):
        return features.mean(dim=1)


class SpatialAverage(nn.Module):
    def forward(self, features):
        return features.mean(dim=(2, 3))


def partition_native(base, name):
    """Partition an already-loaded backbone without changing its feature mapping."""
    if name in ("resnet18", "resnet34"):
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
    elif name == "densenet121":
        features = list(base.features.named_children())
        assert [name for name, _ in features[-2:]] == ["denseblock4", "norm5"]
        prefix = nn.Sequential(OrderedDict(features[:-2]))
        tail = nn.Sequential(OrderedDict(features[-2:] + [
            ("global_pool", base.global_pool), ("head_drop", base.head_drop),
        ]))
        channels = 1024
    elif name == "mobilenetv3_large_100":
        prefix = nn.Sequential(base.conv_stem, base.bn1, *list(base.blocks[:5]))
        tail = nn.Sequential(
            *list(base.blocks[5:]), base.global_pool, base.conv_head,
            base.norm_head, base.act2, base.flatten, nn.Dropout(base.drop_rate),
        )
        channels = 1280
    elif name == "efficientformer_l1":
        prefix = nn.Sequential(base.stem, *list(base.stages[:3]))
        tail = nn.Sequential(base.stages[3], base.norm, TokenAverage(), base.head_drop)
        channels = 448
    elif name == "efficientformerv2_s0":
        prefix = nn.Sequential(base.stem, *list(base.stages[:3]))
        tail = nn.Sequential(base.stages[3], base.norm, SpatialAverage(), base.head_drop)
        channels = 176
    else:
        raise ValueError(f"Unsupported baseline: {name}")
    return prefix.requires_grad_(False).eval(), tail.eval(), channels


def split_backbone(name):
    return partition_native(load_native(name), name)


@torch.no_grad()
def native_descriptor(model, name, images):
    return model.forward_head(model.forward_features(images), pre_logits=True)


class WarmClassifier(nn.Module):
    """Independent trainable terminal stage with frozen BatchNorm state and affine."""

    def __init__(self, tail, state, train_features=None, detail=False):
        super().__init__()
        self.detail = None
        if detail:
            raise ValueError("Detail branches are not part of the baseline comparison")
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
