from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import transforms

from benchmark_backbones import WarmClassifier, split_backbone, weight_path
from train_flower900_benchmark import sha


class ImageClassifier(nn.Module):
    def __init__(self, prefix, tail, head, warm):
        super().__init__()
        self.prefix, self.tail, self.head, self.warm = prefix, tail, head, warm

    def forward(self, images):
        features = self.prefix(images)
        if self.warm:
            return self.head(features)
        return self.head(self.tail(features))


def load_image_classifier(checkpoint, device):
    protocol = json.loads((checkpoint.parent / "protocol.json").read_text("utf-8"))
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    name, variant = saved["name"], saved["variant"]
    if sha(weight_path(name)) != protocol["weights"][name]["sha256"]:
        raise ValueError("Pretrained weights differ from training")
    prefix, tail, dimension = split_backbone(name)
    state = saved["state_dict"]
    if variant == "frozen":
        head = nn.Linear(dimension, len(protocol["classes"]))
    else:
        warm = {"weight": state["head.weight"], "bias": state["head.bias"]}
        head = WarmClassifier(
            tail, warm, torch.zeros(2, 224, 14, 14), variant == "warm_detail"
        )
    head.load_state_dict(state, strict=True)
    model = ImageClassifier(prefix, tail, head, variant != "frozen").to(device).eval()
    return model, protocol["classes"]


def read_image(path):
    Image.MAX_IMAGE_PIXELS = 200_000_000
    transform = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
    ])
    with Image.open(path) as image:
        return transform(image.convert("RGB"))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    model, classes = load_image_classifier(args.checkpoint, device)
    output = model(read_image(args.image).unsqueeze(0).to(device))
    print(json.dumps({
        "image": str(args.image), "checkpoint": str(args.checkpoint),
        "prediction": classes[output.argmax(-1).item()],
        "scores": dict(zip(classes, output.softmax(-1)[0].cpu().tolist())),
        "scores_are_uncalibrated": True,
    }, indent=2))


if __name__ == "__main__":
    main()
