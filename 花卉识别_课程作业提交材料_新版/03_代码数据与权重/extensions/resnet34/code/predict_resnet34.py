"""Classify one image with an archived ResNet-34 model."""
from pathlib import Path
import argparse
import json

from PIL import Image
import torch
from torch import nn
from torchvision import transforms
from resnet34_adapter import ROOT, WarmClassifier, split_backbone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--seed", type=int, choices=(11, 22, 33), default=11)
    parser.add_argument("--variant", choices=("frozen", "warm"), default="warm")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prefix, tail, dimension = split_backbone("resnet34")
    checkpoint = ROOT / "models/comparison" / f"resnet34_{args.variant}_seed{args.seed}.pth"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    if args.variant == "warm":
        model = WarmClassifier(tail, {"weight": state["head.weight"], "bias": state["head.bias"]})
    else:
        head = nn.Linear(dimension, 3)
        head.load_state_dict(state, strict=True)
        model = nn.Sequential(tail, head)
    if args.variant == "warm":
        model.load_state_dict(state, strict=True)
    prefix, model = prefix.to(device).eval(), model.to(device).eval()
    transform = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
    ])
    with Image.open(args.image) as image:
        tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = model(prefix(tensor)).softmax(-1)[0].cpu().tolist()
    classes = ["magnolia_denudata", "jacaranda_mimosifolia", "wisteria_sinensis"]
    result = {"image": str(args.image.resolve()), "model": "resnet34", "variant": args.variant,
              "seed": args.seed, "classes": classes, "probabilities": probabilities,
              "prediction": classes[max(range(3), key=lambda i: probabilities[i])],
              "note": "Single-image GPU batches may produce small numerical differences from the archived 64/128 batch evaluation."}
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text, "utf-8")
    print(text)


if __name__ == "__main__":
    main()
