from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms
from train_fastvit900_staged import load_backbone
from fastvit_flower_specialized import FastViTFlowerSpecialized

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--image",type=Path,required=True)
    args=parser.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    Image.MAX_IMAGE_PIXELS=200_000_000
    backbone=load_backbone().eval()
    prefix=torch.nn.Sequential(backbone.stem,*list(backbone.stages[:3])).to(device).eval()
    tail=torch.nn.Sequential(backbone.stages[3],backbone.final_conv).eval()
    saved=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    state=saved["state_dict"]
    head={"weight":state["head.weight"],"bias":state["head.bias"]}
    model=FastViTFlowerSpecialized(tail,head,saved["variant"]).to(device).eval()
    model.load_state_dict(state,strict=True)
    transform=transforms.Compose([
        transforms.Resize(256),transforms.CenterCrop(224),transforms.ToTensor(),
        transforms.Normalize((.485,.456,.406),(.229,.224,.225))
    ])
    with Image.open(args.image) as im:
        image=transform(im.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        logits=model(prefix(image))
    names=saved["classes"]
    print(json.dumps({"image":str(args.image),"variant":saved["variant"],
        "prediction":names[logits.argmax(-1).item()],
        "scores":dict(zip(names,logits.softmax(-1)[0].cpu().tolist())),
        "scores_are_uncalibrated":True},indent=2))
if __name__=="__main__":main()
