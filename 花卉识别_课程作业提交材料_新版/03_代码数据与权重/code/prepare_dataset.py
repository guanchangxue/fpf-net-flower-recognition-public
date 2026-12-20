"""Copy audited originals and produce a fixed, group-preserving 70/15/15 split."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path


CLASS_INFO = [
    ("magnolia_denudata", "\u7389\u5170", "Magnolia denudata"),
    ("jacaranda_mimosifolia", "\u84dd\u82b1\u6979", "Jacaranda mimosifolia"),
    ("wisteria_sinensis", "\u7d2b\u85e4", "Wisteria sinensis"),
]
SPLITS = ("train", "val", "test")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261103)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text("utf-8"))
    reviewed = json.loads(args.groups.read_text("utf-8"))
    if audit["invalid"] or any(not row["valid"] for row in audit["rows"]):
        raise ValueError("Image audit has unresolved invalid inputs")
    if args.output.exists():
        raise FileExistsError("Choose a fresh dataset directory")
    args.output.mkdir(parents=True)
    rows = audit["rows"]
    membership = {}
    groups = []
    for group in reviewed["groups"]:
        ids = [member["index"] for member in group]
        if len({rows[i]["label"] for i in ids}) != 1:
            raise ValueError("Cross-class source group")
        for member in group:
            i = member["index"]
            if i in membership or rows[i]["sha256"] != member["sha256"]:
                raise ValueError("Audit grouping differs from image records")
            membership[i] = len(groups)
        groups.append(ids)
    for i in range(len(rows)):
        if i not in membership:
            membership[i] = len(groups)
            groups.append([i])
    by_class = defaultdict(list)
    for group in groups:
        by_class[rows[group[0]]["label"]].append(group)
    rng = random.Random(args.seed)
    split_of = {}
    counts_per_class = {}
    classes = []
    group_of = {}
    for label, common, scientific in CLASS_INFO:
        class_groups = by_class[label]
        count = sum(map(len, class_groups))
        targets = {"train": round(count * .7), "val": round(count * .15)}
        targets["test"] = count - sum(targets.values())
        remaining = targets.copy()
        multiples = [g for g in class_groups if len(g) > 1]
        singletons = [g for g in class_groups if len(g) == 1]
        rng.shuffle(multiples)
        rng.shuffle(singletons)
        # Allocate duplicate/source groups first so singleton images fill exact targets.
        for group in multiples + singletons:
            candidates = [s for s in SPLITS if remaining[s] >= len(group)]
            split = rng.choices(candidates, weights=[remaining[s] for s in candidates], k=1)[0]
            remaining[split] -= len(group)
            identity = "\n".join(sorted(rows[i]["path"] for i in group))
            group_id = label + "_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
            for i in group:
                split_of[i] = split
                group_of[i] = group_id
        if any(remaining.values()):
            raise AssertionError("Unable to fill exact partition targets")
        counts_per_class[label] = targets
        classes.append({"label": label, "common_name": common,
                        "scientific_name": scientific, "count": count,
                        "label_provenance": "user-provided class folder; not expert verified"})
    info = {label: (common, scientific) for label, common, scientific in CLASS_INFO}
    annotations = []
    checksums = []
    for i, row in enumerate(rows):
        source = Path(row["path"])
        if sha(source) != row["sha256"]:
            raise ValueError(f"Source changed since audit: {source}")
        image_id = row["label"] + "/" + row["name"]
        relative = "images/" + image_id
        target = args.output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        if sha(target) != row["sha256"]:
            raise ValueError("Copied image checksum mismatch")
        common, scientific = info[row["label"]]
        annotations.append({
            "image_id": image_id, "label": row["label"], "common_name": common,
            "scientific_name": scientific, "relative_path": relative,
            "source_path": str(source), "source_type": "campus_photo", "campus_flag": 1,
            "data_source": "campus photography",
            "group_id": group_of[i], "width": row["width"], "height": row["height"],
            "sha256": row["sha256"], "pixel_sha256": row["pixel_sha256"],
            "split": split_of[i],
        })
        checksums.append(f"{row['sha256']}  {relative}")
    annotations.sort(key=lambda r: r["relative_path"])
    with (args.output / "annotations.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(annotations[0]))
        writer.writeheader()
        writer.writerows(annotations)
    with (args.output / "splits.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["image_id", "split", "group_id"])
        writer.writeheader()
        writer.writerows({key: row[key] for key in writer.fieldnames} for row in annotations)
    write_json(args.output / "classes.json", classes)
    write_json(args.output / "split_spec.json", {
        "scheme": "70/15/15", "seed": args.seed,
        "counts_per_class": counts_per_class,
        "overall_counts": dict(Counter(row["split"] for row in annotations)),
        "group_preserving": True, "source_groups": len(groups),
        "duplicate_or_scene_groups": len(reviewed["groups"]),
        "rounding": "round train and validation per class; test receives remainder",
        "all_original_images_retained": True,
        "source_group_method": reviewed["algorithm"],
        "source_metadata_limit": "No capture/source metadata; visually confirmed groups only",
        "original_pixels_and_exif_preserved": True,
        "loader_exif_behavior": "Original loader does not apply EXIF transpose; retained",
    })
    (args.output / "checksums.sha256").write_text("\n".join(sorted(checksums)) + "\n", "utf-8")
    write_json(args.output / "preparation_provenance.json", {
        "audit_sha256": sha(args.audit), "group_review_sha256": sha(args.groups),
        "generator_sha256": sha(Path(__file__)), "images": len(annotations),
        "input_bytes_preserved": True, "unique_byte_hashes": len({r["sha256"] for r in annotations}),
    })
    print(json.dumps({"images": len(annotations), "classes": counts_per_class,
                      "groups": len(groups)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
