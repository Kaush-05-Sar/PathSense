"""Convert StreetScouting tree and lighting-pole COCO labels to YOLO format."""

import json
import random
import shutil
from collections import defaultdict
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "scene_objects_yolo"
ARCHIVE = DATA_DIR / "annotated_dataset.zip"
EXTRACT_DIR = DATA_DIR / "source"
OUTPUT_DIR = DATA_DIR
CLASS_NAMES = {
    "tree": 0,
    "lighting pole": 1,
    "lighting_pole": 1,
    "street light": 1,
}
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42


def find_dataset_root(root: Path) -> Path:
    for annotation_file in root.rglob("coco_annotations.json"):
        if (annotation_file.parent / "images").is_dir():
            return annotation_file.parent
    raise FileNotFoundError("Could not find coco_annotations.json and images/ in extracted archive")


def main():
    if not ARCHIVE.is_file():
        raise FileNotFoundError(
            f"Dataset archive not found: {ARCHIVE}\n"
            "Download annotated_dataset.zip from https://zenodo.org/records/7564876"
        )

    if not EXTRACT_DIR.exists():
        EXTRACT_DIR.mkdir(parents=True)
        shutil.unpack_archive(str(ARCHIVE), str(EXTRACT_DIR))
    dataset_root = find_dataset_root(EXTRACT_DIR)

    annotations = json.loads((dataset_root / "coco_annotations.json").read_text(encoding="utf-8"))
    categories = {
        int(category["id"]): CLASS_NAMES[category["name"].strip().casefold()]
        for category in annotations["categories"]
        if category["name"].strip().casefold() in CLASS_NAMES
    }
    if set(categories.values()) != {0, 1}:
        raise ValueError(f"Expected Tree and Lighting Pole categories; found {categories}")

    image_records = {}
    for image in annotations["images"]:
        image_records[int(image["id"])] = {
            "file_name": image["file_name"],
            "width": int(image["width"]),
            "height": int(image["height"]),
            "boxes": [],
        }

    for annotation in annotations["annotations"]:
        category_id = int(annotation["category_id"])
        if category_id not in categories:
            continue
        image = image_records[int(annotation["image_id"])]
        x, y, width, height = map(float, annotation["bbox"])
        image["boxes"].append((categories[category_id], x, y, width, height))

    # Seeded shuffle gives a reproducible image-level split.
    records = list(image_records.items())
    random.Random(SEED).shuffle(records)
    train_end = round(len(records) * SPLIT_RATIOS["train"])
    val_end = train_end + round(len(records) * SPLIT_RATIOS["val"])
    splits = {
        "train": records[:train_end],
        "val": records[train_end:val_end],
        "test": records[val_end:],
    }

    for split, rows in splits.items():
        images_dir = OUTPUT_DIR / "images" / split
        labels_dir = OUTPUT_DIR / "labels" / split
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        for index, (_, record) in enumerate(rows):
            source = dataset_root / "images" / record["file_name"]
            image_name = f"{index:05d}{source.suffix.lower()}"
            shutil.copy2(source, images_dir / image_name)
            lines = []
            for class_id, x, y, width, height in record["boxes"]:
                xc = (x + width / 2) / record["width"]
                yc = (y + height / 2) / record["height"]
                lines.append(
                    f"{class_id} {xc:.6f} {yc:.6f} "
                    f"{width / record['width']:.6f} {height / record['height']:.6f}"
                )
            (labels_dir / f"{Path(image_name).stem}.txt").write_text(
                "\n".join(lines), encoding="utf-8"
            )

    print("Converted image counts:", {split: len(rows) for split, rows in splits.items()})
    print("Class box counts:", {
        "tree": sum(1 for image in image_records.values() for box in image["boxes"] if box[0] == 0),
        "lighting_pole": sum(1 for image in image_records.values() for box in image["boxes"] if box[0] == 1),
    })
    print(f"YOLO dataset ready at {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
