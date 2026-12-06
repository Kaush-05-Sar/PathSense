
from pathlib import Path
import xml.etree.ElementTree as ET
import random
import shutil

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SOURCE_DIR = Path("data/stair_dataset")
OUTPUT_DIR = Path("data/stair_yolo")

IMAGE_DIR = SOURCE_DIR / "images"
ANNOTATION_DIR = SOURCE_DIR / "annotations"

CLASSES = {
    "upstair": 0,
    "downstair": 1
}

TRAIN_RATIO = 0.80
RANDOM_SEED = 42

IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp"]

random.seed(RANDOM_SEED)


# --------------------------------------------------
# CREATE OUTPUT DIRECTORIES
# --------------------------------------------------

for split in ["train", "val"]:
    (OUTPUT_DIR / "images" / split).mkdir(
        parents=True, exist_ok=True
    )
    (OUTPUT_DIR / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )


# --------------------------------------------------
# FIND MATCHING IMAGE AND XML FILES
# --------------------------------------------------

image_lookup = {
    image.stem: image
    for image in IMAGE_DIR.rglob("*")
    if image.is_file()
    and image.suffix.lower() in IMAGE_EXTENSIONS
}

valid_samples = []

for xml_file in ANNOTATION_DIR.glob("*.xml"):

    root = ET.parse(xml_file).getroot()

    filename = root.findtext("filename")

    if not filename:
        continue

    image_stem = Path(filename).stem
    image_path = image_lookup.get(image_stem)

    if image_path is None:
        continue

    valid_objects = []

    size = root.find("size")

    if size is None:
        continue

    width = int(size.findtext("width", "0"))
    height = int(size.findtext("height", "0"))

    if width <= 0 or height <= 0:
        continue

    for obj in root.findall("object"):

        class_name = obj.findtext("name", "").strip().lower()

        if class_name not in CLASSES:
            continue

        bbox = obj.find("bndbox")

        if bbox is None:
            continue

        try:
            xmin = float(bbox.findtext("xmin"))
            ymin = float(bbox.findtext("ymin"))
            xmax = float(bbox.findtext("xmax"))
            ymax = float(bbox.findtext("ymax"))
        except (TypeError, ValueError):
            continue

        # Clip coordinates to image boundaries
        xmin = max(0, min(xmin, width))
        xmax = max(0, min(xmax, width))
        ymin = max(0, min(ymin, height))
        ymax = max(0, min(ymax, height))

        if xmax <= xmin or ymax <= ymin:
            continue

        # Convert to normalized YOLO format
        x_center = ((xmin + xmax) / 2) / width
        y_center = ((ymin + ymax) / 2) / height
        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height

        class_id = CLASSES[class_name]

        valid_objects.append(
            f"{class_id} {x_center:.6f} "
            f"{y_center:.6f} {box_width:.6f} "
            f"{box_height:.6f}"
        )

    if valid_objects:
        valid_samples.append(
            (image_path, valid_objects)
        )


# --------------------------------------------------
# SPLIT DATASET
# --------------------------------------------------

random.shuffle(valid_samples)

split_index = int(len(valid_samples) * TRAIN_RATIO)

train_samples = valid_samples[:split_index]
val_samples = valid_samples[split_index:]


# --------------------------------------------------
# SAVE IMAGES AND YOLO LABELS
# --------------------------------------------------

def save_samples(samples, split):

    for image_path, labels in samples:

        destination_image = (
            OUTPUT_DIR / "images" / split / image_path.name
        )

        destination_label = (
            OUTPUT_DIR / "labels" / split /
            f"{image_path.stem}.txt"
        )

        shutil.copy2(image_path, destination_image)

        destination_label.write_text(
            "\n".join(labels),
            encoding="utf-8"
        )


save_samples(train_samples, "train")
save_samples(val_samples, "val")


# --------------------------------------------------
# CREATE YOLO DATASET YAML
# --------------------------------------------------

yaml_content = f"""path: {OUTPUT_DIR.resolve().as_posix()}
train: images/train
val: images/val

names:
  0: upstair
  1: downstair
"""

(OUTPUT_DIR / "data.yaml").write_text(
    yaml_content,
    encoding="utf-8"
)


# --------------------------------------------------
# REPORT
# --------------------------------------------------

print("\n========== DATASET PREPARATION ==========")

print("Valid samples:", len(valid_samples))
print("Training images:", len(train_samples))
print("Validation images:", len(val_samples))

print("Output directory:", OUTPUT_DIR.resolve())
print("Classes:", CLASSES)

print("\nDataset preparation completed!")
print("=========================================")
