
from pathlib import Path
import xml.etree.ElementTree as ET
from collections import Counter

ANNOTATION_DIR = Path("data/stair_dataset/annotations")

class_counts = Counter()
annotation_count = 0
empty_annotations = 0
missing_boxes = 0

for xml_file in ANNOTATION_DIR.glob("*.xml"):

    root = ET.parse(xml_file).getroot()
    objects = root.findall("object")

    if not objects:
        empty_annotations += 1

    for obj in objects:
        annotation_count += 1

        class_name = obj.findtext("name", default="unknown")
        class_counts[class_name] += 1

        if obj.find("bndbox") is None:
            missing_boxes += 1

print("\n========== STAIR CLASS REPORT ==========")

print("Total annotated objects:", annotation_count)
print("Empty annotation files:", empty_annotations)
print("Objects without bounding boxes:", missing_boxes)

print("\nClass distribution:")

for class_name, count in class_counts.items():
    print(f"{class_name}: {count}")

print("========================================")
