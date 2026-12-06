
from pathlib import Path
import xml.etree.ElementTree as ET

DATASET_DIR = Path("data/stair_dataset")

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

images = [
    p for p in DATASET_DIR.rglob("*")
    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
]

xml_files = list(DATASET_DIR.rglob("*.xml"))

print("\n========== STAIR DATASET INSPECTION ==========")

print(f"Images found: {len(images)}")
print(f"XML annotations found: {len(xml_files)}")

if not xml_files:
    print("\nNo XML annotation files found.")
    print("Check the extracted dataset folder.")
else:
    xml_file = xml_files[0]

    print("\nSample annotation:")
    print(xml_file)

    root = ET.parse(xml_file).getroot()

    print("\nImage filename:")
    print(root.findtext("filename"))

    size = root.find("size")

    if size is not None:
        print("\nImage dimensions:")
        print("Width:", size.findtext("width"))
        print("Height:", size.findtext("height"))

    print("\nDetected objects:")

    for obj in root.findall("object"):
        name = obj.findtext("name")
        bbox = obj.find("bndbox")

        print("Class:", name)

        if bbox is not None:
            print(
                "Bounding box:",
                {
                    key: bbox.findtext(key)
                    for key in [
                        "xmin", "ymin", "xmax", "ymax"
                    ]
                }
            )

print("\n==============================================")
