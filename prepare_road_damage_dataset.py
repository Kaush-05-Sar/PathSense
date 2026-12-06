
from pathlib import Path
from collections import Counter
import random
import shutil
import yaml

# =========================================================
# PATH CONFIGURATION
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent

SOURCE_IMAGE_DIR = (
    PROJECT_DIR / "data" / "road_damage_dataset" / "images"
)

SOURCE_LABEL_DIR = (
    PROJECT_DIR / "data" / "road_damage_dataset" / "labels-YOLO"
)

OUTPUT_DIR = (
    PROJECT_DIR / "data" / "surface_hazards_yolo"
)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# =========================================================
# DATASET CONFIGURATION
# =========================================================

RANDOM_SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.20
TEST_RATIO = 0.10

# Original Kaggle class IDs -> PathSense class IDs
CLASS_MAPPING = {
    0: 0,  # Pothole
    1: 1,  # Crack
}

# Full PathSense class list for future dataset merging
CLASS_NAMES = [
    "pothole",
    "crack",
    "speed_bump",
    "uneven_surface",
    "curb",
]


# =========================================================
# PROCESS YOLO ANNOTATIONS
# =========================================================

def process_label_file(label_path):

    processed_lines = []
    class_counts = Counter()
    invalid_annotations = []

    with open(label_path, "r") as file:

        for line_number, line in enumerate(file, start=1):

            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) != 5:
                invalid_annotations.append(
                    f"{label_path.name}, line {line_number}: "
                    "Incorrect number of values"
                )
                continue

            try:
                original_class = int(parts[0])

                coordinates = [
                    float(value) for value in parts[1:]
                ]

            except ValueError:
                invalid_annotations.append(
                    f"{label_path.name}, line {line_number}: "
                    "Invalid numeric value"
                )
                continue

            if original_class not in {0, 1, 2}:
                invalid_annotations.append(
                    f"{label_path.name}, line {line_number}: "
                    "Unknown class ID"
                )
                continue

            # Exclude manholes
            if original_class == 2:
                continue

            x, y, width, height = coordinates

            # Validate normalized coordinates
            if not all(
                0 <= value <= 1 for value in coordinates
            ):
                invalid_annotations.append(
                    f"{label_path.name}, line {line_number}: "
                    "Coordinates outside 0-1 range"
                )
                continue

            # Reject invalid bounding boxes
            if width <= 0 or height <= 0:
                invalid_annotations.append(
                    f"{label_path.name}, line {line_number}: "
                    "Zero or negative bounding-box dimension"
                )
                continue

            # Convert to PathSense class ID
            new_class = CLASS_MAPPING[original_class]

            processed_lines.append(
                f"{new_class} "
                + " ".join(
                    f"{value:.6f}" for value in coordinates
                )
            )

            class_counts[new_class] += 1

    return (
        processed_lines,
        class_counts,
        invalid_annotations
    )


# =========================================================
# COLLECT IMAGE-LABEL PAIRS
# =========================================================

def collect_dataset():

    if not SOURCE_IMAGE_DIR.exists():
        raise FileNotFoundError(
            f"Image directory not found:\n{SOURCE_IMAGE_DIR}"
        )

    if not SOURCE_LABEL_DIR.exists():
        raise FileNotFoundError(
            f"Label directory not found:\n{SOURCE_LABEL_DIR}"
        )

    image_files = [
        path
        for path in SOURCE_IMAGE_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ]

    label_files = {
        path.stem: path
        for path in SOURCE_LABEL_DIR.rglob("*.txt")
    }

    # Detect duplicate image stems
    image_stems = [path.stem for path in image_files]

    if len(image_stems) != len(set(image_stems)):
        raise RuntimeError(
            "Duplicate image filenames detected. "
            "Resolve duplicates before preparing the dataset."
        )

    pairs = []
    missing_labels = []

    for image_path in image_files:

        label_path = label_files.get(image_path.stem)

        if label_path is None:
            missing_labels.append(image_path.name)
            continue

        pairs.append((image_path, label_path))

    print("\n======================================")
    print(" SOURCE DATASET")
    print("======================================")

    print("Images found:", len(image_files))
    print("Matching pairs:", len(pairs))
    print("Images without labels:", len(missing_labels))

    if missing_labels:
        print("\nFirst missing-label examples:")
        for name in missing_labels[:10]:
            print(" ", name)

    if not pairs:
        raise RuntimeError(
            "No matching image-label pairs found."
        )

    return pairs


# =========================================================
# CREATE OUTPUT DIRECTORIES
# =========================================================

def create_output_folders():

    # Recreate only the generated output directory.
    if OUTPUT_DIR.exists():
        print("\nRemoving previous generated output...")
        shutil.rmtree(OUTPUT_DIR)

    for split in ["train", "val", "test"]:

        (OUTPUT_DIR / "images" / split).mkdir(
            parents=True,
            exist_ok=True
        )

        (OUTPUT_DIR / "labels" / split).mkdir(
            parents=True,
            exist_ok=True
        )


# =========================================================
# SPLIT DATASET
# =========================================================

def split_dataset(pairs):

    random.seed(RANDOM_SEED)
    random.shuffle(pairs)

    total = len(pairs)

    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    return {
        "train": pairs[:train_end],
        "val": pairs[train_end:val_end],
        "test": pairs[val_end:]
    }


# =========================================================
# PREPARE EACH DATASET SPLIT
# =========================================================

def prepare_split(split_name, pairs):

    total_counts = Counter()
    invalid_annotations = []
    empty_label_images = 0

    for image_path, label_path in pairs:

        (
            processed_lines,
            class_counts,
            invalid_lines
        ) = process_label_file(label_path)

        invalid_annotations.extend(invalid_lines)

        destination_image = (
            OUTPUT_DIR
            / "images"
            / split_name
            / image_path.name
        )

        destination_label = (
            OUTPUT_DIR
            / "labels"
            / split_name
            / f"{image_path.stem}.txt"
        )

        shutil.copy2(
            image_path,
            destination_image
        )

        with open(destination_label, "w") as file:

            if processed_lines:
                file.write(
                    "\n".join(processed_lines) + "\n"
                )

        total_counts.update(class_counts)

        if not processed_lines:
            empty_label_images += 1

    print(f"\n========== {split_name.upper()} ==========")

    print("Images:", len(pairs))
    print("Potholes:", total_counts[0])
    print("Cracks:", total_counts[1])

    print(
        "Images without retained hazards:",
        empty_label_images
    )

    print(
        "Invalid annotations skipped:",
        len(invalid_annotations)
    )

    return invalid_annotations, total_counts


# =========================================================
# CREATE DATA.YAML
# =========================================================

def create_yaml():

    yaml_data = {
        "path": OUTPUT_DIR.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES
    }

    yaml_path = OUTPUT_DIR / "data.yaml"

    with open(yaml_path, "w") as file:

        yaml.safe_dump(
            yaml_data,
            file,
            sort_keys=False
        )

    print("\nCreated data.yaml successfully.")


# =========================================================
# SAVE INVALID ANNOTATION REPORT
# =========================================================

def save_invalid_report(all_invalid):

    report_path = (
        OUTPUT_DIR / "invalid_annotations.txt"
    )

    with open(report_path, "w") as file:

        if all_invalid:
            file.write("\n".join(all_invalid))
        else:
            file.write("No invalid annotations found.")

    print("\nInvalid annotation report:", report_path)
    print("Total invalid annotations:", len(all_invalid))


# =========================================================
# MAIN
# =========================================================

def main():

    print("\n======================================")
    print(" PATHSENSE ROAD DAMAGE PREPARATION")
    print("======================================")

    # Collect source data
    pairs = collect_dataset()

    # Create clean output folders
    create_output_folders()

    # Split dataset
    splits = split_dataset(pairs)

    all_invalid = []
    overall_counts = Counter()

    # Prepare each split
    for split_name, split_pairs in splits.items():

        invalid, counts = prepare_split(
            split_name,
            split_pairs
        )

        all_invalid.extend(invalid)
        overall_counts.update(counts)

    # Create YAML configuration
    create_yaml()

    # Save annotation report
    save_invalid_report(all_invalid)

    # Final summary
    print("\n======================================")
    print(" DATASET PREPARATION COMPLETED")
    print("======================================")

    print("Total image-label pairs:", len(pairs))

    print("Training images:", len(splits["train"]))
    print("Validation images:", len(splits["val"]))
    print("Testing images:", len(splits["test"]))

    print("\nTotal pothole annotations:", overall_counts[0])
    print("Total crack annotations:", overall_counts[1])

    print("\nClass mapping:")

    for class_id, class_name in enumerate(CLASS_NAMES):
        print(f"{class_id}: {class_name}")

    print("\nManhole annotations excluded.")
    print("Invalid annotations skipped and recorded.")
    print("Original dataset remains unchanged.")

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nPathSense dataset is ready for inspection.")


if __name__ == "__main__":
    main()
