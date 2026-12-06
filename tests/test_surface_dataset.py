
from pathlib import Path
import cv2
import random

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = (
    PROJECT_DIR / "data" / "surface_hazards_yolo"
)

IMAGE_DIR = DATASET_DIR / "images" / "train"
LABEL_DIR = DATASET_DIR / "labels" / "train"

CLASS_NAMES = {
    0: "POTHOLE",
    1: "CRACK",
    2: "SPEED BUMP",
    3: "UNEVEN SURFACE",
    4: "CURB"
}


def draw_annotations(image, label_path):

    height, width = image.shape[:2]

    with open(label_path, "r") as file:

        for line in file:

            parts = line.strip().split()

            if len(parts) != 5:
                continue

            class_id = int(parts[0])

            x, y, w, h = map(float, parts[1:])

            x1 = int((x - w / 2) * width)
            y1 = int((y - h / 2) * height)

            x2 = int((x + w / 2) * width)
            y2 = int((y + h / 2) * height)

            color = (0, 255, 0)

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            label = CLASS_NAMES.get(
                class_id, "UNKNOWN"
            )

            cv2.putText(
                image,
                label,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

    return image


def main():

    image_files = list(IMAGE_DIR.glob("*"))

    if not image_files:
        print("No training images found.")
        return

    random.seed(42)

    samples = random.sample(
        image_files,
        min(15, len(image_files))
    )

    print("Displaying", len(samples), "annotated images.")
    print("Press N for next image, Q to quit.")

    for image_path in samples:

        label_path = LABEL_DIR / (
            image_path.stem + ".txt"
        )

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        if not label_path.exists():
            continue

        image = draw_annotations(
            image,
            label_path
        )

        cv2.imshow(
            "PathSense Dataset Verification",
            image
        )

        key = cv2.waitKey(0) & 0xFF

        if key == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
