"""Train PathSense's street-scene object detector (lamps, poles, trees, dogs, cats)."""

from pathlib import Path

from ultralytics import YOLO


BASE_DIR = Path(__file__).resolve().parent
DATA_YAML = BASE_DIR / "data" / "scene_objects_yolo" / "data.yaml"
BASE_WEIGHTS = BASE_DIR / "yolov8n.pt"
OUTPUT_PROJECT = BASE_DIR / "runs" / "detect" / "scene_objects"
RUN_NAME = "yolov8n_scene_objects"

EPOCHS = 35
IMAGE_SIZE = 640
BATCH_SIZE = 4
DEVICE = "cpu"


def main():
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset config not found: {DATA_YAML}")

    dataset_root = DATA_YAML.parent
    required = (
        dataset_root / "images" / "train",
        dataset_root / "images" / "val",
        dataset_root / "labels" / "train",
        dataset_root / "labels" / "val",
    )
    missing = [str(path) for path in required if not path.is_dir()]
    if missing:
        raise FileNotFoundError(
            "Scene object training data is not ready. Missing directories:\n"
            + "\n".join(missing)
            + "\nSee data/scene_objects_yolo/README.md for the required layout."
        )

    if not BASE_WEIGHTS.is_file():
        raise FileNotFoundError(f"Base YOLO weights not found: {BASE_WEIGHTS}")

    model = YOLO(str(BASE_WEIGHTS))
    results = model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=0,
        patience=12,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        fliplr=0.5,
        mosaic=0.5,
        cache=False,
        amp=False,
        seed=42,
        deterministic=True,
        project=str(OUTPUT_PROJECT),
        name=RUN_NAME,
        exist_ok=True,
        save=True,
        plots=True,
    )
    print(f"Training complete. Results: {results.save_dir}")
    print(f"Best weights: {Path(results.save_dir) / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
