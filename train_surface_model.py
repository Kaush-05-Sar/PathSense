from pathlib import Path
from ultralytics import YOLO

# ==========================================
# PATHSENSE - SURFACE HAZARD MODEL TRAINING
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_YAML = BASE_DIR / "data" / "surface_hazards_yolo" / "data.yaml"

V2_WEIGHTS = (
    BASE_DIR
    / "runs"
    / "detect"
    / "surface_hazards"
    / "yolov8n_pothole_crack_v2"
    / "weights"
    / "best.pt"
)
V1_WEIGHTS = (
    BASE_DIR
    / "runs"
    / "detect"
    / "surface_hazards"
    / "yolov8n_pothole_crack"
    / "weights"
    / "best.pt"
)
MODEL_NAME = (
    str(V2_WEIGHTS)
    if V2_WEIGHTS.exists()
    else (str(V1_WEIGHTS) if V1_WEIGHTS.exists() else "yolov8n.pt")
)

# Continued fine-tuning at full native dataset width (640x384 via rect=True)
EPOCHS = 18
IMAGE_SIZE = 640
BATCH_SIZE = 16
PATIENCE = 8
DEVICE = "cpu"

OUTPUT_PROJECT = BASE_DIR / "runs" / "detect" / "surface_hazards"
RUN_NAME = "yolov8n_pothole_crack_v3"


def main():

    print("\n======================================")
    print(" PATHSENSE - SURFACE HAZARD TRAINING")
    print("======================================")

    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Dataset configuration not found: {DATA_YAML}"
        )

    print("\nDataset:", DATA_YAML)
    print("Base weights:", MODEL_NAME)
    print("Device:", DEVICE)
    print("Epochs:", EPOCHS)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)

    model = YOLO(MODEL_NAME)

    print("Model loaded successfully.")
    print("\nStarting training...\n")

    results = model.train(
        data=str(DATA_YAML),

        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        rect=True,
        batch=BATCH_SIZE,

        device=DEVICE,
        workers=0,

        patience=PATIENCE,

        pretrained=True,
        optimizer="AdamW",
        lr0=0.0005,
        lrf=0.05,
        cos_lr=True,
        warmup_epochs=1.0,

        mosaic=0.0,
        erasing=0.0,
        degrees=5.0,
        scale=0.3,
        translate=0.1,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,

        project=str(OUTPUT_PROJECT),
        name=RUN_NAME,
        exist_ok=True,

        seed=42,
        deterministic=True,

        cache="ram",
        amp=False,

        save=True,
        plots=True,
        verbose=True
    )

    print("\n======================================")
    print(" TRAINING COMPLETED")
    print("======================================")

    print("\nTraining results:", results.save_dir)

    best_weights = Path(results.save_dir) / "weights" / "best.pt"

    print("\nBest model:", best_weights)

    if best_weights.exists():
        print("\nBest model weights saved successfully.")
    else:
        print("\nWARNING: Best model weights were not found.")

    print("\nNext step: Evaluate the model on the test dataset.")


if __name__ == "__main__":
    main()
