
from pathlib import Path
from ultralytics import YOLO

# ==========================================
# PATHSENSE - SURFACE HAZARD MODEL TRAINING
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_YAML = BASE_DIR / "data" / "surface_hazards_yolo" / "data.yaml"

MODEL_NAME = "yolov8n.pt"

# Training configuration
EPOCHS = 30
IMAGE_SIZE = 320
BATCH_SIZE = 4
PATIENCE = 8
DEVICE = "cpu"

OUTPUT_PROJECT = BASE_DIR / "runs" / "detect" / "surface_hazards"
RUN_NAME = "yolov8n_pothole_crack"


def main():

    print("\n======================================")
    print(" PATHSENSE - SURFACE HAZARD TRAINING")
    print("======================================")

    # Verify dataset configuration
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Dataset configuration not found: {DATA_YAML}"
        )

    print("\nDataset:", DATA_YAML)
    print("Model:", MODEL_NAME)
    print("Device:", DEVICE)
    print("Epochs:", EPOCHS)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)

    # Load pretrained YOLOv8 Nano
    print("\nLoading pretrained YOLOv8 Nano model...")

    model = YOLO(MODEL_NAME)

    print("Model loaded successfully.")

    # Begin training
    print("\nStarting training...\n")

    results = model.train(
        data=str(DATA_YAML),

        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,

        device=DEVICE,
        workers=0,

        patience=PATIENCE,

        pretrained=True,
        optimizer="auto",

        project=str(OUTPUT_PROJECT),
        name=RUN_NAME,

        seed=42,
        deterministic=True,

        cache=False,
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
