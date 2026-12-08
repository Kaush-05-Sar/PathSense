from pathlib import Path
from ultralytics import YOLO

# ==========================================
# PATHSENSE - SURFACE MODEL EVALUATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

V3_MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "detect"
    / "surface_hazards"
    / "yolov8n_pothole_crack_v3"
    / "weights"
    / "best.pt"
)
V2_MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "detect"
    / "surface_hazards"
    / "yolov8n_pothole_crack_v2"
    / "weights"
    / "best.pt"
)
V1_MODEL_PATH = (
    BASE_DIR
    / "runs"
    / "detect"
    / "surface_hazards"
    / "yolov8n_pothole_crack"
    / "weights"
    / "best.pt"
)
MODEL_PATH = (
    V3_MODEL_PATH
    if V3_MODEL_PATH.exists()
    else (V2_MODEL_PATH if V2_MODEL_PATH.exists() else V1_MODEL_PATH)
)

DATA_YAML = (
    BASE_DIR
    / "data"
    / "surface_hazards_yolo"
    / "data.yaml"
)

IMAGE_SIZE = 640 if V3_MODEL_PATH.exists() else 480
DEVICE = "cpu"


def main():

    print("\n======================================")
    print(" PATHSENSE - SURFACE MODEL EVALUATION")
    print("======================================")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Dataset configuration not found: {DATA_YAML}"
        )

    print("\nLoading trained model:", MODEL_PATH)

    model = YOLO(str(MODEL_PATH))

    print("Model loaded successfully.")
    print("Classes:", model.names)

    print("\nEvaluating on reserved TEST dataset...")

    results = model.val(
        data=str(DATA_YAML),
        split="test",
        imgsz=IMAGE_SIZE,
        batch=8,
        device=DEVICE,
        workers=0,
        plots=True,
        verbose=True,
        project=str(BASE_DIR / "runs" / "detect" / "evaluation"),
        name="surface_test_results"
    )

    print("\n======================================")
    print(" SURFACE MODEL EVALUATION RESULTS")
    print("======================================")

    print(f"Precision: {results.box.mp:.4f}")
    print(f"Recall:    {results.box.mr:.4f}")
    print(f"mAP50:     {results.box.map50:.4f}")
    print(f"mAP50-95:  {results.box.map:.4f}")

    print("\nPer-class mAP50:")

    for class_id, map50 in zip(
        results.box.ap_class_index,
        results.box.ap50
    ):
        class_name = model.names[int(class_id)]
        print(f"{class_name}: {map50:.4f}")

    print("\n======================================")
    print(" EVALUATION COMPLETED")
    print("======================================")

    print("\nResults saved at:")
    print(results.save_dir)


if __name__ == "__main__":
    main()
