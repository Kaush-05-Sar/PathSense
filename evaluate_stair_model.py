
from ultralytics import YOLO
from pathlib import Path

MODEL_PATH = Path(
    "runs/detect/runs/stair/yolov8n_stairs/weights/best.pt"
)

DATA_YAML = "data/stair_yolo/data.yaml"

# Check model file
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model checkpoint not found: {MODEL_PATH.resolve()}"
    )

print("\nLoading trained stair model...")

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully.")
print("Classes:", model.names)

print("\nEvaluating on validation dataset...")

results = model.val(
    data=DATA_YAML,
    split="val",
    imgsz=320,
    batch=4,
    device="cpu",
    workers=0,
    plots=True
)

print("\n========== STAIR MODEL EVALUATION ==========")

print(f"Precision: {results.box.mp:.4f}")
print(f"Recall: {results.box.mr:.4f}")
print(f"mAP50: {results.box.map50:.4f}")
print(f"mAP50-95: {results.box.map:.4f}")

print("\nPer-class mAP50:")

for class_id, value in enumerate(results.box.maps):
    print(f"{model.names[class_id]}: {value:.4f}")

print("\nEvaluation completed.")
print("============================================")
