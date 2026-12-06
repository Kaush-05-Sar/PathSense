
from ultralytics import YOLO
from pathlib import Path

# -----------------------------------------
# CONFIGURATION
# -----------------------------------------

DATA_YAML = "data/stair_yolo/data.yaml"
BASE_MODEL = "yolov8n.pt"

EPOCHS = 30
IMAGE_SIZE = 320
BATCH_SIZE = 4

# -----------------------------------------
# CHECK DATASET
# -----------------------------------------

if not Path(DATA_YAML).exists():
    raise FileNotFoundError(
        f"Dataset configuration not found: {DATA_YAML}"
    )

# -----------------------------------------
# LOAD PRETRAINED MODEL
# -----------------------------------------

print("\nLoading pretrained YOLOv8n model...")

model = YOLO(BASE_MODEL)

print("Model loaded successfully.")

# -----------------------------------------
# TRAIN
# -----------------------------------------

print("\nStarting stair detection training...")

results = model.train(
    data=DATA_YAML,

    epochs=EPOCHS,
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,

    device="cpu",
    workers=0,

    pretrained=True,
    patience=8,

    project="runs/stair",
    name="yolov8n_stairs",

    exist_ok=True,
    plots=False,
    cache=False,
    verbose=True
)

# -----------------------------------------
# TRAINING COMPLETE
# -----------------------------------------

print("\n================================")
print("STAIR MODEL TRAINING COMPLETED")
print("================================")

print(
    "Best model:",
    Path("runs/stair/yolov8n_stairs/weights/best.pt")
)

print("================================")
