# Tree and lighting pole dataset

This dataset is the input for `train_scene_objects.py`. `prepare_scene_objects_dataset.py`
converts the public StreetScouting COCO annotations into this YOLO format. The
resulting classes are `tree` and `lighting pole`.

Use this layout:

```text
scene_objects_yolo/
  data.yaml
  images/
    train/
    val/
    test/       # optional for training; needed for held-out evaluation
  labels/
    train/
    val/
    test/
```

For every image, add a same-named `.txt` label file. Each line is a YOLO box:
`class_id x_center y_center width height`, with coordinates normalized to 0–1.
Class IDs are fixed by `data.yaml`: `0 tree`, `1 lighting pole`. The source
StreetScouting dataset contains 763 annotated street images from Thessaloniki,
Greece, with 1,922 tree boxes and 716 lighting-pole boxes. It is released under
CC BY 4.0 and requests attribution to the GRUBLES Project Consortium. This
geographic/domain limitation means local street examples should be added for
reliable use in other regions.

Place the downloaded `annotated_dataset.zip` in this directory, then convert
and train from the project root:

```powershell
.\.venv\Scripts\python.exe prepare_scene_objects_dataset.py
.\.venv\Scripts\python.exe train_scene_objects.py
```

The resulting weights are written under
`runs/detect/scene_objects/yolov8n_scene_objects/weights/best.pt`.
