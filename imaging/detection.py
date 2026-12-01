import cv2
import numpy as np

from tiling import merge_boxes, tile_grid

# Tiled YOLO detection used by detect_images.py.
TARGET_CLASSES = ["bear"]
CONFIDENCE = 0.35
TILE_SIZE = 640
TILE_OVERLAP = 128     # px; keep above the largest object's size in px (~100 px for a bear at 100 m)
BATCH_SIZE = 8         # tiles per inference call; keep <= the TensorRT export batch
IOU = 0.5              # per-tile NMS; set explicitly because Ultralytics' default changed (0.7 -> 0.5)
MERGE_THRESHOLD = 0.6


# Ready-made groups for detect_images.py --classes. Names are COCO's (what yolo11n.pt knows).
CLASS_GROUPS = {
    "animals": ["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"],
    "people": ["person"],
    "vehicles": ["bicycle", "car", "motorcycle", "bus", "truck", "boat", "airplane", "train"],
}


def parse_classes(text):
    """'bear' / 'bear,dog' / 'animals,person' / 'all' -> list of class names (None = all)."""
    if text.strip().lower() == "all":
        return None
    names = []
    for part in text.split(","):
        part = part.strip()
        names += CLASS_GROUPS.get(part.lower(), [part])
    return list(dict.fromkeys(n for n in names if n))     # drop repeats, keep order


def class_ids_for(model, class_names):
    if class_names is None:     # all classes
        return None
    missing = [c for c in class_names if c not in model.names.values()]
    if missing:
        raise ValueError(f"model has no class(es) {missing}; it knows: "
                         f"{', '.join(sorted(model.names.values()))}")
    return [i for i, name in model.names.items() if name in class_names]


def detect(model, class_ids, image, conf=CONFIDENCE, gpu_preprocess=False):
    return merge_boxes(*detect_tiles(model, class_ids, image, conf, gpu_preprocess),
                       MERGE_THRESHOLD)


def detect_tiles(model, class_ids, image, conf=CONFIDENCE, gpu_preprocess=False):
    # Per-tile boxes in full-photo coords, before merging across seams. Evaluation runs
    # this once at a low conf, then filters + merges per threshold to match detect() exactly.
    # model is either an Ultralytics YOLO model or a TensorRTDetector (trt_detector.py), which
    # does everything on the GPU and skips model.predict().
    # gpu_preprocess=True (YOLO model only): tiles are prepared by the CUDA kernel in
    # gpu_preprocess.py (needs CuPy and a CUDA GPU) instead of by Ultralytics on the CPU.
    h, w = image.shape[:2]
    origins = tile_grid(w, h, TILE_SIZE, TILE_OVERLAP)
    if hasattr(model, "detect_tiles"):     # TensorRTDetector
        return model.detect_tiles(image, origins, class_ids, conf, IOU, BATCH_SIZE)
    if gpu_preprocess:
        import torch
        from gpu_preprocess import preprocess_tiles, upload
        image_gpu = upload(image)    # whole photo to the GPU once, not once per tile
    boxes, scores, classes = [], [], []
    for start in range(0, len(origins), BATCH_SIZE):
        chunk = origins[start:start + BATCH_SIZE]
        if gpu_preprocess:
            # (n, 3, 640, 640) float16 on the GPU, handed to torch without a copy.
            # Ultralytics sees a ready-made tensor and skips its own preprocessing.
            batch = torch.from_dlpack(preprocess_tiles(image_gpu, chunk, TILE_SIZE))
        else:
            batch = [image[y:y + TILE_SIZE, x:x + TILE_SIZE] for x, y in chunk]
        results = model.predict(batch, imgsz=TILE_SIZE, conf=conf, iou=IOU,
                                classes=class_ids, verbose=False)
        for (x, y), r in zip(chunk, results):
            if len(r.boxes):
                # tile coords -> full-photo coords
                boxes.append(r.boxes.xyxy.cpu().numpy() + np.array([x, y, x, y]))
                scores.append(r.boxes.conf.cpu().numpy())
                classes.append(r.boxes.cls.cpu().numpy().astype(int))
    if not boxes:
        return np.empty((0, 4)), np.empty(0), np.empty(0, int)
    return np.concatenate(boxes), np.concatenate(scores), np.concatenate(classes)


def annotate(image, boxes, scores, classes, names, max_width=1600, truth=None):
    # max_width=None keeps full resolution, for zooming in on small objects.
    # Shrink first, then draw, so boxes and labels stay readable at the output size.
    # truth: optional hand-labelled boxes, drawn in green under the red detections.
    img = image.copy()
    scale = 1.0
    if max_width and img.shape[1] > max_width:
        scale = max_width / img.shape[1]
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        boxes = boxes * scale
    thickness = max(2, img.shape[1] // 1500)
    if truth is not None:
        for x1, y1, x2, y2 in (truth * scale).astype(int):
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), thickness)
    for (x1, y1, x2, y2), s, c in zip(boxes.astype(int), scores, classes):
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), thickness)
        cv2.putText(img, f"{names[int(c)]} {s:.2f}", (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, thickness / 2, (0, 0, 255), max(1, thickness // 2))
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
