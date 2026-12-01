"""Split large photos into overlapping tiles and merge the per-tile detections.

Photogrammetry stills are ~6000x4000 px but the detector runs at ~640 px. Shrinking
the whole frame would turn a bear into a handful of pixels, so instead we run the
detector on native-resolution crops and stitch the boxes back into full-image coords.

Overlap should exceed the largest object's size in pixels, so every bear lies whole
inside at least one tile. The bear that straddles a seam also shows up as a clipped
box in the neighbouring tile; merge_boxes() folds those fragments into one box.
"""
import numpy as np


def tile_starts(length: int, tile: int, overlap: int) -> list[int]:
    """Offsets along one axis so `tile`-px windows cover [0, length), neighbours
    sharing at least `overlap` px. The last window sits flush with the edge."""
    if length <= tile:
        return [0]
    stride = tile - overlap
    if stride <= 0:
        raise ValueError(f"overlap ({overlap}) must be smaller than tile ({tile})")
    starts = list(range(0, length - tile, stride))
    starts.append(length - tile)
    return starts


def tile_grid(width: int, height: int, tile: int, overlap: int) -> list[tuple[int, int]]:
    """(x, y) top-left corners of every tile, row-major."""
    return [(x, y)
            for y in tile_starts(height, tile, overlap)
            for x in tile_starts(width, tile, overlap)]


def _intersection_over_smaller(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """For xyxy `box` vs each row of `others`: intersection area / smaller area.

    Plain IoU fails for seam fragments: a box clipped to 30% of a bear has low IoU
    with the full box but is almost entirely *inside* it, which this catches.
    """
    ix1 = np.maximum(box[0], others[:, 0])
    iy1 = np.maximum(box[1], others[:, 1])
    ix2 = np.minimum(box[2], others[:, 2])
    iy2 = np.minimum(box[3], others[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    other_areas = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return inter / np.maximum(np.minimum(area, other_areas), 1e-9)


def merge_boxes(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray,
                match_threshold: float = 0.6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Greedy non-max *merging*: highest score first, each kept box absorbs
    same-class boxes that overlap it by >= match_threshold (intersection over the
    smaller box) and grows to their union. Unlike NMS this keeps the full extent
    when a clipped fragment happens to outscore the whole bear.

    boxes: (N, 4) xyxy in full-image pixels. Returns (boxes, scores, classes).
    """
    if len(boxes) == 0:
        return boxes.reshape(0, 4), scores, classes
    order = np.argsort(-scores, kind="stable")
    boxes = boxes[order].astype(np.float64)
    scores, classes = scores[order], classes[order]

    alive = np.ones(len(boxes), dtype=bool)
    keep = []
    for i in range(len(boxes)):
        if not alive[i]:
            continue
        alive[i] = False
        # Repeat until stable: a bear larger than the tile overlap comes back as
        # several fragments, and some only match once the box has grown.
        while True:
            candidates = np.flatnonzero(alive & (classes == classes[i]))
            if not candidates.size:
                break
            absorbed = candidates[_intersection_over_smaller(boxes[i], boxes[candidates]) >= match_threshold]
            if not absorbed.size:
                break
            boxes[i, :2] = np.minimum(boxes[i, :2], boxes[absorbed, :2].min(axis=0))
            boxes[i, 2:] = np.maximum(boxes[i, 2:], boxes[absorbed, 2:].max(axis=0))
            alive[absorbed] = False
        keep.append(i)
    return boxes[keep], scores[keep], classes[keep]
