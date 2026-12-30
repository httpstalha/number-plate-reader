"""Image preprocessing implemented from scratch with numpy + Pillow only.

No OpenCV, no pytesseract, no heavy ML dependencies: grayscale conversion,
Otsu thresholding, morphological cleanup, connected-components labelling,
plate-region detection and character normalisation are all hand-written here
so the whole pipeline runs offline on a single laptop at a parking gate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Component:
    """One connected component: label, bounding box (x1/y1 exclusive), area."""

    label: int
    x0: int
    y0: int
    x1: int
    y1: int
    area: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def aspect(self) -> float:
        return self.width / max(1, self.height)


def to_grayscale(image) -> np.ndarray:
    """Convert a PIL image or ndarray to a uint8 grayscale array (H x W)."""
    if isinstance(image, Image.Image):
        arr = np.asarray(image.convert("RGB"), dtype=np.float64)
    else:
        arr = np.asarray(image, dtype=np.float64)
        if arr.ndim == 2:
            return np.clip(arr, 0, 255).astype(np.uint8)
        if arr.shape[2] == 4:  # drop alpha
            arr = arr[:, :, :3]
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    return np.clip(gray, 0, 255).astype(np.uint8)


def otsu_threshold(gray: np.ndarray) -> int:
    """Otsu's threshold, implemented manually from the intensity histogram.

    Returns the threshold t that maximises between-class variance; pixels
    <= t are the dark (ink) class. A uniform image returns its own value.
    """
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = gray.size
    if total == 0:
        return 127
    prob = hist / total
    omega = np.cumsum(prob)                       # class weights
    levels = np.arange(256, dtype=np.float64)
    mu = np.cumsum(prob * levels)                 # cumulative means
    mu_total = mu[-1]
    denom = omega * (1.0 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = np.where(denom > 0, (mu_total * omega - mu) ** 2 / np.maximum(denom, 1e-12), 0.0)
    if between.max() <= 0:
        return int(gray.flat[0])
    return int(np.argmax(between))


def binarize(gray: np.ndarray, threshold: int | None = None) -> np.ndarray:
    """Boolean ink mask: True where the pixel is dark (plate characters)."""
    if threshold is None:
        threshold = otsu_threshold(gray)
    ink = gray <= threshold
    # A plate is mostly light background; if "ink" covers most of the frame
    # the polarity is flipped (e.g. white text on a dark plate).
    if ink.mean() > 0.6:
        ink = ~ink
    return ink


def _shift(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(mask)
    h, w = mask.shape
    ys = slice(max(0, dy), h + min(0, dy))
    xs = slice(max(0, dx), w + min(0, dx))
    yt = slice(max(0, -dy), h - max(0, dy))
    xt = slice(max(0, -dx), w - max(0, dx))
    out[ys, xs] = mask[yt, xt]
    return out


def dilate(mask: np.ndarray) -> np.ndarray:
    """3x3 dilation of a boolean mask."""
    out = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out |= _shift(mask, dy, dx)
    return out


def erode(mask: np.ndarray) -> np.ndarray:
    """3x3 erosion of a boolean mask."""
    out = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            out &= _shift(mask, dy, dx)
    return out


def opening(mask: np.ndarray) -> np.ndarray:
    """Erode then dilate: removes isolated noise specks, keeps strokes."""
    return dilate(erode(mask))


def closing(mask: np.ndarray) -> np.ndarray:
    """Dilate then erode: fills small gaps inside strokes."""
    return erode(dilate(mask))


def connected_components(mask: np.ndarray, connectivity: int = 8) -> tuple[np.ndarray, int]:
    """Run-length union-find labelling, implemented manually.

    Each row is compressed into runs of foreground pixels; runs on adjacent
    rows that overlap (expanded by one pixel for 8-connectivity) are unioned.
    Returns (labels, count) with 0 = background and component ids 1..count.
    """
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    parent: list[int] = [0]

    def find(a: int) -> int:
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            parent[a], a = root, parent[a]
        return root

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    pad = 1 if connectivity == 8 else 0
    prev_runs: list[tuple[int, int, int]] = []  # (x0, x1 exclusive, label)
    next_label = 0
    for y in range(h):
        row = mask[y]
        if not row.any():
            prev_runs = []
            continue
        edges = np.flatnonzero(np.diff(np.concatenate(([0], row.view(np.int8), [0]))))
        runs: list[tuple[int, int, int]] = []
        pi = 0
        for x0, x1 in zip(edges[0::2].tolist(), edges[1::2].tolist()):
            while pi < len(prev_runs) and prev_runs[pi][1] + pad <= x0:
                pi += 1
            overlapping = []
            pj = pi
            while pj < len(prev_runs) and prev_runs[pj][0] - pad < x1:
                overlapping.append(prev_runs[pj][2])
                pj += 1
            if overlapping:
                label = overlapping[0]
                for other in overlapping[1:]:
                    union(label, other)
            else:
                next_label += 1
                parent.append(next_label)
                label = next_label
            labels[y, x0:x1] = label
            runs.append((x0, x1, label))
        prev_runs = runs

    if next_label == 0:
        return labels, 0
    roots = np.array([find(i) for i in range(next_label + 1)], dtype=np.int32)
    unique_roots = np.unique(roots[1:])
    remap = np.zeros(next_label + 1, dtype=np.int32)
    remap[unique_roots] = np.arange(1, len(unique_roots) + 1, dtype=np.int32)
    return remap[roots[labels]], int(len(unique_roots))


def component_boxes(labels: np.ndarray, count: int) -> list[Component]:
    """Bounding box + area for every labelled component (vectorised)."""
    if count == 0:
        return []
    flat = labels.ravel()
    ys, xs = np.nonzero(labels)
    labs = flat[flat > 0]
    area = np.bincount(labs, minlength=count + 1)
    x_min = np.full(count + 1, labels.shape[1], dtype=np.int64)
    x_max = np.full(count + 1, -1, dtype=np.int64)
    y_min = np.full(count + 1, labels.shape[0], dtype=np.int64)
    y_max = np.full(count + 1, -1, dtype=np.int64)
    np.minimum.at(x_min, labs, xs)
    np.maximum.at(x_max, labs, xs)
    np.minimum.at(y_min, labs, ys)
    np.maximum.at(y_max, labs, ys)
    return [Component(label, int(x_min[label]), int(y_min[label]),
                      int(x_max[label]) + 1, int(y_max[label]) + 1, int(area[label]))
            for label in range(1, count + 1) if area[label] > 0]


def components_of(mask: np.ndarray, connectivity: int = 8) -> list[Component]:
    labels, count = connected_components(mask, connectivity)
    return component_boxes(labels, count)


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    """Drop connected components smaller than ``min_area`` pixels (noise)."""
    if min_area <= 1:
        return mask.copy()
    labels, count = connected_components(mask)
    keep = np.zeros(count + 1, dtype=bool)
    for box in component_boxes(labels, count):
        keep[box.label] = box.area >= min_area
    return keep[labels]


def ink_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def detect_plate_region(gray: np.ndarray) -> tuple[int, int, int, int]:
    """Locate the plate as the largest bright, plate-shaped region.

    A Pakistani plate is a light rectangle with dark characters. The bright
    interior stays one connected region around the characters, so the largest
    bright component with a plate-like aspect ratio (roughly 2:1 to 6:1) is
    the plate. Falls back to the dark-ink bounding box, then the full frame.
    """
    h, w = gray.shape
    bright_level = max(170, otsu_threshold(gray))
    bright = gray > bright_level
    candidates = []
    for box in components_of(bright):
        if box.width >= 0.2 * w and box.height >= 0.12 * h and 1.8 <= box.aspect <= 6.5:
            candidates.append(box)
    if candidates:
        best = max(candidates, key=lambda b: b.width * b.height)
        pad_x, pad_y = max(2, best.width // 50), max(2, best.height // 20)
        return (max(0, best.x0 - pad_x), max(0, best.y0 - pad_y),
                min(w, best.x1 + pad_x), min(h, best.y1 + pad_y))
    bbox = ink_bbox(binarize(gray))
    if bbox is not None:
        return bbox
    return 0, 0, w, h


def normalize_char(mask: np.ndarray, size: tuple[int, int] = (24, 32)) -> np.ndarray:
    """Normalise a character ink mask to a fixed-size float array in [0, 1].

    Crops to the ink bounding box, resizes preserving aspect ratio with
    Pillow bilinear interpolation, and centres it on a blank canvas. The same
    normalisation is applied to segmented characters and to OCR templates,
    which is what makes template matching size/font-size independent.
    """
    width, height = size
    canvas = np.zeros((height, width), dtype=np.float32)
    bbox = ink_bbox(mask)
    if bbox is None:
        return canvas
    x0, y0, x1, y1 = bbox
    crop = (mask[y0:y1, x0:x1].astype(np.uint8)) * 255
    scale = min(width / crop.shape[1], height / crop.shape[0])
    new_w = max(1, round(crop.shape[1] * scale))
    new_h = max(1, round(crop.shape[0] * scale))
    resized = Image.fromarray(crop).resize((new_w, new_h), Image.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    oy, ox = (height - new_h) // 2, (width - new_w) // 2
    canvas[oy:oy + new_h, ox:ox + new_w] = arr
    return canvas
