"""Template-matching OCR for number plates — no OpenCV, no tesseract.

Pipeline: grayscale -> plate-region detection -> Otsu binarisation ->
connected-components character segmentation -> normalised template matching
(correlation + IoU) against A-Z / 0-9 templates rendered in the same font
family -> format-aware correction of classic confusions (O/0, I/1, B/8, S/5)
using the letters-block + digits-block structure of Pakistani plates.
"""

from __future__ import annotations

import string
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

from . import preprocess as pp
from .generator import find_font
from .parsing import correct_for_format, parse_plate

CHARSET = string.ascii_uppercase + string.digits
LETTERS = string.ascii_uppercase
DIGITS = string.digits
CHAR_SIZE = (24, 32)


@dataclass(frozen=True)
class CharCandidate:
    char: str
    score: float


@dataclass(frozen=True)
class CharResult:
    char: str
    confidence: float
    bbox: tuple[int, int, int, int]
    top_k: tuple[CharCandidate, ...] = ()


@dataclass(frozen=True)
class PlateRead:
    text: str                       # corrected, formatted e.g. LEA-1234
    raw_text: str                   # best unconstrained OCR guess, no hyphen
    confidence: float               # mean per-character confidence 0..1
    characters: tuple[CharResult, ...] = ()
    plate_bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    valid_format: bool = False
    city: str | None = None

    def roman_urdu_summary(self) -> str:
        return parse_plate(self.text).roman_urdu_summary()


def _render_template(char: str, bold: bool = True) -> np.ndarray:
    img = Image.new("L", (80, 100), 255)
    draw = ImageDraw.Draw(img)
    font = find_font(72, bold=bold)
    box = draw.textbbox((0, 0), char, font=font)
    draw.text(((80 - (box[2] - box[0])) // 2 - box[0],
               (100 - (box[3] - box[1])) // 2 - box[1]), char, font=font, fill=0)
    return pp.normalize_char(np.asarray(img) < 128, CHAR_SIZE)


@lru_cache(maxsize=1)
def build_templates() -> dict[str, tuple[np.ndarray, ...]]:
    """Normalised A-Z / 0-9 templates (bold + regular) in the plate font family."""
    return {char: (_render_template(char, bold=True),
                   _render_template(char, bold=False)) for char in CHARSET}


def match_score(normalized: np.ndarray, template: np.ndarray) -> float:
    """Combined IoU + correlation similarity in [0, 1]."""
    a, b = normalized.ravel().astype(np.float64), template.ravel().astype(np.float64)
    a_bin, b_bin = a > 0.5, b > 0.5
    union = np.logical_or(a_bin, b_bin).sum()
    iou = float(np.logical_and(a_bin, b_bin).sum() / union) if union else 0.0
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    corr = float(np.dot(a, b) / denom) if denom else 0.0
    return round(0.6 * iou + 0.4 * corr, 6)


def match_character(mask: np.ndarray, top_k: int = 5,
                    allowed: str = CHARSET) -> tuple[CharCandidate, ...]:
    """Rank template characters against one segmented character mask."""
    normalized = pp.normalize_char(mask, CHAR_SIZE)
    templates = build_templates()
    scored = [CharCandidate(char, max(match_score(normalized, t) for t in templates[char]))
              for char in allowed]
    scored.sort(key=lambda c: c.score, reverse=True)
    return tuple(scored[:top_k])


def segment_characters(ink: np.ndarray) -> tuple[list[pp.Component], int | None]:
    """Segment character components from a plate-crop ink mask.

    Returns (character boxes sorted left-to-right, hyphen split index or
    None). Border-touching frame components, screw dots and noise specks are
    filtered by size; the hyphen is recognised by its flat shape and used to
    locate the letters/digits split.
    """
    h, w = ink.shape
    cleaned = pp.remove_small_components(ink, min_area=max(6, int(0.0004 * h * w)))
    boxes = pp.components_of(cleaned)
    chars: list[pp.Component] = []
    hyphen: pp.Component | None = None
    for box in boxes:
        touches_edge = box.x0 <= 1 or box.y0 <= 1 or box.x1 >= w - 1 or box.y1 >= h - 1
        if touches_edge and (box.width > 0.6 * w or box.height > 0.6 * h):
            continue  # plate border frame
        if box.height < 0.16 * h and box.width > 1.6 * box.height and box.width > 0.02 * w:
            if hyphen is None or box.area > hyphen.area:
                hyphen = box
            continue
        if box.height < 0.30 * h or box.height > 0.98 * h:
            continue  # screw dots / specks / frame fragments
        if box.width < 2 or box.width > 0.30 * w:
            continue
        if box.area < 0.08 * box.width * box.height:
            continue  # too sparse to be a character stroke
        chars.append(box)
    chars = _merge_overlapping(chars)
    chars.sort(key=lambda b: b.x0)
    split = None
    if hyphen is not None:
        hyphen_cx = (hyphen.x0 + hyphen.x1) / 2
        split = sum(1 for b in chars if (b.x0 + b.x1) / 2 < hyphen_cx)
        if split == 0 or split >= len(chars):
            split = None
    return chars, split


def _merge_overlapping(boxes: list[pp.Component]) -> list[pp.Component]:
    """Merge boxes that overlap heavily in x (a character split in two)."""
    merged = True
    boxes = list(boxes)
    while merged:
        merged = False
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                overlap = min(a.x1, b.x1) - max(a.x0, b.x0)
                if overlap > 0.5 * min(a.width, b.width):
                    boxes[i] = pp.Component(a.label, min(a.x0, b.x0), min(a.y0, b.y0),
                                            max(a.x1, b.x1), max(a.y1, b.y1),
                                            a.area + b.area)
                    del boxes[j]
                    merged = True
                    break
            if merged:
                break
    return boxes


def _candidate_splits(length: int, hyphen_split: int | None) -> list[int]:
    if hyphen_split is not None:
        return [hyphen_split]
    return {5: [2], 6: [3, 2], 7: [3], 8: [3, 4]}.get(length, [max(1, length - 4)])


def read_plate(image) -> PlateRead:
    """Read a plate from a PIL image / ndarray / image file path."""
    if isinstance(image, (str, bytes)):
        image = Image.open(image)
    gray = pp.to_grayscale(image)
    x0, y0, x1, y1 = pp.detect_plate_region(gray)
    crop = gray[y0:y1, x0:x1]
    ink = pp.binarize(crop)
    # No morphological closing here: dilation merges neighbouring characters
    # and the hyphen into one component. Noise specks are dropped by size
    # filtering inside segmentation instead.
    boxes, hyphen_split = segment_characters(ink)

    results: list[CharResult] = []
    all_candidates: list[tuple[CharCandidate, ...]] = []
    for box in boxes:
        char_mask = ink[box.y0:box.y1, box.x0:box.x1]
        candidates = match_character(char_mask, top_k=len(CHARSET))
        all_candidates.append(candidates)
        best = candidates[0]
        results.append(CharResult(
            char=best.char, confidence=best.score,
            bbox=(box.x0 + x0, box.y0 + y0, box.x1 + x0, box.y1 + y0),
            top_k=candidates[:5],
        ))
    raw_text = "".join(r.char for r in results)
    if not results:
        return PlateRead(text="", raw_text="", confidence=0.0,
                         plate_bbox=(x0, y0, x1, y1))

    # Format-aware choice: pick the letters/digits split whose best
    # class-restricted candidates score highest overall. This is what turns
    # a digit-block "B" into "8" and a letters-block "0" into "O".
    best_text, best_score, best_split = raw_text, -1.0, None
    for split in _candidate_splits(len(results), hyphen_split):
        chars, total = [], 0.0
        for i, candidates in enumerate(all_candidates):
            allowed = LETTERS if i < split else DIGITS
            pick = next(c for c in candidates if c.char in allowed)
            chars.append(pick.char)
            total += pick.score
        if total > best_score:
            best_score, best_text, best_split = total, "".join(chars), split
    if best_split is not None and 0 < best_split < len(best_text):
        corrected = f"{best_text[:best_split]}-{best_text[best_split:]}"
    else:
        corrected = correct_for_format(best_text)
    parsed = parse_plate(corrected)
    confidence = round(sum(r.confidence for r in results) / len(results), 4)
    return PlateRead(
        text=corrected, raw_text=raw_text, confidence=confidence,
        characters=tuple(results), plate_bbox=(x0, y0, x1, y1),
        valid_format=parsed.valid, city=parsed.city,
    )
