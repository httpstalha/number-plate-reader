"""Synthetic Pakistani number-plate image generator (Pillow only).

No real photos and no external data: plates are rendered from text with a
system sans-serif font, then optionally degraded with seeded noise, small
rotation, blur, brightness/contrast shifts and background clutter so the OCR
pipeline can be evaluated honestly on synthetic images. Everything is
deterministic for a given seed.
"""

from __future__ import annotations

import random
import string
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

# Common sans-serif locations across Linux / Windows / macOS. The first file
# that exists wins; Pillow's bundled bitmap font is the last resort.
_FONT_CANDIDATES = {
    True: [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
    False: [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ],
}

PLATE_FORMATS = ("LLL-DDDD", "LL-DDDD", "LLL-DDD", "LL-DDD")


def find_font(size: int, bold: bool = True):
    """Load a sans-serif font at ``size`` px, falling back gracefully."""
    for path in _FONT_CANDIDATES[bold]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def random_plate(rng: random.Random, fmt: str | None = None) -> str:
    """A random plate string in one of the supported formats, e.g. LEA-1234."""
    fmt = fmt or rng.choice(PLATE_FORMATS)
    out = []
    for token in fmt:
        if token == "L":
            out.append(rng.choice(string.ascii_uppercase))
        elif token == "D":
            out.append(rng.choice(string.digits))
        else:
            out.append(token)
    return "".join(out)


def _fit_font(draw: ImageDraw.ImageDraw, text: str, max_w: int, max_h: int, bold: bool):
    size = max_h
    while size > 10:
        font = find_font(size, bold=bold)
        box = draw.textbbox((0, 0), text, font=font)
        if box[2] - box[0] <= max_w and box[3] - box[1] <= max_h:
            return font, box
        size -= 4
    font = find_font(10, bold=bold)
    return font, draw.textbbox((0, 0), text, font=font)


def render_plate(plate: str, width: int = 480, height: int = 120, bold: bool = True) -> Image.Image:
    """Render a clean plate: white background, black border, centred text."""
    img = Image.new("RGB", (width, height), (245, 245, 240))
    draw = ImageDraw.Draw(img)
    border = max(4, height // 20)
    draw.rectangle([border // 2, border // 2, width - border // 2 - 1, height - border // 2 - 1],
                   outline=(15, 15, 15), width=border)
    font, box = _fit_font(draw, plate, int(width * 0.84), int(height * 0.62), bold)
    # Draw character by character with tracking, like embossed plate lettering:
    # guarantees a clear gap between neighbours (and around the hyphen).
    spacing = max(4, height // 18)
    widths = []
    for ch in plate:
        cb = draw.textbbox((0, 0), ch, font=font)
        widths.append((cb, cb[2] - cb[0]))
    total_w = sum(w for _cb, w in widths) + spacing * (len(plate) - 1)
    x = (width - total_w) // 2
    y = (height - (box[3] - box[1])) // 2 - box[1]
    for ch, (cb, w) in zip(plate, widths):
        draw.text((x - cb[0], y), ch, font=font, fill=(10, 10, 10))
        x += w + spacing
    # Two small screw dots, like a real mounted plate.
    r = max(3, height // 30)
    for cx in (border + r + 4, width - border - r - 5):
        draw.ellipse([cx - r, height // 2 - r, cx + r, height // 2 + r], fill=(60, 60, 60))
    return img


def _add_clutter_scene(plate_img: Image.Image, rng: random.Random,
                       scene_size: tuple[int, int] = (900, 540)) -> Image.Image:
    """Paste the plate onto a grey, cluttered background (gate-camera view)."""
    w, h = scene_size
    base = rng.randint(95, 140)
    scene = Image.new("RGB", (w, h), (base, base, base + rng.randint(-8, 8)))
    draw = ImageDraw.Draw(scene)
    for _ in range(rng.randint(8, 16)):  # background rectangles / signs / shadows
        x0, y0 = rng.randint(0, w - 60), rng.randint(0, h - 40)
        x1, y1 = x0 + rng.randint(30, 220), y0 + rng.randint(15, 120)
        tone = rng.randint(60, 165)
        draw.rectangle([x0, y0, x1, y1], fill=(tone, tone, tone))
    for _ in range(rng.randint(4, 10)):  # road markings / edges
        tone = rng.randint(50, 160)
        draw.line([rng.randint(0, w), rng.randint(0, h), rng.randint(0, w), rng.randint(0, h)],
                  fill=(tone, tone, tone), width=rng.randint(2, 6))
    px = rng.randint(40, max(41, w - plate_img.width - 40))
    py = rng.randint(40, max(41, h - plate_img.height - 40))
    scene.paste(plate_img, (px, py))
    return scene


def generate_plate(plate: str | None = None, seed: int = 0, augment: bool = False,
                   scene: bool = False, width: int = 480, height: int = 120,
                   noise: float | None = None, rotation: float | None = None,
                   blur: float | None = None, brightness: float | None = None,
                   contrast: float | None = None, bold: bool | None = None,
                   ) -> tuple[Image.Image, str]:
    """Generate one synthetic plate image; returns (image, plate_text).

    Deterministic for a given seed. With ``augment=True`` mild random
    degradations are sampled from the seed (noise, rotation, blur,
    brightness/contrast, font weight); explicit keyword values always win.
    With ``scene=True`` the plate is pasted onto a cluttered background.
    """
    rng = random.Random(seed)
    if plate is None:
        plate = random_plate(rng)
    plate = plate.upper()

    if bold is None:
        bold = rng.random() < 0.8 if augment else True
    img = render_plate(plate, width=width, height=height, bold=bold)

    if rotation is None:
        rotation = rng.uniform(-3.0, 3.0) if augment else 0.0
    if rotation:
        img = img.rotate(rotation, resample=Image.BILINEAR, expand=False,
                         fillcolor=(245, 245, 240))
    if scene:
        img = _add_clutter_scene(img, rng)
    if brightness is None:
        brightness = rng.uniform(0.85, 1.08) if augment else 1.0
    if brightness != 1.0:
        img = ImageEnhance.Brightness(img).enhance(brightness)
    if contrast is None:
        contrast = rng.uniform(0.8, 1.15) if augment else 1.0
    if contrast != 1.0:
        img = ImageEnhance.Contrast(img).enhance(contrast)
    if blur is None:
        blur = rng.uniform(0.0, 1.2) if augment else 0.0
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    if noise is None:
        noise = rng.uniform(0.0, 0.02) if augment else 0.0
    if noise:
        arr = np.asarray(img).astype(np.int16)
        np_rng = np.random.default_rng(seed)
        salt = np_rng.random(arr.shape[:2]) < noise / 2
        pepper = np_rng.random(arr.shape[:2]) < noise / 2
        arr[salt] = 255
        arr[pepper] = 0
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return img, plate


def generate_dataset(count: int, seed: int = 0, augment: bool = True,
                     scene_every: int = 0) -> list[tuple[Image.Image, str]]:
    """A seeded synthetic set of (image, plate_text) pairs for evaluation.

    ``scene_every=N`` puts every Nth plate on a cluttered background.
    """
    dataset = []
    for i in range(count):
        scene = bool(scene_every) and (i + 1) % scene_every == 0
        dataset.append(generate_plate(seed=seed + i, augment=augment, scene=scene))
    return dataset
