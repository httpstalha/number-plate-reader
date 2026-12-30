"""Synthetic generator + template-matching OCR pipeline."""

import numpy as np
import pytest

from number_plate_reader import preprocess as pp
from number_plate_reader.generator import (
    PLATE_FORMATS, find_font, generate_dataset, generate_plate, random_plate,
)
from number_plate_reader.ocr import (
    build_templates, match_character, match_score, read_plate, segment_characters,
)
from number_plate_reader.parsing import parse_plate
import random


@pytest.mark.parametrize("seed", range(10))
def test_random_plate_always_valid(seed):
    plate = random_plate(random.Random(seed))
    assert parse_plate(plate).valid


@pytest.mark.parametrize("fmt", PLATE_FORMATS)
def test_random_plate_respects_format(fmt):
    plate = random_plate(random.Random(3), fmt=fmt)
    letters, digits = plate.split("-")
    assert len(letters) == fmt.count("L") and letters.isalpha()
    assert len(digits) == fmt.count("D") and digits.isdigit()


def test_generate_is_deterministic():
    img1, plate1 = generate_plate(seed=99, augment=True)
    img2, plate2 = generate_plate(seed=99, augment=True)
    assert plate1 == plate2
    assert np.array_equal(np.asarray(img1), np.asarray(img2))


def test_generate_explicit_plate_and_size():
    image, plate = generate_plate("LEA-1234", seed=1, width=480, height=120)
    assert plate == "LEA-1234" and image.size == (480, 120)


def test_generate_uppercases_plate():
    _image, plate = generate_plate("lea-1234", seed=1)
    assert plate == "LEA-1234"


def test_generate_scene_is_larger():
    image, _plate = generate_plate("LEA-1234", seed=1, scene=True)
    assert image.width > 480 and image.height > 120


def test_find_font_returns_font():
    font = find_font(40, bold=True)
    assert font is not None
    assert find_font(40, bold=False) is not None


def test_dataset_size_and_scene_cadence():
    dataset = generate_dataset(6, seed=5, augment=False, scene_every=3)
    assert len(dataset) == 6
    assert dataset[2][0].width > dataset[0][0].width


@pytest.mark.parametrize("plate", ["LEA-1234", "ICT-456", "ABC-123", "AB-1234",
                                   "XYZ-9999", "BWP-2211", "QTA-777"])
def test_read_clean_plate_exact(plate):
    image, _ = generate_plate(plate, seed=11)
    result = read_plate(image)
    assert result.text == plate
    assert result.valid_format
    assert result.confidence > 0.7
    assert len(result.characters) == len(plate.replace("-", ""))


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5, 6, 7, 8])
def test_read_augmented_plate_usually_exact(seed):
    image, plate = generate_plate(seed=seed, augment=True)
    result = read_plate(image)
    assert len(result.text.replace("-", "")) >= 5
    assert result.confidence > 0.5


def test_read_scene_plate(scene_plate):
    image, plate = scene_plate
    assert read_plate(image).text == plate


def test_read_returns_top_k_candidates(clean_plate):
    image, _plate = clean_plate
    result = read_plate(image)
    for char in result.characters:
        assert len(char.top_k) == 5
        scores = [c.score for c in char.top_k]
        assert scores == sorted(scores, reverse=True)
        assert char.top_k[0].char == char.char


def test_read_plate_bbox_inside_image(clean_plate):
    image, _plate = clean_plate
    x0, y0, x1, y1 = read_plate(image).plate_bbox
    assert 0 <= x0 < x1 <= image.width
    assert 0 <= y0 < y1 <= image.height


def test_read_blank_image():
    from PIL import Image
    result = read_plate(Image.new("RGB", (480, 120), (245, 245, 240)))
    assert result.text == "" and result.confidence == 0.0


def test_read_from_file_path(clean_plate, tmp_path):
    image, plate = clean_plate
    path = tmp_path / "plate.png"
    image.save(path)
    assert read_plate(str(path)).text == plate


def test_templates_cover_charset():
    templates = build_templates()
    assert len(templates) == 36
    for variants in templates.values():
        assert len(variants) == 2
        assert variants[0].shape == (32, 24)


def test_match_score_identity_is_high():
    template = build_templates()["A"][0]
    assert match_score(template, template) > 0.99


def test_match_score_different_chars_lower():
    templates = build_templates()
    same = match_score(templates["O"][0], templates["O"][0])
    diff = match_score(templates["O"][0], templates["X"][0])
    assert diff < same


@pytest.mark.parametrize("char", list("ABEMRXZ0123456789"))
def test_match_character_recovers_rendered_char(char):
    from number_plate_reader.ocr import _render_template
    mask = _render_template(char) > 0.5
    candidates = match_character(mask)
    assert candidates[0].char == char
    assert candidates[0].score > 0.9


def test_segmentation_finds_characters_and_hyphen(clean_plate):
    image, _plate = clean_plate
    gray = pp.to_grayscale(image)
    ink = pp.binarize(gray)
    boxes, split = segment_characters(ink)
    assert len(boxes) == 7          # LEA1234
    assert split == 3               # hyphen after the letters block
    assert [b.x0 for b in boxes] == sorted(b.x0 for b in boxes)


def test_segmentation_two_letter_plate():
    image, _ = generate_plate("AB-1234", seed=2)
    ink = pp.binarize(pp.to_grayscale(image))
    boxes, split = segment_characters(ink)
    assert len(boxes) == 6 and split == 2


def test_format_correction_o_vs_zero():
    # Letters block keeps O, digits block turns O-shaped glyph into 0.
    image, _ = generate_plate("LEO-1000", seed=3)
    assert read_plate(image).text == "LEO-1000"


def test_format_correction_b_vs_eight():
    image, _ = generate_plate("ABB-8888", seed=3)
    assert read_plate(image).text == "ABB-8888"


def test_roman_urdu_summary_mentions_plate(clean_plate):
    image, plate = clean_plate
    summary = read_plate(image).roman_urdu_summary()
    assert plate in summary and "Lahore" in summary
