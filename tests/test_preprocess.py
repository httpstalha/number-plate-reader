"""Preprocessing: grayscale, Otsu, morphology, connected components."""

import numpy as np
import pytest
from PIL import Image

from number_plate_reader import preprocess as pp


def test_grayscale_of_rgb_image():
    img = Image.new("RGB", (4, 3), (255, 0, 0))
    gray = pp.to_grayscale(img)
    assert gray.shape == (3, 4)
    assert gray.dtype == np.uint8
    assert int(gray[0, 0]) == pytest.approx(76, abs=1)  # 0.299 * 255


def test_grayscale_passthrough_2d():
    arr = np.array([[0, 128], [200, 255]], dtype=np.uint8)
    assert np.array_equal(pp.to_grayscale(arr), arr)


def test_grayscale_drops_alpha():
    arr = np.zeros((2, 2, 4), dtype=np.uint8)
    arr[:, :, 3] = 128
    assert pp.to_grayscale(arr).shape == (2, 2)


def test_otsu_separates_bimodal():
    gray = np.concatenate([np.full(500, 20, np.uint8), np.full(500, 230, np.uint8)])
    gray = gray.reshape(25, 40)
    threshold = pp.otsu_threshold(gray)
    assert 20 <= threshold < 230


def test_otsu_uniform_image():
    gray = np.full((5, 5), 100, np.uint8)
    assert pp.otsu_threshold(gray) == 100


@pytest.mark.parametrize("dark,light", [(0, 255), (30, 200), (80, 160)])
def test_otsu_various_levels(dark, light):
    gray = np.array([[dark] * 10 + [light] * 10] * 10, dtype=np.uint8)
    assert dark <= pp.otsu_threshold(gray) < light


def test_binarize_dark_text_on_light():
    gray = np.full((10, 10), 240, np.uint8)
    gray[2:5, 2:5] = 10
    ink = pp.binarize(gray)
    assert ink[3, 3] and not ink[0, 0]
    assert ink.sum() == 9


def test_binarize_flips_inverted_polarity():
    gray = np.full((10, 10), 10, np.uint8)   # dark plate
    gray[2:5, 2:5] = 240                    # light characters
    ink = pp.binarize(gray)
    assert ink[3, 3] and not ink[0, 0]


def test_binarize_explicit_threshold():
    gray = np.array([[50, 150]], dtype=np.uint8)
    assert pp.binarize(gray, threshold=100).tolist() == [[True, False]]


def test_dilate_grows_single_pixel():
    mask = np.zeros((5, 5), bool)
    mask[2, 2] = True
    assert pp.dilate(mask).sum() == 9


def test_erode_shrinks_block():
    mask = np.zeros((7, 7), bool)
    mask[1:6, 1:6] = True
    eroded = pp.erode(mask)
    assert eroded.sum() == 9
    assert eroded[3, 3] and not eroded[1, 1]


def test_opening_removes_speck_keeps_block():
    mask = np.zeros((12, 12), bool)
    mask[2:9, 2:9] = True
    mask[11, 11] = True
    opened = pp.opening(mask)
    assert not opened[11, 11]
    assert opened[5, 5]


def test_closing_fills_hole():
    mask = np.ones((7, 7), bool)
    mask[3, 3] = False
    assert pp.closing(mask)[3, 3]


def test_connected_components_counts_blobs():
    mask = np.zeros((10, 20), bool)
    mask[1:4, 1:4] = True
    mask[6:9, 15:18] = True
    labels, count = pp.connected_components(mask)
    assert count == 2
    assert labels[0, 0] == 0


def test_connected_components_diagonal_8_vs_4():
    mask = np.zeros((3, 3), bool)
    mask[0, 0] = mask[1, 1] = mask[2, 2] = True
    assert pp.connected_components(mask, connectivity=8)[1] == 1
    assert pp.connected_components(mask, connectivity=4)[1] == 3


def test_connected_components_empty():
    labels, count = pp.connected_components(np.zeros((4, 4), bool))
    assert count == 0 and labels.max() == 0


def test_connected_components_bad_connectivity():
    with pytest.raises(ValueError):
        pp.connected_components(np.zeros((2, 2), bool), connectivity=6)


def test_component_boxes_geometry():
    mask = np.zeros((10, 10), bool)
    mask[2:5, 3:7] = True
    (box,) = pp.components_of(mask)
    assert (box.x0, box.y0, box.x1, box.y1) == (3, 2, 7, 5)
    assert box.width == 4 and box.height == 3 and box.area == 12
    assert box.aspect == pytest.approx(4 / 3)


def test_remove_small_components():
    mask = np.zeros((12, 12), bool)
    mask[1:6, 1:6] = True
    mask[10, 10] = True
    cleaned = pp.remove_small_components(mask, min_area=5)
    assert cleaned.sum() == 25


def test_remove_small_noop_for_min_area_1():
    mask = np.zeros((3, 3), bool)
    mask[1, 1] = True
    assert pp.remove_small_components(mask, 1).sum() == 1


def test_ink_bbox():
    mask = np.zeros((10, 10), bool)
    mask[3, 4] = mask[7, 8] = True
    assert pp.ink_bbox(mask) == (4, 3, 9, 8)
    assert pp.ink_bbox(np.zeros((3, 3), bool)) is None


def test_detect_plate_region_plate_only(clean_plate):
    image, _plate = clean_plate
    x0, y0, x1, y1 = pp.detect_plate_region(pp.to_grayscale(image))
    assert x1 - x0 > 0.8 * image.width
    assert y1 - y0 > 0.8 * image.height


def test_detect_plate_region_in_scene(scene_plate):
    image, _plate = scene_plate
    x0, y0, x1, y1 = pp.detect_plate_region(pp.to_grayscale(image))
    assert 300 < x1 - x0 < 600          # roughly the plate, not the whole scene
    assert 60 < y1 - y0 < 200
    assert (x1 - x0) < image.width


def test_normalize_char_shape_and_range():
    mask = np.zeros((40, 20), bool)
    mask[5:35, 5:15] = True
    normalized = pp.normalize_char(mask, size=(24, 32))
    assert normalized.shape == (32, 24)
    assert 0.0 <= normalized.min() and normalized.max() <= 1.0
    assert normalized.sum() > 0


def test_normalize_empty_char_is_blank():
    assert pp.normalize_char(np.zeros((10, 10), bool)).sum() == 0


def test_normalize_preserves_aspect_tall_vs_wide():
    tall = np.zeros((60, 10), bool); tall[:, 2:8] = True
    wide = np.zeros((10, 60), bool); wide[2:8, :] = True
    tall_n, wide_n = pp.normalize_char(tall), pp.normalize_char(wide)
    tall_cols = (tall_n.max(axis=0) > 0.5).sum()
    wide_rows = (wide_n.max(axis=1) > 0.5).sum()
    assert tall_cols < 24 and wide_rows < 32
