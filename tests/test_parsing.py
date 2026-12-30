"""Plate parsing, validation, prefix lookup, format-aware correction."""

import pytest

from number_plate_reader.parsing import (
    city_for_prefix, correct_for_format, is_valid_plate, normalize_plate_text,
    parse_plate,
)


@pytest.mark.parametrize("text,letters,digits,pattern", [
    ("LEA-1234", "LEA", "1234", "LLL-DDDD"),
    ("AB-1234", "AB", "1234", "LL-DDDD"),
    ("ICT-456", "ICT", "456", "LLL-DDD"),
    ("AB-123", "AB", "123", "LL-DDD"),
    ("LEA1234", "LEA", "1234", "LLL-DDDD"),
    ("lea-1234", "LEA", "1234", "LLL-DDDD"),
    (" LEA 1234 ", "LEA", "1234", "LLL-DDDD"),
])
def test_parse_valid_formats(text, letters, digits, pattern):
    parsed = parse_plate(text)
    assert parsed.valid
    assert (parsed.letters, parsed.digits, parsed.pattern) == (letters, digits, pattern)
    assert parsed.formatted == f"{letters}-{digits}"


@pytest.mark.parametrize("text", ["", "1234", "LEA", "LEA-12", "LEA-12345",
                                  "LEAB-1234", "L-1234", "12A-3456", "LEA-ABCD",
                                  "hello world", "LEA--1234x"])
def test_parse_invalid(text):
    assert not parse_plate(text).valid
    assert not is_valid_plate(text)


@pytest.mark.parametrize("prefix,city", [
    ("LEA", "Lahore"), ("ICT", "Islamabad"), ("KHI", "Karachi"),
    ("RWP", "Rawalpindi"), ("FSD", "Faisalabad"), ("BWP", "Bahawalpur"),
    ("QTA", "Quetta"), ("PEW", "Peshawar"),
])
def test_prefix_city_lookup(prefix, city):
    assert city_for_prefix(prefix) == city
    assert parse_plate(f"{prefix}-1234").city == city


def test_unknown_prefix_city_is_none():
    assert city_for_prefix("ZZZ") is None
    assert parse_plate("ZZZ-1234").city is None
    assert parse_plate("ZZZ-1234").valid  # unknown city != invalid plate


def test_normalize_plate_text():
    assert normalize_plate_text(" lea_1234 ") == "LEA-1234"
    assert normalize_plate_text("LEA--1234") == "LEA-1234"
    assert normalize_plate_text("-LEA-1234-") == "LEA-1234"


@pytest.mark.parametrize("raw,letters_len,expected", [
    ("LEA-123O", 3, "LEA-1230"),   # O in digits block -> 0
    ("LEA-12B4", 3, "LEA-1284"),   # B in digits block -> 8
    ("LEA-12S4", 3, "LEA-1254"),   # S -> 5
    ("LEA-I234", 3, "LEA-1234"),   # I -> 1
    ("8WP-2211", 3, "BWP-2211"),   # 8 in letters block -> B
    ("LE0-1234", 3, "LEO-1234"),   # 0 in letters block -> O
    ("5EA-1234", 3, "SEA-1234"),   # 5 -> S
    ("1CT-456", 3, "ICT-456"),     # 1 -> I
    ("LEA1234", 3, "LEA-1234"),
    ("AB1234", 2, "AB-1234"),
])
def test_correct_for_format(raw, letters_len, expected):
    assert correct_for_format(raw, letters_len=letters_len) == expected


def test_correct_for_format_infers_split_from_hyphen():
    assert correct_for_format("AB-12O4") == "AB-1204"


def test_correct_for_format_infers_split_from_length():
    assert correct_for_format("LEA123O") == "LEA-1230"


def test_roman_urdu_summary_valid():
    summary = parse_plate("LEA-1234").roman_urdu_summary()
    assert "LEA-1234" in summary and "Lahore" in summary


def test_roman_urdu_summary_invalid():
    summary = parse_plate("nonsense").roman_urdu_summary()
    assert "sahi format" in summary


def test_roman_urdu_summary_unknown_city():
    summary = parse_plate("ZZZ-1234").roman_urdu_summary()
    assert "ZZZ-1234" in summary and "shehar" not in summary
