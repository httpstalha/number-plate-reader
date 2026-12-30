"""Plate text parsing, validation, prefix lookup and format-aware correction.

Supported shapes (letters block + digits block): LLL-DDDD, LL-DDDD, LLL-DDD,
LL-DDD. The prefix table is illustrative — real registration series change
over time and vary by excise office, so treat the city as a helpful hint,
not an official record.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Illustrative registration-prefix -> city hints for common Pakistani plates.
PREFIX_CITIES: dict[str, str] = {
    "LEA": "Lahore", "LEB": "Lahore", "LEC": "Lahore", "LHR": "Lahore",
    "ICT": "Islamabad", "ISB": "Islamabad", "ID": "Islamabad",
    "KHI": "Karachi", "KAR": "Karachi", "BG": "Karachi",
    "RWP": "Rawalpindi", "RI": "Rawalpindi",
    "FSD": "Faisalabad", "FD": "Faisalabad",
    "MUX": "Multan", "MN": "Multan",
    "PEW": "Peshawar", "PR": "Peshawar",
    "QTA": "Quetta", "Q": "Quetta",
    "HYD": "Hyderabad", "HY": "Hyderabad",
    "GUJ": "Gujranwala", "GJ": "Gujranwala",
    "SKT": "Sialkot", "ST": "Sialkot",
    "BWP": "Bahawalpur", "BW": "Bahawalpur",
    "SWL": "Sahiwal", "SGD": "Sargodha", "ABB": "Abbottabad",
    "MRD": "Mardan", "DGK": "Dera Ghazi Khan", "RHM": "Rahim Yar Khan",
    "JHG": "Jhang", "OKR": "Okara", "KSR": "Kasur", "SKP": "Sheikhupura",
}

_PLATE_RE = re.compile(r"^([A-Z]{2,3})-?(\d{3,4})$")

# Classic OCR confusions, corrected using which block a character sits in.
DIGIT_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S",
                   "6": "G", "7": "T", "8": "B"}
LETTER_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "Z": "2",
                   "A": "4", "S": "5", "G": "6", "T": "7", "B": "8"}


@dataclass(frozen=True)
class ParsedPlate:
    raw: str
    letters: str
    digits: str
    formatted: str          # e.g. LEA-1234
    valid: bool
    city: str | None        # illustrative prefix hint, may be None
    pattern: str            # e.g. LLL-DDDD, or "unknown"

    def roman_urdu_summary(self) -> str:
        if not self.valid:
            return (f"Plate '{self.raw}' sahi format mein nahi parhi gayi, "
                    "baraye meharbani dobara check karein.")
        city_part = f", registration shehar {self.city} lagta hai" if self.city else ""
        return (f"Gaari ki plate {self.formatted} parhi gayi{city_part}. "
                f"Harf {self.letters} aur number {self.digits} hain.")


def normalize_plate_text(text: str) -> str:
    """Uppercase, strip spaces/underscores, keep letters, digits and hyphen."""
    cleaned = re.sub(r"[^A-Za-z0-9-]", "", text.strip().upper().replace("_", "-"))
    return re.sub(r"-+", "-", cleaned).strip("-")


def parse_plate(text: str) -> ParsedPlate:
    """Parse and validate plate text against the supported formats."""
    normalized = normalize_plate_text(text)
    match = _PLATE_RE.match(normalized)
    if not match:
        return ParsedPlate(raw=text, letters="", digits="", formatted=normalized,
                           valid=False, city=None, pattern="unknown")
    letters, digits = match.group(1), match.group(2)
    return ParsedPlate(
        raw=text, letters=letters, digits=digits,
        formatted=f"{letters}-{digits}", valid=True,
        city=PREFIX_CITIES.get(letters),
        pattern=f"{'L' * len(letters)}-{'D' * len(digits)}",
    )


def is_valid_plate(text: str) -> bool:
    return parse_plate(text).valid


def city_for_prefix(prefix: str) -> str | None:
    return PREFIX_CITIES.get(prefix.strip().upper())


def correct_for_format(text: str, letters_len: int | None = None) -> str:
    """Fix letter/digit confusions using the letters-block + digits-block rule.

    ``O`` in the digits block becomes ``0``, ``8`` in the letters block
    becomes ``B``, and so on. When ``letters_len`` is unknown it is inferred
    from a hyphen if present, else from the total length (7 -> 3+4, 6 -> 3+3
    preferred, 5 -> 2+3).
    """
    normalized = normalize_plate_text(text)
    if letters_len is None:
        if "-" in normalized:
            letters_len = normalized.index("-")
        else:
            letters_len = {7: 3, 6: 3, 5: 2, 8: 3}.get(len(normalized), max(0, len(normalized) - 4))
    compact = normalized.replace("-", "")
    fixed = []
    for i, ch in enumerate(compact):
        if i < letters_len and ch.isdigit():
            fixed.append(DIGIT_TO_LETTER.get(ch, ch))
        elif i >= letters_len and ch.isalpha():
            fixed.append(LETTER_TO_DIGIT.get(ch, ch))
        else:
            fixed.append(ch)
    joined = "".join(fixed)
    if 0 < letters_len < len(joined):
        return f"{joined[:letters_len]}-{joined[letters_len:]}"
    return joined
