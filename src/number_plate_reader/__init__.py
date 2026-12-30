"""Offline computer-vision number plate reader for Pakistani gates.

Synthetic plate generation, hand-written image preprocessing (Otsu,
morphology, connected components), template-matching OCR with format-aware
correction, plate parsing, and a vehicle entry/exit gate log — numpy +
Pillow only, no OpenCV and no external data.
"""

from .gate import EntryRecord, GateDecision, GateLog
from .generator import generate_dataset, generate_plate, random_plate
from .ocr import PlateRead, read_plate
from .parsing import ParsedPlate, is_valid_plate, parse_plate

__version__ = "0.1.0"

__all__ = [
    "EntryRecord", "GateDecision", "GateLog", "ParsedPlate", "PlateRead",
    "generate_dataset", "generate_plate", "is_valid_plate", "parse_plate",
    "random_plate", "read_plate",
]
