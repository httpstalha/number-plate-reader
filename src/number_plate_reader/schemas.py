"""Pydantic request/response schemas for the FastAPI app."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ParseRequest(BaseModel):
    plate: str = Field(..., examples=["LEA-1234"])


class ParseResponse(BaseModel):
    raw: str
    formatted: str
    letters: str
    digits: str
    valid: bool
    city: str | None
    pattern: str
    roman_urdu_summary: str


class GenerateRequest(BaseModel):
    plate: str | None = None
    seed: int = 0
    augment: bool = False
    scene: bool = False


class GenerateResponse(BaseModel):
    plate: str
    image_png_base64: str


class ReadImageRequest(BaseModel):
    image_png_base64: str


class CharOut(BaseModel):
    char: str
    confidence: float
    bbox: list[int]
    top_k: list[dict]


class ReadResponse(BaseModel):
    text: str
    raw_text: str
    confidence: float
    valid_format: bool
    city: str | None
    plate_bbox: list[int]
    characters: list[CharOut]
    roman_urdu_summary: str


class EntryRequest(BaseModel):
    plate: str
    vehicle_type: str = "car"
    gate: str = "main"
    owner_name: str = ""


class ExitRequest(BaseModel):
    plate: str


class PlateListRequest(BaseModel):
    plate: str


class DecisionResponse(BaseModel):
    plate: str
    allowed: bool
    reason: str
    message_roman_urdu: str
    recorded: bool = False
