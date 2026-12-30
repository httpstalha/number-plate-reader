"""FastAPI app: plate reading/parsing plus the gate entry/exit log.

Run: ``uvicorn number_plate_reader.api:app --reload`` then open /docs.
State is an in-memory seeded demo log — fully offline, synthetic data only.
"""

from __future__ import annotations

import base64
import io

from fastapi import FastAPI, HTTPException
from PIL import Image

from .gate import GateLog
from .generator import generate_plate
from .ocr import read_plate
from .parsing import parse_plate
from .sample import build_demo_log
from .schemas import (
    DecisionResponse, EntryRequest, ExitRequest, GenerateRequest,
    GenerateResponse, ParseRequest, ParseResponse, PlateListRequest,
    ReadImageRequest, ReadResponse,
)

app = FastAPI(title="number-plate-reader",
              description="Offline number plate reader for Pakistani parking/security gates.")
log: GateLog = build_demo_log()


def _read_response(result) -> ReadResponse:
    return ReadResponse(
        text=result.text, raw_text=result.raw_text, confidence=result.confidence,
        valid_format=result.valid_format, city=result.city,
        plate_bbox=list(result.plate_bbox),
        characters=[{"char": c.char, "confidence": c.confidence, "bbox": list(c.bbox),
                     "top_k": [{"char": t.char, "score": t.score} for t in c.top_k]}
                    for c in result.characters],
        roman_urdu_summary=result.roman_urdu_summary(),
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "number-plate-reader",
            "entries": len(log.records), "inside": len(log.vehicles_inside())}


@app.post("/parse", response_model=ParseResponse)
def parse(request: ParseRequest) -> ParseResponse:
    parsed = parse_plate(request.plate)
    return ParseResponse(raw=parsed.raw, formatted=parsed.formatted,
                         letters=parsed.letters, digits=parsed.digits,
                         valid=parsed.valid, city=parsed.city, pattern=parsed.pattern,
                         roman_urdu_summary=parsed.roman_urdu_summary())


@app.post("/generate", response_model=GenerateResponse)
def generate(request: GenerateRequest) -> GenerateResponse:
    image, plate = generate_plate(request.plate, seed=request.seed,
                                  augment=request.augment, scene=request.scene)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return GenerateResponse(plate=plate,
                            image_png_base64=base64.b64encode(buffer.getvalue()).decode())


@app.post("/read", response_model=ReadResponse)
def read(request: ReadImageRequest) -> ReadResponse:
    try:
        raw = base64.b64decode(request.image_png_base64, validate=True)
        image = Image.open(io.BytesIO(raw))
        image.load()
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"invalid image: {exc}") from exc
    return _read_response(read_plate(image))


@app.get("/entries")
def entries(inside_only: bool = False) -> list[dict]:
    records = log.vehicles_inside() if inside_only else log.records
    return [{**r.to_row(), "inside": r.is_inside} for r in records]


@app.post("/entries", response_model=DecisionResponse)
def create_entry(request: EntryRequest) -> DecisionResponse:
    decision, record = log.record_entry(request.plate, vehicle_type=request.vehicle_type,
                                        gate=request.gate, owner_name=request.owner_name)
    return DecisionResponse(plate=decision.plate, allowed=decision.allowed,
                            reason=decision.reason,
                            message_roman_urdu=decision.message_roman_urdu,
                            recorded=record is not None)


@app.post("/exits")
def create_exit(request: ExitRequest) -> dict:
    record = log.record_exit(request.plate)
    if record is None:
        raise HTTPException(status_code=404,
                            detail=f"plate {request.plate} is not inside")
    return {**record.to_row(), "stay_minutes": round(record.stay_minutes(), 2)}


@app.get("/check/{plate}", response_model=DecisionResponse)
def check(plate: str) -> DecisionResponse:
    decision = log.check_plate(plate)
    return DecisionResponse(plate=decision.plate, allowed=decision.allowed,
                            reason=decision.reason,
                            message_roman_urdu=decision.message_roman_urdu)


@app.post("/allowlist", response_model=DecisionResponse)
def add_allowlist(request: PlateListRequest) -> DecisionResponse:
    canonical = log.add_allowlist(request.plate)
    decision = log.check_plate(canonical)
    return DecisionResponse(plate=canonical, allowed=decision.allowed,
                            reason=decision.reason,
                            message_roman_urdu=decision.message_roman_urdu, recorded=True)


@app.post("/blocklist", response_model=DecisionResponse)
def add_blocklist(request: PlateListRequest) -> DecisionResponse:
    canonical = log.add_blocklist(request.plate)
    decision = log.check_plate(canonical)
    return DecisionResponse(plate=canonical, allowed=decision.allowed,
                            reason=decision.reason,
                            message_roman_urdu=decision.message_roman_urdu, recorded=True)


@app.get("/analytics")
def analytics() -> dict:
    return log.analytics()


@app.get("/overstays")
def overstays() -> list[dict]:
    return [r.to_row() for r in log.overstays()]
