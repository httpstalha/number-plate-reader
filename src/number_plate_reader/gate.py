"""Vehicle entry/exit gate log with allowlist/blocklist and analytics.

This is the parking/security-gate side of the reader: every plate read at the
gate becomes an entry record, exits close the stay, overstays are flagged,
blocked plates are refused, and the log exports to CSV for the society /
plaza office. All sample data is synthetic.
"""

from __future__ import annotations

import csv
import io
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from .parsing import normalize_plate_text, parse_plate

ENTRY_FIELDS = ["plate", "entry_time", "exit_time", "vehicle_type", "gate", "owner_name"]


@dataclass
class EntryRecord:
    plate: str
    entry_time: datetime
    exit_time: datetime | None = None
    vehicle_type: str = "car"
    gate: str = "main"
    owner_name: str = ""

    def __post_init__(self) -> None:
        parsed = parse_plate(self.plate)
        self.plate = parsed.formatted if parsed.valid else normalize_plate_text(self.plate)

    @property
    def is_inside(self) -> bool:
        return self.exit_time is None

    def stay_minutes(self, now: datetime | None = None) -> float:
        end = self.exit_time or now or datetime.now()
        return max(0.0, (end - self.entry_time).total_seconds() / 60.0)

    def to_row(self) -> dict[str, str]:
        return {
            "plate": self.plate,
            "entry_time": self.entry_time.isoformat(timespec="minutes"),
            "exit_time": self.exit_time.isoformat(timespec="minutes") if self.exit_time else "",
            "vehicle_type": self.vehicle_type,
            "gate": self.gate,
            "owner_name": self.owner_name,
        }


@dataclass(frozen=True)
class GateDecision:
    plate: str
    allowed: bool
    reason: str            # allowlisted / blocklisted / guest / already_inside / invalid
    message_roman_urdu: str


@dataclass
class GateLog:
    records: list[EntryRecord] = field(default_factory=list)
    allowlist: set[str] = field(default_factory=set)
    blocklist: set[str] = field(default_factory=set)
    max_stay_hours: float = 12.0

    def __post_init__(self) -> None:
        self.allowlist = {_canonical(p) for p in self.allowlist}
        self.blocklist = {_canonical(p) for p in self.blocklist}

    # -- list management -------------------------------------------------
    def add_allowlist(self, plate: str) -> str:
        canonical = _canonical(plate)
        self.allowlist.add(canonical)
        self.blocklist.discard(canonical)
        return canonical

    def add_blocklist(self, plate: str) -> str:
        canonical = _canonical(plate)
        self.blocklist.add(canonical)
        self.allowlist.discard(canonical)
        return canonical

    def check_plate(self, plate: str) -> GateDecision:
        parsed = parse_plate(plate)
        if not parsed.valid:
            return GateDecision(plate, False, "invalid",
                                f"Plate '{plate}' ka format sahi nahi, entry roki gayi hai.")
        canonical = parsed.formatted
        if canonical in self.blocklist:
            return GateDecision(canonical, False, "blocklisted",
                                f"Plate {canonical} blocklist mein hai, gaari ko andar na aane dein.")
        if canonical in self.allowlist:
            return GateDecision(canonical, True, "allowlisted",
                                f"Plate {canonical} allowlist mein hai, gaari andar ja sakti hai.")
        return GateDecision(canonical, True, "guest",
                            f"Plate {canonical} mehman gaari hai, entry note kar ke andar bhejein.")

    # -- entry / exit ----------------------------------------------------
    def record_entry(self, plate: str, at: datetime | None = None,
                     vehicle_type: str = "car", gate: str = "main",
                     owner_name: str = "") -> tuple[GateDecision, EntryRecord | None]:
        decision = self.check_plate(plate)
        if not decision.allowed:
            return decision, None
        if self.open_record(decision.plate) is not None:
            return GateDecision(decision.plate, False, "already_inside",
                                f"Plate {decision.plate} pehle se andar hai, dobara entry nahi hogi."), None
        record = EntryRecord(decision.plate, at or datetime.now(),
                             vehicle_type=vehicle_type, gate=gate, owner_name=owner_name)
        self.records.append(record)
        return decision, record

    def record_exit(self, plate: str, at: datetime | None = None) -> EntryRecord | None:
        record = self.open_record(plate)
        if record is None:
            return None
        record.exit_time = at or datetime.now()
        if record.exit_time < record.entry_time:
            record.exit_time = record.entry_time
        return record

    def open_record(self, plate: str) -> EntryRecord | None:
        canonical = _canonical(plate)
        for record in reversed(self.records):
            if record.plate == canonical and record.is_inside:
                return record
        return None

    def vehicles_inside(self) -> list[EntryRecord]:
        return [r for r in self.records if r.is_inside]

    def overstays(self, now: datetime | None = None,
                  max_stay_hours: float | None = None) -> list[EntryRecord]:
        limit = timedelta(hours=max_stay_hours if max_stay_hours is not None else self.max_stay_hours)
        moment = now or datetime.now()
        return [r for r in self.vehicles_inside() if moment - r.entry_time > limit]

    # -- analytics -------------------------------------------------------
    def entries_per_hour(self) -> dict[int, int]:
        counts = Counter(r.entry_time.hour for r in self.records)
        return {hour: counts.get(hour, 0) for hour in range(24)}

    def peak_entry_hour(self) -> int | None:
        if not self.records:
            return None
        return max(self.entries_per_hour().items(), key=lambda kv: kv[1])[0]

    def average_stay_minutes(self) -> float:
        closed = [r for r in self.records if not r.is_inside]
        if not closed:
            return 0.0
        return round(sum(r.stay_minutes() for r in closed) / len(closed), 2)

    def most_frequent_plates(self, limit: int = 5) -> list[tuple[str, int]]:
        return Counter(r.plate for r in self.records).most_common(limit)

    def analytics(self, now: datetime | None = None) -> dict:
        return {
            "total_entries": len(self.records),
            "currently_inside": len(self.vehicles_inside()),
            "overstays": len(self.overstays(now)),
            "average_stay_minutes": self.average_stay_minutes(),
            "peak_entry_hour": self.peak_entry_hour(),
            "entries_per_hour": self.entries_per_hour(),
            "most_frequent_plates": [
                {"plate": plate, "visits": visits}
                for plate, visits in self.most_frequent_plates()
            ],
            "allowlist_size": len(self.allowlist),
            "blocklist_size": len(self.blocklist),
        }

    # -- CSV -------------------------------------------------------------
    def export_csv(self) -> str:
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=ENTRY_FIELDS)
        writer.writeheader()
        for record in self.records:
            writer.writerow(record.to_row())
        return buffer.getvalue()

    def import_csv(self, text: str) -> list[str]:
        """Import entry rows; returns row-level errors instead of crashing."""
        errors: list[str] = []
        reader = csv.DictReader(io.StringIO(text))
        for line_no, row in enumerate(reader, start=2):
            try:
                plate = (row.get("plate") or "").strip()
                if not parse_plate(plate).valid:
                    raise ValueError(f"invalid plate '{plate}'")
                entry_time = datetime.fromisoformat((row.get("entry_time") or "").strip())
                exit_raw = (row.get("exit_time") or "").strip()
                exit_time = datetime.fromisoformat(exit_raw) if exit_raw else None
                if exit_time and exit_time < entry_time:
                    raise ValueError("exit_time before entry_time")
                self.records.append(EntryRecord(
                    plate, entry_time, exit_time,
                    vehicle_type=(row.get("vehicle_type") or "car").strip() or "car",
                    gate=(row.get("gate") or "main").strip() or "main",
                    owner_name=(row.get("owner_name") or "").strip(),
                ))
            except (ValueError, TypeError) as exc:
                errors.append(f"line {line_no}: {exc}")
        return errors


def _canonical(plate: str) -> str:
    parsed = parse_plate(plate)
    return parsed.formatted if parsed.valid else normalize_plate_text(plate)


def export_plate_list_csv(plates) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["plate"])
    for plate in sorted(plates):
        writer.writerow([plate])
    return buffer.getvalue()


def import_plate_list_csv(text: str) -> tuple[set[str], list[str]]:
    plates: set[str] = set()
    errors: list[str] = []
    reader = csv.DictReader(io.StringIO(text))
    for line_no, row in enumerate(reader, start=2):
        plate = (row.get("plate") or "").strip()
        if not plate:
            continue
        if parse_plate(plate).valid:
            plates.add(_canonical(plate))
        else:
            errors.append(f"line {line_no}: invalid plate '{plate}'")
    return plates, errors
