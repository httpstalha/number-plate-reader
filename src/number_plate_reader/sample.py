"""Seeded synthetic demo state: a small gate log with allow/block lists.

All plates, names and times are invented for demonstration — no real vehicle
or owner data anywhere.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from .gate import GateLog

DEMO_NOW = datetime(2026, 12, 29, 18, 0)

_SAMPLE = [
    # plate, entry hour:min, stay minutes (None = still inside), type, gate, owner
    ("LEA-1234", (7, 5), 95, "car", "main", "Ali Raza (sample)"),
    ("ICT-456", (7, 40), 210, "car", "main", "Sara Khan (sample)"),
    ("ABC-123", (8, 15), None, "bike", "side", "Usman Tariq (sample)"),
    ("LEA-1234", (10, 2), 130, "car", "main", "Ali Raza (sample)"),
    ("RWP-7788", (11, 30), 45, "car", "main", "Guest (sample)"),
    ("FSD-9012", (12, 10), None, "truck", "cargo", "Bilal Ahmed (sample)"),
    ("LEA-1234", (14, 45), None, "car", "main", "Ali Raza (sample)"),
    ("KHI-3345", (16, 20), 60, "car", "main", "Guest (sample)"),
    ("BWP-2211", (4, 30), None, "car", "main", "Overstay Demo (sample)"),
]


def build_demo_log(now: datetime = DEMO_NOW) -> GateLog:
    """A deterministic demo gate log anchored at ``now``'s date."""
    log = GateLog(allowlist={"LEA-1234", "ICT-456", "ABC-123"},
                  blocklist={"XYZ-9999"}, max_stay_hours=12.0)
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    for plate, (hour, minute), stay, vehicle, gate, owner in _SAMPLE:
        entry = day + timedelta(hours=hour, minutes=minute)
        # Bypass the already-inside guard for repeat visits of the same plate
        # by closing earlier stays first — the sample rows already model that.
        _decision, record = log.record_entry(plate, at=entry, vehicle_type=vehicle,
                                             gate=gate, owner_name=owner)
        if record is not None and stay is not None:
            log.record_exit(plate, at=entry + timedelta(minutes=stay))
    return log
