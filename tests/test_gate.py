"""Gate entry/exit log, allow/block lists, overstay, analytics, CSV."""

from datetime import datetime, timedelta

import pytest

from conftest import NOW
from number_plate_reader.gate import (
    EntryRecord, GateLog, export_plate_list_csv, import_plate_list_csv,
)


def test_entry_record_canonicalises_plate():
    record = EntryRecord("lea1234", NOW)
    assert record.plate == "LEA-1234"
    assert record.is_inside


def test_stay_minutes_closed_and_open():
    record = EntryRecord("LEA-1234", NOW, exit_time=NOW + timedelta(minutes=90))
    assert record.stay_minutes() == 90
    open_record = EntryRecord("LEA-1234", NOW)
    assert open_record.stay_minutes(now=NOW + timedelta(hours=2)) == 120


def test_allowlisted_entry_recorded(gate_log):
    decision, record = gate_log.record_entry("LEA-1234", at=NOW)
    assert decision.allowed and decision.reason == "allowlisted"
    assert record is not None and gate_log.vehicles_inside() == [record]


def test_guest_entry_allowed(gate_log):
    decision, record = gate_log.record_entry("RWP-7788", at=NOW)
    assert decision.allowed and decision.reason == "guest" and record is not None


def test_blocklisted_entry_refused(gate_log):
    decision, record = gate_log.record_entry("XYZ-9999", at=NOW)
    assert not decision.allowed and decision.reason == "blocklisted"
    assert record is None and gate_log.records == []
    assert "blocklist" in decision.message_roman_urdu


def test_invalid_plate_refused(gate_log):
    decision, record = gate_log.record_entry("not-a-plate", at=NOW)
    assert not decision.allowed and decision.reason == "invalid" and record is None


def test_double_entry_refused(gate_log):
    gate_log.record_entry("LEA-1234", at=NOW)
    decision, record = gate_log.record_entry("LEA-1234", at=NOW + timedelta(hours=1))
    assert not decision.allowed and decision.reason == "already_inside"
    assert record is None and len(gate_log.records) == 1


def test_exit_closes_stay_and_allows_reentry(gate_log):
    gate_log.record_entry("LEA-1234", at=NOW)
    closed = gate_log.record_exit("LEA-1234", at=NOW + timedelta(hours=2))
    assert closed is not None and not closed.is_inside
    assert gate_log.vehicles_inside() == []
    _decision, again = gate_log.record_entry("LEA-1234", at=NOW + timedelta(hours=3))
    assert again is not None


def test_exit_unknown_plate_returns_none(gate_log):
    assert gate_log.record_exit("LEA-1234", at=NOW) is None


def test_exit_before_entry_clamped(gate_log):
    gate_log.record_entry("LEA-1234", at=NOW)
    closed = gate_log.record_exit("LEA-1234", at=NOW - timedelta(hours=1))
    assert closed.stay_minutes() == 0


def test_overstay_detection(gate_log):
    gate_log.record_entry("LEA-1234", at=NOW - timedelta(hours=13))
    gate_log.record_entry("RWP-7788", at=NOW - timedelta(hours=1))
    overstays = gate_log.overstays(now=NOW)
    assert [r.plate for r in overstays] == ["LEA-1234"]


def test_overstay_custom_limit(gate_log):
    gate_log.record_entry("LEA-1234", at=NOW - timedelta(hours=3))
    assert gate_log.overstays(now=NOW) == []
    assert len(gate_log.overstays(now=NOW, max_stay_hours=2)) == 1


def test_allowlist_blocklist_are_exclusive(gate_log):
    gate_log.add_blocklist("LEA-1234")
    assert "LEA-1234" in gate_log.blocklist
    assert "LEA-1234" not in gate_log.allowlist
    gate_log.add_allowlist("LEA-1234")
    assert "LEA-1234" in gate_log.allowlist
    assert "LEA-1234" not in gate_log.blocklist


def test_check_plate_roman_urdu_messages(gate_log):
    assert "allowlist" in gate_log.check_plate("LEA-1234").message_roman_urdu
    assert "mehman" in gate_log.check_plate("RWP-7788").message_roman_urdu


def test_analytics_on_demo_log(demo_log):
    stats = demo_log.analytics(now=NOW)
    assert stats["total_entries"] == 9
    assert stats["currently_inside"] == 4
    assert stats["overstays"] == 1
    assert stats["average_stay_minutes"] > 0
    assert stats["most_frequent_plates"][0] == {"plate": "LEA-1234", "visits": 3}
    assert sum(stats["entries_per_hour"].values()) == 9
    assert len(stats["entries_per_hour"]) == 24


def test_entries_per_hour_and_peak():
    log = GateLog()
    for hour in (8, 8, 8, 17):
        log.records.append(EntryRecord(f"LEA-100{hour}", NOW.replace(hour=hour % 24)))
    assert log.entries_per_hour()[8] == 3
    assert log.peak_entry_hour() == 8


def test_average_stay_empty_log():
    assert GateLog().average_stay_minutes() == 0.0
    assert GateLog().peak_entry_hour() is None


def test_most_frequent_limit(demo_log):
    assert len(demo_log.most_frequent_plates(limit=2)) == 2


def test_csv_export_import_roundtrip(demo_log):
    exported = demo_log.export_csv()
    fresh = GateLog()
    errors = fresh.import_csv(exported)
    assert errors == []
    assert len(fresh.records) == len(demo_log.records)
    assert fresh.records[0].plate == demo_log.records[0].plate
    assert fresh.records[0].entry_time == demo_log.records[0].entry_time


def test_csv_import_collects_errors():
    log = GateLog()
    errors = log.import_csv(
        "plate,entry_time,exit_time,vehicle_type,gate,owner_name\n"
        "LEA-1234,2026-12-29T07:05,,car,main,Ali\n"
        "BAD,2026-12-29T07:05,,car,main,X\n"
        "ICT-456,not-a-time,,car,main,Y\n"
        "ABC-123,2026-12-29T09:00,2026-12-29T08:00,car,main,Z\n"
    )
    assert len(log.records) == 1
    assert len(errors) == 3


def test_plate_list_csv_roundtrip():
    exported = export_plate_list_csv({"LEA-1234", "ICT-456"})
    plates, errors = import_plate_list_csv(exported)
    assert plates == {"LEA-1234", "ICT-456"} and errors == []


def test_plate_list_csv_errors():
    plates, errors = import_plate_list_csv("plate\nLEA-1234\nnope\n\n")
    assert plates == {"LEA-1234"} and len(errors) == 1


def test_sample_csv_files_import():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    log = GateLog()
    errors = log.import_csv((root / "data" / "sample_entries.csv").read_text())
    assert errors == [] and len(log.records) == 9
    for name in ("sample_allowlist.csv", "sample_blocklist.csv"):
        plates, errors = import_plate_list_csv((root / "data" / name).read_text())
        assert errors == [] and plates
