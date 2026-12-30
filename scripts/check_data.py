"""Validate the sample CSV files in data/ parse cleanly.

Run from the repo root: ``python scripts/check_data.py``
"""

from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from number_plate_reader.gate import GateLog, import_plate_list_csv  # noqa: E402
from number_plate_reader.parsing import PREFIX_CITIES  # noqa: E402


def main() -> int:
    failed = False

    log = GateLog()
    errors = log.import_csv((ROOT / "data" / "sample_entries.csv").read_text(encoding="utf-8"))
    ok = not errors and len(log.records) > 0
    failed |= not ok
    print(f"{'OK ' if ok else 'FAIL'} sample_entries.csv: {len(log.records)} records, "
          f"{len(errors)} errors")
    for error in errors:
        print(f"     {error}")

    for filename in ("sample_allowlist.csv", "sample_blocklist.csv"):
        plates, errors = import_plate_list_csv(
            (ROOT / "data" / filename).read_text(encoding="utf-8"))
        ok = not errors and len(plates) > 0
        failed |= not ok
        print(f"{'OK ' if ok else 'FAIL'} {filename}: {len(plates)} plates, {len(errors)} errors")
        for error in errors:
            print(f"     {error}")

    rows = list(csv.DictReader(io.StringIO(
        (ROOT / "data" / "sample_prefixes.csv").read_text(encoding="utf-8"))))
    mismatches = [r for r in rows if PREFIX_CITIES.get(r["prefix"]) != r["city"]]
    ok = bool(rows) and not mismatches
    failed |= not ok
    print(f"{'OK ' if ok else 'FAIL'} sample_prefixes.csv: {len(rows)} prefixes, "
          f"{len(mismatches)} mismatches with the built-in table")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
