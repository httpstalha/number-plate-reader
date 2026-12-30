"""FastAPI endpoints and CLI subcommands."""

import base64
import io

import pytest
from fastapi.testclient import TestClient

from number_plate_reader import api
from number_plate_reader.cli import main as cli_main
from number_plate_reader.generator import generate_plate


@pytest.fixture(scope="module")
def client():
    return TestClient(api.app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok" and body["entries"] >= 9


@pytest.mark.parametrize("plate,valid,city", [
    ("LEA-1234", True, "Lahore"), ("ICT-456", True, "Islamabad"),
    ("ZZZ-1234", True, None), ("nonsense", False, None),
])
def test_parse_endpoint(client, plate, valid, city):
    body = client.post("/parse", json={"plate": plate}).json()
    assert body["valid"] is valid and body["city"] == city
    assert body["roman_urdu_summary"]


def test_generate_then_read_roundtrip(client):
    generated = client.post("/generate", json={"plate": "LEA-1234", "seed": 5}).json()
    assert generated["plate"] == "LEA-1234"
    read = client.post("/read", json={"image_png_base64": generated["image_png_base64"]})
    assert read.status_code == 200
    body = read.json()
    assert body["text"] == "LEA-1234"
    assert body["valid_format"] and body["city"] == "Lahore"
    assert len(body["characters"]) == 7
    assert body["characters"][0]["top_k"]


def test_read_rejects_garbage_base64(client):
    response = client.post("/read", json={"image_png_base64": "!!!not-base64!!!"})
    assert response.status_code == 422


def test_read_rejects_non_image(client):
    payload = base64.b64encode(b"hello").decode()
    assert client.post("/read", json={"image_png_base64": payload}).status_code == 422


def test_entries_list_and_filter(client):
    all_entries = client.get("/entries").json()
    inside = client.get("/entries", params={"inside_only": True}).json()
    assert len(all_entries) >= 9
    assert all(e["inside"] for e in inside)
    assert len(inside) < len(all_entries)


def test_entry_exit_flow(client):
    created = client.post("/entries", json={"plate": "GUJ-5555", "owner_name": "Test"})
    assert created.status_code == 200
    assert created.json()["recorded"] is True
    duplicate = client.post("/entries", json={"plate": "GUJ-5555"})
    assert duplicate.json()["reason"] == "already_inside"
    exited = client.post("/exits", json={"plate": "GUJ-5555"})
    assert exited.status_code == 200 and "stay_minutes" in exited.json()


def test_exit_not_inside_404(client):
    assert client.post("/exits", json={"plate": "GUJ-6666"}).status_code == 404


def test_blocklisted_entry_via_api(client):
    body = client.post("/entries", json={"plate": "XYZ-9999"}).json()
    assert body["allowed"] is False and body["recorded"] is False


def test_check_endpoint(client):
    body = client.get("/check/LEA-1234").json()
    assert body["allowed"] is True and body["reason"] == "allowlisted"


def test_allowlist_and_blocklist_endpoints(client):
    added = client.post("/allowlist", json={"plate": "SKT-1111"}).json()
    assert added["reason"] == "allowlisted"
    blocked = client.post("/blocklist", json={"plate": "SKT-1111"}).json()
    assert blocked["reason"] == "blocklisted" and blocked["allowed"] is False


def test_analytics_endpoint(client):
    body = client.get("/analytics").json()
    assert body["total_entries"] >= 9
    assert "entries_per_hour" in body and "most_frequent_plates" in body


def test_overstays_endpoint(client):
    body = client.get("/overstays").json()
    assert isinstance(body, list)


# -- CLI -------------------------------------------------------------------

def test_cli_parse(capsys):
    assert cli_main(["parse", "LEA-1234"]) == 0
    assert "Lahore" in capsys.readouterr().out


def test_cli_parse_invalid(capsys):
    assert cli_main(["parse", "junk"]) == 1


def test_cli_generate_and_read(tmp_path, capsys):
    out = tmp_path / "plate.png"
    assert cli_main(["generate", "--plate", "ICT-456", "--seed", "3",
                     "--out", str(out)]) == 0
    assert out.exists()
    assert cli_main(["read", str(out), "--verbose"]) == 0
    captured = capsys.readouterr().out
    assert "ICT-456" in captured


def test_cli_log(capsys):
    assert cli_main(["log"]) == 0
    out = capsys.readouterr().out
    assert "Total entries: 9" in out and "OVERSTAY" in out


def test_cli_demo(capsys):
    assert cli_main(["demo", "--seed", "7"]) == 0
    assert "Parhi gayi plate" in capsys.readouterr().out


def test_cli_requires_subcommand():
    with pytest.raises(SystemExit):
        cli_main([])


def test_app_module_imports_without_streamlit():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "dashboard_app", Path(__file__).resolve().parents[1] / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, "main")
