"""Shared fixtures: clean/augmented synthetic plates and a demo gate log."""

from datetime import datetime

import pytest

from number_plate_reader.gate import GateLog
from number_plate_reader.generator import generate_plate
from number_plate_reader.sample import build_demo_log

NOW = datetime(2026, 12, 29, 18, 0)


@pytest.fixture
def clean_plate():
    return generate_plate("LEA-1234", seed=1)


@pytest.fixture
def augmented_plate():
    return generate_plate("ICT-456", seed=42, augment=True)


@pytest.fixture
def scene_plate():
    return generate_plate("ABC-123", seed=7, augment=True, scene=True)


@pytest.fixture
def gate_log():
    return GateLog(allowlist={"LEA-1234"}, blocklist={"XYZ-9999"}, max_stay_hours=12)


@pytest.fixture
def demo_log():
    return build_demo_log()
