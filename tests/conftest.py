"""Gemeinsame Fixtures und Pfade: die Handbeispiele (Einplanung I1 bis I4, Packen B1 bis B4), an denen jede Einheit von Hand geprüft wird."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import rvw_scenario as S  # noqa: E402


@pytest.fixture
def hand_instanzen():
    """Vier Instanzen mit je vier Aufträgen (p, w, d). Von Hand: Optimum 8, 12, 0, 2."""
    return {**S.HAND_TRAIN, **S.HAND_TEST}


@pytest.fixture
def hand_folgen():
    """Vier Folgen mit je sechs Gegenständen bei Kapazität 10. Von Hand: Optimum 2, 3, 3, 4."""
    return {**S.PACK_HAND_TRAIN, **S.PACK_HAND_TEST}
