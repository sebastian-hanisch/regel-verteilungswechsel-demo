"""Kopier-Tests: die Dateien `rvw_e_*.py` und `rvw_p_*.py` sind die Quellen aus den beiden Vorgänger-Demos nach der Ersetzung des Präfixes
(`tools/rvw_kopien.py`), `rvw_rng.py` ist die wörtliche Kopie der Vorlage. Fehlt eine Quelle (CI ohne Nachbarordner), wird der Test übersprungen."""

import pytest

import rvw_kopien as K
import rvw_rng
import rvw_e_scenario as ES
import rvw_p_scenario as PS


def _norm(path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


@pytest.mark.parametrize("gruppe,quelle,ziel", K.KOPIEN)
def test_kopie_stimmt_mit_der_quelle_ueberein_falls_vorhanden(gruppe, quelle, ziel):
    if not (K.QUELLEN[gruppe][0] / quelle).exists():
        pytest.skip("Quelle nicht vorhanden (CI ohne Nachbarordner)")
    assert _norm(K.ROOT / ziel) == K.soll_inhalt(gruppe, quelle)


def test_rng_ist_die_vorlage_falls_vorhanden():
    if not K.VORLAGE_RNG.exists():
        pytest.skip("Vorlage nicht vorhanden (CI ohne Website-Repo)")
    assert _norm(K.ROOT / "rvw_rng.py") == _norm(K.VORLAGE_RNG)


def test_keine_kopie_nennt_noch_das_alte_praefix():
    for _, _, ziel in K.KOPIEN:
        if ziel.endswith(".py"):
            text = _norm(K.ROOT / ziel)
            assert "prg_" not in text and "plf_" not in text, ziel


def test_splitmix64_bekannte_werte():
    """Erste drei Ausgaben der veröffentlichten Referenzimplementierung mit Zufalls-Seed 0."""
    r = rvw_rng.SplitMix64(0)
    assert [r.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_seed_faltung_beider_kerne_ist_fest_und_getrennt():
    assert ES.seed_for(1, 2, 10, 0) == ES.seed_for(1, 2, 10, 0) != ES.seed_for(2, 2, 10, 0)
    assert PS.seed_for(11, 0, 0, 20, 60) == PS.seed_for(11, 0, 0, 20, 60) != PS.seed_for(12, 0, 0, 20, 60)
    seeds = {ES.seed_for(z, f, n, lauf) for z in (1, 2, 4, 7) for f in range(5) for n in (10, 40) for lauf in range(20)}
    assert len(seeds) == 4 * 5 * 2 * 20
