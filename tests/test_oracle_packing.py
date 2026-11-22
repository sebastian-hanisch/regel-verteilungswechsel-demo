"""Orakel Packen (anderer Rechenweg, `tests/referenz.py`): der Stapel-Simulator gegen eine reine Schleife mit Brüchen, das Optimum auf drei Wegen
(Rekursion des Kerns, Aufzählung der Zerlegungen, ganzzahliges Programm mit scipy), Schranken, das Handbeispiel B1 bis B4.

Beim Bau lief die achtfache Fassung (RVW_ORAKEL_FAKTOR=8: 960 Folgen mal drei Regeln, 96 Optima auf drei Wegen, 240 Schranken) ohne Abweichung."""

import os
import random

import numpy as np
import pytest

import referenz as R
import rvw_evaluation as EV
import rvw_p_algorithm as PA
import rvw_scenario as S

BEHAELTER_VON_HAND = {"B1": (3, 2, 3), "B2": (3, 3, 3), "B3": (3, 4, 4), "B4": (4, 5, 4)}   # Best Fit, Lückenziel a = 2, First Fit
OPT_VON_HAND = {"B1": 2, "B2": 3, "B3": 3, "B4": 4}
FAKTOR = int(os.environ.get("RVW_ORAKEL_FAKTOR", "1"))     # größere Fassung beim Bau: RVW_ORAKEL_FAKTOR=8
SCHRANKE_VON_HAND = {"B1": 2, "B2": 3, "B3": 3, "B4": 4}                                     # aufgerundet: 20/10, 25/10, 30/10, 33/10


def test_handbeispiel_behaelter_schranke_optimum(hand_folgen):
    h = EV.hand_packen()
    for name, g in hand_folgen.items():
        row = h["folgen"][name]
        assert row["schranke"] == SCHRANKE_VON_HAND[name] == -(-sum(g) // 10)
        assert row["optimum"] == OPT_VON_HAND[name] == R.packen_optimum(list(g), 10)
        for (anzeige, regel), erwartet in zip((("Best Fit", "BF"), ("Lückenziel a = 2", "PR"), ("First Fit", "FF")), BEHAELTER_VON_HAND[name]):
            b, z, _ = R.packen(g, regel, 10, a=2)
            assert b == erwartet == row["regeln"][anzeige]["behaelter"]
            assert [j + 1 for j in z] == row["regeln"][anzeige]["zuordnung"]
    assert h["folgen"]["B1"]["regeln"]["Lückenziel a = 2"]["zuordnung"] == [1, 2, 2, 1, 1, 2]
    assert h["folgen"]["B4"]["regeln"]["Lückenziel a = 2"]["zuordnung"] == [1, 2, 3, 1, 4, 5]     # die dritte 7 bekommt einen neuen Behälter

    # Satz in der App: die ersten beiden 7 gehen in den leeren Behälter, obwohl sie in einen offenen passen; die dritte passt in keinen offenen
    b4, zuordnung = S.PACK_HAND_TEST["B4"], h["folgen"]["B4"]["regeln"]["Lückenziel a = 2"]["zuordnung"]
    rest, passt, neu = {}, [], []
    for g, j in zip(b4, zuordnung):
        if g == 7:
            passt.append(any(r >= g for r in rest.values()))
            neu.append(j not in rest)
        rest[j] = rest.get(j, 10) - g
    assert passt == [True, True, False] and neu == [True, True, True]


def test_handbeispiel_ueberschuss_und_delta():
    h = EV.hand_packen()
    assert h["training"]["behaelter"] == {"Best Fit": 6, "Lückenziel a = 2": 5, "First Fit": 6}
    assert h["test"]["behaelter"] == {"Best Fit": 7, "Lückenziel a = 2": 9, "First Fit": 8}
    assert h["training"]["ueberschuss"]["Best Fit"] == pytest.approx(100 * ((3 / 2 + 3 / 3) / 2 - 1))          # 25
    assert h["training"]["delta"]["Lückenziel a = 2"] == pytest.approx(-25.0)
    assert h["test"]["delta"]["Lückenziel a = 2"] == pytest.approx(100 * 7 / 24)                             # 29,17
    assert h["gewaehlt"] == "Lückenziel a = 2"


@pytest.mark.parametrize("kapazitaet,lo,hi", [(100, 1, 100), (100, 20, 70), (10, 1, 10)])
def test_simulator_gegen_schleife(kapazitaet, lo, hi):
    rnd = random.Random(kapazitaet + lo)
    for i in range(40 * FAKTOR):
        g = [rnd.randint(lo, hi) for _ in range(rnd.randint(1, 40))]
        sizes = np.array([g], dtype=np.int64)
        a = rnd.randint(0, 4) * kapazitaet // 10
        for regel, fn in (("BF", PA.score_bf), ("FF", PA.score_ff), ("PR", PA.score_pr(a / kapazitaet))):
            bins, assign = PA.simulate(sizes, fn, want_assign=True, capacity=kapazitaet)
            b, z, gefuellt = R.packen(g, regel, kapazitaet, a=a)
            assert int(bins[0]) == b and [int(x) for x in assign[0]] == z, (regel, a, g)
            assert max(gefuellt) <= kapazitaet


def test_optimum_auf_drei_wegen():
    milp = pytest.importorskip("scipy.optimize").milp
    from scipy.optimize import Bounds, LinearConstraint
    rnd = random.Random(5)
    for _ in range(12 * FAKTOR):
        n = rnd.randint(4, 8)
        g = [rnd.randint(10, 70) for _ in range(n)]
        opt = PA.opt_dp(g)
        assert opt == R.packen_optimum(g, 100)
        # ganzzahliges Programm: x[i][b] Gegenstand i in Behälter b, y[b] Behälter b offen
        nv = n * n + n
        c = np.zeros(nv)
        c[n * n:] = 1
        rows, lo, hi = [], [], []
        for i in range(n):
            r = np.zeros(nv)
            r[i * n:(i + 1) * n] = 1
            rows.append(r)
            lo.append(1)
            hi.append(1)
        for b in range(n):
            r = np.zeros(nv)
            for i in range(n):
                r[i * n + b] = g[i]
            r[n * n + b] = -100
            rows.append(r)
            lo.append(-np.inf)
            hi.append(0)
        res = milp(c, constraints=LinearConstraint(np.array(rows), lo, hi), integrality=np.ones(nv), bounds=Bounds(0, 1))
        assert res.success and round(res.fun) == opt
        assert int(PA.lower_bound(np.array([g]))[0]) <= opt <= int(PA.run_known(np.array([g]), "BF")[0])


def test_schranke_optimum_regel():
    rnd = random.Random(6)
    for _ in range(30 * FAKTOR):
        g = [rnd.randint(1, 100) for _ in range(rnd.randint(2, 10))]
        sizes = np.array([g], dtype=np.int64)
        opt = PA.opt_dp(g)
        assert int(PA.lower_bound(sizes)[0]) == -(-sum(g) // 100) <= opt
        for name in ("BF", "FF"):
            assert opt <= int(PA.run_known(sizes, name)[0])


def test_pr_mit_a_null_ist_best_fit_und_pr2_mit_lambda_null_auch():
    rnd = random.Random(7)
    sizes = np.array([[rnd.randint(1, 100) for _ in range(50)] for _ in range(20)], dtype=np.int64)
    bf = PA.simulate(sizes, PA.score_bf, want_assign=True)[1]
    assert (PA.simulate(sizes, PA.score_pr(0.0), want_assign=True)[1] == bf).all()
    assert (PA.simulate(sizes, PA.score_pr2(0.0, 0.3), want_assign=True)[1] == bf).all()
    assert not (PA.simulate(sizes, PA.score_pr(S.PACK_HAND_A), want_assign=True)[1] == bf).all()      # der Zweig wirkt
