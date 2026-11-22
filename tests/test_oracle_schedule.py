"""Orakel Einplanung (anderer Rechenweg, `tests/referenz.py`): Einplanen mit Regel gegen eine reine Schleife mit Brüchen, die exakte Rekursion
gegen die Aufzählung aller Reihenfolgen, der Baum-Auswerter gegen einen skalaren Interpreter, das Handbeispiel I1 bis I4 gegen die Handrechnung.

Beim Bau lief die achtfache Fassung (RVW_ORAKEL_FAKTOR=8: je 320 Instanzen bei n = 5, 10, 30 und fünf Regeln, 1 440 Einplanungen mit ATC,
240 Instanzen für die Aufzählung, 480 Bäume) ohne Abweichung; hier steht die schnelle Fassung."""

import os
import random

import numpy as np
import pytest

import referenz as R
import rvw_e_algorithm as A
import rvw_e_exact as X
import rvw_e_tree as T
import rvw_evaluation as EV
import rvw_scenario as S
from rvw_rng import SplitMix64

FOLGEN_VON_HAND = {   # 1-basierte Auftragsnummern
    ("I1", "EDD"): [1, 2, 4, 3], ("I1", "WSPT"): [4, 3, 1, 2], ("I1", "SD"): [1, 4, 3, 2],
    ("I2", "EDD"): [4, 1, 3, 2], ("I2", "WSPT"): [1, 3, 2, 4], ("I2", "SD"): [3, 1, 2, 4],
    ("I3", "EDD"): [1, 2, 4, 3], ("I3", "WSPT"): [1, 2, 3, 4], ("I3", "SD"): [1, 3, 2, 4],
    ("I4", "EDD"): [1, 2, 3, 4], ("I4", "WSPT"): [4, 2, 1, 3], ("I4", "SD"): [1, 4, 2, 3],
}
KOSTEN_VON_HAND = {
    ("I1", "EDD"): 28, ("I1", "WSPT"): 14, ("I1", "SD"): 8, ("I2", "EDD"): 24, ("I2", "WSPT"): 12, ("I2", "SD"): 12,
    ("I3", "EDD"): 0, ("I3", "WSPT"): 4, ("I3", "SD"): 4, ("I4", "EDD"): 3, ("I4", "WSPT"): 2, ("I4", "SD"): 2,
}
OPT_VON_HAND = {"I1": 8, "I2": 12, "I3": 0, "I4": 2}
FAKTOR = int(os.environ.get("RVW_ORAKEL_FAKTOR", "1"))     # größere Fassung beim Bau: RVW_ORAKEL_FAKTOR=8
DEMO_RULES = {"SPT": A.rule_spt, "EDD": A.rule_edd, "WSPT": A.rule_wspt, "MDD": A.rule_mdd, "SD": T.tree_rule(T.MOTIF_TREE)}


def _zufall(rnd, n, eng=False):
    p = [rnd.randint(1, 100) for _ in range(n)]
    w = [rnd.randint(1, 10) for _ in range(n)]
    total = sum(p)
    d = [rnd.randint(0, total // 3 if eng else total) for _ in range(n)]
    return p, w, d


def _arr(p, w, d):
    return tuple(np.array([x], dtype=float) for x in (p, w, d))


def test_handbeispiel_folgen_kosten_und_optimum(hand_instanzen):
    h = EV.hand_einplanung()
    gleich = 0
    for name, (p, w, d) in hand_instanzen.items():
        assert R.optimum_aufzaehlung(p, w, d) == OPT_VON_HAND[name] == h["instanzen"][name]["optimum"]
        for regel in S.HAND_RULES:
            folge, g = R.einplanen(regel, p, w, d)
            gleich += g
            assert [j + 1 for j in folge] == FOLGEN_VON_HAND[(name, regel)] == h["instanzen"][name]["regeln"][regel]["folge"]
            assert R.kosten(p, w, d, folge) == KOSTEN_VON_HAND[(name, regel)] == h["instanzen"][name]["regeln"][regel]["kosten"]
    assert gleich == 7                       # 7 der 48 Schritte haben Gleichstand an der Spitze


def test_handbeispiel_summen_reue_und_rangumkehr():
    h = EV.hand_einplanung()
    assert h["training"]["summe"] == {"EDD": 52, "WSPT": 26, "SD": 20} and h["training"]["referenz"] == 20
    assert h["test"]["summe"] == {"EDD": 3, "WSPT": 6, "SD": 6} and h["test"]["referenz"] == 2
    assert h["training"]["reue"] == pytest.approx({"EDD": 52 / 20 - 1, "WSPT": 26 / 20 - 1, "SD": 0.0})
    assert h["test"]["reue"] == pytest.approx({"EDD": 3 / 2 - 1, "WSPT": 6 / 2 - 1, "SD": 6 / 2 - 1})
    assert h["gewaehlt"] == "SD"
    assert max(h["training"]["summe"], key=h["training"]["summe"].get) == "EDD" and min(h["test"]["summe"], key=h["test"]["summe"].get) == "EDD"


@pytest.mark.parametrize("n", [5, 10, 30])
def test_einplanen_gegen_schleife_mit_bruechen(n):
    rnd = random.Random(700 + n)
    for i in range(40 * FAKTOR):
        p, w, d = _zufall(rnd, n, eng=i % 2 == 0)
        for name, rule in DEMO_RULES.items():
            cost, seq = A.dispatch(*_arr(p, w, d), rule)
            folge, _ = R.einplanen(name, p, w, d)
            assert [int(j) for j in seq[0]] == folge, (name, p, w, d)
            assert cost[0] == R.kosten(p, w, d, folge)


def test_atc_gegen_schleife():
    """ATC rechnet mit exp: die Schleife nutzt math.exp, der Kern numpy; ein knapper Gleichstand darf anders ausgehen (höchstens 1 von 180 Einplanungen)."""
    rnd = random.Random(71)
    anders = 0
    for i in range(60 * FAKTOR):
        p, w, d = _zufall(rnd, 10 if i % 2 else 30)
        for k in (0.5, 2.0, 6.0):
            cost, seq = A.dispatch(*_arr(p, w, d), A.rule_atc(k))
            folge, _ = R.einplanen(("ATC", k), p, w, d)
            anders += [int(j) for j in seq[0]] != folge
            assert cost[0] == R.kosten(p, w, d, [int(j) for j in seq[0]])
    assert anders <= FAKTOR


def test_stapel_gleich_einzeln():
    rnd = random.Random(72)
    inst = [_zufall(rnd, 12) for _ in range(25)]
    P, W, D = (np.array([x[i] for x in inst], dtype=float) for i in range(3))
    for rule in list(DEMO_RULES.values()) + [A.rule_atc(1.0)]:
        cost, seq = A.dispatch(P, W, D, rule)
        for i, (p, w, d) in enumerate(inst):
            c1, s1 = A.dispatch(*_arr(p, w, d), rule)
            assert c1[0] == cost[i] and list(s1[0]) == list(seq[i])


@pytest.mark.parametrize("n", [5, 6, 7])
def test_rekursion_gegen_aufzaehlung(n):
    rnd = random.Random(900 + n)
    for i in range(10 * FAKTOR):
        p, w, d = _zufall(rnd, n, eng=i % 2 == 0)
        opt, folge = X.optimum_folge(p, w, d)
        assert opt == X.optimum_dp(p, w, d) == R.optimum_aufzaehlung(p, w, d)
        assert sorted(folge) == list(range(n)) and R.kosten(p, w, d, folge) == opt     # die rekonstruierte Folge kostet das Optimum


def test_baum_auswerter_gegen_skalaren_interpreter():
    rng = SplitMix64(4711)
    rnd = random.Random(73)
    geprueft = 0
    for i in range(60 * FAKTOR):
        tree = T.random_tree(rng, 2 + i % 4, "wachsen" if i % 2 else "voll")
        p, w, d = _zufall(rnd, 8)
        _, seq = A.dispatch(*_arr(p, w, d), T.tree_rule(tree))
        assert [int(j) for j in seq[0]] == R.einplanen_baum(tree, p, w, d), T.tree_text(tree)
        geprueft += 1
    assert geprueft == 60 * FAKTOR


def test_schlupf_deckel_ist_wspt_bei_kleinem_schlupf():
    """max(p, s) = p, wenn s <= p: mit Fristen 0 (Schlupf negativ) plant SD wie WSPT."""
    rnd = random.Random(74)
    for _ in range(20):
        p, w, _ = _zufall(rnd, 9)
        d = [0] * 9
        assert list(A.dispatch(*_arr(p, w, d), DEMO_RULES["SD"])[1][0]) == list(A.dispatch(*_arr(p, w, d), A.rule_wspt)[1][0])
