"""Eigenschaften (ohne Referenzwert): Invarianzen der Einplanung und des Packens, Familien, Zufall.

Kein Literaturwert-Test: die Aussage "WSPT ist optimal, wenn alle Fristen 0 sind" (Smith) wird hier nur als Eigenschaft gegen die exakte
Rekursion geprüft, der Primärtext wurde nicht gelesen."""

import random

import numpy as np
import pytest

import rvw_e_algorithm as A
import rvw_e_exact as X
import rvw_e_scenario as ES
import rvw_e_tree as T
import rvw_evaluation as EV
import rvw_measure as M
import rvw_p_algorithm as PA
import rvw_p_scenario as PS
import rvw_scenario as S

RULES = {"EDD": A.rule_edd, "WSPT": A.rule_wspt, "ATC": A.rule_atc(1.0), "SD": T.tree_rule(T.MOTIF_TREE)}


def test_skalierung_von_dauern_und_fristen_laesst_die_folge_und_skaliert_die_kosten():
    p, w, d = ES.generate_instances("M", 12, 30, 123)
    for c in (2.0, 8.0):
        for name, rule in RULES.items():
            cost, seq = A.dispatch(p, w, d, rule)
            cost2, seq2 = A.dispatch(c * p, w, c * d, rule)
            assert (seq == seq2).all(), name
            assert cost2 == pytest.approx(c * cost)


def test_reue_gegen_exakte_referenz_ist_nie_negativ():
    p, w, d = ES.generate_instances("S", 9, 40, 5)
    ref = X.optimum_batch(p, w, d)
    for rule in RULES.values():
        cost = A.dispatch(p, w, d, rule)[0]
        assert (cost >= ref).all()
        assert EV.reue(cost, ref) >= 0


def test_wspt_ist_optimal_wenn_alle_fristen_null_sind():
    rnd = random.Random(11)
    for _ in range(20):
        p = np.array([[rnd.randint(1, 100) for _ in range(8)]], dtype=float)
        w = np.array([[rnd.randint(1, 10) for _ in range(8)]], dtype=float)
        d = np.zeros((1, 8))
        assert A.dispatch(p, w, d, A.rule_wspt)[0][0] == X.optimum_dp(p[0], w[0], d[0])


def test_umnummerieren_aendert_die_kosten_nicht_ohne_gleichstand():
    """Prioritäten paarweise verschieden (EDD mit verschiedenen Fristen): die Kosten hängen nicht von der Nummerierung ab."""
    rnd = random.Random(12)
    for _ in range(20):
        n = 9
        p = [rnd.randint(1, 100) for _ in range(n)]
        w = [rnd.randint(1, 10) for _ in range(n)]
        d = rnd.sample(range(0, 500), n)
        perm = list(range(n))
        rnd.shuffle(perm)
        a = A.dispatch(*(np.array([x], dtype=float) for x in (p, w, d)), A.rule_edd)[0][0]
        b = A.dispatch(*(np.array([[x[i] for i in perm]], dtype=float) for x in (p, w, d)), A.rule_edd)[0][0]
        assert a == b


@pytest.mark.parametrize("n", [10, 40])
def test_familie_w_hat_selten_optimum_null(n):
    """Fristen der Familie W: höchstens 5 % der Testinstanzen haben Optimum 0 (EDD ohne Verspätung)."""
    assert ES.share_optimum_zero(*ES.test_set("W", n)) <= 0.05


def test_fristenbereiche_der_familien():
    for fam, (tau, beta) in ES.FAMILIES.items():
        p, w, d = ES.generate_instances(fam, 10, 50, 77)
        total = p.sum(1, keepdims=True)
        assert (p >= 1).all() and (p <= 100).all() and (w >= 1).all() and (w <= 10).all()
        assert (d >= np.maximum(np.round(total * (1 - tau - beta / 2)), 0) - 1e-9).all() and (d <= np.round(total * (1 - tau + beta / 2)) + 1e-9).all()


def test_gleicher_seed_gleiche_instanz_und_kleinere_menge_ist_der_anfang():
    a = ES.training_set("E", 10, 3)
    b = ES.training_set("E", 10, 3)
    assert all((x == y).all() for x, y in zip(a, b))
    klein, gross = ES.training_set("W", 10, 4, 5), ES.training_set("W", 10, 4, 80)
    assert all((x == y[:5]).all() for x, y in zip(klein, gross))
    assert not (ES.training_set("E", 10, 3)[0] == ES.training_set("E", 10, 4)[0]).all()


def test_gemischte_trainingsmenge_besteht_aus_den_ersten_fuenf_jeder_familie():
    p, w, d = M.mix_training_set(10, 2)
    assert p.shape == (20, 10)
    for i, fam in enumerate(M.FAMILIES):
        q = ES.training_set(fam, 10, 2, 5)
        assert (p[5 * i:5 * i + 5] == q[0]).all() and (d[5 * i:5 * i + 5] == q[2]).all()


def test_beispielinstanz_ist_fest_je_seed_und_haengt_an_familie_und_n():
    a = S.beispiel_instanz("M", 10, 5)
    assert all((x == y).all() for x, y in zip(a, S.beispiel_instanz("M", 10, 5)))
    assert not (a[0] == S.beispiel_instanz("M", 10, 6)[0]).all()
    assert S.beispiel_instanz("W", 60, 0)[0].shape == (1, 60)


# ---------------------------------------------------------------- Packen
def _fuellstaende(sizes, assign, capacity):
    """Unabhängiger Prüfer: Füllstand je Behälter aus der Zuordnung."""
    out = []
    for row, zu in zip(sizes, assign):
        f = {}
        for s, b in zip(row, zu):
            f[int(b)] = f.get(int(b), 0) + int(s)
        assert set(f) == set(range(len(f)))            # Behälter lückenlos nummeriert
        out.append(f)
    return out


@pytest.mark.parametrize("fam", PS.TRAIN_FAMILIES)
def test_kein_behaelter_ist_ueberfuellt(fam):
    sizes = PS.training_set(fam, 0, K=10, n=40)
    for fn in (PA.score_bf, PA.score_ff, PA.score_pr(0.2), PA.score_pr2(0.5, 0.2)):
        bins, assign = PA.simulate(sizes, fn, want_assign=True)
        for f, b in zip(_fuellstaende(sizes, assign, 100), bins):
            assert max(f.values()) <= 100 and len(f) == int(b)


def test_online_eigenschaft_der_anfang_der_folge_wird_gleich_gepackt():
    sizes = PS.training_set("gl_20_70", 1, K=10, n=40)
    for fn in (PA.score_bf, PA.score_ff, PA.score_pr(0.1)):
        voll = PA.simulate(sizes, fn, want_assign=True)[1]
        halb = PA.simulate(sizes[:, :20], fn, want_assign=True)[1]
        assert (voll[:, :20] == halb).all()


def test_skalierung_von_groessen_und_kapazitaet_aendert_die_zuordnung_nicht():
    sizes = PS.training_set("stark", 2, K=10, n=30)
    for fn in (PA.score_bf, PA.score_ff, PA.score_pr(0.2)):
        a = PA.simulate(sizes, fn, want_assign=True, capacity=100)[1]
        b = PA.simulate(3 * sizes, fn, want_assign=True, capacity=300)[1]
        assert (a == b).all()


def test_packfamilien_liegen_im_bereich_und_sind_fest():
    for fam in PS.TRAIN_FAMILIES:
        a = PS.test_set(fam, n=30, K=20)
        assert (a >= 1).all() and (a <= 100).all()
        assert (a == PS.test_set(fam, n=30, K=20)).all()
        assert (a == PS.test_set(fam, n=30, K=40)[:20]).all()         # die ersten Zeilen hängen nicht von K ab
    assert (PS.test_set("gl_20_70", n=30, K=20) >= 20).all() and (PS.test_set("gl_20_70", n=30, K=20) <= 70).all()
