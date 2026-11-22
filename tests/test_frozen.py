"""Eingefrorene Messreihen: Schema, und Ausschnitte neu gerechnet.

Ganze Zahlen und Bäume werden exakt verglichen (die Operatoren +, −, ×, ÷, min, max sind auf jeder Plattform gleich), Reue und Deltas als Band
(ATC rechnet mit exp, Mittelwerte hängen an der Summenreihenfolge)."""

import numpy as np
import pytest

import rvw_constants as C
import rvw_e_algorithm as A
import rvw_e_exact as X
import rvw_e_measure as EM
import rvw_e_scenario as ES
import rvw_e_tree as T
import rvw_frozen as F
import rvw_measure as M

DATA = F.load()


def test_schema_und_zahl_der_laeufe():
    assert F.check_schema(DATA) == []
    assert DATA["meta"]["laeufe"] == 20 and DATA["meta"]["budgets"] == [1000, 4000, 16000]
    assert sum(len(DATA["wechsel"][r]) for r in C.REGIMES) == 160 and sum(len(DATA["menge"][f]) for f in C.FAMILIES) == 240
    assert sum(len(DATA["mix"][r]) for r in C.REGIMES) == 40
    assert sum(len(rows) for f in C.PACK_FAMILIES for rows in DATA["packen"][f]["methods"].values()) == 540


def test_jeder_baum_haelt_die_tiefengrenze_und_passt_zum_text():
    zahl = 0
    for regime in C.REGIMES:
        for run in DATA["wechsel"][regime] + DATA["mix"][regime]:
            for e in run["res"].values():
                tree = T.tree_from_json(e["tree"])
                assert T.depth(tree) <= 6 and T.tree_text(tree) == e["text"]
                zahl += 1
    for f in C.FAMILIES:
        for row in DATA["menge"][f]:
            assert T.depth(T.tree_from_json(row["tree"])) <= 6
            zahl += 1
    assert zahl == 160 * 3 + 40 * 3 + 240


@pytest.mark.parametrize("regime", C.REGIMES)
def test_jede_trainingssumme_und_jedes_k_wird_aus_der_neu_erzeugten_trainingsmenge_wiedergerechnet(regime):
    n = ES.REGIMES[regime]["n_train"]
    for run in DATA["wechsel"][regime]:
        p, w, d = ES.training_set(run["fam"], n, run["lauf"])
        k, summe = A.learn_atc_k(p, w, d)
        assert k == run["k"] and summe == pytest.approx(run["atc_train"], rel=1e-9)
        for e in run["res"].values():
            assert A.train_sum(p, w, d, T.tree_rule(T.tree_from_json(e["tree"]))) == e["train"]       # ganzzahlige Kosten: exakt


@pytest.mark.parametrize("regime,fam,lauf", [("klein", "E", 0), ("gross", "W", 0)])
def test_ein_neu_lauf_gibt_den_gespeicherten_baum(regime, fam, lauf):
    """GP bis 1 000 Auswertungen neu gerechnet: derselbe Baum, dieselbe Trainingssumme, Reue auf allen 24 Zellen im Band."""
    neu = M.wechsel_run(regime, fam, lauf, budgets=(1000,))
    alt = next(r for r in DATA["wechsel"][regime] if r["fam"] == fam and r["lauf"] == lauf)
    assert neu["k"] == alt["k"]
    assert neu["res"]["1000"]["tree"] == alt["res"]["1000"]["tree"] and neu["res"]["1000"]["train"] == alt["res"]["1000"]["train"]
    for cell, r in alt["res"]["1000"]["test"].items():
        assert neu["res"]["1000"]["test"][cell] == pytest.approx(r, rel=1e-6, abs=1e-8)
    for cell, r in alt["atc"].items():
        assert neu["atc"][cell] == pytest.approx(r, rel=1e-6, abs=1e-8)


def test_gespeicherte_reue_als_band_auch_auf_den_zellen_des_anderen_regimes():
    for regime, fam, lauf, budget in (("klein", "M", 7, 16000), ("gross", "S", 13, 4000), ("klein", "W", 19, 4000)):
        run = next(r for r in DATA["wechsel"][regime] if r["fam"] == fam and r["lauf"] == lauf)
        neu = M.tree_on_cells(T.tree_from_json(run["res"][str(budget)]["tree"]))
        assert set(neu) == set(M.all_cells())
        for cell, r in run["res"][str(budget)]["test"].items():
            assert neu[cell] == pytest.approx(r, rel=1e-6, abs=1e-8)


def test_feste_tabellen_passen_zur_referenz():
    ref = M.fixed_tables()
    assert ref["ref_sum"] == DATA["fest"]["ref_sum"]
    for cell, kurve in DATA["fest"]["atc_grid"].items():
        assert ref["atc_grid"][cell] == pytest.approx(kurve, rel=1e-6, abs=1e-8)


def test_referenz_ist_nie_schlechter_als_eine_bekannte_regel_und_bei_n_12_das_exakte_optimum():
    for regime in C.REGIMES:
        for fam in C.FAMILIES:
            for n in ES.REGIMES[regime]["n_tests"]:
                p, w, d, ref = EM.test_cell(regime, fam, n)
                known = EM.known_on_cell(regime, fam, n)
                for cost, _ in list(known["fixed"].values()) + list(known["atc"].values()):
                    assert (ref <= cost).all(), (regime, fam, n)
    p, w, d, ref = EM.test_cell("klein", "S", 12)
    assert [X.optimum_dp(p[i], w[i], d[i]) for i in range(20)] == list(ref[:20])


def test_trainingsmenge_20_ist_der_hauptlauf_und_ein_lauf_mit_5_instanzen_neu_gerechnet():
    for fam in C.FAMILIES:
        for row in DATA["menge"][fam]:
            if row["m"] == 20:
                haupt = next(r for r in DATA["wechsel"]["klein"] if r["fam"] == fam and r["lauf"] == row["lauf"])
                assert row["tree"] == haupt["res"]["4000"]["tree"] and row["k"] == haupt["k"]
    neu = M.menge_run("W", 3, 5)
    alt = next(r for r in DATA["menge"]["W"] if r["m"] == 5 and r["lauf"] == 3)
    assert neu["tree"] == alt["tree"] and neu["train"] == alt["train"] and neu["k"] == alt["k"]
    assert neu["q_train"] == pytest.approx(alt["q_train"], rel=1e-6) and neu["q_test"] == pytest.approx(alt["q_test"], rel=1e-6)


def test_gemischter_lauf_neu_gerechnet():
    neu = M.mix_run("klein", 0, budgets=(1000,))
    alt = DATA["mix"]["klein"][0]
    assert neu["k"] == alt["k"] and neu["res"]["1000"]["tree"] == alt["res"]["1000"]["tree"] and neu["res"]["1000"]["train"] == alt["res"]["1000"]["train"]
    for cell, r in alt["res"]["1000"]["test"].items():
        assert neu["res"]["1000"]["test"][cell] == pytest.approx(r, rel=1e-6, abs=1e-8)


def test_packen_endregel_neu_gesucht_und_deltas_als_band():
    """Ein Suchlauf (Genetische Programmierung über Bäume, 1 000 Auswertungen) und eine Gitterregel neu gerechnet; dazu die neun Deltas zweier Regeln."""
    ind, train = M.pack_search_ind("GP-T", "clu3", 0)
    alt = DATA["packen"]["clu3"]["methods"]["GP-T"][0]
    assert ind == alt["ind"] and train == pytest.approx(alt["train"], abs=1e-7)
    ind2, train2 = M.pack_param_ind("PR2", "gl_20_70", 1)
    alt2 = DATA["packen"]["gl_20_70"]["methods"]["PR2"][1]
    assert ind2 == pytest.approx(alt2["ind"]) and train2 == pytest.approx(alt2["train"], abs=1e-7)
    for method, fam, lauf in (("EA-S", "stark", 5), ("11-W", "gl_20_70", 9)):
        row = DATA["packen"][fam]["methods"][method][lauf]
        neu = M.pack_record(method, fam, lauf, row["ind"], row["train"])
        assert neu["rule"] == row["rule"]
        for cell, v in row["test"].items():
            assert neu["test"][cell] == pytest.approx(v, abs=1e-7)


def test_scan_first_fit_gleich_best_fit_neu_gezaehlt():
    assert M.pack_scan("clu3") == DATA["packen"]["clu3"]["scan"]


def test_testmengen_des_packens_haben_die_genannte_groesse():
    for n, k in M.PACK_K_TEST.items():
        sizes, lb, bf = M.pack_test("gl_20_70", n)
        assert sizes.shape == (k, n) and (bf >= lb).all() and DATA["meta"]["pack_k_test"][str(n)] == k
    assert np.array_equal(M.pack_test("gl_20_70", 60)[0], M.PS.test_set("gl_20_70"))


def test_zusammenfassung_zum_kopieren_stimmt_mit_den_eingefrorenen_laeufen():
    """`rvw_tabellen.json` ist die Ausgabe von `rvw_frozen.tabellen()` (Zählungen exakt, Mediane auf 1e-9)."""
    import json
    gespeichert = json.loads((F.DATEI.parent / "rvw_tabellen.json").read_text(encoding="utf-8"))
    neu = json.loads(json.dumps(F.tabellen()))
    assert gespeichert["einplanung"]["familienwechsel"] == neu["einplanung"]["familienwechsel"]
    assert gespeichert["einplanung"]["kippen"] == neu["einplanung"]["kippen"]
    assert gespeichert["mix"] == neu["mix"] and gespeichert["meta"] == neu["meta"]
    assert gespeichert["packen"]["baum_und_schablone"]["zaehlung"] == neu["packen"]["baum_und_schablone"]["zaehlung"]

    def flach(x, pfad=""):
        if isinstance(x, dict):
            for k, v in x.items():
                yield from flach(v, pfad + "/" + str(k))
        elif isinstance(x, list):
            for i, v in enumerate(x):
                yield from flach(v, pfad + "/" + str(i))
        else:
            yield pfad, x

    a, b = dict(flach(gespeichert)), dict(flach(neu))
    assert a.keys() == b.keys()
    for k in a:
        assert a[k] == pytest.approx(b[k], abs=1e-9) if isinstance(a[k], float) else a[k] == b[k], k
