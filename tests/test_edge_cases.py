"""Randfälle: leere und entartete Eingaben, Ränder der Regler, die Beispielinstanz bei jeder Auftragszahl."""

import numpy as np
import pytest

import rvw_constants as C
import rvw_evaluation as EV
import rvw_frozen as F
import rvw_p_algorithm as PA
import rvw_verdicts as V
import rvw_visualization as VIS


def test_quartile_und_zaehlen():
    assert F.quartile([1, 2, 3, 4, 5]) == (2.0, 3.0, 4.0)
    assert F.quartile([7]) == (7.0, 7.0, 7.0)
    assert F.quartile([0, 10]) == (2.5, 5.0, 7.5)
    assert F.zaehle(["besser", "gleich", "gleich", "schlechter"]) == (1, 2, 1) and F.zaehle([]) == (0, 0, 0)


def test_lage_zu_auftragszahl():
    assert [F.n_for("klein", lage) for lage in C.LAGEN] == [8, 10, 12]
    assert [F.n_for("gross", lage) for lage in C.LAGEN] == [30, 40, 60]


@pytest.mark.parametrize("regime,n", [("klein", 8), ("klein", 12), ("gross", 30), ("gross", 60)])
def test_beispielinstanz_an_den_raendern(regime, n):
    for seed, lauf, budget in ((0, 0, 1000), (C.SEED_MAX, C.RUNS - 1, 16000)):
        b = EV.beispiel(regime, "W", "E", n, lauf, budget, seed)
        assert len(b["p"]) == n and sorted(b["spuren"]["Erzeugte Regel"]["folge"]) == list(range(1, n + 1))
        if regime == "klein":
            assert b["optimum"] is not None and b["optimum"] <= min(b["spuren"]["Erzeugte Regel"]["kosten"], b["spuren"]["ATC(k)"]["kosten"])
            for schritt in (0, 1, n, C.SCHRITT_MAX):
                fig = VIS.build_gantt(b, schritt)
                assert len(fig.data) == 3 * min(schritt, n)
        else:
            assert b["optimum"] is None and "Optimum" not in b["spuren"]
        assert V.verdikt_beispiel(b["spuren"]["Erzeugte Regel"]["kosten"], b["spuren"]["ATC(k)"]["kosten"], b["optimum"])[0] in ("success", "info", "warning")


def test_spur_rechnet_kosten_wie_die_einplanung():
    b = EV.beispiel("klein", "E", "M", 10, 0, 16000, 0)
    for spur in b["spuren"].values():
        t, summe = 0, 0
        for j in spur["folge"]:
            t += b["p"][j - 1]
            summe += b["w"][j - 1] * max(0, t - b["d"][j - 1])
        assert summe == spur["kosten"]


def test_packen_eine_folge_ein_gegenstand_und_volle_gegenstaende():
    assert int(PA.simulate(np.array([[100]]), PA.score_bf)[0][0]) == 1
    assert int(PA.simulate(np.array([[100, 100, 100]]), PA.score_pr(0.2))[0][0]) == 3
    assert int(PA.simulate(np.array([[1] * 100]), PA.score_ff)[0][0]) == 1
    assert EV.ueberschuss([3, 3], [2, 3]) == pytest.approx(25.0)


def test_alle_achsen_sind_gesperrt():
    b = EV.beispiel("klein", "E", "M", 10, 0, 16000, 0)
    figs = [VIS.build_gantt(b, 5), VIS.build_heatmaps(F.heatmap("klein", 16000, 10), ("E", "M")), VIS.build_laeufe(F.zelle("klein", 16000, "E", "M", 10)),
            VIS.build_menge({m: F.menge("W", m) for m in C.MENGEN}, "W", 5)]
    for fig in figs:
        for achse in fig.select_xaxes():
            assert achse.fixedrange is True
        for achse in fig.select_yaxes():
            assert achse.fixedrange is True
