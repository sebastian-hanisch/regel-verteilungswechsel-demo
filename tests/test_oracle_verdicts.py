"""Orakel der Urteile: der exakte Wilcoxon-Test gegen die unabhängige Verteilung der Rangsumme (`tests/referenz.py`) und gegen scipy,
der Vorzeichentest hinter "15 von 20", die Schwellen der beiden Entscheidungsregeln an ihren Rändern."""

import random
from math import comb

import pytest

import referenz as R
import rvw_verdicts as V
from rvw_e_evaluation import wilcoxon_exact


def test_wilcoxon_gegen_rangsummen_verteilung():
    rnd = random.Random(7)
    for _ in range(40):
        n = rnd.randint(6, 20)
        v = [rnd.gauss(rnd.choice([-0.5, 0.0, 0.8]), 1.0) for _ in range(n)]
        assert wilcoxon_exact(v) == pytest.approx(R.wilcoxon_rangsumme(v), abs=1e-12)


def test_wilcoxon_gegen_scipy():
    stats = pytest.importorskip("scipy.stats")
    rnd = random.Random(8)
    for _ in range(25):
        n = rnd.randint(6, 20)
        v = [rnd.gauss(0.3, 1.0) for _ in range(n)]
        assert wilcoxon_exact(v) == pytest.approx(float(stats.wilcoxon(v, mode="exact").pvalue), abs=1e-12)


def test_wilcoxon_randfaelle():
    assert wilcoxon_exact([0.0] * 20) == 1.0
    assert wilcoxon_exact([0.5] * 20) == pytest.approx(2 / 2 ** 20)         # alle positiv: nur das eine Vorzeichenmuster ist so extrem (und sein Spiegel)
    assert wilcoxon_exact([-1.0, 1.0]) == 1.0


def test_vorzeichentest_15_von_20():
    p = V.vorzeichentest_p(15, 20)
    assert p == sum(comb(20, i) for i in range(15, 21)) / 2 ** 20
    assert round(p, 4) == 0.0207


def test_d1_handfaelle():
    assert V.urteil_d1([-0.02] * 20)["urteil"] == "besser"
    assert V.urteil_d1([0.02] * 20)["urteil"] == "schlechter"
    assert V.urteil_d1([-0.02] * 14 + [0.02] * 6)["urteil"] == "gleich"                # Anteil 0,70 reicht nicht
    assert V.urteil_d1([-0.005] * 20)["urteil"] == "gleich"                            # Median über der Schwelle
    assert V.urteil_d1([-0.0100001] * 20)["urteil"] == "besser" and V.urteil_d1([-0.0099] * 20)["urteil"] == "gleich"
    assert V.urteil_d1([-0.02] * 15 + [0.2] * 5)["urteil"] == "gleich"                 # Anteil und Median stimmen, p >= 0,01
    assert V.urteil_d1([0.0] * 20)["urteil"] == "gleich"
    assert V.urteil_d1([])["urteil"] == "keine Daten"


def test_packen_handfaelle():
    assert V.urteil_packen([-0.3] * 15 + [0.0] * 5)[0] == "besser"
    assert V.urteil_packen([-0.3] * 14 + [0.5] * 6)[0] == "gleich"                     # nur 14 von 20
    assert V.urteil_packen([0.19] * 20)[0] == "gleich" and V.urteil_packen([0.2] * 20)[0] == "schlechter"
    assert V.urteil_packen([0.0] * 20) == ("gleich", 0.0, 0, 0)
    assert V.urteil_packen([])[0] == "keine Daten"


def test_spiegelung():
    rnd = random.Random(9)
    spiegel = {"besser": "schlechter", "schlechter": "besser", "gleich": "gleich"}
    for _ in range(50):
        v = [rnd.gauss(rnd.choice([-0.05, 0.0, 0.05]), 0.03) for _ in range(20)]
        assert V.urteil_d1([-x for x in v])["urteil"] == spiegel[V.urteil_d1(v)["urteil"]]
        w = [10 * x for x in v]
        assert V.urteil_packen([-x for x in w])[0] == spiegel[V.urteil_packen(w)[0]]
