"""Verdikte als reine Funktionen: jeder Zweig, die Ränder der Schwellen, Nenner 0, und je Preset die erwartete Art der Verdikt-Zeile
aus den eingefrorenen Läufen (die Zahlen dazu prüft `tests/test_claims.py`)."""

import pytest

import rvw_constants as C
import rvw_evaluation as EV
import rvw_frozen as F
import rvw_verdicts as V


def test_zahlenformat():
    assert V.de(1.25, 1) == "1,2" or V.de(1.25, 1) == "1,3"
    assert V.de(-0.04, 1) == "0,0" and V.de(-3.5, 1) == "−3,5"
    assert V.de_pm(0.492, 3) == "+0,492" and V.de_pm(-0.2) == "−0,20" and V.de_pm(0.0) == "0,00"
    assert V.ganz(16000) == "16 000" and V.pct(0.0719) == "7,2"


def test_baender_des_overfittings():
    assert V.band_overfitting(0.0199) == "kaum" and V.band_overfitting(0.02) == "spürbar"
    assert V.band_overfitting(0.0999) == "spürbar" and V.band_overfitting(0.10) == "stark"
    assert V.band_overfitting(-0.3) == "kaum"


@pytest.mark.parametrize("urteil,art", [("besser", "success"), ("gleich", "info"), ("schlechter", "warning")])
def test_verdikt_wechsel_drei_urteile_und_beide_formen(urteil, art):
    a, text = V.verdikt_wechsel("klein", 10, 16000, "E", "M", 0.012, 0.012, 0.142, 0.072, urteil, 20, 9, 9, 1000.0)
    assert a == art and "Beim Wechsel von E nach M" in text and "14,2 %" in text and "7,2 %" in text and V.URTEILSWORT[urteil] in text
    assert "16 000 Auswertungen" in text and "11 für ATC(k)" in text and "In 9 von 9 Familienwechsel-Zellen" in text
    assert "Untergrenze" not in text
    a2, eigen = V.verdikt_wechsel("gross", 40, 4000, "E", "E", 0.01, 0.02, 0.01, 0.02, urteil, 20, 3, 9, 1000.0)
    assert a2 == art and "Auf der eigenen Familie E (n = 40)" in eigen and "Untergrenze" in eigen and "Regime groß" in eigen


def test_verdikt_wechsel_ohne_referenz_ist_nicht_definiert():
    assert V.verdikt_wechsel("klein", 10, 1000, "E", "W", 0.0, 0.0, 0.0, 0.0, "gleich", 20, 0, 9, 0.0) == V.NICHT_DEFINIERT
    assert EV.reue([0, 0], [0, 0]) is None and EV.q_verhaeltnis([1, 2], [0, 0]) is None
    assert EV.reue([3, 3], [2, 2]) == pytest.approx(0.5) and EV.q_verhaeltnis([3, 3], [2, 2]) == pytest.approx(1.5)


def test_verdikt_trainingsmenge():
    art, text = V.verdikt_trainingsmenge(5, "W", 0.492, 1.519)
    assert art == "warning" and "+0,492: stark" in text and "1,519-Fache" in text and "Familie W, n = 10, 20 Läufe, 4 000 Auswertungen" in text
    assert "Auch mit" not in text
    art, text = V.verdikt_trainingsmenge(80, "W", 0.025, 1.069)
    assert art == "info" and "spürbar" in text and "Auch mit 80 Instanzen bleibt die Regel im Median hinter ATC(k)." in text
    art, text = V.verdikt_trainingsmenge(80, "E", 0.001, 1.004)
    assert art == "success" and "kaum" in text and "Auch mit" not in text


def test_verdikt_n():
    art, text = V.verdikt_n("E", 10, 40, 1.0, 3.0, 0.0508, 0.019, 0.0238, 0.0508, "gleich", -0.02)
    assert art == "info" and "k = 3,00 am besten" in text and "k = 1,00" in text and "5,1 %" in text and "1,9 %" in text
    assert "nach Regel D1 ist der Unterschied aber nicht belegt" in text and "Untergrenze" in text
    art, text = V.verdikt_n("W", 40, 10, 1.0, 0.75, 0.2, 0.19, 0.3, 0.2, "schlechter", 0.1)
    assert art == "warning" and "nicht belegt" not in text.split("ATC(k aus")[1].replace(V.URTEILSWORT["gleich"], "") and "Untergrenze" not in text
    assert "nicht belegt" not in V.verdikt_n("E", 10, 40, 1.0, 3.0, 0.05, 0.02, 0.03, 0.035, "gleich", -0.005)[1].replace(V.URTEILSWORT["gleich"], "")


def test_verdikt_mix_drei_faelle():
    art, text = V.verdikt_mix("M", 10, "klein", 0.10, 0.08, 0.15, "schlechter", 0.07)
    assert art == "info" and "besser als eine auf einer anderen Familie trainierte Regel (15,0 %), aber schlechter als eine auf M trainierte (8,0 %)" in text
    art, text = V.verdikt_mix("M", 10, "klein", 0.085, 0.08, 0.15, "gleich", 0.07)
    assert art == "success" and "nicht schlechter als eine auf M trainierte" in text
    art, text = V.verdikt_mix("M", 40, "gross", 0.145, 0.08, 0.15, "gleich", 0.07)
    assert art == "warning" and "keinen Schutz" in text and "Regime groß" in text and "Untergrenze" in text
    # beiderseits der Schwelle von einem Prozentpunkt (die Schwelle selbst ist in Gleitkommazahlen nicht scharf prüfbar)
    assert V.verdikt_mix("M", 10, "klein", 0.139, 0.14, 0.15, "gleich", 0.07)[0] == "success"
    assert V.verdikt_mix("M", 10, "klein", 0.141, 0.14, 0.15, "gleich", 0.07)[0] == "warning"


@pytest.mark.parametrize("urteil,art", [("besser", "success"), ("gleich", "info"), ("schlechter", "warning")])
def test_verdikt_packen(urteil, art):
    a, text = V.verdikt_packen("GP-T", "Häufungen", "gleichverteilt", 60, 1.19, 0.5, 1.6, 1, urteil, 200)
    assert a == art and "+1,19" in text and "+0,50 bis +1,60" in text and "in 1 von 20 Läufen" in text and "200 Testfolgen" in text
    assert V.URTEILSWORT_PACKEN[urteil] in text and "Der Median ist negativ" not in text


def test_verdikt_packen_negativer_median_ohne_urteil():
    art, text = V.verdikt_packen("EA-S", "gleichverteilt", "gleichverteilt", 120, -0.1, -0.2, 0.05, 12, "gleich", 100)
    assert art == "info" and "Der Median ist negativ, die Schwelle von 0,2 Punkten und 15 von 20 Läufen wird nicht erreicht." in text


def test_verdikt_beispiel():
    assert V.verdikt_beispiel(120, 100, 80)[0] == "warning" and "50,0 % darüber" in V.verdikt_beispiel(120, 100, 80)[1]
    assert V.verdikt_beispiel(90, 100, 80)[0] == "success"
    art, text = V.verdikt_beispiel(0, 0, 0)
    assert art == "info" and "nicht definiert" in text
    assert "Optimum" not in V.verdikt_beispiel(500, 400, None)[1]


# ---------------------------------------------------------------- je Preset die erwartete Verdikt-Zeile (Art aus den eingefrorenen Läufen)
def _stand(name):
    return dict(C.DEFAULTS, **C.PRESETS[name])


def test_preset_eng_mittel_und_eng_weit_sind_schlechter_die_eigene_familie_ist_gleich():
    for name, erwartet in (("Eng trainiert, mittel getestet", "schlechter"), ("Eng trainiert, weit getestet", "schlechter"),
                           ("Eigene Familie (Gegenprobe)", "gleich")):
        s = _stand(name)
        assert F.urteil_zelle(s["regime"], s["budget"], s["train_fam"], s["test_fam"], F.n_for(s["regime"], s["lage"])) == erwartet, name


def test_preset_wenig_und_viel_training():
    wenig, viel = _stand("Wenig Training"), _stand("Viel Training")
    a = F.menge(wenig["menge_fam"], wenig["menge"])
    b = F.menge(viel["menge_fam"], viel["menge"])
    assert V.band_overfitting(a["ueber_med"]) == "stark"
    assert V.band_overfitting(b["ueber_med"]) in ("kaum", "spürbar") and b["ueber_med"] < a["ueber_med"]
    assert "Auch mit 80 Instanzen" in V.verdikt_trainingsmenge(80, viel["menge_fam"], b["ueber_med"], b["q_test_q"][1])[1]


def test_preset_packen():
    s = _stand("Packen: auf Häufungen trainiert")
    assert F.packen(s["pack_methode"], s["pack_fam"], s["pack_test_fam"], s["pack_test_n"])["urteil"] == "schlechter"
    s = _stand("Packen: doppelt so lange Folgen")
    assert F.packen(s["pack_methode"], s["pack_fam"], s["pack_test_fam"], s["pack_test_n"])["urteil"] == "gleich"


def test_preset_sprung_der_auftragszahl_median_kleiner_aber_nicht_belegt():
    s = _stand("Größerer Sprung in n")
    zz = F.zelle("klein", s["budget"], s["n_fam"], s["n_fam"], 40)
    k = F.k_gelernt("klein", s["n_fam"])
    k_star, r_star = F.k_rueckblick(s["n_fam"], 40)
    art, text = V.verdikt_n(s["n_fam"], 10, 40, k, k_star, F.reue_fest(s["n_fam"], 40, k), r_star, zz["gp_med"], zz["atc_med"], zz["urteil"]["urteil"],
                            zz["urteil"]["median"])
    assert art == "info" and "k = 2,00 am besten" in text and "k = 1,00" in text and "nach Regel D1 ist der Unterschied aber nicht belegt" in text


def test_preset_gemischt_trainiert_schuetzt_und_kostet():
    s = _stand("Gemischt trainiert")
    assert F.urteil_zelle(s["regime"], s["budget"], s["train_fam"], s["test_fam"], 10) == "schlechter"          # W -> E
    m = F.mix(s["regime"], s["budget"], s["test_fam"], 10)
    art, text = V.verdikt_mix(s["test_fam"], 10, s["regime"], m["mix_med"], m["eigen_med"], m["fremd_med"], m["urteil"]["urteil"], m["atc_med"])
    assert art == "info" and "aber schlechter als eine auf E trainierte" in text and V.URTEILSWORT_MIX["gleich"] in text


def test_verdikt_mix_urteilswoerter_gegen_atc():
    for urteil, wort in V.URTEILSWORT_MIX.items():
        assert wort in V.verdikt_mix("M", 10, "klein", 0.10, 0.08, 0.15, urteil, 0.07)[1]
