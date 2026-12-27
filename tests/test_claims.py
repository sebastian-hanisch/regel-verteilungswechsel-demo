"""Jede gemessene Zahl der README: aus den eingefrorenen Läufen gerechnet, mit dem gedruckten Wert verglichen, und der gedruckte Satz steht in der README.

Die Zählungen sind exakt (die eingefrorenen Daten sind fest); dass die Daten zum Code passen, prüft `tests/test_frozen.py` (Ausschnitte neu gerechnet,
Reue als Band). Die Zahlen der Vormessung in der Korrekturtabelle sind Angaben der Planung und haben keinen Test."""

import re
import subprocess
import sys
from pathlib import Path
from statistics import median

import pytest

import rvw_constants as C
import rvw_frozen as F
import rvw_measure as M
import rvw_texts as TX
import rvw_verdicts as V

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
B = 16000


def steht(*texte):
    for t in texte:
        assert t in README, f"nicht in der README: {t}"


def z(t) -> str:
    return " / ".join(str(x) for x in t)


def p1(x) -> str:
    return V.de(100 * x, 1)


def test_familienwechsel():
    erwartet = {("klein", 16000): (0, 6, 30), ("gross", 16000): (0, 12, 24), ("klein", 4000): (0, 1, 35), ("gross", 4000): (0, 9, 27),
                ("klein", 1000): (0, 0, 36), ("gross", 1000): (0, 2, 34)}
    for (regime, b), wert in erwartet.items():
        assert F.zaehlung_familienwechsel(regime, b) == wert and sum(wert) == 36
    schlechter = {b: sum(F.zaehlung_familienwechsel(r, b)[2] for r in C.REGIMES) for b in C.BUDGETS}
    assert schlechter == {1000: 70, 4000: 62, 16000: 54}
    assert sum(F.zaehlung_familienwechsel(r, b)[0] for r in C.REGIMES for b in C.BUDGETS) == 0        # in keiner der 216 Zählungen besser
    assert 54 / 72 == 0.75                                                                            # "drei Viertel"
    # die sechs "gleich"-Zellen im Regime klein bei 16 000 liegen alle zwischen M, S und W
    gleich = [(a, b, n) for a in C.FAMILIES for b in C.FAMILIES if a != b for n in (8, 10, 12) if F.urteil_zelle("klein", B, a, b, n) == "gleich"]
    assert gleich == [("M", "W", 8), ("M", "W", 10), ("M", "S", 8), ("S", "M", 8), ("S", "M", 12), ("S", "W", 10)]
    steht("In **54 von 72** Familienwechsel-Zellen", "in 18 gleich", "Regime klein 0 / 6 / 30, Regime groß 0 / 12 / 24",
          "klein 0 / 6 / 30, groß 0 / 12 / 24. Bei 4 000 Auswertungen 0 / 1 / 35 und 0 / 9 / 27, bei 1 000 Auswertungen 0 / 0 / 36 und 0 / 2 / 34",
          "In keiner der 216 Zählungen (72 Zellen, 3 Budgets)", "Bei 4 000 Auswertungen 62 von 72", "bei 1 000 Auswertungen 70 von 72",
          "70, 62, 54 von 72 Zellen schlechter bei 1 000, 4 000, 16 000 Auswertungen", "(M → W bei n = 8 und 10, M → S bei n = 8, S → M bei n = 8 und 12, S → W bei n = 10)")


def test_eigene_familie():
    assert F.zaehlung_eigene_zelle("klein", B) == (0, 1, 3) and F.zaehlung_eigene_zelle("gross", B) == (2, 2, 0)
    assert F.zaehlung_n_wechsel("klein", B) == (0, 5, 3) and F.zaehlung_n_wechsel("gross", B) == (3, 4, 1)
    assert F.zaehlung_eigene_zelle("gross", B)[0] == 2                    # "im Regime groß in 2 von 4 eigenen Zellen" ein Gewinn
    steht("im Regime groß in 2 von 4 eigenen Zellen", "3 und 1 von 8 Zellen; Sprung zwischen den Regimen: 4 und 0 von 12 Zellen",
          "in 9 bzw. 11 von 12 Zellen unter der fremd trainierten und in 10 bzw. 11 von 12 Zellen über der eigen trainierten")
    steht("Eigene Zelle: klein 0 / 1 / 3, groß 2 / 2 / 0", "Eigene Familie mit anderer Auftragszahl: klein 0 / 5 / 3, groß 3 / 4 / 1",
          "Auf der eigenen Familie (8 Zellen) ist sie in 2 Zellen besser, in 3 gleich und in 3 schlechter", "klein 0 / 5 / 3, groß 3 / 4 / 1 |")


def test_groessenordnung():
    klein = {("E", "E"): ("1,2", "1,2", "gleich"), ("E", "M"): ("11,9", "7,3", "schlechter"), ("E", "W"): ("59,0", "17,4", "schlechter"),
             ("E", "S"): ("15,5", "7,2", "schlechter"), ("W", "E"): ("15,6", "2,2", "schlechter")}
    for (a, b), (gp, atc, urteil) in klein.items():
        zz = F.zelle("klein", B, a, b, 10)
        assert (p1(zz["gp_med"]), p1(zz["atc_med"]), zz["urteil"]["urteil"]) == (gp, atc, urteil)
        steht(f"{a} → {b} {gp} % gegen {atc} %")
    gross = {("E", "E"): ("0,8", "1,9", "besser"), ("E", "M"): ("17,1", "17,9", "gleich")}
    for (a, b), (gp, atc, urteil) in gross.items():
        zz = F.zelle("gross", B, a, b, 40)
        assert (p1(zz["gp_med"]), p1(zz["atc_med"]), zz["urteil"]["urteil"]) == (gp, atc, urteil)
        steht(f"{a} → {b} {gp} % gegen {atc} %")
    ew = F.zelle("gross", B, "E", "W", 40)
    assert (round(100 * ew["gp_med"]), round(100 * ew["atc_med"]), ew["urteil"]["urteil"], ew["ref_sum"]) == (309, 79, "schlechter", 28922)
    steht("E → W 309 % gegen 79 %", "nur 28 922", "E → M klein: 11,9 % gegen 7,3 %; E → W groß: 309 % gegen 79 %")


def test_kippen():
    assert F.kippen("klein", B) == [("E", "M"), ("E", "W"), ("E", "S")]
    assert len(F.kippen("gross", B)) == 7
    assert [f for f in C.FAMILIES if F.urteil_zelle("klein", B, f, f, 10) != "schlechter"] == ["E"]
    steht("klein 3 von 12 (E → M, E → W, E → S), groß 7 von 12", "klein 3 (nur aus E, denn nur dort ist die eigene Zelle nicht schlechter), groß 7")


def test_atc_k():
    erwartet = {"E": (1, 1, 1, 2, 2, 3), "M": (1, 1, 1, 2, 2, 3), "W": (0.75, 1, 0.75, 0.75, 1, 1), "S": (0.75, 1, 1, 1, 1, 1.5)}
    for fam, ks in erwartet.items():
        assert tuple(F.k_rueckblick(fam, n)[0] for n in (8, 10, 12, 30, 40, 60)) == ks
    assert [F.k_gelernt("klein", f) for f in C.FAMILIES] == [1.0, 1.0, 0.75, 0.75] and [F.k_gelernt("gross", f) for f in C.FAMILIES] == [2.0, 2.0, 1.0, 1.0]
    for regime in C.REGIMES:                                   # der häufigste Wert ist auch der Median der 20 gelernten k
        assert [median(r["k"] for r in F.runs_of(regime, f)) for f in C.FAMILIES] == [F.k_gelernt(regime, f) for f in C.FAMILIES]
    assert p1(F.reue_fest("M", 40, 1.0)) == "28,4" and p1(F.reue_fest("M", 40, 2.0)) == "17,9"
    steht("E 1 / 1 / 1 / 2 / 2 / 3; M 1 / 1 / 1 / 2 / 2 / 3; W 0,75 / 1 / 0,75 / 0,75 / 1 / 1; S 0,75 / 1 / 1 / 1 / 1 / 1,5",
          "k = 1 gibt 28,4 % Regret, k = 2 gibt 17,9 %", "mit k = 1 bei 28,4 % Regret, mit k = 2 bei 17,9 %", "häufigster Wert 1 / 1 / 0,75 / 0,75 gegen 2 / 2 / 1 / 1",
          "| 28,4 % und 17,9 % |")


def test_n_sprung():
    assert F.zaehlung_n_sprung("klein", B, True) == (0, 8, 4) and F.zaehlung_n_sprung("klein", B, False) == (0, 10, 26)
    assert F.zaehlung_n_sprung("gross", B, True) == (0, 12, 0) and F.zaehlung_n_sprung("gross", B, False) == (0, 16, 20)
    erwartet = {"E": ("1,9", "3,0", "gleich"), "M": ("25,3", "28,4", "gleich"), "W": ("66,5", "34,2", "schlechter"), "S": ("19,3", "20,3", "gleich")}
    for fam, (gp, atc, urteil) in erwartet.items():
        zz = F.zelle("klein", B, fam, fam, 40)
        assert (p1(zz["gp_med"]), p1(zz["atc_med"]), zz["urteil"]["urteil"]) == (gp, atc, urteil)
        steht(f"{fam} {gp} % gegen {atc} % ({urteil})")
    for fam in ("E", "M"):                                     # Median kleiner, nach D1 nicht belegt
        zz = F.zelle("klein", B, fam, fam, 40)
        assert zz["gp_med"] < zz["atc_med"] and zz["urteil"]["urteil"] == "gleich"
    steht("eigene Familie 0 / 8 / 4, fremde Familie 0 / 10 / 26", "eigene Familie 0 / 12 / 0, fremde Familie 0 / 16 / 20",
          "klein → groß: 0 / 8 / 4 und 0 / 10 / 26; groß → klein: 0 / 12 / 0 und 0 / 16 / 20")


def test_trainingsmenge():
    erwartet = {"E": ("+0,015", "+0,004", "+0,002"), "M": ("+0,109", "+0,039", "+0,019"), "W": ("+0,369", "+0,170", "+0,048"), "S": ("+0,077", "+0,034", "−0,001")}
    for fam, werte in erwartet.items():
        assert tuple(V.de_pm(F.menge(fam, m)["ueber_med"], 3) for m in C.MENGEN) == werte
        steht(f"{fam} {' / '.join(werte)}")
    assert tuple(V.de(F.menge("W", m)["q_test_q"][1], 3) for m in C.MENGEN) == ("1,346", "1,215", "1,041")
    assert F.menge("W", 80)["q_test_q"][1] > C.Q_HINTER
    for fam in ("E", "M", "W", "S"):                           # mehr Instanzen, weniger Overfitting (E liegt bei allen drei Mengen unter 0,02)
        u = [F.menge(fam, m)["ueber_med"] for m in C.MENGEN]
        assert u[0] > u[1] > u[2]
    steht("das 1,346- / 1,215- / 1,041-Fache", "+0,369 / +0,170 / +0,048 (der Wert bei 20 Instanzen")


def test_mix():
    k, g = F.zaehlung_mix("klein", B), F.zaehlung_mix("gross", B)
    assert (k["zellen"], k["schuetzt"], k["kostet"], k["d1"]) == (12, 9, 10, (0, 5, 7))
    assert (g["zellen"], g["schuetzt"], g["kostet"], g["d1"]) == (12, 11, 11, (2, 5, 5))
    steht("in 9 (klein) und 11 (groß) Zellen mindestens einen Prozentpunkt unter", "in 10 (klein) und 11 (groß) Zellen mindestens einen Prozentpunkt über",
          "klein 0 / 5 / 7, groß 2 / 5 / 5", "in 9 von 12 (klein) und 11 von 12 (groß) Zellen", "in 10 bzw. 11 von 12 Zellen")
    w = F.mix("gross", B, "W", 40)                             # "bleibt in W weit hinter der eigen trainierten Regel"
    assert w["mix_med"] > 2 * w["eigen_med"]


def test_packen_fremd():
    bs, gw = C.PACK_BAUM_SCHABLONE, C.PACK_GEWICHT
    assert len(bs) == 5 and len(gw) == 2
    assert F.zaehlung_packen(bs, "fremd") == (0, 17, 13) and F.zaehlung_packen(gw, "fremd") == (0, 2, 10) and F.zaehlung_packen(C.PACK_SUCHE, "fremd") == (0, 19, 23)
    lo, hi, neg = F.packen_extreme(bs, "fremd")
    assert (V.de(lo, 2), V.de_pm(hi, 2), neg) == ("0,00", "+1,23", 0)
    assert V.de_pm(F.packen_extreme(gw, "fremd")[1], 2) == "+1,80" == V.de_pm(F.packen_extreme(C.PACK_SUCHE, "fremd")[1], 2)
    assert [V.de_pm(F.packen_fremd_median(bs, a), 2) for a in C.PACK_FAMILIES] == ["+0,32", "+1,09", "+0,15"]
    assert F.zaehlung_packen(("PR",), "fremd") == (0, 6, 0) and F.zaehlung_packen(("PR2",), "fremd") == (0, 6, 0)
    assert C.PACK_EVALS == {"PR": 21, "PR2": 64}
    steht("in **13 von 30** Zellen schlechter als Best Fit, in 17 gleich", "30 Zellen: 0 / 17 / 13, Median-Delta von 0,00 bis +1,23 Punkten",
          "gleichverteilt +0,32, Häufungen +1,09, breit gestreut +0,15", "12 Zellen: 0 / 2 / 10, bis +1,80", "je 6 von 6 Zellen gleich",
          "**0 / 17 / 13**, größtes Median-Delta +1,23", "(42 Zellen): 0 / 19 / 23, größtes +1,80")


def test_packen_laenge():
    bs = C.PACK_BAUM_SCHABLONE
    assert F.zaehlung_packen(bs, "n30") == (0, 9, 6) and F.zaehlung_packen(bs, "n120") == (0, 15, 0) and F.zaehlung_packen(bs, "eigen") == (0, 13, 2)
    assert V.de_pm(F.packen_extreme(bs, "n30")[1], 2) == "+0,39"
    lo, hi, neg = F.packen_extreme(bs, "n120")
    assert (V.de(lo, 2), V.de_pm(hi, 2), neg) == ("−0,11", "+0,09", 2)
    steht("mit 30 Gegenständen 0 / 9 / 6 (Median-Delta bis +0,39)", "mit 120 Gegenständen 0 / 15 / 0 (Median-Delta von −0,11 bis +0,09, in 2 Zellen negativ",
          "0 / 13 / 2", "15 mal gleich, Median −0,11 bis +0,09, in 2 von 15 Zellen negativ")


def test_packen_eigene_familie_alle_verfahren():
    assert len(C.PACK_METHODS) == 9 and F.zaehlung_packen(C.PACK_METHODS, "eigen") == (0, 21, 6)
    steht("in den 27 Zellen aller neun Suchverfahren keines besser als Best Fit, in 21 gleich, in 6 schlechter")


def test_scan_und_first_fit():
    train = [F.scan(a)["train_gleich"] for a in C.PACK_FAMILIES]
    test = [F.scan(a)["test_gleich"] for a in C.PACK_FAMILIES]
    assert train == [261, 386, 281] and test == [129, 192, 143]
    assert all(F.scan(a)["train_n"] == 400 and F.scan(a)["test_n"] == 200 for a in C.PACK_FAMILIES)
    assert M.pack_scan("gl_20_70") == F.scan("gl_20_70")                                   # neu gezählt
    assert [F.wie_first_fit(m, "clu3") for m in ("GP-T", "11-T", "Z-T")] == [9, 7, 2]
    assert all(F.wie_first_fit(m, a) == 0 for m in C.PACK_METHODS for a in ("gl_20_70", "stark"))
    assert (V.de_pm(F.ff_delta("gl_20_70", 60), 2), V.de_pm(F.ff_delta("stark", 60), 2)) == ("+1,14", "+1,09")
    steht("in 386 von 400 Trainingsfolgen gleich viele Behälter (gleichverteilt 261, breit gestreut 281)",
          "9 der 20 Endregeln der Genetischen Programmierung", "(+1,14 und +1,09 Punkte), bei der (1+1)-Suche über Bäume 7, bei der Zufallssuche über Bäume 2",
          "auf den 200 Testfolgen 192, 129 und 143; auf den 400 Trainingsfolgen 386, 261 und 281")


def test_handbeispiel_zahlen_der_readme():
    import rvw_evaluation as EV
    e, p = EV.hand_einplanung(), EV.hand_packen()
    assert list(e["training"]["summe"].values()) == [52, 26, 20] and e["training"]["referenz"] == 20
    assert list(e["test"]["summe"].values()) == [3, 6, 6] and e["test"]["referenz"] == 2
    assert e["test"]["reue"]["SD"] == pytest.approx(2.0) and e["test"]["reue"]["EDD"] == pytest.approx(0.5) and e["training"]["reue"]["SD"] == 0
    assert (p["training"]["behaelter"]["Lückenziel a = 2"], p["training"]["behaelter"]["Best Fit"]) == (5, 6)
    assert (p["test"]["behaelter"]["Lückenziel a = 2"], p["test"]["behaelter"]["Best Fit"]) == (9, 7)
    assert V.de_pm(p["training"]["delta"]["Lückenziel a = 2"], 0) == "−25" and V.de_pm(p["test"]["delta"]["Lückenziel a = 2"], 1) == "+29,2"
    steht("kosten sie 52, 26 und 20 (Optimum 20)", "kosten sie 3, 6 und 6 (Optimum 2): SD hat 200 % Regret, EDD 50 %", "zusammen 5 Behälter, Best Fit 6 (Delta −25 Punkte",
          "9 gegen 7 (Delta +29,2 Punkte)")


def test_groesse_der_messung():
    d = F.load()
    assert sum(len(d["wechsel"][r]) for r in C.REGIMES) == 160 and len(M.all_cells()) == 24
    assert sum(len(d["menge"][f]) for f in C.FAMILIES) == 240 and sum(1 for f in C.FAMILIES for r in d["menge"][f] if r["m"] != 20) == 160
    assert sum(len(d["mix"][r]) for r in C.REGIMES) == 40
    assert sum(len(rows) for f in C.PACK_FAMILIES for rows in d["packen"][f]["methods"].values()) == 540 == 9 * 3 * 20
    assert d["meta"]["pack_k_test"] == {"30": 200, "60": 200, "120": 100}
    assert d["meta"]["regime"]["klein"]["m_test"] == 200 and d["meta"]["regime"]["gross"]["m_test"] == 80
    steht("160 Läufe (2 Regime, 4 Familien, 20 Läufe)", "240 Läufe zur Trainingsmenge", "40 Läufe mit gemischter Trainingsmenge",
          "540 Endregeln (9 Verfahren, 3 Familien, 20 Läufe)", "(200 Folgen, bei 120 Gegenständen 100 Folgen)", "160 Läufe mit 4 000 Auswertungen",
          "40 Läufe mit 16 000 Auswertungen")


def test_annahmen_tabelle_steht_wortgleich_in_der_readme():
    for zeile in TX.ANNAHMEN.strip().splitlines():
        assert zeile in README, zeile[:60]


def test_readme_nennt_keine_planungsbegriffe_und_keinen_live_link_auf_die_reihe():
    for wort in ("Stück ", "Fahrzeug", "Phase 0", "trägt", "tragen", "Saatwert", "Schwanz"):
        assert wort not in README, wort
        assert wort not in TX.EINLEITUNG + TX.EINFACH + TX.SO_FUNKTIONIERT + TX.ANNAHMEN + TX.VERFAHREN
    assert "streamlit.app" not in README.split("-->", 1)[1]            # Demos dieser Reihe sind nicht deployt: nur mit Namen genannt


def test_testzahl_der_readme():
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", str(ROOT / "tests")],
                         capture_output=True, text=True, cwd=str(ROOT), stdin=subprocess.DEVNULL).stdout
    zahl = int(re.search(r"(\d+) tests? collected", out).group(1))
    assert int(re.search(r"^(\d+) Tests \(pytest\)", README, re.M).group(1)) == zahl


def test_aussagen_nach_unabhaengiger_pruefung():
    """Sätze, die nach der unabhängigen Prüfung eingeschränkt oder ergänzt wurden."""
    # Sprung der Auftragszahl: auch in S liegt der Median der erzeugten Regel unter dem von ATC(k von n = 10), nach D1 ist der Unterschied nirgends belegt
    for fam in ("E", "M", "S"):
        zz = F.zelle("klein", B, fam, fam, 40)
        assert zz["gp_med"] < zz["atc_med"] and zz["urteil"]["urteil"] == "gleich"
    steht("In E, M und S liegt der Median der erzeugten Regel unter dem von ATC(k von n = 10); nach Regel D1 ist der Unterschied nirgends belegt")
    # gemischtes Training: 5 von 20 Instanzen aus der Testfamilie, die fremd trainierten Regeln haben keine
    assert M.MIX_JE_FAMILIE == 5 and M.mix_training_set(10, 0)[0].shape[0] == 4 * M.MIX_JE_FAMILIE == 20
    steht("Die gemischte Menge enthält 5 Instanzen der Testfamilie, die fremd trainierten Regeln keine")
    # Wechsel nur der Auftragszahl gegen Wechsel mit Familie: schlechter in 26 und 20 von 36 Zellen
    assert F.zaehlung_n_sprung("klein", B, False)[2] == 26 and F.zaehlung_n_sprung("gross", B, False)[2] == 20
    assert F.zaehlung_n_sprung("klein", B, True)[2] == 4 and F.zaehlung_n_sprung("gross", B, True)[2] == 0
    assert F.zaehlung_n_wechsel("klein", B)[2] == 3 and F.zaehlung_n_wechsel("gross", B)[2] == 1
    steht("(26 und 20 von 36 Zellen)", "in 54 von 72 Zellen schlechter")
    # PR2: 6 von 6 gleich, aber größtes Median-Delta +0,33 (weniger als 15 von 20 Läufen schlechter)
    assert V.de_pm(F.packen_extreme(("PR2",), "fremd")[1], 2) == "+0,33"
    steht("bei den zwei Einstellwerten ist das größte Median-Delta +0,33")
