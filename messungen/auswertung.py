"""Druckt alle Zählungen und Tabellen der Neumessung aus `rvw_precomputed.json` (Grundlage der README und des Bauberichts).

Aufruf vom Ordner der Demo:  python messungen/auswertung.py > messungen/ausgabe_auswertung.txt"""

import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rvw_constants as C  # noqa: E402
import rvw_frozen as F  # noqa: E402


def pc(x):
    return f"{100 * x:.2f}"


def main():
    d = F.load()
    print("Schema:", F.check_schema(d) or "in Ordnung")
    print("\n== Familienwechsel (36 Zellen je Regime), eigene Zelle (4), n-Wechsel eigene Familie (8), Kippen: besser/gleich/schlechter")
    for regime in C.REGIMES:
        for b in C.BUDGETS:
            print(regime, b, "Familienwechsel", F.zaehlung_familienwechsel(regime, b), "eigene Zelle", F.zaehlung_eigene_zelle(regime, b),
                  "n-Wechsel", F.zaehlung_n_wechsel(regime, b), "Kippen", len(F.kippen(regime, b)), F.kippen(regime, b))
            print("   je Trainingsfamilie:", {a: F.zaehlung_familienwechsel(regime, b, a) for a in C.FAMILIES},
                  " nur Trainings-n:", F.zaehlung_familienwechsel(regime, b, n=F.N_TRAIN[regime]))
    print("\n== Median-Reue in % (erzeugte Regel / ATC(k)), Trainings-n, B = 16000; Zeile Training, Spalte Test; Urteil")
    for regime in C.REGIMES:
        n = F.N_TRAIN[regime]
        for a in C.FAMILIES:
            print(regime, a, "  ".join(f"{b}: {pc(F.zelle(regime, 16000, a, b, n)['gp_med'])}/{pc(F.zelle(regime, 16000, a, b, n)['atc_med'])} "
                                       f"{F.urteil_zelle(regime, 16000, a, b, n)[:2]}" for b in C.FAMILIES))
    print("\n== Summe der Referenz je Zelle, Anteil Referenz 0")
    for key, v in d["fest"]["ref_sum"].items():
        print(key, v, d["fest"]["opt_zero"][key])
    print("\n== ATC: bestes k im Nachhinein je Zelle (k, Reue %), häufigstes gelerntes k je Regime")
    for f in C.FAMILIES:
        print(f, {n: (F.k_rueckblick(f, n)[0], pc(F.k_rueckblick(f, n)[1])) for r in C.REGIMES for n in F.N_TESTS[r]},
              "gelernt:", {r: F.k_gelernt(r, f) for r in C.REGIMES},
              "Median gelernt:", {r: median(x["k"] for x in F.runs_of(r, f)) for r in C.REGIMES})
    print("ATC M n=40: k=1", pc(F.reue_fest("M", 40, 1.0)), "k=2", pc(F.reue_fest("M", 40, 2.0)))
    print("\n== n-Sprung: Regeln und k aus Regime X auf den n des anderen Regimes: eigene Familie (12) / fremde (36)")
    for regime in C.REGIMES:
        for b in C.BUDGETS:
            print(regime, "->", "anderes", b, F.zaehlung_n_sprung(regime, b, True), F.zaehlung_n_sprung(regime, b, False))
    for regime in C.REGIMES:
        other = "gross" if regime == "klein" else "klein"
        for f in C.FAMILIES:
            print(regime, f, {n: (pc(F.zelle(regime, 16000, f, f, n)["gp_med"]), pc(F.zelle(regime, 16000, f, f, n)["atc_med"]),
                                  F.urteil_zelle(regime, 16000, f, f, n), round(F.zelle(regime, 16000, f, f, n)["urteil"]["share_neg"], 2),
                                  round(F.zelle(regime, 16000, f, f, n)["urteil"]["p"], 4)) for n in F.N_TESTS[other]})
    print("\n== Trainingsmenge (klein, B = 4000): Median Overfitting, Median Q(Test), Median Q(Training)")
    for f in C.FAMILIES:
        print(f, {m: (round(F.menge(f, m)["ueber_med"], 3), round(F.menge(f, m)["q_test_q"][1], 3), round(F.menge(f, m)["q_train_q"][1], 3)) for m in C.MENGEN})
    print("\n== Gemischtes Training: Zählung je Regime und Budget; Zellen beim Trainings-n (mix / eigen / fremd / ATC mix, Urteil)")
    for regime in C.REGIMES:
        for b in C.BUDGETS:
            print(regime, b, F.zaehlung_mix(regime, b))
        for f in C.FAMILIES:
            for n in F.N_TESTS[regime]:
                x = F.mix(regime, 16000, f, n)
                print("  ", regime, f, n, pc(x["mix_med"]), pc(x["eigen_med"]), pc(x["fremd_med"]), pc(x["atc_med"]), x["urteil"]["urteil"],
                      {a: pc(v) for a, v in x["fremd_je_familie"].items()})
        print("   gelerntes k der Mischung:", sorted(r["k"] for r in d["mix"][regime]))
    print("\n== Packen: Zählungen besser/gleich/schlechter")
    gruppen = {"Baum+Schablone (5)": C.PACK_BAUM_SCHABLONE, "Gewichtsvektor (2)": C.PACK_GEWICHT, "alle 7 Suchverfahren": C.PACK_SUCHE, "PR": ("PR",), "PR2": ("PR2",)}
    for name, ms in gruppen.items():
        print(name, {art: F.zaehlung_packen(ms, art) for art in ("eigen", "fremd", "n30", "n120", "fremd_n")},
              {art: tuple(round(v, 3) if isinstance(v, float) else v for v in F.packen_extreme(ms, art)) for art in ("fremd", "n30", "n120")})
        print("   Median der Fremd-Mediane je Trainingsfamilie:", {a: round(F.packen_fremd_median(ms, a), 3) for a in C.PACK_FAMILIES})
    for m in C.PACK_METHODS:
        for a in C.PACK_FAMILIES:
            print("  ", m, a, {f"{b}|{n}": (round(F.packen(m, a, b, n)["median"], 2), F.packen(m, a, b, n)["urteil"][:2]) for b in C.PACK_FAMILIES for n in C.PACK_NS},
                  "Training", round(F.packen(m, a, a, 60)["train_median"], 2))
    print("Scan FF = BF:", {a: F.scan(a) for a in C.PACK_FAMILIES})
    print("First Fit gegen Best Fit je Testmenge:", {k: round(v, 3) for k, v in d["packen_fest"]["ff_delta"].items()})
    print("Best Fit, Überschuss in %:", {k: round(v, 2) for k, v in d["packen_fest"]["bf_ueberschuss"].items()})
    print("Läufe mit demselben Delta wie First Fit auf beiden Fremdfamilien (n = 60):")
    for a in C.PACK_FAMILIES:
        print("  ", a, {m: F.wie_first_fit(m, a) for m in C.PACK_METHODS})
    print("\n== Einzelwerte für die README")
    for regime, a, b in (("klein", "E", "M"), ("klein", "E", "W"), ("klein", "W", "E"), ("gross", "E", "W"), ("gross", "E", "M")):
        z = F.zelle(regime, 16000, a, b, F.N_TRAIN[regime])
        print(regime, a, b, pc(z["gp_med"]), pc(z["atc_med"]), z["urteil"])
    for b in C.BUDGETS:
        print("zusammen schlechter bei", b, sum(F.zaehlung_familienwechsel(r, b)[2] for r in C.REGIMES), "besser", sum(F.zaehlung_familienwechsel(r, b)[0] for r in C.REGIMES))


if __name__ == "__main__":
    main()
