"""Eingefrorene Messreihen (`rvw_precomputed.json`): Laden, Schema, Zellen, Zählungen.

Reue steht als Anteil in der Datei (0,05 = 5 %); Delta der Einplanung = Reue(erzeugte Regel) − Reue(ATC(k gelernt)), gepaart je Lauf.
Delta des Packens = Überschuss(Regel) − Überschuss(Best Fit) in Prozentpunkten. Urteile stehen nicht in der Datei, sie werden hier
aus den Einzelwerten der 20 Läufe gerechnet (`rvw_verdicts.urteil_d1`, `urteil_packen`)."""

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import median

import rvw_constants as C
from rvw_e_algorithm import K_GRID
from rvw_verdicts import urteil_d1, urteil_packen

DATEI = Path(__file__).resolve().parent / "rvw_precomputed.json"
N_TESTS = {"klein": (8, 10, 12), "gross": (30, 40, 60)}
N_TRAIN = {"klein": 10, "gross": 40}
URTEILE = ("besser", "gleich", "schlechter")


@lru_cache(maxsize=1)
def load() -> dict:
    with open(DATEI, encoding="utf-8") as fh:
        return json.load(fh)


def check_schema(data: dict) -> list[str]:
    """Liste der Schemafehler (leer = in Ordnung): Abschnitte, Zahl der Läufe, Zellen."""
    fehler = []
    for teil in ("meta", "fest", "wechsel", "menge", "mix", "packen", "packen_fest"):
        if teil not in data:
            fehler.append(f"Abschnitt {teil} fehlt")
    if fehler:
        return fehler
    zellen = {cell(f, n) for r in C.REGIMES for f in C.FAMILIES for n in N_TESTS[r]}
    for regime in C.REGIMES:
        runs = data["wechsel"][regime]
        if len(runs) != len(C.FAMILIES) * C.RUNS:
            fehler.append(f"wechsel {regime}: {len(runs)} Läufe")
        for run in runs:
            if set(run["atc"]) != zellen or set(run["res"]) != {str(b) for b in C.BUDGETS}:
                fehler.append(f"wechsel {regime} {run['fam']} {run['lauf']}: Zellen oder Budgets")
            for e in run["res"].values():
                if set(e["test"]) != zellen:
                    fehler.append(f"wechsel {regime} {run['fam']} {run['lauf']}: Testzellen")
        mix = data["mix"][regime]
        if len(mix) != C.RUNS:
            fehler.append(f"mix {regime}: {len(mix)} Läufe")
    for fam in C.FAMILIES:
        rows = data["menge"][fam]
        if Counter(r["m"] for r in rows) != Counter({m: C.RUNS for m in C.MENGEN}):
            fehler.append(f"menge {fam}: Zahl der Läufe je Trainingsmenge")
    pzellen = {pack_cell(f, n) for f in C.PACK_FAMILIES for n in C.PACK_NS}
    for fam in C.PACK_FAMILIES:
        methods = data["packen"][fam]["methods"]
        if set(methods) != set(C.PACK_METHODS):
            fehler.append(f"packen {fam}: Verfahren")
        for name, rows in methods.items():
            if len(rows) != C.RUNS or any(set(r["test"]) != pzellen for r in rows):
                fehler.append(f"packen {fam} {name}: Läufe oder Testmengen")
    return fehler


# ---------------------------------------------------------------- Hilfen
def cell(fam: str, n: int) -> str:
    return f"{fam}|{n}"


def pack_cell(fam: str, n: int) -> str:
    return f"{fam}|{n}"


def n_for(regime: str, lage: str) -> int:
    """Test-n zur Lage (kleiner, wie Training, größer) im Regime."""
    return N_TESTS[regime][C.LAGEN.index(lage)]


def quartile(values) -> tuple[float, float, float]:
    """(Q25, Median, Q75) mit linearer Interpolation."""
    v = sorted(float(x) for x in values)

    def q(a: float) -> float:
        pos = a * (len(v) - 1)
        lo = int(pos)
        hi = min(lo + 1, len(v) - 1)
        return v[lo] + (v[hi] - v[lo]) * (pos - lo)

    return q(0.25), q(0.5), q(0.75)


def zaehle(urteile) -> tuple[int, int, int]:
    """(besser, gleich, schlechter)."""
    u = list(urteile)
    return u.count("besser"), u.count("gleich"), u.count("schlechter")


def runs_of(regime: str, fam: str) -> list[dict]:
    return [r for r in load()["wechsel"][regime] if r["fam"] == fam]


# ---------------------------------------------------------------- Einplanung: eine Zelle
@lru_cache(maxsize=None)
def zelle(regime: str, budget: int, train_fam: str, test_fam: str, n: int) -> dict:
    """Die 20 Läufe (Training: Regime, Familie) auf der Testzelle (Familie, n): Reue der erzeugten Regel und von ATC(k gelernt) je Lauf,
    Mediane, Delta je Lauf, Urteil D1. n darf aus dem anderen Regime sein (n-Sprung)."""
    key = cell(test_fam, n)
    gp = [r["res"][str(budget)]["test"][key] for r in runs_of(regime, train_fam)]
    atc = [r["atc"][key] for r in runs_of(regime, train_fam)]
    delta = [a - b for a, b in zip(gp, atc)]
    return {"gp": gp, "atc": atc, "delta": delta, "gp_med": median(gp), "atc_med": median(atc), "urteil": urteil_d1(delta),
            "ref_sum": load()["fest"]["ref_sum"][key], "m_test": load()["fest"]["m_test"][key]}


def urteil_zelle(regime: str, budget: int, train_fam: str, test_fam: str, n: int) -> str:
    return zelle(regime, budget, train_fam, test_fam, n)["urteil"]["urteil"]


def zaehlung_familienwechsel(regime: str, budget: int, train_fam: str | None = None, n: int | None = None) -> tuple[int, int, int]:
    """Urteile über die Familienwechsel-Zellen des Regimes: Trainingsfamilie ≠ Testfamilie, alle drei Test-n (36 Zellen);
    mit `train_fam` nur diese Zeile (9 Zellen), mit `n` nur dieses Test-n."""
    ns = N_TESTS[regime] if n is None else (n,)
    trains = C.FAMILIES if train_fam is None else (train_fam,)
    return zaehle(urteil_zelle(regime, budget, a, b, m) for a in trains for b in C.FAMILIES if a != b for m in ns)


def zaehlung_eigene_zelle(regime: str, budget: int) -> tuple[int, int, int]:
    """Urteile der vier eigenen Zellen (Trainingsfamilie, Trainings-n)."""
    return zaehle(urteil_zelle(regime, budget, f, f, N_TRAIN[regime]) for f in C.FAMILIES)


def zaehlung_n_wechsel(regime: str, budget: int) -> tuple[int, int, int]:
    """Urteile der acht Zellen mit eigener Familie und anderem n desselben Regimes."""
    return zaehle(urteil_zelle(regime, budget, f, f, n) for f in C.FAMILIES for n in N_TESTS[regime] if n != N_TRAIN[regime])


def kippen(regime: str, budget: int) -> list[tuple[str, str]]:
    """Paare (Training, Test) beim Trainings-n: auf der eigenen Familie nicht schlechter als ATC(k), auf der fremden Familie schlechter."""
    n = N_TRAIN[regime]
    return [(a, b) for a in C.FAMILIES for b in C.FAMILIES
            if a != b and urteil_zelle(regime, budget, a, a, n) != "schlechter" and urteil_zelle(regime, budget, a, b, n) == "schlechter"]


def zaehlung_n_sprung(regime: str, budget: int, eigene: bool) -> tuple[int, int, int]:
    """Regeln und k aus `regime`, getestet auf den drei n des anderen Regimes: eigene Familie (12 Zellen) oder fremde Familien (36)."""
    anderes = "gross" if regime == "klein" else "klein"
    return zaehle(urteil_zelle(regime, budget, a, b, n) for a in C.FAMILIES for b in C.FAMILIES if (a == b) == eigene for n in N_TESTS[anderes])


def heatmap(regime: str, budget: int, n: int) -> dict:
    """4 × 4 (Zeile Trainingsfamilie, Spalte Testfamilie): Median-Reue der erzeugten Regel und von ATC(k), Urteil."""
    gp = [[zelle(regime, budget, a, b, n)["gp_med"] for b in C.FAMILIES] for a in C.FAMILIES]
    atc = [[zelle(regime, budget, a, b, n)["atc_med"] for b in C.FAMILIES] for a in C.FAMILIES]
    urt = [[urteil_zelle(regime, budget, a, b, n) for b in C.FAMILIES] for a in C.FAMILIES]
    return {"gp": gp, "atc": atc, "urteil": urt}


# ---------------------------------------------------------------- Einplanung: ATC(k)
def k_gelernt(regime: str, fam: str) -> float:
    """Häufigstes gelerntes k der 20 Läufe (Gleichstand: das kleinere)."""
    zahl = Counter(r["k"] for r in runs_of(regime, fam))
    return min(zahl, key=lambda k: (-zahl[k], k))


def k_kurve(fam: str, n: int) -> list[float]:
    """Reue von ATC je k des Gitters auf der Testzelle."""
    return load()["fest"]["atc_grid"][cell(fam, n)]


def k_rueckblick(fam: str, n: int) -> tuple[float, float]:
    """Bestes k im Nachhinein auf der Testzelle und seine Reue (Gleichstand: kleinstes k)."""
    kurve = k_kurve(fam, n)
    i = min(range(len(kurve)), key=lambda j: (kurve[j], j))
    return K_GRID[i], kurve[i]


def reue_fest(fam: str, n: int, k: float) -> float:
    return k_kurve(fam, n)[K_GRID.index(k)]


# ---------------------------------------------------------------- Einplanung: Trainingsmenge
@lru_cache(maxsize=None)
def menge(fam: str, m: int) -> dict:
    """Die 20 Läufe mit m Trainingsinstanzen: Q auf Training und Test, Overfitting = Q(Test) − Q(Training), je Lauf und als Quartile."""
    rows = [r for r in load()["menge"][fam] if r["m"] == m]
    qtr = [r["q_train"] for r in rows]
    qte = [r["q_test"] for r in rows]
    ueb = [b - a for a, b in zip(qtr, qte)]
    return {"q_train": qtr, "q_test": qte, "ueber": ueb, "q_train_q": quartile(qtr), "q_test_q": quartile(qte), "ueber_med": median(ueb),
            "laeufe": len(rows)}


# ---------------------------------------------------------------- Einplanung: gemischtes Training
@lru_cache(maxsize=None)
def mix(regime: str, budget: int, test_fam: str, n: int) -> dict:
    """Testzelle (Familie, n): gemischt trainierte Regel, ATC(k) der gemischten Menge, auf der Testfamilie trainierte Regel und der Median der
    drei Mediane der auf je einer anderen Familie trainierten Regeln."""
    key = cell(test_fam, n)
    runs = load()["mix"][regime]
    gp = [r["res"][str(budget)]["test"][key] for r in runs]
    atc = [r["atc"][key] for r in runs]
    eigen = zelle(regime, budget, test_fam, test_fam, n)["gp"]
    fremd = {a: zelle(regime, budget, a, test_fam, n)["gp_med"] for a in C.FAMILIES if a != test_fam}
    return {"mix": gp, "atc": atc, "eigen": eigen, "mix_med": median(gp), "atc_med": median(atc), "eigen_med": median(eigen),
            "fremd_med": median(fremd.values()), "fremd_je_familie": fremd, "urteil": urteil_d1([a - b for a, b in zip(gp, atc)])}


def zaehlung_mix(regime: str, budget: int) -> dict:
    """Über die 12 Testzellen des Regimes: wie oft die gemischt trainierte Regel schützt (mindestens ein Prozentpunkt unter dem Median der
    fremd trainierten), kostet (mindestens ein Prozentpunkt über der eigen trainierten) und das Urteil D1 gegen ATC(k der gemischten Menge)."""
    zellen = [mix(regime, budget, f, n) for f in C.FAMILIES for n in N_TESTS[regime]]
    return {"zellen": len(zellen),
            "schuetzt": sum(z["mix_med"] <= z["fremd_med"] - C.MIX_SCHWELLE for z in zellen),
            "kostet": sum(z["mix_med"] >= z["eigen_med"] + C.MIX_SCHWELLE for z in zellen),
            "d1": zaehle(z["urteil"]["urteil"] for z in zellen)}


# ---------------------------------------------------------------- Packen
@lru_cache(maxsize=None)
def packen(method: str, train_fam: str, test_fam: str, n: int) -> dict:
    """Die 20 Läufe eines Verfahrens (Training: Familie, 60 Gegenstände) auf der Testmenge (Familie, n): Delta je Lauf, Quartile, Urteil."""
    rows = load()["packen"][train_fam]["methods"][method]
    delta = [r["test"][pack_cell(test_fam, n)] for r in rows]
    urteil, med, neg, pos = urteil_packen(delta)
    q1, _, q3 = quartile(delta)
    return {"delta": delta, "median": med, "q1": q1, "q3": q3, "n_neg": neg, "n_pos": pos, "urteil": urteil,
            "train_median": median(r["train"] for r in rows)}


def zaehlung_packen(methods, art: str) -> tuple[int, int, int]:
    """Urteile über Zellen (Verfahren, Trainingsfamilie, Testmenge). art: "fremd" (andere Familie, n = 60), "n30", "n120" (eigene Familie),
    "eigen" (eigene Familie, n = 60), "fremd_n" (andere Familie und n = 30 oder 120)."""
    urteile = []
    for m in methods:
        for a in C.PACK_FAMILIES:
            if art == "fremd":
                ziele = [(b, 60) for b in C.PACK_FAMILIES if b != a]
            elif art == "fremd_n":
                ziele = [(b, n) for b in C.PACK_FAMILIES if b != a for n in (30, 120)]
            elif art == "eigen":
                ziele = [(a, 60)]
            else:
                ziele = [(a, int(art[1:]))]
            urteile += [packen(m, a, b, n)["urteil"] for b, n in ziele]
    return zaehle(urteile)


def packen_extreme(methods, art: str) -> tuple[float, float, int]:
    """(kleinstes, größtes Median-Delta, Zahl der Zellen mit negativem Median) über dieselben Zellen wie `zaehlung_packen`."""
    werte = []
    for m in methods:
        for a in C.PACK_FAMILIES:
            if art == "fremd":
                ziele = [(b, 60) for b in C.PACK_FAMILIES if b != a]
            elif art == "eigen":
                ziele = [(a, 60)]
            else:
                ziele = [(a, int(art[1:]))]
            werte += [packen(m, a, b, n)["median"] for b, n in ziele]
    return min(werte), max(werte), sum(w < 0 for w in werte)


def packen_fremd_median(methods, train_fam: str) -> float:
    """Median der Median-Deltas über die Fremdfamilien-Zellen (n = 60) einer Trainingsfamilie."""
    return median(packen(m, train_fam, b, 60)["median"] for m in methods for b in C.PACK_FAMILIES if b != train_fam)


def scan(fam: str) -> dict:
    return load()["packen"][fam]["scan"]


def ff_delta(test_fam: str, n: int) -> float:
    """Delta von First Fit gegen Best Fit auf der Testmenge (Prozentpunkte Überschuss)."""
    return load()["packen_fest"]["ff_delta"][pack_cell(test_fam, n)]


def wie_first_fit(method: str, train_fam: str) -> int:
    """Zahl der Läufe, deren Endregel auf beiden fremden Familien (n = 60) dasselbe Delta hat wie First Fit (auf 1e-6 Punkte)."""
    fremd = [b for b in C.PACK_FAMILIES if b != train_fam]
    rows = load()["packen"][train_fam]["methods"][method]
    return sum(all(abs(r["test"][pack_cell(b, 60)] - ff_delta(b, 60)) < 1e-6 for b in fremd) for r in rows)


# ---------------------------------------------------------------- Zusammenfassung zum Kopieren (rvw_tabellen.json)
def tabellen() -> dict:
    """Alle Zählungen und Mediane dieser Demo als kleine Tabelle (für die Demo zur Kostenfrage der Meta-Ebene; `rvw_tabellen.json`).
    Zählungen sind [besser, gleich, schlechter]; Reue als Anteil; Deltas des Packens in Prozentpunkten Überschuss."""
    paare = [(a, b) for a in C.FAMILIES for b in C.FAMILIES]
    ein = {"familienwechsel": {}, "eigene_zelle": {}, "n_wechsel_eigene_familie": {}, "kippen": {}, "n_sprung_eigene_familie": {},
           "n_sprung_fremde_familie": {}, "median_reue_trainings_n": {}}
    for r in C.REGIMES:
        for name, fn in (("familienwechsel", zaehlung_familienwechsel), ("eigene_zelle", zaehlung_eigene_zelle), ("n_wechsel_eigene_familie", zaehlung_n_wechsel)):
            ein[name][r] = {str(b): list(fn(r, b)) for b in C.BUDGETS}
        ein["kippen"][r] = {str(b): [f"{x}>{y}" for x, y in kippen(r, b)] for b in C.BUDGETS}
        ein["n_sprung_eigene_familie"][r] = {str(b): list(zaehlung_n_sprung(r, b, True)) for b in C.BUDGETS}
        ein["n_sprung_fremde_familie"][r] = {str(b): list(zaehlung_n_sprung(r, b, False)) for b in C.BUDGETS}
        ein["median_reue_trainings_n"][r] = {
            str(b): {f"{x}>{y}": [round(zelle(r, b, x, y, N_TRAIN[r])["gp_med"], 6), round(zelle(r, b, x, y, N_TRAIN[r])["atc_med"], 6),
                                  urteil_zelle(r, b, x, y, N_TRAIN[r])] for x, y in paare} for b in C.BUDGETS}
    menge_tab = {f: {str(m): {"overfitting": round(menge(f, m)["ueber_med"], 6), "q_test": round(menge(f, m)["q_test_q"][1], 6),
                              "q_training": round(menge(f, m)["q_train_q"][1], 6)} for m in C.MENGEN} for f in C.FAMILIES}
    mix_tab = {r: {str(b): {"zellen": zaehlung_mix(r, b)["zellen"], "schuetzt": zaehlung_mix(r, b)["schuetzt"], "kostet": zaehlung_mix(r, b)["kostet"],
                            "d1_gegen_atc": list(zaehlung_mix(r, b)["d1"])} for b in C.BUDGETS} for r in C.REGIMES}
    gruppen = {"baum_und_schablone": C.PACK_BAUM_SCHABLONE, "gewichtsvektor": C.PACK_GEWICHT, "PR": ("PR",), "PR2": ("PR2",)}
    pack_tab = {}
    for name, ms in gruppen.items():
        pack_tab[name] = {"verfahren": list(ms), "zaehlung": {art: list(zaehlung_packen(ms, art)) for art in ("eigen", "fremd", "n30", "n120")},
                          "median_delta_min_max": {art: [round(v, 6) for v in packen_extreme(ms, art)[:2]] for art in ("eigen", "fremd", "n30", "n120")},
                          "fremd_median_je_trainingsfamilie": {a: round(packen_fremd_median(ms, a), 6) for a in C.PACK_FAMILIES}}
    return {
        "meta": {
            "quelle": "rvw_precomputed.json (regel-verteilungswechsel-demo), Zufall SplitMix64", "laeufe_je_zelle": C.RUNS,
            "einplanung": {"auswertungen_suche": list(C.BUDGETS), "auswertungen_atc": C.ATC_EVALS, "regel": "D1: Anteil >= 0,75, Median 0,01, Wilcoxon p < 0,01",
                           "regime": {"klein": "Training n = 10, Test n = 8, 10, 12, je 200 Instanzen, Referenz exakt",
                                      "gross": "Training n = 40, Test n = 30, 40, 60, je 80 Instanzen, Referenz beste bekannte Folge"},
                           "trainingsmenge": "klein, 4 000 Auswertungen", "mix": "je 5 Trainingsinstanzen aus E, M, W, S"},
            "packen": {"auswertungen_suche": C.PACK_BUDGET, "auswertungen_gitter": dict(C.PACK_EVALS), "regel": "Median 0,2 Punkte und 15 von 20 Läufen",
                       "training": "20 Folgen mit 60 Gegenständen", "arten": {"eigen": "eigene Familie, n = 60", "fremd": "andere Familie, n = 60",
                                                                          "n30": "eigene Familie, n = 30", "n120": "eigene Familie, n = 120"}},
            "hinweis": "Die beiden Entscheidungsregeln nie in einer Zählung mischen.",
        },
        "einplanung": ein, "trainingsmenge": menge_tab, "mix": mix_tab, "packen": pack_tab,
    }
