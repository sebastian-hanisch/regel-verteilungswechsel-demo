"""Kennzahlen (Reue, Ähnlichkeit der Folgen, Entscheidungsregel D1, Knotenauswertungen, Nachbarschaft des ATC-Baums) und Verdikte.

Jedes Verdikt ist eine reine Funktion `verdict_*(...) -> (Art, Text)`; die App ruft `getattr(st, Art)(Text)`. Jede Zahl im Text kommt aus den
Eingaben der Funktion. Zähleinheit überall: Auswertungen (eine Regel auf den Trainingsinstanzen); Sekunden sind kein Befund."""

from statistics import median

import numpy as np

from rvw_e_algorithm import K_GRID, dispatch
from rvw_e_tree import mutate, ramp, tree_rule

ATC_EVALS = len(K_GRID)                    # 11 Auswertungen, um k einzustellen
D1_SHARE, D1_MEDIAN, D1_P = 0.75, 0.01, 0.01   # Entscheidungsregel D1 (vorab gesetzt): Anteil, Median (ein Prozentpunkt), Wilcoxon-p
RHO_THRESHOLD = 0.9                        # "ähnelt ATC": rho >= 0,9 und höher als gegen jede andere bekannte Regel
BAND_FACTOR = 1.10                         # "im 10-%-Band": Trainingssumme höchstens das 1,10-Fache der von ATC(k)
KNOWN_RULE_NAMES = ("SPT", "EDD", "WSPT", "MDD", "ATC")


# ---------------------------------------------------------------- Zahlen in Texten
def de(x: float, digits: int = 1) -> str:
    """Zahl mit Dezimalkomma und Leerzeichen als Tausendertrenner."""
    s = f"{x:,.{digits}f}"
    return s.replace(",", " ").replace(".", ",")


def ganz(x) -> str:
    return de(float(x), 0)


# ---------------------------------------------------------------- Kennzahlen
def regret(costs, ref) -> float:
    """Reue = Summe der Kosten / Summe der Referenz - 1 (Verhältnis der Summen über die Instanzen)."""
    return float(np.sum(costs) / np.sum(ref) - 1.0)


def instance_regret_median(costs, ref) -> float:
    """Median der Reue je Instanz (Kosten / Referenz - 1) über die Instanzen mit Referenz > 0; ohne solche Instanzen 0."""
    costs = np.asarray(costs, dtype=float)
    ref = np.asarray(ref, dtype=float)
    ok = ref > 0
    if not ok.any():
        return 0.0
    return float(np.median(costs[ok] / ref[ok] - 1.0))


def share_not_worse(costs_a, costs_b) -> float:
    """Anteil der Instanzen, auf denen a höchstens so viel kostet wie b."""
    return float(np.mean(np.asarray(costs_a) <= np.asarray(costs_b)))


def positions(seq):
    """Position (1..n) jedes Auftrags in den Reihenfolgen `seq` (m, n)."""
    seq = np.asarray(seq)
    pos = np.empty_like(seq)
    np.put_along_axis(pos, seq, np.arange(1, seq.shape[1] + 1)[None, :].repeat(seq.shape[0], 0), 1)
    return pos


def spearman_rho(pos_a, pos_b) -> float:
    """rho = 1 - 6 * Summe d^2 / (n (n^2 - 1)) für zwei Positionsvektoren ohne Bindungen."""
    n = len(pos_a)
    if n < 2:
        return 1.0
    d2 = sum((int(a) - int(b)) ** 2 for a, b in zip(pos_a, pos_b))
    return 1.0 - 6.0 * d2 / (n * (n * n - 1))


def rank_similarity(seq_a, seq_b) -> float:
    """Mittel der Spearman-rho der Positionsfolgen über die Instanzen (Reihenfolgen (m, n))."""
    pa, pb = positions(seq_a), positions(seq_b)
    n = pa.shape[1]
    if n < 2:
        return 1.0
    d2 = ((pa - pb) ** 2).sum(1)
    return float(np.mean(1.0 - 6.0 * d2 / (n * (n * n - 1))))


def evaluate_on_cell(rule, cell) -> dict:
    """Regel auf einer Testzelle `(p, w, d, ref)`: Kosten je Instanz, Reihenfolgen, Reue."""
    p, w, d, ref = cell
    costs, seq = dispatch(p, w, d, rule)
    return {"costs": costs, "seq": seq, "regret": regret(costs, ref)}


def node_evaluations(nodes: int, m: int, n: int) -> int:
    """Knotenauswertungen einer Auswertung: Knoten * m * n(n+1)/2 (der Baum wird je Schritt für jeden wartenden Auftrag gerechnet)."""
    return nodes * m * (n * (n + 1) // 2)


def count_trees(max_depth: int, unary: bool = False) -> int:
    """Zahl der Bäume bis zur Tiefe: 7 Blattarten (Konstante als eine Art), 6 zweistellige und wahlweise 2 einstellige Operatoren."""
    n = 7
    for _ in range(max_depth):
        n = 7 + (2 * n if unary else 0) + 6 * n * n
    return n


def evaluations_after(generations: int, pop: int = 50) -> int:
    """Auswertungen des GP nach so vielen Generationen: Anfangspopulation plus 50 je Generation."""
    return pop + pop * generations


def cost_factor(budget: int) -> float:
    """Auswertungen der Suche im Verhältnis zu den 11 Auswertungen von ATC(k)."""
    return budget / ATC_EVALS


# ---------------------------------------------------------------- Entscheidungsregel D1
def wilcoxon_exact(deltas) -> float:
    """Zweiseitiger p-Wert des Wilcoxon-Vorzeichen-Rang-Tests, exakt über alle 2^n Vorzeichenmuster (Nullen entfallen, Bindungen bekommen
    mittlere Ränge). Ohne Werte ungleich null: 1."""
    nz = [float(x) for x in deltas if x != 0]
    n = len(nz)
    if n == 0:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(nz[i]))
    rank2 = [0] * n                                   # doppelte Ränge (ganzzahlig auch bei Bindungen)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(nz[order[j + 1]]) == abs(nz[order[i]]):
            j += 1
        for q in range(i, j + 1):
            rank2[order[q]] = (i + 1) + (j + 1)
        i = j + 1
    total = sum(rank2)
    counts = [0] * (total + 1)
    counts[0] = 1
    for r in rank2:
        for s in range(total, r - 1, -1):
            counts[s] += counts[s - r]
    w_plus = sum(r for r, x in zip(rank2, nz) if x > 0)
    denom = 2 ** n
    lower = sum(counts[: w_plus + 1]) / denom
    upper = sum(counts[w_plus:]) / denom
    return min(1.0, 2.0 * min(lower, upper))


def d1_verdict(deltas) -> dict:
    """Entscheidungsregel D1 für gepaarte Differenzen Delta = Regret(Regel) - Regret(Gegner) (als Anteil, 0,01 = ein Prozentpunkt):
    "besser", wenn mindestens 75 % der Läufe Delta < 0 haben, der Median höchstens -0,01 ist und p < 0,01; "schlechter" spiegelbildlich;
    sonst "gleich". Ohne Läufe: "keine Daten"."""
    deltas = [float(x) for x in deltas]
    if not deltas:
        return {"urteil": "keine Daten", "share_neg": 0.0, "share_pos": 0.0, "median": 0.0, "p": 1.0, "n": 0}
    n = len(deltas)
    neg = sum(x < 0 for x in deltas) / n
    pos = sum(x > 0 for x in deltas) / n
    med = float(median(deltas))
    p = wilcoxon_exact(deltas)
    if neg >= D1_SHARE and med <= -D1_MEDIAN and p < D1_P:
        urteil = "besser"
    elif pos >= D1_SHARE and med >= D1_MEDIAN and p < D1_P:
        urteil = "schlechter"
    else:
        urteil = "gleich"
    return {"urteil": urteil, "share_neg": neg, "share_pos": pos, "median": med, "p": p, "n": n}


def count_verdicts(urteile) -> tuple[int, int, int]:
    """(besser, gleich, schlechter) einer Liste von D1-Urteilen."""
    urteile = list(urteile)
    return urteile.count("besser"), urteile.count("gleich"), urteile.count("schlechter")


# ---------------------------------------------------------------- Nachbarschaft des ATC-Baums
def neighbourhood(tree, train, test, n_mutants: int, rng, ops, max_depth: int = 6) -> dict:
    """Mutanten eines Baums, erzeugt wie in der (1+1)-Suche (`rvw_e_tree.mutate`). Vergleicht die Trainingssumme jedes Mutanten mit der des Baums
    (besser, gleich, schlechter), je Mutationsart, und prüft für die verbessernden, ob auch die Testsumme sinkt.
    `train` = (p, w, d), `test` = (p, w, d) oder None. Rückgabe: Zählungen gesamt und je Art, Verhältnisse Mutant / Baum."""
    base_rule = tree_rule(tree)
    f0 = float(dispatch(*train, base_rule)[0].sum())
    t0 = None if test is None else float(dispatch(*test, base_rule)[0].sum())
    kinds = {}
    ratios = []
    cache = {}
    total = {"n": 0, "better": 0, "same": 0, "worse": 0, "test_better": 0}
    for _ in range(n_mutants):
        child, kind = mutate(rng, tree, max_depth, ops)
        f = cache.get(child)
        if f is None:
            f = float(dispatch(*train, tree_rule(child))[0].sum())
            cache[child] = f
        row = kinds.setdefault(kind, {"n": 0, "better": 0, "same": 0, "worse": 0, "test_better": 0})
        ratios.append(f / f0 if f0 > 0 else 1.0)
        for target in (row, total):
            target["n"] += 1
            if f < f0:
                target["better"] += 1
            elif f == f0:
                target["same"] += 1
            else:
                target["worse"] += 1
        if f < f0 and t0 is not None and float(dispatch(*test, tree_rule(child))[0].sum()) < t0:
            row["test_better"] += 1
            total["test_better"] += 1
    return {"base_train": f0, "base_test": t0, "total": total, "kinds": kinds, "ratios": ratios}


def random_band(train, base_train: float, n_trees: int, rng, ops, factor: float = BAND_FACTOR) -> int:
    """Zahl der Zufallsbäume aus der Rampe, deren Trainingssumme höchstens das `factor`-Fache von `base_train` beträgt."""
    hits = 0
    for i in range(n_trees):
        if float(dispatch(*train, tree_rule(ramp(rng, i, ops)))[0].sum()) <= factor * base_train:
            hits += 1
    return hits


# ---------------------------------------------------------------- Verdikte
NO_DATA = ("info", "Keine Daten: Für diese Auswahl liegt keine Messung vor.")


def verdict_lauf(train_rule: float, train_atc: float, regret_rule: float, regret_atc: float, budget: int, k: float,
                 m_test: int = 200, test_cost_rule: float = 0.0, test_cost_atc: float = 0.0) -> tuple[str, str]:
    """Ein Lauf gegen ATC(k). Reue in Prozent; Delta = Regret Regel - Regret ATC in Prozentpunkten. Schwellen: Trainingssumme echt kleiner,
    Delta <= -1 (success), Delta >= 1 (warning), dazwischen info; Trainingssumme nicht kleiner: info."""
    if budget <= 0:
        return NO_DATA
    factor = de(cost_factor(budget), 1)
    kosten = f"Sie kostete das {factor}-Fache an Auswertungen ({ganz(budget)} gegen {ATC_EVALS})."
    if not train_rule < train_atc:
        return "info", (f"Bei {ganz(budget)} Auswertungen erreicht die Regel die Trainingssumme von ATC(k = {de(k, 2)}) nicht "
                        f"({ganz(train_rule)} gegen {ganz(train_atc)}); ATC(k) kostet {ATC_EVALS} Auswertungen.")
    kopf = f"In diesem einen Lauf ({ganz(budget)} Auswertungen) liegt die Regel auf dem Training unter ATC(k = {de(k, 2)}) ({ganz(train_rule)} gegen {ganz(train_atc)})"
    if regret_atc == 0:
        diff = test_cost_rule - test_cost_atc
        return "info", (f"{kopf}. Auf den {ganz(m_test)} zurückgehaltenen Instanzen trifft ATC(k) die Referenz genau, ein Regret in Prozent gegen ATC "
                        f"gibt es deshalb nicht; die Regel kostet dort {ganz(diff)} mehr (Summe {ganz(test_cost_rule)} gegen {ganz(test_cost_atc)}). {kosten}")
    delta = regret_rule - regret_atc
    reue = f"Regret {de(regret_rule, 2)} % gegen {de(regret_atc, 2)} %"
    schluss = "Ein Lauf ist kein Urteil; das Experiment „Was die Suche kostet und was sie bringt“ zählt über 20 Läufe."
    if delta <= -1.0:
        return "success", f"{kopf} und auch auf den {ganz(m_test)} zurückgehaltenen Instanzen ({reue}). {kosten} {schluss}"
    if delta >= 1.0:
        return "warning", f"{kopf}, auf den {ganz(m_test)} zurückgehaltenen Instanzen aber nicht ({reue}). {kosten} {schluss}"
    return "info", (f"{kopf}; auf den {ganz(m_test)} zurückgehaltenen Instanzen zeigt sich kein Unterschied von mindestens einem Prozentpunkt ({reue}). "
                    f"{kosten} {schluss}")


def verdict_kosten(besser: int, gleich: int, schlechter: int, zellen: int, budget: int, besser_fest: int, zellen_fest: int,
                   laeufe: int = 20) -> tuple[str, str]:
    """Zählung der D1-Urteile gegen ATC(k) über die Zellen. warning bei besser = 0, info bei 2 * besser < zellen, sonst success."""
    if zellen <= 0 or budget <= 0:
        return NO_DATA
    art = "warning" if besser == 0 else ("info" if 2 * besser < zellen else "success")
    mindestens = int(-(-D1_SHARE * laeufe // 1))
    return art, (f"Bei {ganz(budget)} Auswertungen (das {ganz(round(cost_factor(budget)))}-Fache der {ATC_EVALS} von ATC(k)) ist die gefundene Regel in "
                 f"{besser} von {zellen} Zellen besser als ATC(k), in {gleich} gleich, in {schlechter} schlechter (Zelle = Regime × Familie, je {laeufe} Läufe; "
                 f"besser = in mindestens {mindestens} von {laeufe} Läufen vorn, Median mindestens einen Prozentpunkt, Wilcoxon p < 0,01; gleich = nicht entschieden). "
                 f"Gegen die beste feste Regel (SPT, EDD, WSPT, MDD) ist sie in {besser_fest} von {zellen_fest} Zellen besser. "
                 "Gilt für diese Umsetzung, Tiefengrenze 6, 20 Trainingsinstanzen.")


def verdict_lesen(rhos: dict, exp_mit_schlupf: bool) -> tuple[str, str]:
    """Liest sich die Regel wie ATC? `rhos`: Name -> mittleres rho gegen SPT, EDD, WSPT, MDD, ATC. Ähnlich = rho gegen ATC >= 0,9 und
    höher als gegen jede andere Regel."""
    if not rhos or "ATC" not in rhos:
        return NO_DATA
    rho_atc = rhos["ATC"]
    andere = {k: v for k, v in rhos.items() if k != "ATC"}
    name_andere = max(andere, key=andere.get) if andere else None
    rho_andere = andere[name_andere] if andere else -1.0
    aehnlich = rho_atc >= RHO_THRESHOLD and rho_atc > rho_andere
    if aehnlich and exp_mit_schlupf:
        return "success", (f"Die Folgen der Regel ähneln ATC (ρ = {de(rho_atc, 3)}, höher als gegen {name_andere} mit {de(rho_andere, 3)}), "
                           "und der Baum enthält exp mit dem Schlupf darunter.")
    if aehnlich:
        return "info", (f"Die Folgen der Regel ähneln ATC (ρ = {de(rho_atc, 3)}, höher als gegen {name_andere} mit {de(rho_andere, 3)}), "
                        "die Form exp(−s/(k·p̄)) enthält der Baum nicht.")
    beste = max(rhos, key=rhos.get)
    return "info", (f"Nach der Vorabregel (ρ gegen ATC mindestens 0,9 und höher als gegen jede andere Regel) ähnelt die Regel ATC nicht: "
                    f"ρ gegen ATC = {de(rho_atc, 3)}, größtes ρ = {de(rhos[beste], 3)} gegen {beste}.")


def verdict_exp_form(mit_form: int, laeufe: int, zelle: str) -> tuple[str, str]:
    """Eingefrorene Zählung: Endbäume mit exp und Schlupf darunter."""
    if laeufe <= 0:
        return NO_DATA
    return "info", f"Mit exp im Operatorsatz enthalten {mit_form} von {laeufe} Endbäumen exp mit dem Schlupf darunter ({zelle})."


def verdict_suche(b11: int, g11: int, s11: int, bz: int, gz: int, sz: int, zellen: int, budget: int, laeufe: int = 20,
                  zellen_text: str = "Zelle = Trainingsfamilie × Testzelle im Regime klein") -> tuple[str, str]:
    """GP gegen (1+1)-Suche und gegen Zufallssuche über die Zellen (D1)."""
    if zellen <= 0 or budget <= 0:
        return NO_DATA
    text = (f"Bei {ganz(budget)} Auswertungen ist GP gegen die (1+1)-Suche in {b11} von {zellen} Zellen besser, {g11} gleich, {s11} schlechter; "
            f"gegen die Zufallssuche in {bz} besser, {gz} gleich, {sz} schlechter ({zellen_text}, je {laeufe} Läufe; gleich = nicht entschieden). ")
    if b11 + s11 == 0:
        text += ("Zwischen der Population mit Kreuzung und der einfachen (1+1)-Suche ist in dieser Umsetzung (Tiefengrenze 6, 20 Trainingsinstanzen) "
                 "nach der Entscheidungsregel kein Unterschied zu sehen, das heißt nicht: gleich gut. ")
    else:
        text += f"Zwischen Population und (1+1)-Suche zeigt sich in {b11 + s11} von {zellen} Zellen ein Unterschied. "
    text += "Die Basislinien benutzen hier kein Sprachmodell; das ist ein Analogon zu Zhang u. a. 2024, keine Wiederholung ihrer Messung."
    return "info", text


def verdict_nachbarschaft(n: int, besser: int, gleich: int, schlechter: int, test_besser: int) -> tuple[str, str]:
    """Mutanten des ATC-Baums: Zählung auf dem Training und Übertragung der verbessernden auf den Test."""
    if n <= 0:
        return NO_DATA
    return "info", (f"Von {ganz(n)} Mutanten des ATC-Baums verbessern {ganz(besser)} ({de(100.0 * besser / n, 1)} %) die Trainingssumme, "
                    f"{ganz(gleich)} lassen sie unverändert, {ganz(schlechter)} verschlechtern sie; von den verbessernden verbessern "
                    f"{ganz(test_besser)} auch die Testsumme.")


def verdict_impfung(anteil_training: float, besser_test_zellen: int, zellen: int, besser_gegen_ungeimpft: int, budget: int) -> tuple[str, str]:
    """ATC als Startbaum: Anteil der Läufe mit Trainingssumme unter ATC(k) (in Prozent), D1-Zählungen auf der Testzelle."""
    if zellen <= 0 or budget <= 0:
        return NO_DATA
    return "info", (f"Mit ATC als Startbaum liegt die Regel bei {ganz(budget)} Auswertungen in {de(anteil_training, 0)} % der Läufe auf dem Training unter ATC(k); "
                    f"auf der Testzelle ist sie in {besser_test_zellen} von {zellen} Zellen besser als ATC(k) und in {besser_gegen_ungeimpft} von {zellen} "
                    "besser als GP ohne Startbaum (Zelle = Regime × Familie, je 20 Läufe). Die Startbaum-Variante rechnet zugleich mit dem Operatorsatz mit exp, "
                    "GP ohne Startbaum mit dem Basissatz: beides ist in diesem Vergleich vermengt.")


def verdict_tiefe(zeilen: list[dict]) -> tuple[str, str]:
    """Baumgröße. `zeilen`: je Tiefengrenze {"dmax", "nodes" (Liste je Familie), "q_test" (Liste je Familie), "over_w" (Überanpassung Familie W)}."""
    if len(zeilen) < 2:
        return NO_DATA
    first, last = zeilen[0], zeilen[-1]
    over = ", ".join(f"{z['over_w']:+.3f}".replace(".", ",") for z in zeilen)
    tiefen = ", ".join(str(z["dmax"]) for z in zeilen)
    return "info", (f"Mit Tiefengrenze {first['dmax']} haben die Endregeln im Median {ganz(min(first['nodes']))} bis {ganz(max(first['nodes']))} Knoten und ein Q auf dem Test "
                    f"von {de(min(first['q_test']), 3)} bis {de(max(first['q_test']), 3)}, mit Tiefengrenze {last['dmax']} {ganz(min(last['nodes']))} bis "
                    f"{ganz(max(last['nodes']))} Knoten und ein Q von {de(min(last['q_test']), 3)} bis {de(max(last['q_test']), 3)} "
                    f"(Überanpassung in Familie W: {over} bei Tiefe {tiefen}).")


def verdict_hand(kosten: dict, optimum: float) -> tuple[str, str]:
    """Handbeispiel: Kosten der Regeln auf einer Instanz gegen das Optimum. Keine Aussage über Verfahren."""
    if not kosten:
        return NO_DATA
    teile = ", ".join(f"{name} {ganz(c)}" for name, c in sorted(kosten.items(), key=lambda kv: (kv[1], kv[0])))
    treffer = [name for name, c in kosten.items() if c == optimum]
    return "info", (f"Kosten auf dieser einen Instanz: {teile}; das Optimum ist {ganz(optimum)} "
                    f"({'erreicht von ' + ', '.join(sorted(treffer)) if treffer else 'von keiner der Regeln erreicht'}). "
                    "Vier Aufträge sind ein Rechenbeispiel zum Nachvollziehen, kein Befund über die Regeln; hier läuft keine Suche.")
