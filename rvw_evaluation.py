"""Auswertung: Kennzahlen (Reue, Kostenverhältnis Q, Überschuss), die beiden Handbeispiele und die Beispielinstanz der Primäransicht.

Die Zählungen über die eingefrorenen Läufe stehen in `rvw_frozen.py`, die Urteile und Verdikt-Sätze in `rvw_verdicts.py`."""

import numpy as np

import rvw_e_algorithm as A
import rvw_e_exact as X
import rvw_e_tree as T
import rvw_frozen as F
import rvw_p_algorithm as PA
import rvw_scenario as S

DP_MAX_N = 12                                  # Optimum der Beispielinstanz nur bis n = 12 (Teilmengen-Rekursion)


# ---------------------------------------------------------------- Kennzahlen
def reue(kosten, referenz) -> float | None:
    """Reue = Summe der Kosten / Summe der Referenz − 1 (Verhältnis der Summen, nicht Mittel der Verhältnisse); bei Referenzsumme 0 nicht definiert."""
    ref = float(np.sum(referenz))
    if ref <= 0:
        return None
    return float(np.sum(kosten)) / ref - 1.0


def q_verhaeltnis(kosten_regel, kosten_atc) -> float | None:
    """Q = Summe der Kosten der Regel / Summe der Kosten von ATC(k); bei Nenner 0 nicht definiert."""
    nenner = float(np.sum(kosten_atc))
    if nenner <= 0:
        return None
    return float(np.sum(kosten_regel)) / nenner


def ueberschuss(behaelter, schranke) -> float:
    """Überschuss in Prozent: Mittel über die Folgen von Behälterzahl / untere Schranke, minus 1, mal 100."""
    return 100.0 * (float(np.mean(np.asarray(behaelter, dtype=float) / np.asarray(schranke, dtype=float))) - 1.0)


# ---------------------------------------------------------------- Handbeispiel A (Einplanung)
def _hand_rules() -> dict:
    return {"EDD": A.rule_edd, "WSPT": A.rule_wspt, "SD": T.tree_rule(T.MOTIF_TREE)}


def hand_einplanung() -> dict:
    """Vier Instanzen mal drei Regeln: Folge (1-basiert), Kosten, Optimum; dazu Summen und Reue für Training und Test."""
    rules = _hand_rules()
    rows = {}
    for name, (p, w, d) in {**S.HAND_TRAIN, **S.HAND_TEST}.items():
        arr = tuple(np.array([x], dtype=float) for x in (p, w, d))
        opt, opt_seq = X.optimum_folge(p, w, d)
        row = {"p": p, "w": w, "d": d, "optimum": int(opt), "opt_folge": [j + 1 for j in opt_seq], "regeln": {}}
        for rname, rule in rules.items():
            cost, seq = A.dispatch(*arr, rule)
            row["regeln"][rname] = {"folge": [int(j) + 1 for j in seq[0]], "kosten": int(cost[0])}
        rows[name] = row
    out = {"instanzen": rows}
    for teil, namen in (("training", S.HAND_TRAIN), ("test", S.HAND_TEST)):
        ref = sum(rows[n]["optimum"] for n in namen)
        summe = {r: sum(rows[n]["regeln"][r]["kosten"] for n in namen) for r in S.HAND_RULES}
        out[teil] = {"summe": summe, "referenz": ref, "reue": {r: summe[r] / ref - 1.0 for r in S.HAND_RULES}}
    out["gewaehlt"] = min(S.HAND_RULES, key=lambda r: out["training"]["summe"][r])
    return out


# ---------------------------------------------------------------- Handbeispiel B (Packen)
def _pack_hand_rules() -> dict:
    return {"Best Fit": PA.score_bf, "Lückenziel a = 2": PA.score_pr(S.PACK_HAND_A), "First Fit": PA.score_ff}


def hand_packen() -> dict:
    """Vier Folgen mal drei Regeln bei Kapazität 10: Behälterzahl und Zuordnung; untere Schranke, Optimum; Überschuss und Delta gegen Best Fit."""
    cap = S.PACK_HAND_CAPACITY
    rules = _pack_hand_rules()
    rows = {}
    for name, items in {**S.PACK_HAND_TRAIN, **S.PACK_HAND_TEST}.items():
        sizes = np.array([items], dtype=np.int64)
        row = {"folge": items, "schranke": int(PA.lower_bound(sizes, cap)[0]), "optimum": int(PA.opt_dp(items, cap)), "regeln": {}}
        for rname, fn in rules.items():
            bins, assign = PA.simulate(sizes, fn, want_assign=True, capacity=cap)
            row["regeln"][rname] = {"behaelter": int(bins[0]), "zuordnung": [int(j) + 1 for j in assign[0]]}
        rows[name] = row
    out = {"folgen": rows}
    for teil, namen in (("training", S.PACK_HAND_TRAIN), ("test", S.PACK_HAND_TEST)):
        ues = {r: ueberschuss([rows[n]["regeln"][r]["behaelter"] for n in namen], [rows[n]["schranke"] for n in namen]) for r in S.PACK_HAND_RULES}
        out[teil] = {"behaelter": {r: sum(rows[n]["regeln"][r]["behaelter"] for n in namen) for r in S.PACK_HAND_RULES}, "ueberschuss": ues,
                     "delta": {r: ues[r] - ues["Best Fit"] for r in S.PACK_HAND_RULES}}
    out["gewaehlt"] = min(S.PACK_HAND_RULES, key=lambda r: out["training"]["behaelter"][r])
    return out


# ---------------------------------------------------------------- Beispielinstanz (Primäransicht)
def _spur(p, w, d, folge) -> dict:
    """Ablauf einer Reihenfolge auf einer Instanz: Start, Ende, Verspätung und Kosten je Auftrag in der Reihenfolge der Folge."""
    t = 0.0
    schritte = []
    for j in folge:
        ende = t + p[j]
        spaet = max(ende - d[j], 0.0)
        schritte.append({"auftrag": int(j) + 1, "start": t, "ende": ende, "frist": float(d[j]), "gewicht": float(w[j]), "verspaetung": spaet,
                         "kosten": float(w[j] * spaet)})
        t = ende
    return {"folge": [int(j) + 1 for j in folge], "schritte": schritte, "kosten": float(sum(s["kosten"] for s in schritte))}


def beispiel(regime: str, train_fam: str, test_fam: str, n: int, lauf: int, budget: int, seed: int) -> dict:
    """Eine frische Instanz der Testfamilie mit n Aufträgen; darauf die erzeugte Regel des Laufs (Training: Regime, Familie, Budget), ATC mit dem
    in diesem Lauf gelernten k und, bis n = 12, eine optimale Folge."""
    run = F.runs_of(regime, train_fam)[lauf]
    eintrag = run["res"][str(budget)]
    tree = T.tree_from_json(eintrag["tree"])
    p, w, d = S.beispiel_instanz(test_fam, n, seed)
    spuren = {}
    for name, rule in (("Erzeugte Regel", T.tree_rule(tree)), ("ATC(k)", A.rule_atc(run["k"]))):
        _, seq = A.dispatch(p, w, d, rule)
        spuren[name] = _spur(p[0], w[0], d[0], seq[0])
    optimum = None
    if n <= DP_MAX_N:
        _, opt_seq = X.optimum_folge(p[0], w[0], d[0])
        spuren["Optimum"] = _spur(p[0], w[0], d[0], opt_seq)
        optimum = spuren["Optimum"]["kosten"]
    return {"p": [int(x) for x in p[0]], "w": [int(x) for x in w[0]], "d": [int(x) for x in d[0]], "n": n, "k": run["k"], "baum": eintrag["text"],
            "knoten": eintrag["size"], "tiefe": eintrag["depth"], "spuren": spuren, "optimum": optimum}
