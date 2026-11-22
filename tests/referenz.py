"""Unabhängige Rechenwege für die Orakel-Tests: reine Python-Schleifen mit Brüchen, Aufzählung, ein skalarer Baum-Interpreter.

Nichts hier importiert den Kern der Demo; die Tests vergleichen den Kern mit diesen Funktionen."""

import itertools
import math
from fractions import Fraction as Fr


# ---------------------------------------------------------------- Einplanung
def kosten(p, w, d, folge):
    """Summe w_j * max(0, C_j - d_j) einer Reihenfolge (0-basiert)."""
    t = 0
    summe = 0
    for j in folge:
        t += p[j]
        summe += w[j] * max(0, t - d[j])
    return summe


def prio(regel, p, w, d, t, rest_p):
    """Prioritätswert eines Auftrags (kleinster zuerst). Brüche für EDD, WSPT, SD, MDD, SPT; Gleitkomma für ATC(k) ("ATC", k)."""
    s = d - t - p
    if regel == "SPT":
        return Fr(p)
    if regel == "EDD":
        return Fr(d)
    if regel == "WSPT":
        return Fr(p, w)
    if regel == "MDD":
        return Fr(max(d, t + p))
    if regel == "SD":
        return Fr(max(p, s), w)
    if isinstance(regel, tuple) and regel[0] == "ATC":
        pb = sum(rest_p) / len(rest_p)
        return -(w / p) * math.exp(-max(s, 0) / (regel[1] * pb))
    raise ValueError(regel)


def einplanen(regel, p, w, d):
    """Reine Schleife: je Schritt den wartenden Auftrag mit dem kleinsten Wert, Gleichstand kleinster Index.
    Rückgabe: Folge (0-basiert), Zahl der Schritte mit Gleichstand an der Spitze."""
    rest = list(range(len(p)))
    t = 0
    folge = []
    gleich = 0
    while rest:
        rest_p = [p[j] for j in rest]
        werte = {j: prio(regel, p[j], w[j], d[j], t, rest_p) for j in rest}
        kleinster = min(werte.values())
        if sum(1 for j in rest if werte[j] == kleinster) > 1:
            gleich += 1
        j = min(rest, key=lambda x: (werte[x], x))
        folge.append(j)
        rest.remove(j)
        t += p[j]
    return folge, gleich


def optimum_aufzaehlung(p, w, d):
    """Kleinste Kosten über alle Permutationen."""
    return min(kosten(p, w, d, f) for f in itertools.permutations(range(len(p))))


def baum_wert(node, env):
    """Skalarer Interpreter eines Baums der Einplanung (verschachtelte Tupel; geschützte Division: |b| <= 1e-6 gibt 1)."""
    if isinstance(node, str):
        return float(env[node])
    if isinstance(node, (int, float)):
        return float(node)
    op, a, b = node[0], baum_wert(node[1], env), baum_wert(node[2], env)
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return a / b if abs(b) > 1e-6 else 1.0
    if op == "min":
        return min(a, b)
    if op == "max":
        return max(a, b)
    raise ValueError(op)


def einplanen_baum(tree, p, w, d):
    """Einplanen mit einem Baum über den skalaren Interpreter; nicht endliche Werte zählen als 1e300."""
    rest = list(range(len(p)))
    t = 0.0
    folge = []
    while rest:
        pb = sum(p[j] for j in rest) / len(rest)
        werte = {}
        for j in rest:
            v = baum_wert(tree, {"p": p[j], "w": w[j], "d": d[j], "s": d[j] - t - p[j], "t": t, "pb": pb})
            werte[j] = v if math.isfinite(v) else 1e300
        j = min(rest, key=lambda x: (werte[x], x))
        folge.append(j)
        rest.remove(j)
        t += p[j]
    return folge


# ---------------------------------------------------------------- Packen
def packen(gegenstaende, regel, kapazitaet, a=0):
    """Reine Schleife mit Brüchen: Bewertung je zulässigem offenem Behälter und für den leeren (steht zuletzt); höchste Bewertung gewinnt,
    Gleichstand kleinster Index. Regeln: "BF" (-g), "FF" (-Index / (offene + 1)), "PR" (-|g - a|, a in Größeneinheiten).
    Rückgabe: (Behälterzahl, Zuordnung 0-basiert, Füllstände)."""
    gefuellt = []
    zuordnung = []
    for s in gegenstaende:
        kand = [(j, kapazitaet - f) for j, f in enumerate(gefuellt) if kapazitaet - f >= s] + [(len(gefuellt), kapazitaet)]

        def wert(jr):
            j, r = jr
            g = r - s
            return {"BF": Fr(-g), "PR": -abs(Fr(g) - Fr(a)), "FF": Fr(-j, len(gefuellt) + 1)}[regel]

        j, _ = max(kand, key=lambda jr: (wert(jr), -jr[0]))
        if j == len(gefuellt):
            gefuellt.append(0)
        gefuellt[j] += s
        zuordnung.append(j)
    return len(gefuellt), zuordnung, gefuellt


def packen_optimum(gegenstaende, kapazitaet):
    """Aufzählung aller Zerlegungen: jeder Gegenstand in einen bestehenden oder einen neuen Behälter."""
    n = len(gegenstaende)
    beste = [n]

    def rek(i, fuell):
        if len(fuell) >= beste[0]:
            return
        if i == n:
            beste[0] = len(fuell)
            return
        for k in range(len(fuell)):
            if fuell[k] + gegenstaende[i] <= kapazitaet:
                fuell[k] += gegenstaende[i]
                rek(i + 1, fuell)
                fuell[k] -= gegenstaende[i]
        fuell.append(gegenstaende[i])
        rek(i + 1, fuell)
        fuell.pop()

    rek(0, [])
    return beste[0]


# ---------------------------------------------------------------- Statistik
def wilcoxon_rangsumme(delta):
    """Exakter zweiseitiger p-Wert des Wilcoxon-Vorzeichen-Rang-Tests ohne Bindungen und ohne Nullen, über die Verteilung der Rangsumme."""
    d = [x for x in delta if x != 0]
    n = len(d)
    betraege = sorted(abs(x) for x in d)
    assert len(set(betraege)) == n, "nur ohne Bindungen"
    rang = {b: i + 1 for i, b in enumerate(betraege)}
    w_plus = sum(rang[abs(x)] for x in d if x > 0)
    gesamt = n * (n + 1) // 2
    verteilung = [0] * (gesamt + 1)
    verteilung[0] = 1
    for r in range(1, n + 1):
        neu = verteilung[:]
        for s in range(gesamt + 1 - r):
            neu[s + r] += verteilung[s]
        verteilung = neu
    t = min(w_plus, gesamt - w_plus)
    return min(1.0, 2.0 * sum(verteilung[: t + 1]) / 2 ** n)
