"""Kern der Einplanung (nur numpy): Kosten einer Reihenfolge, Einplanen mit einer Prioritätsregel, die fünf bekannten Regeln, ATC(k) einstellen.

Konventionen: Der Auftrag mit dem KLEINSTEN Prioritätswert kommt als Nächster; Gleichstand: kleinster Index; nicht endliche Werte (nan, +-inf)
zählen als 1e300. Jede Regel ist eine Funktion `f(p, w, d, s, t, pb)` über Arrays der Form (m, n): s = d - t - p (Schlupf), t = aktuelle Zeit
je Instanz (m, 1), pb = mittlere Dauer der noch wartenden Aufträge (m, 1). Eine Instanzmenge ist `(p, w, d)` mit float64-Arrays (m, n)."""

import numpy as np

K_GRID = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)   # 11 Werte: ATC(k) einstellen kostet 11 Auswertungen
NOT_FINITE = 1e300


def cost_of_sequence(p, w, d, seq):
    """Summe w_j * max(0, C_j - d_j) je Instanz für Reihenfolgen `seq` (m, n) ganzer Zahlen."""
    ps = np.take_along_axis(p, seq, 1)
    ws = np.take_along_axis(w, seq, 1)
    ds = np.take_along_axis(d, seq, 1)
    return (ws * np.maximum(np.cumsum(ps, 1) - ds, 0.0)).sum(1)


def dispatch(p, w, d, priority):
    """Einplanen mit Prioritätsregel, alle m Instanzen zugleich. Rückgabe: Kosten (m,), Reihenfolge (m, n).

    Hat `priority` eine Methode `bind(p, w, d)` (Baumregel), liefert diese eine Schrittfunktion `(s, t, pb)`; Teilbäume ohne s, t und pb
    werden dann nur einmal gerechnet. Das Ergebnis ist dasselbe wie beim Aufruf `priority(p, w, d, s, t, pb)` in jedem Schritt."""
    m, n = p.shape
    waiting = np.ones((m, n), dtype=bool)
    t = np.zeros(m)
    seq = np.empty((m, n), dtype=np.int64)
    rows = np.arange(m)
    cost = np.zeros(m)
    psum = p.sum(1)
    with np.errstate(all="ignore"):
        step_fn = priority.bind(p, w, d) if hasattr(priority, "bind") else None
        for step in range(n):
            pb = (psum / (n - step))[:, None]
            tt = t[:, None]
            s = d - tt - p
            val = step_fn(s, tt, pb) if step_fn is not None else priority(p, w, d, s, tt, pb)
            val = np.broadcast_to(val, (m, n))
            bad = ~np.isfinite(val)
            if bad.any():
                val = np.where(bad, NOT_FINITE, val)
            val = np.where(waiting, val, np.inf)
            j = val.argmin(1)                      # argmin nimmt bei Gleichstand den kleinsten Index
            pj = p[rows, j]
            t = t + pj
            cost += w[rows, j] * np.maximum(t - d[rows, j], 0.0)
            waiting[rows, j] = False
            psum = psum - pj
            seq[:, step] = j
    return cost, seq


def rule_spt(p, w, d, s, t, pb):
    """Kürzeste Dauer zuerst."""
    return p


def rule_edd(p, w, d, s, t, pb):
    """Früheste Frist zuerst."""
    return d


def rule_wspt(p, w, d, s, t, pb):
    """Kleinstes Verhältnis Dauer zu Gewicht zuerst (Smith)."""
    return p / w


def rule_mdd(p, w, d, s, t, pb):
    """Modified Due Date: kleinstes max(d, t + p) zuerst."""
    return np.maximum(d, t + p)


def rule_atc(k: float):
    """ATC(k): größtes (w/p) * exp(-max(s, 0) / (k * pb)) zuerst, hier als aufsteigender Wert negiert."""
    def f(p, w, d, s, t, pb):
        return -(w / p) * np.exp(-np.maximum(s, 0.0) / (k * pb))
    return f


FIXED_RULES = {"SPT": rule_spt, "EDD": rule_edd, "WSPT": rule_wspt, "MDD": rule_mdd}


def train_sum(p, w, d, priority) -> float:
    """Fitness F: Summe der Kosten der Regel über die Instanzen der Menge (eine Auswertung)."""
    return float(dispatch(p, w, d, priority)[0].sum())


def learn_atc_k(p, w, d, grid=K_GRID):
    """k aus dem Gitter mit der kleinsten Summe auf (p, w, d); Gleichstand: kleinstes k. Rückgabe (k, Summe); kostet len(grid) Auswertungen."""
    best = None
    for k in grid:
        f = train_sum(p, w, d, rule_atc(k))
        if best is None or f < best[1]:
            best = (k, f)
    return best
