"""Szenario: Instanzen der Einplanung 1||Summe w_j T_j (eine Maschine, keine Freigabezeiten), vier erzeugte Familien, Zufallsströme.

Alle Zufallszahlen kommen aus SplitMix64 (`rvw_rng.py`); der Zufalls-Seed eines Stroms entsteht aus einem Tupel (Zweck, ...), siehe `seed_for`.
Eine Instanzmenge ist ein Tripel `(p, w, d)` aus numpy-Arrays der Form (m, n) mit ganzzahligen Werten als float64 (alle Summen bleiben exakt)."""

import numpy as np

from rvw_rng import MASK, SplitMix64

# Familie -> (tau, beta): Enge und Spanne der Fristen. W stand in der Vormessung zuerst auf (0,2; 0,6); dort ist das Optimum fast immer 0.
FAMILIES = {"E": (0.8, 0.2), "M": (0.5, 0.6), "W": (0.3, 0.6), "S": (0.5, 1.0)}
FAMILY_ID = {"E": 0, "M": 1, "W": 2, "S": 3}
FAMILY_TEXT = {"E": "enge Fristen", "M": "mittlere Enge", "W": "weite Fristen", "S": "breite Spanne"}
P_MAX, W_MAX = 100, 10                     # Dauer 1..100, Gewicht 1..10 (eigene Wahl)

# Zweck eines Zufallsstroms (erstes Element des Seed-Tupels)
PURPOSE_TEST, PURPOSE_TRAIN, PURPOSE_ORACLE, PURPOSE_SEARCH, PURPOSE_REFERENCE, PURPOSE_LANDSCAPE = 1, 2, 3, 4, 5, 6

M_TRAIN = 20                               # Trainingsinstanzen je Lauf: eine Auswertung = eine Regel auf diesen 20 Instanzen
REGIMES = {
    "klein": {"n_train": 10, "n_tests": (8, 10, 12), "m_test": 200},
    "gross": {"n_train": 40, "n_tests": (30, 40, 60), "m_test": 80},
}

# Handbeispiel (PLAN-05): Instanz A zum Nachrechnen, B und C für "Training gewinnt, Test nicht" (gesucht, nicht gezogen)
HAND_A = ((4, 4, 5, 1), (1, 2, 4, 1), (3, 0, 0, 14))
HAND_B = ((5, 6, 1, 5), (2, 1, 2, 4), (2, 6, 12, 5))
HAND_C = ((2, 2, 2, 4), (4, 1, 4, 2), (10, 1, 5, 0))


def seed_for(*teile: int) -> int:
    """Faltet ein Tupel ganzer Zahlen (Zweck, Familie, n, Lauf, ...) zu einem 64-Bit-Zufalls-Seed (SplitMix64-Schritt je Teil, kein `hash`)."""
    h = 0x243F6A8885A308D3
    for teil in teile:
        h = SplitMix64((h ^ (int(teil) & MASK)) & MASK).next_u64()
    return h


def stream(*teile: int) -> SplitMix64:
    """Zufallsstrom zum Seed-Tupel."""
    return SplitMix64(seed_for(*teile))


def uniform(rng: SplitMix64, a: float, b: float) -> float:
    """Gleichverteilt in [a, b)."""
    return a + (b - a) * rng.random()


def due_date_range(total: int, tau: float, beta: float) -> tuple[int, int]:
    """Fristenbereich einer Instanz mit Gesamtdauer `total`: von rd(P(1 - tau - beta/2)), mindestens 0, bis rd(P(1 - tau + beta/2))."""
    lo = max(int(round(total * (1 - tau - beta / 2))), 0)
    hi = int(round(total * (1 - tau + beta / 2)))
    return lo, hi


def generate_instances(fam: str, n: int, m: int, seed: int):
    """m Instanzen mit n Aufträgen. Je Instanz erst alle Dauern p ~ U{1..100}, dann alle Gewichte w ~ U{1..10}, dann alle Fristen d ~ U{lo..hi}."""
    tau, beta = FAMILIES[fam]
    rng = SplitMix64(seed)
    p = np.empty((m, n))
    w = np.empty((m, n))
    d = np.empty((m, n))
    for i in range(m):
        pi = [1 + rng.below(P_MAX) for _ in range(n)]
        wi = [1 + rng.below(W_MAX) for _ in range(n)]
        lo, hi = due_date_range(sum(pi), tau, beta)
        di = [lo + rng.below(hi - lo + 1) for _ in range(n)]
        p[i], w[i], d[i] = pi, wi, di
    return p, w, d


def test_set(fam: str, n: int, m: int | None = None):
    """Feste Testinstanzen der Zelle (Familie, n): Seed-Tupel (1, Familie, n, 0); m = 200 (n <= 12) bzw. 80, wenn nicht angegeben."""
    if m is None:
        m = 200 if n <= 12 else 80
    return generate_instances(fam, n, m, seed_for(PURPOSE_TEST, FAMILY_ID[fam], n, 0))


def training_set(fam: str, n: int, lauf: int, m: int = M_TRAIN):
    """Trainingsinstanzen eines Laufs: Seed-Tupel (2, Familie, n, Lauf)."""
    return generate_instances(fam, n, m, seed_for(PURPOSE_TRAIN, FAMILY_ID[fam], n, lauf))


def hand_instance(triple):
    """Handbeispiel als Instanzmenge mit einer Instanz."""
    p, w, d = triple
    return (np.array([p], dtype=float), np.array([w], dtype=float), np.array([d], dtype=float))


def share_optimum_zero(p, w, d) -> float:
    """Anteil der Instanzen mit Optimum 0. Das Optimum ist genau dann 0, wenn die Reihenfolge nach Frist (EDD) keinen Auftrag verspätet."""
    order = np.argsort(d, axis=1, kind="stable")
    c = np.cumsum(np.take_along_axis(p, order, 1), axis=1)
    late = (c > np.take_along_axis(d, order, 1)).any(axis=1)
    return float(1.0 - late.mean())
