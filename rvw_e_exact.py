"""Referenzen: exaktes Optimum per Teilmengen-DP (kleine n), Aufzählung als Orakel (n <= 8), beste bekannte Folge für große n.

`reference_costs` liest die eingefrorenen Referenzen der Testzellen (`data/rvw_e_referenz.json`, Ganzzahlen, erzeugt von `tools/rvw_e_make_referenz.py`)."""

import itertools
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from rvw_e_algorithm import FIXED_RULES, K_GRID, dispatch, rule_atc

DATA_DIR = Path(__file__).resolve().parent / "data"
DP_MAX_N = 20
ENUM_MAX_N = 8
ILS_STARTS, ILS_KICKS, ILS_KICK_SWAPS = 3, 30, 5


@lru_cache(maxsize=None)
def _layers(n: int):
    """Teilmengen (als Bitmasken) nach Größe geordnet."""
    masks = np.arange(1 << n)
    popcount = np.zeros(1 << n, dtype=np.int8)
    for j in range(n):
        popcount += ((masks >> j) & 1).astype(np.int8)
    return [np.nonzero(popcount == k)[0] for k in range(n + 1)]


def _dp_table(p, w, d):
    """dp[S] = min über j in S von dp[S ohne j] + w_j * max(0, C(S) - d_j); C(S) = Summe der Dauern in S."""
    n = len(p)
    if n > DP_MAX_N:
        raise ValueError(f"Teilmengen-DP nur bis n = {DP_MAX_N}")
    size = 1 << n
    c = np.zeros(size)
    for j in range(n):
        c[1 << j: 1 << (j + 1)] = c[: 1 << j] + p[j]
    dp = np.full(size, np.inf)
    dp[0] = 0.0
    layers = _layers(n)
    for k in range(1, n + 1):
        masks = layers[k]
        ck = c[masks]
        best = np.full(len(masks), np.inf)
        for j in range(n):
            has = ((masks >> j) & 1).astype(bool)
            mj = masks[has]
            cand = dp[mj ^ (1 << j)] + w[j] * np.maximum(ck[has] - d[j], 0.0)
            best[has] = np.minimum(best[has], cand)
        dp[masks] = best
    return dp, c


def optimum_dp(p, w, d) -> float:
    """Exaktes Optimum einer Instanz (Vektoren p, w, d)."""
    p, w, d = (np.asarray(x, dtype=float) for x in (p, w, d))
    return float(_dp_table(p, w, d)[0][-1])


def optimum_folge(p, w, d):
    """Optimum und eine optimale Reihenfolge (Rückverfolgung; bei mehreren optimalen Folgen steht der kleinste Index hinten)."""
    p, w, d = (np.asarray(x, dtype=float) for x in (p, w, d))
    dp, c = _dp_table(p, w, d)
    n = len(p)
    s = (1 << n) - 1
    rev = []
    while s:
        for j in range(n):
            if (s >> j) & 1 and dp[s ^ (1 << j)] + w[j] * max(c[s] - d[j], 0.0) == dp[s]:
                rev.append(j)
                s ^= 1 << j
                break
    return float(dp[-1]), tuple(rev[::-1])


def optimum_batch(p, w, d):
    """Optimum je Instanz einer Instanzmenge (m, n)."""
    return np.array([optimum_dp(p[i], w[i], d[i]) for i in range(len(p))])


def enumerate_optimum(p, w, d):
    """Alle n! Reihenfolgen (nur n <= 8): kleinste Kosten und die lexikografisch erste optimale Folge. Unabhängig vom DP."""
    n = len(p)
    if n > ENUM_MAX_N:
        raise ValueError(f"Aufzählung nur bis n = {ENUM_MAX_N}")
    best = None
    for folge in itertools.permutations(range(n)):
        t = 0.0
        total = 0.0
        for j in folge:
            t += p[j]
            total += w[j] * max(0.0, t - d[j])
        if best is None or total < best[0]:
            best = (total, folge)
    return best


# ---------------------------------------------------------------- beste bekannte Folge für große n
@lru_cache(maxsize=None)
def _neighbourhood(n: int):
    """Indexfelder aller Einfüge- und Tauschzüge."""
    ins = []
    for i in range(n):
        for j in range(n):
            if i != j:
                o = list(range(n))
                o.pop(i)
                o.insert(j, i)
                ins.append(o)
    swp = []
    for i in range(n):
        for j in range(i + 1, n):
            o = list(range(n))
            o[i], o[j] = o[j], o[i]
            swp.append(o)
    return np.array(ins, dtype=np.int64), np.array(swp, dtype=np.int64)


def local_descent(p, w, d, seq):
    """Bester-Zug-Abstieg, abwechselnd über Einfügen und Tauschen, bis kein Zug mehr verbessert. Rückgabe (Folge, Kosten)."""
    ins, swp = _neighbourhood(len(p))
    ps, ws, ds = p[seq], w[seq], d[seq]
    c = float((ws * np.maximum(np.cumsum(ps) - ds, 0.0)).sum())
    while True:
        improved = False
        for idx in (ins, swp):
            while True:
                cs = (ws[idx] * np.maximum(np.cumsum(ps[idx], 1) - ds[idx], 0.0)).sum(1)
                i = int(cs.argmin())
                if cs[i] < c - 1e-9:
                    ps, ws, ds = ps[idx[i]], ws[idx[i]], ds[idx[i]]
                    seq = seq[idx[i]]
                    c = float(cs[i])
                    improved = True
                else:
                    break
        if not improved:
            return seq, c


def reference_ils(p, w, d, rng, starts=ILS_STARTS, kicks=ILS_KICKS):
    """Beste bekannte Folge einer Instanz (nicht bewiesen optimal): Abstieg von den Folgen der drei besten Regeln (SPT, EDD, WSPT, MDD,
    ATC über das k-Gitter), danach `kicks` Störungen (fünf Zufallstausche) mit erneutem Abstieg. Rückgabe (Kosten, Folge)."""
    pm, wm, dm = p[None, :], w[None, :], d[None, :]
    cands = []
    for rule in list(FIXED_RULES.values()) + [rule_atc(k) for k in K_GRID]:
        c, sq = dispatch(pm, wm, dm, rule)
        cands.append((float(c[0]), sq[0]))
    cands.sort(key=lambda x: x[0])
    best_c, best_s = np.inf, None
    seen = set()
    for _, s0 in cands:
        key = tuple(int(x) for x in s0)
        if key in seen:
            continue
        seen.add(key)
        if len(seen) > starts:
            break
        s, c = local_descent(p, w, d, s0.copy())
        if c < best_c - 1e-9:
            best_c, best_s = c, s
    n = len(p)
    cur_s, cur_c = best_s.copy(), best_c
    for _ in range(kicks):
        s = cur_s.copy()
        for _ in range(ILS_KICK_SWAPS):
            i, j = rng.below(n), rng.below(n)
            s[i], s[j] = s[j], s[i]
        s, c = local_descent(p, w, d, s)
        if c <= cur_c + 1e-9:
            cur_s, cur_c = s, c
        if cur_c < best_c - 1e-9:
            best_c, best_s = cur_c, cur_s.copy()
    return best_c, best_s


# ---------------------------------------------------------------- eingefrorene Referenzen
@lru_cache(maxsize=1)
def _reference_file():
    with open(DATA_DIR / "rvw_e_referenz.json", encoding="utf-8") as fh:
        return json.load(fh)


def reference_costs(regime: str, fam: str, n: int):
    """Referenzkosten der Testinstanzen der Zelle als float-Array (klein: exaktes Optimum, gross: beste bekannte Folge)."""
    return np.array(_reference_file()["cells"][f"{regime}|{fam}|{n}"], dtype=float)
