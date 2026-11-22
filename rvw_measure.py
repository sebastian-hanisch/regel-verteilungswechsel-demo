"""Messblöcke dieser Demo: was `generate_precomputed.py` einfriert und was ein Test als Ausschnitt neu rechnet.

Einplanung (Kern aus `rvw_e_*.py`): Läufe der Suche mit ihren Endregeln, bewertet auf den Testzellen beider Regime (Familien- und n-Wechsel),
Läufe mit 5, 20 und 80 Trainingsinstanzen, Läufe mit gemischter Trainingsmenge. Packen (Kern aus `rvw_p_*.py`): die Endregeln der Suche
und die Gitterregeln, bewertet auf neun Testmengen (drei Familien mal drei Längen).

Eine Testzelle der Einplanung heißt "Familie|n" (z. B. "M|10"); n = 8, 10, 12 gehört zum Regime klein, n = 30, 40, 60 zum Regime gross.
Eine Testmenge des Packens heißt "Familie|n" (z. B. "clu3|120")."""

import numpy as np

import rvw_e_evaluation as EV
import rvw_e_measure as EM
import rvw_e_scenario as ES
import rvw_e_search as SE
import rvw_e_tree as T
import rvw_p_algorithm as PA
import rvw_p_rules as PR
import rvw_p_scenario as PS
import rvw_p_search as PH
from rvw_e_algorithm import dispatch, learn_atc_k

REGIMES = ("klein", "gross")
FAMILIES = tuple(ES.FAMILIES)                 # E, M, W, S
BUDGETS = (1000, 4000, 16000)
RUNS = 20
ROUND = 8

MENGEN = (5, 20, 80)                          # Trainingsinstanzen im Experiment "Trainingsmenge"
MENGE_BUDGET = 4000
MIX_JE_FAMILIE = 5                            # gemischte Trainingsmenge: je 5 Instanzen aus E, M, W, S
MIX_ID = 4                                    # Kennzahl der gemischten Menge im Seed-Tupel der Suche (die Familien haben 0 bis 3)

PACK_FAMILIES = PS.TRAIN_FAMILIES             # gl_20_70, clu3, stark
PACK_NS = (30, 60, 120)
PACK_K_TEST = {30: 200, 60: 200, 120: 100}    # Testfolgen je Länge
PACK_SEARCH = PH.METHOD_ORDER                 # Z-W, 11-W, Z-T, 11-T, GP-T, Z-S, EA-S
PACK_PARAM = ("PR", "PR2")                    # Gitterregeln mit einem bzw. zwei Parametern
PACK_METHODS = PACK_SEARCH + PACK_PARAM


def _r(x: float) -> float:
    return round(float(x), ROUND)


def other_regime(regime: str) -> str:
    return "gross" if regime == "klein" else "klein"


def all_cells() -> list[str]:
    """Alle 24 Testzellen: vier Familien mal sechs Auftragszahlen."""
    return [EM.cell_key(f, n) for regime in REGIMES for f in FAMILIES for n in ES.REGIMES[regime]["n_tests"]]


def regime_of_n(n: int) -> str:
    return "klein" if n in ES.REGIMES["klein"]["n_tests"] else "gross"


# ---------------------------------------------------------------- Einplanung: Bewertung einer Regel auf allen Zellen
def tree_on_cells(tree, regimes=REGIMES) -> dict:
    """Reue eines Baums je Testzelle der genannten Regime."""
    rule = T.tree_rule(tree)
    out = {}
    for regime in regimes:
        for f in FAMILIES:
            for n in ES.REGIMES[regime]["n_tests"]:
                p, w, d, ref = EM.test_cell(regime, f, n)
                out[EM.cell_key(f, n)] = _r(EV.regret(dispatch(p, w, d, rule)[0], ref))
    return out


def atc_on_cells(k: float, regimes=REGIMES) -> dict:
    """Reue von ATC(k) je Testzelle der genannten Regime."""
    out = {}
    for regime in regimes:
        for f in FAMILIES:
            for n in ES.REGIMES[regime]["n_tests"]:
                ref = EM.test_cell(regime, f, n)[3]
                out[EM.cell_key(f, n)] = _r(EV.regret(EM.known_on_cell(regime, f, n)["atc"][k][0], ref))
    return out


def fixed_tables() -> dict:
    """Je Testzelle (24): Reue von ATC je k des Gitters, Summe der Referenz, Anteil der Instanzen mit Referenz 0, Zahl der Instanzen."""
    grid, ref_sum, zero, m = {}, {}, {}, {}
    for regime in REGIMES:
        tab = EM.fixed_tables(regime)
        grid.update(tab["atc_grid_test"])
        ref_sum.update(tab["ref_sum"])
        zero.update(tab["opt_zero"])
        for key in tab["ref_sum"]:
            m[key] = ES.REGIMES[regime]["m_test"]
    return {"atc_grid": grid, "ref_sum": ref_sum, "opt_zero": zero, "m_test": m}


# ---------------------------------------------------------------- Einplanung: Läufe der Suche (Familien- und n-Wechsel)
def wechsel_run_from_trees(regime: str, fam: str, lauf: int, k: float, atc_train: float, trees: dict) -> dict:
    """Datensatz eines Laufs aus seinen Endbäumen je Budget: Reue der Regel und von ATC(k) auf allen 24 Testzellen.
    `trees`: {Budget: (Baum, Trainingssumme)}."""
    res = {}
    memo = {}
    for b, (tree, fit) in trees.items():
        if tree not in memo:
            memo[tree] = tree_on_cells(tree)
        res[str(b)] = {"tree": T.tree_to_json(tree), "text": T.tree_text(tree), "size": T.size(tree), "depth": T.depth(tree), "train": float(fit),
                       "test": memo[tree]}
    return {"fam": fam, "lauf": lauf, "k": k, "atc_train": float(atc_train), "atc": atc_on_cells(k), "res": res}


def wechsel_run(regime: str, fam: str, lauf: int, budgets=BUDGETS) -> dict:
    """Ein Lauf neu gerechnet: Trainingsmenge (Familie, n des Regimes, Lauf), ATC(k) einstellen, GP bis zum größten Budget."""
    n = ES.REGIMES[regime]["n_train"]
    run = SE.run_configured(fam, n, lauf, "gp", budgets)
    return wechsel_run_from_trees(regime, fam, lauf, run["k"], run["atc_train"], {b: run["out"][b] for b in budgets})


# ---------------------------------------------------------------- Einplanung: Trainingsmenge
def menge_run(fam: str, lauf: int, m: int, budget: int = MENGE_BUDGET) -> dict:
    """Lauf im Regime klein mit m Trainingsinstanzen (die ersten m des Trainingsstroms des Laufs; derselbe Suchstrom für jedes m).
    Q = Kosten der Regel / Kosten von ATC(k gelernt auf diesen m Instanzen), auf dem Training und auf der eigenen Testzelle."""
    n = ES.REGIMES["klein"]["n_train"]
    run = SE.run_configured(fam, n, lauf, "gp", (budget,), m_train=m)
    tree, fit = run["out"][budget]
    k = run["k"]
    p, w, d, ref = EM.test_cell("klein", fam, n)
    cost_tree = float(dispatch(p, w, d, T.tree_rule(tree))[0].sum())
    cost_atc = float(EM.known_on_cell("klein", fam, n)["atc"][k][0].sum())
    return {"fam": fam, "lauf": lauf, "m": m, "k": k, "tree": T.tree_to_json(tree), "text": T.tree_text(tree), "train": float(fit),
            "atc_train": float(run["atc_train"]), "q_train": _r(fit / run["atc_train"]), "q_test": _r(cost_tree / cost_atc),
            "test": _r(cost_tree / ref.sum() - 1.0), "atc_test": _r(cost_atc / ref.sum() - 1.0)}


# ---------------------------------------------------------------- Einplanung: gemischte Trainingsmenge
def mix_training_set(n: int, lauf: int, je: int = MIX_JE_FAMILIE):
    """Je `je` Instanzen aus E, M, W, S: die ersten `je` Instanzen der Trainingsmenge (Familie, n, Lauf), hintereinander."""
    teile = [ES.training_set(f, n, lauf, je) for f in FAMILIES]
    return tuple(np.concatenate([t[i] for t in teile], axis=0) for i in range(3))


def mix_stream(n: int, lauf: int):
    """Suchstrom der gemischten Läufe: Seed-Tupel (4, 0, 4, n, Lauf)."""
    return ES.stream(ES.PURPOSE_SEARCH, SE.METHOD_ID["gp"], MIX_ID, n, lauf)


def mix_run(regime: str, lauf: int, budgets=BUDGETS) -> dict:
    """Lauf mit gemischter Trainingsmenge: ATC(k) auf der gemischten Menge einstellen, GP, Reue auf den 12 Testzellen des Regimes."""
    n = ES.REGIMES[regime]["n_train"]
    p, w, d = mix_training_set(n, lauf)
    k, atc_train = learn_atc_k(p, w, d)
    out = SE.gp(mix_stream(n, lauf), SE.Evaluator(p, w, d), budgets)
    res = {}
    memo = {}
    for b in budgets:
        tree, fit = out[b]
        if tree not in memo:
            memo[tree] = tree_on_cells(tree, (regime,))
        res[str(b)] = {"tree": T.tree_to_json(tree), "text": T.tree_text(tree), "train": float(fit), "test": memo[tree]}
    return {"lauf": lauf, "k": k, "atc_train": float(atc_train), "atc": atc_on_cells(k, (regime,)), "res": res}


# ---------------------------------------------------------------- Packen
_PACK_TESTS: dict = {}


def pack_test(fam: str, n: int):
    """Testmenge des Packens (Folgen, untere Schranke, Behälter von Best Fit); fest je (Familie, n)."""
    key = (fam, n)
    if key not in _PACK_TESTS:
        sizes = PS.test_set(fam, n=n, K=PACK_K_TEST[n])
        lb = PA.lower_bound(sizes)
        _PACK_TESTS[key] = (sizes, lb, PA.run_known(sizes, "BF"))
    return _PACK_TESTS[key]


def pack_key(fam: str, n: int) -> str:
    return f"{fam}|{n}"


def pack_delta(fn, fam: str, n: int) -> float:
    """Überschuss(Regel) minus Überschuss(Best Fit) in Prozentpunkten auf der Testmenge (Familie, n)."""
    sizes, lb, bf = pack_test(fam, n)
    bins = PA.simulate(sizes, fn)[0]
    return 100.0 * (float(np.mean(bins / lb)) - float(np.mean(bf / lb)))


def pack_rule_fn(method: str, ind):
    """Platzierungsfunktion zu einem gespeicherten Individuum: Suchverfahren (Raum = Endung des Kürzels) oder PR / PR2 (Parameter)."""
    if method == "PR":
        return PA.score_pr(float(ind[0]))
    if method == "PR2":
        return PA.score_pr2(float(ind[0]), float(ind[1]))
    space = PH.METHODS[method][0]
    return PR.make_fn(space, PR.ind_from_json(space, ind))


def pack_rule_text(method: str, ind) -> str:
    if method == "PR":
        return f"−|g − {float(ind[0]):.2f}|".replace(".", ",")
    if method == "PR2":
        return f"−g − {float(ind[0]):.3f}·[0 < g < {float(ind[1]):.3f}]".replace(".", ",")
    space = PH.METHODS[method][0]
    return PR.ind_str(space, PR.ind_from_json(space, ind))


def pack_record(method: str, fam: str, lauf: int, ind, train_delta: float) -> dict:
    """Datensatz einer Endregel: Delta gegen Best Fit auf den neun Testmengen."""
    fn = pack_rule_fn(method, ind)
    return {"lauf": lauf, "ind": ind, "rule": pack_rule_text(method, ind), "train": _r(train_delta),
            "test": {pack_key(f, n): _r(pack_delta(fn, f, n)) for f in PACK_FAMILIES for n in PACK_NS}}


def pack_search_ind(method: str, fam: str, lauf: int, budget: int = 1000):
    """Die Endregel eines Suchlaufs neu gerechnet (Trainingsmenge und Suchstrom wie in der Demo zu den Platzierungsfunktionen)."""
    sizes = PS.training_set(fam, lauf)
    seed = PS.seed_for(PS.SEED_METHOD, PH.METHOD_ORDER.index(method), PS.FAMILY_ORDER.index(fam), lauf)
    bud = PH.run_search(method, sizes, seed, checkpoints=(budget,))
    space = PH.METHODS[method][0]
    lb = PA.lower_bound(sizes)
    bf = PA.run_known(sizes, "BF")
    train = 100.0 * (bud.best[0] - float(np.mean(bf / lb)))
    return PR.ind_to_json(space, bud.best[1]), train


def pack_param_ind(method: str, fam: str, lauf: int):
    """Die Gitterregel eines Laufs neu gerechnet: PR (21 Auswertungen) oder PR2 (64 Auswertungen) auf der Trainingsmenge des Laufs."""
    sizes = PS.training_set(fam, lauf)
    lb = PA.lower_bound(sizes)
    bf_fit = float(np.mean(PA.run_known(sizes, "BF") / lb))
    if method == "PR":
        idx, fits = PH.grid_pr(sizes, lb)
        return [PH.PR_GRID[idx]], 100.0 * (fits[idx] - bf_fit)
    (i, j), fits = PH.grid_pr2(sizes, lb)
    return [PH.PR2_LAM_GRID[i], PH.PR2_M_GRID[j]], 100.0 * (fits[i][j] - bf_fit)


def pack_scan(fam: str) -> dict:
    """Wie oft packen First Fit und Best Fit gleich viele Behälter? Auf den 200 Testfolgen (n = 60) und auf den 400 Trainingsfolgen der 20 Läufe."""
    sizes = pack_test(fam, 60)[0]
    eq_test = int((PA.run_known(sizes, "FF") == PA.run_known(sizes, "BF")).sum())
    eq_train = 0
    for lauf in range(RUNS):
        tr = PS.training_set(fam, lauf)
        eq_train += int((PA.run_known(tr, "FF") == PA.run_known(tr, "BF")).sum())
    return {"test_gleich": eq_test, "test_n": int(len(sizes)), "train_gleich": eq_train, "train_n": RUNS * PS.K_TRAIN}


def pack_fixed() -> dict:
    """Je Testmenge: Überschuss von Best Fit in Prozent und Delta von First Fit gegen Best Fit in Prozentpunkten."""
    bf, ff = {}, {}
    for f in PACK_FAMILIES:
        for n in PACK_NS:
            sizes, lb, bins = pack_test(f, n)
            bf[pack_key(f, n)] = _r(100.0 * (float(np.mean(bins / lb)) - 1.0))
            ff[pack_key(f, n)] = _r(pack_delta(PA.score_ff, f, n))
    return {"bf_ueberschuss": bf, "ff_delta": ff}
