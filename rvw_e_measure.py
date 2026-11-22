"""Messläufe: ein Lauf (Trainingsmenge, ATC(k) einstellen, Suche, Bewertung auf den Testzellen) als JSON-fähiger Datensatz.

Derselbe Code rechnet die eingefrorenen Reihen (`tools/rvw_e_make_*.py`), den Ausschnitt, den ein Test als Band neu rechnet, und den Lauf der App.
Eine Testzelle heißt "Familie|n" (z. B. "M|10"); die eigene Zelle eines Laufs ist die Trainingsfamilie mit n = Trainings-n."""

from functools import lru_cache

import numpy as np

import rvw_e_evaluation as ev
from rvw_e_algorithm import FIXED_RULES, K_GRID, dispatch, learn_atc_k, rule_atc
from rvw_e_exact import reference_costs
from rvw_e_scenario import FAMILIES, FAMILY_ID, PURPOSE_LANDSCAPE, REGIMES, stream, test_set, training_set
from rvw_e_search import DEFAULT_DEPTH, run_configured
from rvw_e_tree import OPS_EXP, atc_tree, depth, has_exp, has_exp_with_slack, size, tree_rule, tree_text, tree_to_json

BUDGETS = (500, 1000, 2000, 4000, 8000, 16000)
# Variante -> (Verfahren, Operatorsatz mit exp und neg, ATC als Startbaum)
VARIANTS = {
    "gp": ("gp", False, False),
    "ones": ("ones", False, False),
    "zufall": ("zufall", False, False),
    "gp_exp": ("gp", True, False),
    "gp_impf": ("gp", False, True),
}
VARIANT_TEXT = {"gp": "GP", "ones": "(1+1)-Suche", "zufall": "Zufallssuche", "gp_exp": "GP mit exp", "gp_impf": "GP mit ATC als Startbaum"}
ROUND_REGRET = 8


def cell_key(fam: str, n: int) -> str:
    return f"{fam}|{n}"


def own_cell(regime: str, fam: str) -> str:
    return cell_key(fam, REGIMES[regime]["n_train"])


def cell_keys(regime: str) -> list[str]:
    return [cell_key(f, n) for f in FAMILIES for n in REGIMES[regime]["n_tests"]]


@lru_cache(maxsize=None)
def test_cell(regime: str, fam: str, n: int):
    """Testzelle (p, w, d, Referenzkosten)."""
    p, w, d = test_set(fam, n, REGIMES[regime]["m_test"])
    return p, w, d, reference_costs(regime, fam, n)


@lru_cache(maxsize=None)
def known_on_cell(regime: str, fam: str, n: int) -> dict:
    """Kosten und Reihenfolgen der festen Regeln und von ATC für jedes k des Gitters auf der Testzelle."""
    p, w, d, _ = test_cell(regime, fam, n)
    return {
        "fixed": {name: dispatch(p, w, d, rule) for name, rule in FIXED_RULES.items()},
        "atc": {k: dispatch(p, w, d, rule_atc(k)) for k in K_GRID},
    }


def _r(x: float) -> float:
    return round(float(x), ROUND_REGRET)


def fixed_tables(regime: str) -> dict:
    """Je Testzelle: Reue der vier festen Regeln, Reue von ATC je k des Gitters, Anteil der Instanzen mit Referenz 0, Summe der Referenz."""
    fixed, grid, zero, ref_sum = {}, {}, {}, {}
    for fam in FAMILIES:
        for n in REGIMES[regime]["n_tests"]:
            key = cell_key(fam, n)
            ref = test_cell(regime, fam, n)[3]
            known = known_on_cell(regime, fam, n)
            fixed[key] = {name: _r(ev.regret(c, ref)) for name, (c, _) in known["fixed"].items()}
            grid[key] = [_r(ev.regret(known["atc"][k][0], ref)) for k in K_GRID]
            zero[key] = float(np.mean(ref == 0))
            ref_sum[key] = int(ref.sum())
    return {"fixed_test": fixed, "atc_grid_test": grid, "opt_zero": zero, "ref_sum": ref_sum}


def rule_record(tree, regime: str, fam: str, k: float, all_cells: bool = True) -> dict:
    """Bewertung eines Baums: Reue je Testzelle; auf der eigenen Zelle zusätzlich der Anteil der Instanzen, auf denen der Baum höchstens so viel
    kostet wie ATC(k), der Median der Reue je Instanz und das mittlere Spearman-rho gegen SPT, EDD, WSPT, MDD und ATC(k)."""
    rule = tree_rule(tree)
    n_own = REGIMES[regime]["n_train"]
    test = {}
    own = None
    cells = [(f, n) for f in FAMILIES for n in REGIMES[regime]["n_tests"]] if all_cells else [(fam, n_own)]
    for f, n in cells:
        p, w, d, ref = test_cell(regime, f, n)
        costs, seq = dispatch(p, w, d, rule)
        test[cell_key(f, n)] = _r(ev.regret(costs, ref))
        if f == fam and n == n_own:
            known = known_on_cell(regime, f, n)
            atc_costs, atc_seq = known["atc"][k]
            rho = {name: round(ev.rank_similarity(seq, s), 6) for name, (_, s) in known["fixed"].items()}
            rho["ATC"] = round(ev.rank_similarity(seq, atc_seq), 6)
            own = {"le_atc": round(ev.share_not_worse(costs, atc_costs), 6), "inst_med": _r(ev.instance_regret_median(costs, ref)),
                   "cost_sum": float(costs.sum()), "rho": rho}
    return {"test": test, "own": own}


def atc_record(regime: str, fam: str, k: float, all_cells: bool = True) -> dict:
    """Reue von ATC(k) je Testzelle und Median der Reue je Instanz auf der eigenen Zelle."""
    n_own = REGIMES[regime]["n_train"]
    cells = [(f, n) for f in FAMILIES for n in REGIMES[regime]["n_tests"]] if all_cells else [(fam, n_own)]
    test = {}
    for f, n in cells:
        ref = test_cell(regime, f, n)[3]
        test[cell_key(f, n)] = _r(ev.regret(known_on_cell(regime, f, n)["atc"][k][0], ref))
    ref = test_cell(regime, fam, n_own)[3]
    costs = known_on_cell(regime, fam, n_own)["atc"][k][0]
    return {"test": test, "own": {"inst_med": _r(ev.instance_regret_median(costs, ref)), "cost_sum": float(costs.sum())}}


def compute_run(regime: str, fam: str, lauf: int, variants=tuple(VARIANTS), budgets=BUDGETS, max_depth: int = DEFAULT_DEPTH,
                all_cells: bool = True) -> dict:
    """Ein Lauf je Variante: {"fam", "lauf", "k", "atc_train", "atc_test", "atc_own", "res": [je Variante und Kontrollpunkt ein Eintrag]}.
    Eintrag: {"v", "B", "tree" (verschachtelte Liste), "text", "size", "depth", "train", "exp", "exp_s", "test": {Zelle: Reue}, "own": {...}}."""
    n = REGIMES[regime]["n_train"]
    p, w, d = training_set(fam, n, lauf)
    k, atc_train = learn_atc_k(p, w, d)
    atc = atc_record(regime, fam, k, all_cells)
    row = {"fam": fam, "lauf": lauf, "k": k, "atc_train": atc_train, "atc_test": atc["test"], "atc_own": atc["own"], "res": []}
    memo = {}
    for v in variants:
        method, exp, seeded = VARIANTS[v]
        run = run_configured(fam, n, lauf, method, budgets, max_depth, exp, seeded)
        for b in budgets:
            tree, fit = run["out"][b]
            if tree not in memo:
                memo[tree] = rule_record(tree, regime, fam, k, all_cells)
            rec = memo[tree]
            row["res"].append({"v": v, "B": b, "tree": tree_to_json(tree), "text": tree_text(tree), "size": size(tree), "depth": depth(tree),
                               "train": fit, "exp": has_exp(tree), "exp_s": has_exp_with_slack(tree), "test": rec["test"], "own": rec["own"]})
    return row


def landscape_run(fam: str, lauf: int, n_mutants: int = 1000, n_random: int = 1000, regime: str = "klein", max_depth: int = DEFAULT_DEPTH,
                  with_ratios: bool = False) -> dict:
    """Nachbarschaft des ATC-Baums eines Laufs: Trainingsmenge (Familie, n, Lauf), ATC(k) einstellen, `n_mutants` Mutanten (Strom (6, Familie, n,
    Lauf, 0)), Test auf der eigenen Zelle; dazu `n_random` Zufallsbäume aus der Rampe (Strom (6, Familie, n, Lauf, 1)) im 10-%-Band."""
    n = REGIMES[regime]["n_train"]
    train = training_set(fam, n, lauf)
    k, _ = learn_atc_k(*train)
    tree = atc_tree(k)
    test = test_cell(regime, fam, n)[:3]
    nb = ev.neighbourhood(tree, train, test, n_mutants, stream(PURPOSE_LANDSCAPE, FAMILY_ID[fam], n, lauf, 0), OPS_EXP, max_depth)
    band = ev.random_band(train, nb["base_train"], n_random, stream(PURPOSE_LANDSCAPE, FAMILY_ID[fam], n, lauf, 1), OPS_EXP) if n_random else 0
    out = {"fam": fam, "lauf": lauf, "k": k, "base_train": nb["base_train"], "total": nb["total"], "kinds": nb["kinds"],
           "random_n": n_random, "random_band": band}
    if with_ratios:
        out["ratios"] = nb["ratios"]
    return out


def live_run(fam: str, lauf: int, method: str, budget: int, exp: bool = False, seeded: bool = False, max_depth: int = DEFAULT_DEPTH,
             step: int = 50, regime: str = "klein") -> dict:
    """Lauf der App: wie `compute_run`, aber mit frei gewählter Kombination (Verfahren, exp, Startbaum, Tiefengrenze), Kontrollpunkten alle
    `step` Auswertungen und Bewertung nur auf der eigenen Testzelle. Mit Zufalls-Seed = Lauf und Tiefengrenze 6 ist das Ergebnis dasselbe
    wie in den eingefrorenen Reihen."""
    n = REGIMES[regime]["n_train"]
    checkpoints = list(range(step, budget + 1, step))
    run = run_configured(fam, n, lauf, method, checkpoints, max_depth, exp, seeded)
    p, w, d = run["train"]
    k = run["k"]
    key = own_cell(regime, fam)
    atc = atc_record(regime, fam, k, all_cells=False)
    ref = test_cell(regime, fam, n)[3]
    known = known_on_cell(regime, fam, n)
    memo = {}
    points = []
    for b in checkpoints:
        tree, fit = run["out"][b]
        if tree not in memo:
            memo[tree] = rule_record(tree, regime, fam, k, all_cells=False)
        rec = memo[tree]
        points.append({"B": b, "tree": tree_to_json(tree), "text": tree_text(tree), "size": size(tree), "depth": depth(tree), "train": fit,
                       "exp": has_exp(tree), "exp_s": has_exp_with_slack(tree), "regret": rec["test"][key], "le_atc": rec["own"]["le_atc"],
                       "inst_med": rec["own"]["inst_med"], "cost_sum": rec["own"]["cost_sum"], "rho": rec["own"]["rho"]})
    evaluator = run["evaluator"]
    return {
        "fam": fam, "lauf": lauf, "method": method, "budget": budget, "exp": exp, "seeded": seeded, "max_depth": max_depth, "n": n,
        "m_train": len(p), "m_test": len(ref), "k": k, "atc_train": run["atc_train"], "atc_regret": atc["test"][key],
        "atc_inst_med": atc["own"]["inst_med"], "atc_cost_sum": atc["own"]["cost_sum"],
        "fixed_train": {name: float(dispatch(p, w, d, rule)[0].sum()) for name, rule in FIXED_RULES.items()},
        "fixed_regret": {name: _r(ev.regret(c, ref)) for name, (c, _) in known["fixed"].items()},
        "opt_zero": float(np.mean(ref == 0)), "points": points, "evaluations": evaluator.count, "node_evals": evaluator.node_evals,
        "atc_node_evals": ev.ATC_EVALS * ev.node_evaluations(size(atc_tree(k)), len(p), n),
    }


def hand_example() -> dict:
    """Handbeispiel Instanz A: Folge, Fertigstellungen und Kosten der fünf Regeln und des Baums max(p, s) / w, dazu das Optimum."""
    from rvw_e_exact import optimum_folge
    from rvw_e_scenario import HAND_A, hand_instance
    from rvw_e_tree import MOTIF_TREE
    p, w, d = hand_instance(HAND_A)
    rules = dict(FIXED_RULES)
    rules["ATC(k = 1)"] = rule_atc(1.0)
    rules["Baum max(p, s) / w"] = tree_rule(MOTIF_TREE)
    opt, opt_seq = optimum_folge(*HAND_A)
    rows = {}
    for name, rule in rules.items():
        cost, seq = dispatch(p, w, d, rule)
        rows[name] = {"seq": [int(j) for j in seq[0]], "cost": float(cost[0]), "regret": float(cost[0]) / opt - 1.0}
    return {"p": list(HAND_A[0]), "w": list(HAND_A[1]), "d": list(HAND_A[2]), "optimum": opt, "opt_seq": list(opt_seq), "rules": rows}
