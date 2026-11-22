"""Suche im Raum der Regeln: Bewerter mit Zählung, Zufallssuche, (1+1)-Suche, Genetische Programmierung (GP).

Zähleinheit: eine Auswertung = eine Regel auf der Trainingsmenge. Jede angeforderte Bewertung zählt, auch bei einem Treffer im Zwischenspeicher;
die Elite des GP zählt je Generation mit, ohne neu gerechnet zu werden. Jedes Verfahren liefert `{B: (Baum, Trainingssumme)}` für die
angeforderten Kontrollpunkte B (bester Baum nach B Auswertungen). Ordnung der Bäume: erst Trainingssumme, dann Knotenzahl."""

from rvw_e_algorithm import dispatch, learn_atc_k
from rvw_e_scenario import FAMILY_ID, M_TRAIN, PURPOSE_SEARCH, stream, training_set
from rvw_e_tree import OPS_BASE, OPS_EXP, atc_tree, crossover, mutate, ramp, size, subtree_mutation, tree_rule

POP_SIZE = 50
TOURNAMENT = 3
P_CROSSOVER, P_MUTATION = 0.8, 0.15        # Rest 0,05: Kopie
DEFAULT_DEPTH = 6
METHODS = ("gp", "ones", "zufall")
METHOD_ID = {"gp": 0, "ones": 1, "zufall": 2}
METHOD_TEXT = {"gp": "Genetische Programmierung", "ones": "(1+1)-Suche", "zufall": "Zufallssuche"}


class Evaluator:
    """Fitness F auf einer Trainingsmenge mit Zählung. `count` = Auswertungen, `node_evals` = Knotenauswertungen
    (Knoten des Baums mal Instanzen mal n(n+1)/2 je angeforderter Bewertung, als Formel gezählt)."""

    def __init__(self, p, w, d):
        self.p, self.w, self.d = p, w, d
        self.count = 0
        self.node_evals = 0
        self.cache = {}
        m, n = p.shape
        self.pairs = m * (n * (n + 1) // 2)

    def __call__(self, tree) -> float:
        self.count += 1
        self.node_evals += size(tree) * self.pairs
        v = self.cache.get(tree)
        if v is None:
            v = float(dispatch(self.p, self.w, self.d, tree_rule(tree))[0].sum())
            self.cache[tree] = v
        return v

    def count_known(self, tree) -> None:
        """Zählt eine Bewertung, deren Wert schon bekannt ist (Elite des GP)."""
        self.count += 1
        self.node_evals += size(tree) * self.pairs


def order_key(fit: float, tree):
    return (fit, size(tree))


def random_search(rng, evaluator, checkpoints, ops=OPS_BASE, max_depth=DEFAULT_DEPTH):
    """Zufallssuche: B Bäume aus der Rampe (Tiefe 2 bis 4, höchstens die Tiefengrenze), der beste bleibt. Genau max(checkpoints) Auswertungen."""
    checkpoints = set(checkpoints)
    best = None
    out = {}
    for i in range(max(checkpoints)):
        t = ramp(rng, i, ops, max_depth)
        f = evaluator(t)
        if best is None or order_key(f, t) < order_key(best[1], best[0]):
            best = (t, f)
        if (i + 1) in checkpoints:
            out[i + 1] = best
    return out


def one_plus_one(rng, evaluator, checkpoints, max_depth=DEFAULT_DEPTH, ops=OPS_BASE, start=None):
    """(1+1)-Suche: ein Baum, je Schritt eine Mutation (`rvw_e_tree.mutate`); das Kind ersetzt den Baum, wenn es nicht schlechter ist
    (bei gleicher Summe nur, wenn es nicht größer ist). Genau max(checkpoints) Auswertungen."""
    checkpoints = set(checkpoints)
    t = ramp(rng, 0, ops, max_depth) if start is None else start
    f = evaluator(t)
    out = {}
    if 1 in checkpoints:
        out[1] = (t, f)
    for i in range(1, max(checkpoints)):
        c, _ = mutate(rng, t, max_depth, ops)
        fc = evaluator(c)
        if order_key(fc, c) <= order_key(f, t):
            t, f = c, fc
        if (i + 1) in checkpoints:
            out[i + 1] = (t, f)
    return out


def tournament(rng, population, fitness):
    """Turnier der Größe 3 mit Zurücklegen: der beste der gezogenen Bäume."""
    drawn = [rng.below(len(population)) for _ in range(TOURNAMENT)]
    return population[min(drawn, key=lambda i: order_key(fitness[i], population[i]))]


def gp(rng, evaluator, checkpoints, max_depth=DEFAULT_DEPTH, ops=OPS_BASE, seeds=None, pop=POP_SIZE):
    """GP: Population 50 aus der Rampe (davor die Bäume aus `seeds`), Turnier 3, Kreuzung 0,8, Teilbaum-Mutation 0,15, Kopie 0,05, Elite 1.
    50 Auswertungen je Generation; Kontrollpunkte liegen bei Vielfachen von 50."""
    checkpoints = set(checkpoints)
    seeds = list(seeds or [])
    population = seeds + [ramp(rng, i, ops, max_depth) for i in range(pop - len(seeds))]
    fitness = [evaluator(t) for t in population]
    out = {}
    count = pop

    def best_of():
        i = min(range(pop), key=lambda j: order_key(fitness[j], population[j]))
        return population[i], fitness[i]

    bt, bf = best_of()
    if count in checkpoints:
        out[count] = (bt, bf)
    while count < max(checkpoints):
        new, new_fit = [bt], [bf]
        evaluator.count_known(bt)
        for _ in range(pop - 1):
            u = rng.random()
            if u < P_CROSSOVER:
                child = crossover(rng, tournament(rng, population, fitness), tournament(rng, population, fitness), max_depth)
            elif u < P_CROSSOVER + P_MUTATION:
                child = subtree_mutation(rng, tournament(rng, population, fitness), max_depth, ops)
            else:
                child = tournament(rng, population, fitness)
            new.append(child)
            new_fit.append(evaluator(child))
        population, fitness = new, new_fit
        count += pop
        bt, bf = best_of()
        if count in checkpoints:
            out[count] = (bt, bf)
    return out


def stream_id(method: str, exp: bool = False, seeded: bool = False) -> int:
    """Kennzahl des Suchstroms: GP 0, (1+1) 1, Zufall 2; mit exp im Operatorsatz 10, 11, 12; mit ATC als Startbaum 13 (GP), 14 ((1+1))."""
    if seeded:
        if method == "zufall":
            raise ValueError("Die Zufallssuche hat keinen Startbaum")
        return 13 + METHOD_ID[method]
    return METHOD_ID[method] + (10 if exp else 0)


def search_stream(method: str, fam: str, n: int, lauf: int, exp: bool = False, seeded: bool = False, max_depth: int = DEFAULT_DEPTH):
    """Zufallsstrom einer Suche: Seed-Tupel (4, Kennzahl, Familie, n, Lauf); bei einer Tiefengrenze ungleich 6 hängt die Grenze an."""
    teile = [PURPOSE_SEARCH, stream_id(method, exp, seeded), FAMILY_ID[fam], n, lauf]
    if max_depth != DEFAULT_DEPTH:
        teile.append(max_depth)
    return stream(*teile)


def run_search(method: str, rng, evaluator, checkpoints, max_depth=DEFAULT_DEPTH, ops=OPS_BASE, seed_tree=None):
    """Ruft das Verfahren auf; `seed_tree` ist der Startbaum (GP: erster Platz der Anfangspopulation, (1+1): Startpunkt)."""
    if method == "gp":
        return gp(rng, evaluator, checkpoints, max_depth, ops, seeds=None if seed_tree is None else [seed_tree])
    if method == "ones":
        return one_plus_one(rng, evaluator, checkpoints, max_depth, ops, start=seed_tree)
    if method == "zufall":
        return random_search(rng, evaluator, checkpoints, ops, max_depth)
    raise ValueError(method)


def run_configured(fam: str, n: int, lauf: int, method: str, checkpoints, max_depth=DEFAULT_DEPTH, exp=False, seeded=False, m_train=M_TRAIN):
    """Ein vollständiger Lauf wie in den eingefrorenen Reihen: Trainingsmenge (Familie, n, Lauf), ATC(k) einstellen, Suche mit eigenem Strom.
    Mit `seeded` startet die Suche vom ATC-Baum des eingestellten k und nutzt den Operatorsatz mit exp und neg.
    Rückgabe: dict mit train, k, atc_train, out ({B: (Baum, Summe)}), evaluator."""
    p, w, d = training_set(fam, n, lauf, m_train)
    k, atc_train = learn_atc_k(p, w, d)
    ops = OPS_EXP if (exp or seeded) else OPS_BASE
    evaluator = Evaluator(p, w, d)
    rng = search_stream(method, fam, n, lauf, exp, seeded, max_depth)
    out = run_search(method, rng, evaluator, checkpoints, max_depth, ops, atc_tree(k) if seeded else None)
    return {"train": (p, w, d), "k": k, "atc_train": atc_train, "out": out, "evaluator": evaluator, "ops": ops}
