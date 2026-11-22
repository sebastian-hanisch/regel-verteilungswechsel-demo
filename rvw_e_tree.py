"""Rechenbäume als Prioritätsregeln: Darstellung, Auswertung (ohne `eval`), Erzeugung und Variation, ATC als Baum.

Knotenformen: Blatt = str (Terminal aus TERMINALS) oder float (Konstante); einstellig = (op, kind); zweistellig = (op, links, rechts).
Ein Baum liefert je wartendem Auftrag eine Zahl; der kleinste Wert kommt als Nächster dran (`rvw_e_algorithm.dispatch`).
Der Operatorsatz ist ein Argument (`ops`): OPS_BASE ohne, OPS_EXP mit exp und Vorzeichenwechsel; jede Teilmenge ist erlaubt.
Zufall nur über den übergebenen Generator (SplitMix64: `random()`, `below(n)`, `normal()`)."""

import math

import numpy as np

TERMINALS = ("p", "w", "d", "s", "t", "pb")
STEP_TERMINALS = ("s", "t", "pb")                      # ändern sich von Schritt zu Schritt; p, w, d nicht
BINARY_OPS = ("+", "-", "*", "/", "min", "max")
UNARY_OPS = ("exp", "neg")
OPS_BASE = BINARY_OPS
OPS_EXP = BINARY_OPS + UNARY_OPS
N_LEAF_KINDS = len(TERMINALS) + 1                      # sechs Terminale und "Konstante" als eine Art
CONST_LOW, CONST_HIGH = 0.1, 5.0                       # neue Konstanten: auf zwei Nachkommastellen gerundet
CONST_MIN, CONST_MAX = 0.05, 10.0                      # Grenzen nach einer Punktmutation (drei Nachkommastellen)
DIV_EPS = 1e-6                                         # geschützte Division: a / b für |b| > 1e-6, sonst 1
MUTATION_KINDS = ("Konstante", "Operator", "Terminal", "Teilbaum")
TERMINAL_LABEL = {"p": "p", "w": "w", "d": "d", "s": "s", "t": "t", "pb": "p̄"}


def is_leaf(node) -> bool:
    return isinstance(node, (str, float))


def size(node) -> int:
    """Zahl der Knoten."""
    if is_leaf(node):
        return 1
    return 1 + sum(size(c) for c in node[1:])


def depth(node) -> int:
    """Tiefe: ein Blatt hat Tiefe 0."""
    if is_leaf(node):
        return 0
    return 1 + max(depth(c) for c in node[1:])


def terminals_of(node, acc=None) -> set:
    """Menge der Terminale im Baum; Konstanten erscheinen als "c"."""
    if acc is None:
        acc = set()
    if isinstance(node, str):
        acc.add(node)
    elif isinstance(node, float):
        acc.add("c")
    else:
        for c in node[1:]:
            terminals_of(c, acc)
    return acc


def operator_nodes(node, acc=None) -> list:
    """Alle inneren Knoten (Operatoren) in Vorordnung."""
    if acc is None:
        acc = []
    if not is_leaf(node):
        acc.append(node)
        for c in node[1:]:
            operator_nodes(c, acc)
    return acc


def has_exp(tree) -> bool:
    return any(n[0] == "exp" for n in operator_nodes(tree))


def has_exp_with_slack(tree) -> bool:
    """True, wenn unter einem exp-Knoten das Terminal s (Schlupf) steht."""
    return any(n[0] == "exp" and "s" in terminals_of(n[1]) for n in operator_nodes(tree))


# ---------------------------------------------------------------- Auswertung
def protected_div(a, b):
    """a / b für |b| > 1e-6, sonst 1 (elementweise)."""
    b_ = np.asarray(b, dtype=float)
    ok = np.abs(b_) > DIV_EPS
    return np.where(ok, a / np.where(ok, b_, 1.0), 1.0)


_BINARY = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": protected_div, "min": np.minimum, "max": np.maximum}
_UNARY = {"exp": np.exp, "neg": np.negative}


def evaluate_tree(node, p, w, d, s, t, pb):
    """Wert des Baums für die Arrays p, w, d, s (m, n) und t, pb (m, 1): einfacher rekursiver Interpreter, kein `eval`."""
    if isinstance(node, str):
        return {"p": p, "w": w, "d": d, "s": s, "t": t, "pb": pb}[node]
    if isinstance(node, float):
        return node
    if len(node) == 2:
        return _UNARY[node[0]](evaluate_tree(node[1], p, w, d, s, t, pb))
    return _BINARY[node[0]](evaluate_tree(node[1], p, w, d, s, t, pb), evaluate_tree(node[2], p, w, d, s, t, pb))


def _bind(node, p, w, d):
    """(fest, Wert) für Teilbäume ohne s, t, pb, sonst (False, Funktion(s, t, pb)). Feste Teilbäume werden hier einmal gerechnet."""
    if isinstance(node, str):
        if node == "p":
            return True, p
        if node == "w":
            return True, w
        if node == "d":
            return True, d
        if node == "s":
            return False, lambda s, t, pb: s
        if node == "t":
            return False, lambda s, t, pb: t
        if node == "pb":
            return False, lambda s, t, pb: pb
        raise ValueError(node)
    if isinstance(node, float):
        return True, node
    if len(node) == 2:
        f1 = _UNARY[node[0]]
        fest, a = _bind(node[1], p, w, d)
        if fest:
            return True, f1(a)
        return False, lambda s, t, pb: f1(a(s, t, pb))
    f2 = _BINARY[node[0]]
    fa, a = _bind(node[1], p, w, d)
    fb, b = _bind(node[2], p, w, d)
    if fa and fb:
        return True, f2(a, b)
    if fa:
        return False, lambda s, t, pb: f2(a, b(s, t, pb))
    if fb:
        return False, lambda s, t, pb: f2(a(s, t, pb), b)
    return False, lambda s, t, pb: f2(a(s, t, pb), b(s, t, pb))


class TreeRule:
    """Baum als Prioritätsregel für `dispatch`. `bind` rechnet Teilbäume ohne s, t, pb einmal vor (gleiche Werte, weniger Rechenschritte)."""

    __slots__ = ("tree",)

    def __init__(self, tree):
        self.tree = tree

    def __call__(self, p, w, d, s, t, pb):
        return evaluate_tree(self.tree, p, w, d, s, t, pb)

    def bind(self, p, w, d):
        fest, v = _bind(self.tree, p, w, d)
        if fest:
            return lambda s, t, pb: v
        return v


def tree_rule(tree) -> TreeRule:
    return TreeRule(tree)


# ---------------------------------------------------------------- Text, Graph, JSON
def _const_text(x: float) -> str:
    return f"{x:g}"


def tree_text(node) -> str:
    """Lesbare Infix-Schreibweise, z. B. `(max(p, s) / w)`."""
    if isinstance(node, str):
        return node
    if isinstance(node, float):
        return _const_text(node)
    if len(node) == 2:
        return f"{node[0]}({tree_text(node[1])})"
    op, left, right = node
    a, b = tree_text(left), tree_text(right)
    if op in ("+", "-", "*", "/"):
        return f"({a} {op} {b})"
    return f"{op}({a}, {b})"


def tree_dot(tree) -> str:
    """Graphviz-Quelltext des Baums (für `st.graphviz_chart`)."""
    lines = ["digraph baum {", '  node [fontname="Helvetica", fontsize=11];', '  edge [arrowsize=0.6];']
    counter = [0]

    def visit(node) -> str:
        name = f"n{counter[0]}"
        counter[0] += 1
        if isinstance(node, str):
            lines.append(f'  {name} [label="{TERMINAL_LABEL[node]}", shape=box, style="rounded,filled", fillcolor="#e8f0ee"];')
        elif isinstance(node, float):
            lines.append(f'  {name} [label="{_const_text(node)}", shape=box, style="rounded,filled", fillcolor="#f3efe2"];')
        else:
            label = {"neg": "−", "*": "×", "/": "÷"}.get(node[0], node[0])
            lines.append(f'  {name} [label="{label}", shape=ellipse];')
            for child in node[1:]:
                lines.append(f"  {name} -> {visit(child)};")
        return name

    visit(tree)
    lines.append("}")
    return "\n".join(lines)


def tree_to_json(node):
    """Baum als verschachtelte Liste (JSON-fähig): Terminal str, Konstante Zahl, Operator [op, Kinder...]."""
    if is_leaf(node):
        return node
    return [node[0]] + [tree_to_json(c) for c in node[1:]]


def tree_from_json(obj):
    """Umkehrung von `tree_to_json`; prüft Terminale, Operatoren und Stelligkeit."""
    if isinstance(obj, str):
        if obj not in TERMINALS:
            raise ValueError(f"unbekanntes Terminal {obj!r}")
        return obj
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return float(obj)
    op = obj[0]
    if op in UNARY_OPS and len(obj) == 2:
        return (op, tree_from_json(obj[1]))
    if op in BINARY_OPS and len(obj) == 3:
        return (op, tree_from_json(obj[1]), tree_from_json(obj[2]))
    raise ValueError(f"ungültiger Knoten {obj!r}")


# ---------------------------------------------------------------- Erzeugung
def random_leaf(rng):
    """Blatt: eine der sieben Blattarten gleich wahrscheinlich; Konstante = round(0,1 + 4,9 * u, 2)."""
    k = rng.below(N_LEAF_KINDS)
    if k < len(TERMINALS):
        return TERMINALS[k]
    return round(CONST_LOW + (CONST_HIGH - CONST_LOW) * rng.random(), 2)


def random_tree(rng, max_depth: int, method: str, ops=OPS_BASE):
    """`method` "voll" (alle Blätter in der Tiefe max_depth) oder "wachsen" (Blatt mit Wahrscheinlichkeit 7 / (7 + Zahl der Operatoren))."""
    if max_depth == 0:
        return random_leaf(rng)
    if method == "wachsen" and rng.random() < N_LEAF_KINDS / (N_LEAF_KINDS + len(ops)):
        return random_leaf(rng)
    op = ops[rng.below(len(ops))]
    if op in UNARY_OPS:
        return (op, random_tree(rng, max_depth - 1, method, ops))
    return (op, random_tree(rng, max_depth - 1, method, ops), random_tree(rng, max_depth - 1, method, ops))


def ramp(rng, i: int, ops=OPS_BASE, max_depth: int = 4):
    """Rampe (ramped half and half): Tiefe 2, 2, 3, 3, 4, 4, 2, ... abwechselnd "voll" und "wachsen"; nie tiefer als `max_depth`."""
    return random_tree(rng, min(2 + (i // 2) % 3, max_depth), "voll" if i % 2 == 0 else "wachsen", ops)


# ---------------------------------------------------------------- Variation
def paths(node, path=()) -> list:
    """Pfade aller Knoten in Vorordnung; der leere Pfad ist die Wurzel."""
    out = [path]
    if not is_leaf(node):
        for i in range(1, len(node)):
            out += paths(node[i], path + (i,))
    return out


def subtree(node, path):
    for i in path:
        node = node[i]
    return node


def replace(node, path, new):
    """Baum, in dem der Teilbaum am Pfad durch `new` ersetzt ist."""
    if not path:
        return new
    parts = list(node)
    parts[path[0]] = replace(node[path[0]], path[1:], new)
    return tuple(parts)


def crossover(rng, a, b, max_depth: int):
    """Ersetzt einen zufälligen Teilbaum von a durch einen zufälligen Teilbaum von b; bis zu vier Versuche, die Tiefengrenze zu halten, sonst a."""
    for _ in range(4):
        pa = paths(a)
        pb = paths(b)
        ca = pa[rng.below(len(pa))]
        cb = pb[rng.below(len(pb))]
        child = replace(a, ca, subtree(b, cb))
        if depth(child) <= max_depth:
            return child
    return a


def subtree_mutation(rng, a, max_depth: int, ops=OPS_BASE):
    """Ersetzt einen zufälligen Teilbaum durch einen neuen ("wachsen", Tiefe 1 bis 3); bis zu vier Versuche, sonst a."""
    for _ in range(4):
        pa = paths(a)
        ca = pa[rng.below(len(pa))]
        new = random_tree(rng, 1 + rng.below(3), "wachsen", ops)
        child = replace(a, ca, new)
        if depth(child) <= max_depth:
            return child
    return a


def point_mutation(rng, a, ops=OPS_BASE):
    """Ändert einen zufälligen Knoten. Rückgabe (Baum, Art): Terminal -> neues Blatt ("Terminal"), Konstante -> mal exp(0,3 * z)
    mit z standardnormal, begrenzt auf [0,05; 10] ("Konstante"), Operator -> anderer Operator gleicher Stelligkeit aus `ops` ("Operator")."""
    pa = paths(a)
    c = pa[rng.below(len(pa))]
    node = subtree(a, c)
    if isinstance(node, str):
        return replace(a, c, random_leaf(rng)), "Terminal"
    if isinstance(node, float):
        v = node * math.exp(0.3 * rng.normal())
        return replace(a, c, round(min(CONST_MAX, max(CONST_MIN, v)), 3)), "Konstante"
    pool = [o for o in ops if (o in UNARY_OPS) == (len(node) == 2)]
    if not pool:
        return a, "Operator"
    return replace(a, c, (pool[rng.below(len(pool))],) + tuple(node[1:])), "Operator"


def mutate(rng, a, max_depth: int, ops=OPS_BASE, p_subtree: float = 0.6):
    """Variation der (1+1)-Suche: Teilbaum-Mutation (0,6) oder Punktmutation (0,4). Rückgabe (Baum, Art aus MUTATION_KINDS)."""
    if rng.random() < p_subtree:
        return subtree_mutation(rng, a, max_depth, ops), "Teilbaum"
    child, kind = point_mutation(rng, a, ops)
    if depth(child) > max_depth:
        child = a
    return child, kind


# ---------------------------------------------------------------- ATC als Baum
def atc_tree(k: float):
    """ATC(k) als Baum, rangäquivalent zur Priorität (kleinster Wert zuerst): (p / w) * exp(max(s, p - p) / (k * pb)). 14 Knoten, Tiefe 5."""
    zero = ("-", "p", "p")
    return ("*", ("/", "p", "w"), ("exp", ("/", ("max", "s", zero), ("*", float(k), "pb"))))


def atc_tree_exact(k: float):
    """ATC(k) in der Form der Regel: neg((w / p) * exp(neg(max(s, 0) / (k * pb)))). 16 Knoten, Tiefe 7 (über der Tiefengrenze 6)."""
    zero = ("-", "p", "p")
    return ("neg", ("*", ("/", "w", "p"), ("exp", ("neg", ("/", ("max", "s", zero), ("*", float(k), "pb"))))))


MOTIF_TREE = ("/", ("max", "p", "s"), "w")             # WSPT mit Schlupf-Deckel: 5 Knoten, Tiefe 2
WSPT_TREE = ("/", "p", "w")
