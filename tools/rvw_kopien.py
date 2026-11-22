"""Kopien aus den beiden Vorgänger-Demos: welche Datei woher kommt und wie ihr Inhalt aus der Quelle entsteht.

Die Einplanung kommt aus `prioritaetsregel-evolution-demo` (Präfix `prg_`), das Packen aus `platzierungsfunktion-demo` (Präfix `plf_`).
Beide Quellen haben Dateien gleichen Namens (`*_scenario.py`, `*_algorithm.py`, `*_search.py`); deshalb bekommen die Kopien die Präfixe
`rvw_e_` (Einplanung) und `rvw_p_` (Packen). Der Zufallsgenerator ist in beiden Quellen dieselbe Datei und heißt hier einmal `rvw_rng.py`.
Der Inhalt einer Kopie ist die Quelle nach den Ersetzungen in `ERSETZUNGEN` (der Reihe nach), sonst bytegleich; `tests/test_copies.py` prüft das.

Aufruf (nur beim Bau, überschreibt die Kopien):  python tools/rvw_kopien.py
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJEKTE = ROOT.parent
VORLAGE_RNG = PROJEKTE / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"

QUELLEN = {
    "e": (PROJEKTE / "prioritaetsregel-evolution-demo", "prg_", "rvw_e_"),
    "p": (PROJEKTE / "platzierungsfunktion-demo", "plf_", "rvw_p_"),
}
# (Gruppe, Datei in der Quelle, Datei hier)
KOPIEN = [
    ("e", "prg_scenario.py", "rvw_e_scenario.py"),
    ("e", "prg_algorithm.py", "rvw_e_algorithm.py"),
    ("e", "prg_tree.py", "rvw_e_tree.py"),
    ("e", "prg_search.py", "rvw_e_search.py"),
    ("e", "prg_exact.py", "rvw_e_exact.py"),
    ("e", "prg_evaluation.py", "rvw_e_evaluation.py"),
    ("e", "prg_measure.py", "rvw_e_measure.py"),
    ("e", "data/prg_referenz.json", "data/rvw_e_referenz.json"),
    ("p", "plf_algorithm.py", "rvw_p_algorithm.py"),
    ("p", "plf_scenario.py", "rvw_p_scenario.py"),
    ("p", "plf_rules.py", "rvw_p_rules.py"),
    ("p", "plf_search.py", "rvw_p_search.py"),
]


def ersetzungen(gruppe: str) -> list[tuple[str, str]]:
    """Ersetzungen der Reihe nach: erst der Name des Zufallsgenerators, dann das Präfix."""
    _, alt, neu = QUELLEN[gruppe]
    return [(alt + "rng", "rvw_rng"), (alt, neu)]


def soll_inhalt(gruppe: str, quelle: str) -> str:
    """Inhalt der Kopie, wie er aus der Quelle entsteht (Zeilenenden als \\n)."""
    text = (QUELLEN[gruppe][0] / quelle).read_text(encoding="utf-8").replace("\r\n", "\n")
    if quelle.endswith(".json"):
        return text
    for alt, neu in ersetzungen(gruppe):
        text = text.replace(alt, neu)
    return text


def main() -> None:
    (ROOT / "data").mkdir(exist_ok=True)
    for gruppe, quelle, ziel in KOPIEN:
        (ROOT / ziel).write_text(soll_inhalt(gruppe, quelle), encoding="utf-8", newline="\n")
        print("kopiert:", quelle, "->", ziel)
    (ROOT / "rvw_rng.py").write_text(VORLAGE_RNG.read_text(encoding="utf-8").replace("\r\n", "\n"), encoding="utf-8", newline="\n")
    print("kopiert: Vorlage ->", "rvw_rng.py")


if __name__ == "__main__":
    main()
