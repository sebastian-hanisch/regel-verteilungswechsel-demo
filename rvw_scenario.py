"""Szenario dieser Demo: die Handbeispiele (kleinstes Beispiel für "im Training am besten, auf fremden Instanzen schlecht") und die
Beispielinstanz der Primäransicht. Die Instanzfamilien selbst stehen in den kopierten Dateien `rvw_e_scenario.py` (Einplanung) und
`rvw_p_scenario.py` (Packen).

Handbeispiel A (Einplanung, je vier Aufträge, Tripel p, w, d): I1 und I2 sind das Training ("eng"), I3 und I4 der Test ("weit").
Handbeispiel B (Packen, Kapazität 10, je sechs Gegenstände): B1 und B2 Training, B3 und B4 Test. Die Instanzen sind gesucht, nicht gezogen;
sie übertreiben die Wirkung und sind keine Messung."""

import rvw_e_scenario as ES

HAND_TRAIN = {"I1": ((2, 5, 2, 1), (2, 1, 3, 2), (1, 4, 5, 4)), "I2": ((1, 4, 2, 4), (2, 2, 3, 1), (4, 5, 4, 3))}
HAND_TEST = {"I3": ((2, 1, 3, 5), (3, 1, 3, 2), (7, 8, 11, 9)), "I4": ((4, 1, 4, 1), (3, 1, 2, 3), (8, 8, 9, 9))}
HAND_RULES = ("EDD", "WSPT", "SD")            # SD = "Schlupf-Deckel": max(p, s) / w

PACK_HAND_CAPACITY = 10
PACK_HAND_TRAIN = {"B1": (6, 5, 3, 2, 2, 2), "B2": (3, 2, 6, 4, 4, 6)}
PACK_HAND_TEST = {"B3": (5, 5, 5, 6, 4, 5), "B4": (3, 7, 7, 4, 5, 7)}
PACK_HAND_RULES = ("Best Fit", "Lückenziel a = 2", "First Fit")
PACK_HAND_A = 0.2                             # Lückenziel 2 bei Kapazität 10, als Anteil der Kapazität

PURPOSE_BEISPIEL = 7                          # Zweck des Zufallsstroms der Beispielinstanz (die kopierten Dateien nutzen 1 bis 6)


def beispiel_instanz(fam: str, n: int, seed: int):
    """Eine frische Instanz der Familie mit n Aufträgen: Seed-Tupel (7, Familie, n, Zufalls-Seed). Rückgabe (p, w, d) der Form (1, n)."""
    return ES.generate_instances(fam, n, 1, ES.seed_for(PURPOSE_BEISPIEL, ES.FAMILY_ID[fam], n, seed))
