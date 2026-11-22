"""Urteile und Verdikt-Sätze als reine Funktionen (keine Daten, kein Zustand); Schwellen aus `rvw_constants.py`.

Zwei Entscheidungsregeln, je Aufgabe eine, nie in einer Zählung gemischt:
* Einplanung, Regel D1: Delta = Reue(erzeugte Regel) − Reue(ATC(k)) je Lauf (Reue als Anteil). "besser", wenn mindestens 75 % der Läufe
  Delta < 0 haben, der Median höchstens −0,01 ist (ein Prozentpunkt) und der exakte zweiseitige Wilcoxon-Vorzeichen-Rang-Test p < 0,01 gibt.
* Packen: Delta = Überschuss(Regel) − Überschuss(Best Fit) in Prozentpunkten. "besser", wenn der Median höchstens −0,2 ist und mindestens
  15 von 20 Läufen Delta < 0 haben.
"schlechter" jeweils spiegelbildlich, sonst "gleich". Jede Verdikt-Funktion gibt (Art, Text) zurück; Art ist success, info oder warning."""

from math import comb
from statistics import median

import rvw_constants as C
from rvw_e_evaluation import wilcoxon_exact

URTEILSWORT = {
    "besser": "Die erzeugte Regel ist hier besser als ATC(k).",
    "gleich": "Kein belegter Unterschied zu ATC(k) (Regel D1 verlangt einen Anteil von mindestens 0,75, einen Prozentpunkt im Median und p < 0,01).",
    "schlechter": "Die erzeugte Regel ist hier schlechter als ATC(k).",
    "keine Daten": "Für diese Zelle liegen keine Läufe vor.",
}
ART = {"besser": "success", "gleich": "info", "schlechter": "warning", "keine Daten": "info"}
HINWEIS_GROSS = "Referenz ist bei n ab 30 die beste bekannte Folge, nicht bewiesen optimal; der Regret ist dort eine Untergrenze."
NICHT_DEFINIERT = ("info", "Der Regret ist für diese Zelle nicht definiert: die Summe der Referenzkosten ist 0.")


def de(x: float, stellen: int = 1) -> str:
    """Zahl mit Dezimalkomma; eine gerundete Null hat kein Vorzeichen; Minuszeichen typografisch."""
    v = round(float(x), stellen)
    if v == 0:
        v = 0.0
    return f"{v:.{stellen}f}".replace(".", ",").replace("-", "−")


def de_pm(x: float, stellen: int = 2) -> str:
    """Wie `de`, mit Pluszeichen bei positiven Werten."""
    v = round(float(x), stellen)
    return ("+" if v > 0 else "") + de(v, stellen)


def ganz(n) -> str:
    """Ganze Zahl mit Leerzeichen als Tausendertrenner."""
    return f"{int(n):,}".replace(",", " ")


def pct(anteil: float, stellen: int = 1) -> str:
    """Reue als Anteil -> Prozentzahl mit Dezimalkomma (ohne Prozentzeichen)."""
    return de(100.0 * anteil, stellen)


# ---------------------------------------------------------------- Urteile
def urteil_d1(deltas) -> dict:
    """Regel D1 (siehe Modulkopf). Rückgabe: {"urteil", "share_neg", "share_pos", "median", "p", "n"}; ohne Läufe "keine Daten"."""
    deltas = [float(x) for x in deltas]
    if not deltas:
        return {"urteil": "keine Daten", "share_neg": 0.0, "share_pos": 0.0, "median": 0.0, "p": 1.0, "n": 0}
    n = len(deltas)
    neg = sum(x < 0 for x in deltas) / n
    pos = sum(x > 0 for x in deltas) / n
    med = float(median(deltas))
    p = wilcoxon_exact(deltas)
    if neg >= C.D1_SHARE and med <= -C.D1_MEDIAN and p < C.D1_P:
        urteil = "besser"
    elif pos >= C.D1_SHARE and med >= C.D1_MEDIAN and p < C.D1_P:
        urteil = "schlechter"
    else:
        urteil = "gleich"
    return {"urteil": urteil, "share_neg": neg, "share_pos": pos, "median": med, "p": p, "n": n}


def urteil_packen(deltas, tol: float = C.PACK_TOL, k_min: int = C.PACK_K_MIN) -> tuple[str, float, int, int]:
    """Regel des Packens (siehe Modulkopf). Rückgabe: (Urteil, Median, Läufe mit Delta < 0, Läufe mit Delta > 0). Nullen zählen für keine Seite."""
    deltas = [float(x) for x in deltas]
    if not deltas:
        return "keine Daten", 0.0, 0, 0
    med = float(median(deltas))
    neg = sum(x < 0 for x in deltas)
    pos = sum(x > 0 for x in deltas)
    if med <= -tol and neg >= k_min:
        return "besser", med, neg, pos
    if med >= tol and pos >= k_min:
        return "schlechter", med, neg, pos
    return "gleich", med, neg, pos


def vorzeichentest_p(k: int, n: int) -> float:
    """Einseitige Wahrscheinlichkeit P(X >= k) für X ~ Bin(n; 0,5): der Wert hinter "mindestens 15 von 20"."""
    return sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n


def band_overfitting(ueber: float) -> str:
    """Bänder (gesetzt): unter 0,02 "kaum", unter 0,10 "spürbar", sonst "stark"."""
    if ueber < C.BAND_KAUM:
        return "kaum"
    if ueber < C.BAND_STARK:
        return "spürbar"
    return "stark"


# ---------------------------------------------------------------- Verdikte Einplanung
def verdikt_wechsel(regime: str, n: int, budget: int, train: str, test: str, gp_eigen: float, atc_eigen: float, gp: float, atc: float,
                    urteil: str, laeufe: int, s: int, t: int, ref_sum: float = 1.0) -> tuple[str, str]:
    """Kernfrage 1. Reue-Werte als Anteil (Median über die Läufe); s von t Familienwechsel-Zellen dieser Trainingsfamilie sind schlechter."""
    if ref_sum <= 0:
        return NICHT_DEFINIERT
    einheit = f"Zähleinheit: {ganz(budget)} Auswertungen für die Suche, {C.ATC_EVALS} für ATC(k)."
    if train == test:
        text = (f"Auf der eigenen Familie {train} (n = {n}) liegt die erzeugte Regel im Median bei {pct(gp)} % Regret, ATC(k) bei {pct(atc)} %. "
                f"{URTEILSWORT[urteil]} Urteil nach Regel D1 über {laeufe} Läufe. {einheit}")
    else:
        text = (f"Beim Wechsel von {train} nach {test} (n = {n}) liegt der Regret der erzeugten Regel im Median bei {pct(gp)} % statt {pct(gp_eigen)} % "
                f"auf der eigenen Familie, die von ATC(k) (k auf {train} eingestellt) bei {pct(atc)} % statt {pct(atc_eigen)} %. "
                f"{URTEILSWORT[urteil]} Urteil nach Regel D1 über {laeufe} Läufe. {einheit}")
    text += f" In {s} von {t} Familienwechsel-Zellen mit der Trainingsfamilie {train} ist die erzeugte Regel schlechter (Regime {C.REGIME_KURZ[regime]}, dieses Budget)."
    if n >= 30:
        text += " " + HINWEIS_GROSS
    return ART[urteil], text


def verdikt_trainingsmenge(m: int, fam: str, ueber: float, q_test: float, laeufe: int = C.RUNS) -> tuple[str, str]:
    """Kernfrage 2. ueber = Median von Q(Test) − Q(Training), q_test = Median von Q(Test)."""
    band = band_overfitting(ueber)
    text = (f"Mit {m} Trainingsinstanzen liegt das Overfitting (Q auf dem Test minus Q auf dem Training, Q = Kosten der Regel / Kosten von ATC(k)) "
            f"im Median bei {de_pm(ueber, 3)}: {band}. Auf frischen Instanzen derselben Familie kostet die Regel im Median das {de(q_test, 3)}-Fache "
            f"von ATC(k) (Familie {fam}, n = 10, {laeufe} Läufe, {ganz(C.MENGE_BUDGET)} Auswertungen).")
    if m == max(C.MENGEN) and q_test > C.Q_HINTER:
        text += f" Auch mit {m} Instanzen bleibt die Regel im Median hinter ATC(k)."
    return {"kaum": "success", "spürbar": "info", "stark": "warning"}[band], text


def verdikt_n(fam: str, n_train: int, n_test: int, k_train: float, k_star: float, r_fest: float, r_star: float, gp: float, atc: float,
              urteil: str, median_delta: float, laeufe: int = C.RUNS) -> tuple[str, str]:
    """Kernfrage 3. r_fest: Reue von ATC mit dem häufigsten gelernten k; r_star: mit dem im Nachhinein besten k (beides Anteile)."""
    text = (f"Familie {fam}, Test bei n = {n_test}: im Nachhinein ist k = {de(k_star, 2)} am besten. Mit dem bei n = {n_train} am häufigsten gelernten "
            f"k = {de(k_train, 2)} liegt ATC bei {pct(r_fest)} % Regret, mit dem besten k bei {pct(r_star)} % (nur Rückblick, kein Verfahren). "
            f"Die erzeugte Regel liegt im Median bei {pct(gp)} %, ATC(k aus n = {n_train}) bei {pct(atc)} %. {URTEILSWORT[urteil]}")
    if urteil == "gleich" and median_delta <= -C.D1_MEDIAN:
        text += " Der Median der erzeugten Regel ist kleiner, nach Regel D1 ist der Unterschied aber nicht belegt."
    text += f" Urteil über {laeufe} Läufe."
    if n_test >= 30:
        text += " " + HINWEIS_GROSS
    return ART[urteil], text


URTEILSWORT_MIX = {
    "besser": "Die gemischt trainierte Regel ist besser (Regel D1).",
    "gleich": "Kein belegter Unterschied (Regel D1).",
    "schlechter": "Die gemischt trainierte Regel ist schlechter (Regel D1).",
    "keine Daten": "Keine Läufe.",
}


def verdikt_mix(fam: str, n: int, regime: str, mix: float, eigen: float, fremd: float, urteil_atc: str, atc: float, laeufe: int = C.RUNS) -> tuple[str, str]:
    """Kernfrage 4. Mediane der Reue (Anteile): gemischt trainiert, auf der Testfamilie trainiert, Median der drei fremd trainierten."""
    schuetzt = mix <= fremd - C.MIX_SCHWELLE
    kostet = mix >= eigen + C.MIX_SCHWELLE
    kopf = f"Das gemischte Training liegt auf {fam} (n = {n}) im Median bei {pct(mix)} % Regret"
    if schuetzt and kostet:
        art, text = "info", (f"{kopf}: besser als eine auf einer anderen Familie trainierte Regel ({pct(fremd)} %), aber schlechter als eine "
                             f"auf {fam} trainierte ({pct(eigen)} %).")
    elif schuetzt:
        art, text = "success", (f"{kopf}: besser als eine auf einer anderen Familie trainierte Regel ({pct(fremd)} %) und nicht schlechter als eine "
                                f"auf {fam} trainierte ({pct(eigen)} %).")
    else:
        art, text = "warning", (f"Das gemischte Training bringt auf {fam} (n = {n}) keinen Schutz: {pct(mix)} % Regret gegen {pct(fremd)} % bei einer "
                                f"auf einer anderen Familie trainierten Regel (auf {fam} trainiert: {pct(eigen)} %).")
    text += (f" Gegen ATC(k), auf derselben gemischten Menge eingestellt ({pct(atc)} %): {URTEILSWORT_MIX[urteil_atc]} Mediane über {laeufe} Läufe im Regime "
             f"{C.REGIME_KURZ[regime]}; die Schwelle von einem Prozentpunkt zwischen den Medianen ist gesetzt.")
    if n >= 30:
        text += " " + HINWEIS_GROSS
    return art, text


# ---------------------------------------------------------------- Verdikt Packen
URTEILSWORT_PACKEN = {"besser": "besser als Best Fit", "gleich": "kein belegter Unterschied zu Best Fit", "schlechter": "schlechter als Best Fit",
                      "keine Daten": "keine Läufe"}


def verdikt_packen(verfahren: str, train: str, test: str, n: int, delta: float, q1: float, q3: float, n_neg: int, urteil: str, k_test: int,
                   laeufe: int = C.RUNS) -> tuple[str, str]:
    """Kernfrage 5. delta, q1, q3: Median und Quartile des Deltas gegen Best Fit in Prozentpunkten Überschuss."""
    text = (f"{verfahren}, auf der Familie „{train}“ trainiert (60 Gegenstände), auf „{test}“ mit {n} Gegenständen getestet: Delta gegen Best Fit {de_pm(delta)} "
            f"Prozentpunkte Überschuss im Median (Q25 bis Q75: {de_pm(q1)} bis {de_pm(q3)}), Delta < 0 in {n_neg} von {laeufe} Läufen: "
            f"{URTEILSWORT_PACKEN[urteil]}. Best Fit ist die Referenz; Maß: mittlerer Überschuss über die untere Schranke auf {k_test} Testfolgen.")
    if urteil == "gleich" and delta < 0:
        text += f" Der Median ist negativ, die Schwelle von {de(C.PACK_TOL, 1)} Punkten und {C.PACK_K_MIN} von {laeufe} Läufen wird nicht erreicht."
    return ART[urteil], text


# ---------------------------------------------------------------- Verdikt Beispielinstanz
def verdikt_beispiel(kosten_regel: float, kosten_atc: float, optimum: float | None) -> tuple[str, str]:
    """Eine Instanz: Kosten der erzeugten Regel, von ATC(k) und (bei n bis 12) des Optimums. Eine Instanz ist kein Befund."""
    if optimum is None:
        ref = ""
    elif optimum > 0:
        ref = (f" Das Optimum kostet {ganz(optimum)}: die erzeugte Regel liegt {de(100.0 * (kosten_regel / optimum - 1.0))} % darüber, "
               f"ATC(k) {de(100.0 * (kosten_atc / optimum - 1.0))} %.")
    else:
        ref = " Das Optimum kostet 0 (alle Aufträge pünktlich); ein Abstand in Prozent ist für diese Instanz nicht definiert."
    if kosten_regel < kosten_atc:
        art, wort = "success", "weniger als"
    elif kosten_regel > kosten_atc:
        art, wort = "warning", "mehr als"
    else:
        art, wort = "info", "gleich viel wie"
    return art, (f"Auf dieser einen Instanz kostet die Reihenfolge der erzeugten Regel {ganz(kosten_regel)} (Summe der gewichteten Verspätungen), "
                 f"die von ATC(k) {ganz(kosten_atc)}: die erzeugte Regel kostet {wort} ATC(k).{ref} Eine Instanz ist kein Befund; die Urteile unten zählen 20 Läufe "
                 f"auf 200 bzw. 80 Testinstanzen.")
