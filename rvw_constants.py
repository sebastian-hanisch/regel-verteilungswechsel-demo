"""Feste Werte der Demo: Auswahlmöglichkeiten der Regler, Schwellen der Urteile, Presets, Farben.

Alle Regler haben feste Auswahlwerte, weil nur eingefrorene Zellen existieren (kein Regler mit berechneten Grenzen)."""

# ---------------------------------------------------------------- Einplanung
REGIMES = ("klein", "gross")
REGIME_LABEL = {"klein": "klein (Training n = 10, Test n = 8, 10, 12)", "gross": "groß (Training n = 40, Test n = 30, 40, 60)"}
REGIME_KURZ = {"klein": "klein", "gross": "groß"}
FAMILIES = ("E", "M", "W", "S")
FAMILY_LABEL = {"E": "E: enge Fristen", "M": "M: mittlere Enge", "W": "W: weite Fristen", "S": "S: breite Spanne"}
BUDGETS = (1000, 4000, 16000)
LAGEN = ("kleiner", "wie Training", "größer")          # Lage des Test-n im Regime: Index in die drei Test-n
RUNS = 20
ATC_EVALS = 11                                         # Auswertungen, um k auf dem Gitter einzustellen
MENGEN = (5, 20, 80)
MENGE_BUDGET = 4000
RICHTUNGEN = ("klein → groß", "groß → klein")
RICHTUNG_REGIME = {"klein → groß": "klein", "groß → klein": "gross"}     # Regime des Trainings
SEED_MAX = 999
SCHRITT_MAX = 12                                       # Schritt-Regler der Beispielinstanz: 0 bis 12 eingeplante Aufgaben

# ---------------------------------------------------------------- Packen
PACK_FAMILIES = ("gl_20_70", "clu3", "stark")
PACK_FAMILY_LABEL = {"gl_20_70": "gleichverteilt (20 bis 70)", "clu3": "drei Häufungen (20, 35, 55)", "stark": "breit gestreut (Normal 40; 22)"}
PACK_FAMILY_KURZ = {"gl_20_70": "gleichverteilt", "clu3": "Häufungen", "stark": "breit gestreut"}
PACK_NS = (30, 60, 120)
PACK_N_TRAIN = 60
PACK_BUDGET = 1000
PACK_METHODS = ("GP-T", "EA-S", "PR2", "Z-T", "11-T", "Z-S", "Z-W", "11-W", "PR")
PACK_METHOD_LABEL = {
    "GP-T": "GP-T: Genetische Programmierung über Bäume", "EA-S": "EA-S: Evolution über Schablonen", "PR2": "PR2: Zwei-Parameter-Regel (Gitter)",
    "Z-T": "Z-T: Zufallssuche über Bäume", "11-T": "11-T: (1+1)-Suche über Bäume", "Z-S": "Z-S: Zufallssuche über Schablonen",
    "Z-W": "Z-W: Zufallssuche über Gewichtsvektoren", "11-W": "11-W: (1+1)-Suche über Gewichtsvektoren", "PR": "PR: Ein-Parameter-Regel (Gitter)",
}
PACK_EVALS = {"PR": 21, "PR2": 64}                     # Auswertungen der Gitterregeln; alle Suchverfahren: PACK_BUDGET
PACK_BAUM_SCHABLONE = ("Z-T", "11-T", "GP-T", "Z-S", "EA-S")    # Suchverfahren der Räume Baum und Schablone
PACK_GEWICHT = ("Z-W", "11-W")                                  # Suchverfahren des Raums Gewichtsvektor
PACK_SUCHE = PACK_BAUM_SCHABLONE + PACK_GEWICHT

# ---------------------------------------------------------------- Schwellen (gesetzt, nicht aus Daten)
D1_SHARE = 0.75            # Anteil der Läufe mit Delta < 0 (bzw. > 0)
D1_MEDIAN = 0.01           # ein Prozentpunkt Reue (Reue als Anteil)
D1_P = 0.01                # zweiseitiger exakter Wilcoxon-Vorzeichen-Rang-Test
PACK_TOL = 0.2             # Prozentpunkte Überschuss
PACK_K_MIN = 15            # von 20 Läufen
BAND_KAUM = 0.02           # Overfitting unter 0,02: "kaum"
BAND_STARK = 0.10          # ab 0,10: "stark"
Q_HINTER = 1.01            # Q(Test) über 1,01: die Regel bleibt hinter ATC(k)
MIX_SCHWELLE = 0.01        # ein Prozentpunkt Reue zwischen den Medianen

# ---------------------------------------------------------------- Standardwerte der Regler
DEFAULTS = {
    "regime": "klein", "budget": 16000, "train_fam": "E", "test_fam": "M", "lage": "wie Training", "lauf": 0, "seed": 0,
    "menge": 20, "menge_fam": "W", "n_fam": "W", "richtung": "klein → groß",
    "pack_methode": "GP-T", "pack_fam": "gl_20_70", "pack_test_fam": "gl_20_70", "pack_test_n": 60,
}

# Presets: nur die genannten Regler weichen vom Standard ab (ein Preset ohne Eintrag meint den Standardwert).
PRESETS = {
    "Eng trainiert, mittel getestet": {},
    "Eng trainiert, weit getestet": {"regime": "gross", "test_fam": "W"},
    "Eigene Familie (Gegenprobe)": {"test_fam": "E"},
    "Wenig Training": {"menge": 5},
    "Viel Training": {"menge": 80},
    "Größerer Sprung in n": {"n_fam": "E"},
    "Gemischt trainiert": {"train_fam": "W", "test_fam": "E"},
    "Packen: auf Häufungen trainiert": {"pack_fam": "clu3"},
    "Packen: doppelt so lange Folgen": {"pack_test_n": 120},
}
PRESET_HELP = {
    "Eng trainiert, mittel getestet": "Einplanung, Regime klein, 16 000 Auswertungen: auf Familie E trainiert, auf Familie M getestet (Kernfrage 1).",
    "Eng trainiert, weit getestet": "Regime groß: auf E trainiert, auf W getestet. In W ist die Referenzsumme klein, die Prozentwerte sind groß (Kernfrage 1).",
    "Eigene Familie (Gegenprobe)": "Auf E trainiert und auf frischen Instanzen aus E getestet: die Lage der beiden Vorgänger-Demos (Kernfrage 1).",
    "Wenig Training": "Nur 5 Trainingsinstanzen, Familie W, 4 000 Auswertungen (Kernfrage 2).",
    "Viel Training": "80 Trainingsinstanzen, Familie W, 4 000 Auswertungen (Kernfrage 2).",
    "Größerer Sprung in n": "Familie E: bei n = 10 trainiert, bei n = 30, 40 und 60 getestet (Kernfrage 3).",
    "Gemischt trainiert": "Test auf Familie E: Regel aus W, Regel aus E und Regel aus der gemischten Trainingsmenge nebeneinander (Kernfragen 1 und 4).",
    "Packen: auf Häufungen trainiert": "Genetische Programmierung über Bäume, auf der Familie mit drei Häufungen trainiert, auf der gleichverteilten getestet (Kernfrage 5).",
    "Packen: doppelt so lange Folgen": "Auf Folgen mit 60 Gegenständen trainiert, auf Folgen mit 120 getestet (Kernfrage 5).",
}

# ---------------------------------------------------------------- Farben
FARBE_REGEL = "#d95f02"        # erzeugte Regel
FARBE_ATC = "#1b9e77"          # ATC(k) bzw. Best Fit als Gegner
FARBE_OPT = "#7570b3"          # Optimum / Referenz
FARBE_MIX = "#e7298a"          # gemischt trainiert
FARBE_GRAU = "#8c8c8c"
FARBE_URTEIL = {"besser": "#1b9e77", "gleich": "#8c8c8c", "schlechter": "#d95f02", "keine Daten": "#cccccc"}
FARBE_SPAET = "#d62728"
FARBE_PUENKTLICH = "#2ca02c"
