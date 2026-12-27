"""Feste Texte der App (ohne gemessene Zahlen: die stehen in den Verdikten und Zählzeilen, die aus den eingefrorenen Läufen gerechnet werden).

`ANNAHMEN` steht wortgleich in der README (Test `tests/test_claims.py`)."""

TITEL = "🧭 Auf fremden Instanzen: Was bleibt von einer erzeugten Regel?"

EINLEITUNG = """
Diese Demo der Reihe **Hyperheuristiken erklärt** fragt, was von einer **erzeugten Regel** übrig bleibt, wenn die Instanzen anders aussehen als im Training: andere Fristen, andere Größe, weniger Trainingsbeispiele, beim Packen andere Gegenstandsgrößen. Die beiden Vorgänger-Demos (Prioritätsregeln erzeugen, Platzierungsfunktionen erzeugen) testen auf frischen Instanzen **derselben Verteilung**; hier wechselt die Verteilung, und daneben steht jeweils eine **einfache Regel** (ATC mit einem eingestellten Wert k, beim Packen Best Fit). Beide Aufgaben sind erzeugte Modelle, keine Messung echter Betriebe.

Weiter unten: **💬 In einfachen Worten**, das Beispiel an einer Instanz, fünf **Kernfragen** mit Urteil, der Expander **🔧 Wie wir das erreichen – vollständiger Vergleich**, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""

EINFACH = """
Eine Suche kann eine Regel finden, die Aufträge in eine Reihenfolge bringt oder Gegenstände in Behälter legt. Bewertet wird sie an Beispielen, die man ihr vorher gezeigt hat. Das ist, als zeige man einem Lehrling alle Aufträge einer Woche und prüfe dann, ob er sie richtig sortiert: Er kann die Woche auswendig gelernt haben. Ob die Regel etwas taugt, zeigt sich erst bei Aufträgen, die anders aussehen: knappere Fristen, andere Größen, längere Listen. Diese Demo stellt die erzeugte Regel auf solche fremden Aufträge und daneben eine einfache feste Regel, die man mit wenig Aufwand einstellt. So sieht man, wann die gelernte Regel ihren Vorsprung behält und wann sie ihn verliert. Das gilt für die erzeugten Beispiele dieser Demo, nicht für ein echtes Lager oder eine echte Werkstatt.
"""

SO_FUNKTIONIERT = """
1. **Trainieren.** Eine Suche (Genetische Programmierung, kurz GP) baut aus Bausteinen eine Prioritätsregel und bewertet jeden Kandidaten auf 20 Trainingsinstanzen **einer** Familie. Eine **Auswertung** ist eine Regel auf diesen Trainingsinstanzen; das ist die Zähleinheit. Die einfache Regel ATC(k) bekommt ihr k auf denselben Instanzen aus 11 Werten: 11 Auswertungen.
2. **Wechseln.** Die fertige Regel wird auf Testinstanzen angewendet, die nie im Training waren, und zwar aus derselben Familie, aus einer **anderen Familie** (andere Enge und Spanne der Fristen) oder mit **anderer Auftragszahl n**.
3. **Vergleichen.** Gemessen wird der **Regret** (auch Reue genannt): Summe der Kosten über die Testinstanzen, geteilt durch die Summe einer Referenz (Optimum bzw. beste bekannte Folge), minus 1. Das Urteil „besser“, „gleich“ oder „schlechter“ gegen ATC(k) fällt über 20 Läufe nach einer vorab festgelegten Regel (D1).
4. **Warum das zählt:** Die Suche belohnt alles, was auf den Trainingsinstanzen Kosten spart, auch Eigenheiten, die nur diese Familie hat; ob das die gemessenen Verluste erklärt, ist hier nicht gemessen. Ob eine Regel solche Eigenheiten gelernt hat, zeigt erst der Wechsel.
"""

HAND_KOPF = """
**Kleinstes Beispiel zum Nachrechnen** (gesucht, nicht gemessen; es übertreibt die Wirkung). Der Regelraum hat nur drei Regeln, die „Suche“ wählt die mit der kleinsten Trainingssumme. Regeln der Einplanung, kleinster Wert zuerst, Gleichstand kleinster Index: **EDD** (Frist d), **WSPT** (p / w), **SD** (max(p, s) / w mit dem Schlupf s = d − t − p). Kosten = Σ w · max(0, Fertigstellung − Frist).
"""

HAND_PACKEN_KOPF = """
**Dasselbe beim Packen** (Kapazität 10, sechs Gegenstände, jeder sofort und endgültig platziert). Bewertet werden jeder offene Behälter, in den der Gegenstand passt, und der leere Behälter; die höchste Bewertung gewinnt, bei Gleichstand der kleinste Index. **Best Fit:** kleinste Lücke g nach dem Einsetzen. **Lückenziel a = 2:** die Lücke möglichst nahe an 2. **First Fit:** der vorderste passende Behälter. Überschuss = Mittel von Behälterzahl / untere Schranke, minus 1.
"""

ANNAHMEN = """
| Annahme | Was passiert, wenn sie nicht gilt | Wer setzt an |
|---|---|---|
| **Die Instanzen sind erzeugt.** Vier Familien der Einplanung aus Enge τ und Spanne β der Fristen, Dauern und Gewichte gleichverteilt; drei Familien von Gegenstandsgrößen beim Packen | Für Betriebsdaten ist nichts gemessen. Ein Nutzen in Logistik, Lager oder Fertigung ist nicht belegt | – |
| **Eine Zielfunktion, eine eigene Umsetzung.** Summe der gewichteten Verspätungen auf einer Maschine; eigene Genetische Programmierung (Population 50, Tiefengrenze 6), nicht irace und nicht HyFlex | Andere Operatoren, Populationen oder Fitnessfunktionen können das Bild ändern; gemessen ist nur diese Umsetzung | Demo „Prioritätsregeln erzeugen“ (Varianten der Suche) |
| **Referenz bei n ab 30 nicht bewiesen optimal** (beste bekannte Folge, an der exakten Rekursion bei n = 20 geeicht) | Der Regret ist dort eine Untergrenze; in Familie W ist die Referenzsumme klein, einzelne Instanzen bestimmen die Prozentwerte | – |
| **Der Gegner ATC(k) ist gerastert** (11 Werte für k) und mit 11 Auswertungen eingestellt | Ein feineres Gitter oder ein je Auftragszahl eingestelltes k ist nicht gemessen; „bestes k im Nachhinein“ ist ein Rückblick, kein Verfahren | – |
| **Das Urteil hat gesetzte Schwellen** (Anteil 0,75, ein Prozentpunkt, p < 0,01; beim Packen 0,2 Punkte und 15 von 20 Läufen) | Keine Korrektur für viele Vergleiche; alle Läufe einer Zelle teilen dieselben Testinstanzen. Die Zählungen sind mit dieser Einschränkung zu lesen | – |
| **Gemischtes Training nur in einer Form** (je 5 Instanzen aus vier Familien, zusammen 20) | Andere Mischungen, mehr Instanzen je Familie oder Familien außerhalb der vier sind nicht gemessen | – |
| **Packen: eindimensional, online, Kapazität 100, 1 000 Auswertungen**, eigene Regelräume | Größere Budgets, andere Trainingsmengen und die Wahl aus einer Menge von Regeln sind hier nicht gemessen | Demo „Platzierungsfunktionen erzeugen“ |
| **Kein Sprachmodell.** Alle Regeln stammen aus Zufallssuche, (1+1)-Suche, Genetischer Programmierung oder Evolution über Schablonen | Über Regeln, die ein Sprachmodell vorschlägt, sagt die Demo nichts | – |
| **Zähleinheit Auswertungen.** Verglichen wird die fertige Regel mit der fertigen Regel, nicht gleicher Aufwand | Gleiche Auswertungszahl heißt nicht gleiche Rechenzeit (Branke u. a. 2016); die Suche bekommt 1 000 bis 16 000 Auswertungen, ATC(k) 11 | – |
"""

VERFAHREN = """
| Name | Was es ist |
|---|---|
| **EDD** (Earliest Due Date) | Der Auftrag mit der frühesten Frist zuerst |
| **WSPT** (Weighted Shortest Processing Time) | Der Auftrag mit dem kleinsten Verhältnis Dauer / Gewicht zuerst |
| **ATC(k)** (Apparent Tardiness Cost) | Verbindet WSPT mit dem Schlupf: Aufträge mit viel Schlupf werden zurückgestellt, die Skala k regelt, wie stark. k wird auf den Trainingsinstanzen aus 11 Werten gewählt |
| **Erzeugte Regel** | Ein Ausdrucksbaum aus Dauer p, Gewicht w, Frist d, Schlupf s, Zeit t, mittlerer Restdauer p̄, Konstanten und den Operatoren +, −, ×, geschützte Division, min, max |
| **GP** (Genetische Programmierung) | Suche über Ausdrucksbäume: eine Population von 50 Bäumen, Auswahl im Turnier, Kreuzung und Mutation von Teilbäumen |
| **Regel D1** | Entscheidungsregel der Einplanung über 20 Läufe: „besser“ nur, wenn mindestens 75 % der Läufe besser sind, der Median mindestens einen Prozentpunkt Regret besser ist und ein Wilcoxon-Vorzeichen-Rang-Test p < 0,01 gibt |
| **Wilcoxon-Vorzeichen-Rang-Test** | Test für gepaarte Differenzen, der Vorzeichen und Rangfolge der Beträge nutzt; hier exakt gerechnet, zweiseitig |
| **Best Fit, First Fit** | Beim Packen: der passende Behälter mit der kleinsten Lücke bzw. der vorderste passende Behälter |
| **PR, PR2** | Feste Regeln des Packens mit einem bzw. zwei Einstellwerten, auf einem Gitter eingestellt (21 bzw. 64 Auswertungen) |
| **Z-, 11-, GP-, EA-** mit **-W, -T, -S** | Suchverfahren des Packens: Zufallssuche, (1+1)-Suche, Genetische Programmierung, Evolution; über Gewichtsvektoren (W), Bäume (T) oder Schablonen (S) |
| **Untere Schranke** | Summe der Gegenstandsgrößen durch die Kapazität, aufgerundet: weniger Behälter sind unmöglich |
"""

FORMELN_LESEHILFE = """
**Lesehilfe.** Gegeben sind bei der Einplanung n Aufträge mit Dauer, Gewicht und Frist, gesucht ist eine Reihenfolge mit kleiner Summe gewichteter Verspätungen. Beim Packen sind Gegenstandsgrößen in fester Reihenfolge gegeben, gesucht sind wenige Behälter. Der Block beschreibt Modell, Regeln und Maße vollständig; die **Suche** nach den Regeln ist ausdrücklich nur eine **Skizze** (sie wird hier nicht neu erklärt, die Demo wertet ihre Endregeln aus).

| Symbol | Bedeutung |
|---|---|
| $n$ | Zahl der Aufträge bzw. Gegenstände |
| $p_j, w_j, d_j$ | Dauer, Gewicht, Frist des Auftrags $j$ |
| $P$ | Summe der Dauern einer Instanz |
| $\\pi$ | Reihenfolge der Aufträge |
| $C_j, T_j$ | Fertigstellung und Verspätung |
| $\\tau, \\beta$ | Enge und Spanne der Fristen einer Familie |
| $U$, $t$, $s_j$, $\\bar p$ | wartende Aufträge, aktuelle Zeit, Schlupf, mittlere Dauer der wartenden Aufträge |
| $\\rho_j$ | Prioritätswert (kleinster zuerst) |
| $k$ | Skala von ATC |
| $Z$, $i$, $\\mathrm{ref}_i$ | Menge der Testinstanzen, Instanz, Referenzkosten |
| $\\ell$, $A_\\ell$, $k_\\ell$ | Lauf, erzeugte Regel des Laufs, im Lauf gelerntes k |
| $\\Delta_\\ell, Q_\\ell, \\mathrm{Ov}_\\ell$ | Differenz des Regrets, Kostenverhältnis, Overfitting |
| $K$ | Kapazität eines Behälters (100) |
| $b$, $u$, $g$, $q$, $e$ | Gegenstandsgröße, Rest des Behälters, Lücke nach dem Einsetzen, relative Position des Behälters, Kennzeichen des leeren Behälters |
| $m$ | Zahl der offenen Behälter |
| $a$, $\\lambda$, $\\mu$ | Einstellwerte der festen Regeln PR und PR2 |
| $\\beta_A(i)$ | Zahl der Behälter der Regel $A$ auf der Folge $i$ |
| $\\mathrm{Ues}$, $\\delta_\\ell$ | Überschuss über die untere Schranke und seine Differenz zu Best Fit |
"""

FORMELN = [
    ("md", "**Einplanung.** $n$ Aufträge mit Dauer $p_j\\in\\{1,\\dots,100\\}$, Gewicht $w_j\\in\\{1,\\dots,10\\}$ und Frist $d_j\\ge 0$ (ganzzahlig); eine Maschine, keine Freigabezeiten, keine Leerzeit. Gesucht ist eine Reihenfolge $\\pi$:"),
    ("tex", "\\min_{\\pi}\\ \\sum_{j=1}^{n} w_j\\,T_j,\\qquad T_j=\\max\\{0,\\,C_j-d_j\\},\\qquad C_{\\pi(i)}=\\sum_{l=1}^{i}p_{\\pi(l)}"),
    ("md", "**Instanzfamilie** $(\\tau,\\beta)$: mit $P=\\sum_j p_j$ ist $d_j$ gleichverteilt auf den ganzen Zahlen von $\\max\\{0,\\mathrm{rd}(P(1-\\tau-\\beta/2))\\}$ bis $\\mathrm{rd}(P(1-\\tau+\\beta/2))$ ($\\mathrm{rd}$: Runden auf die nächste ganze Zahl). Die vier Familien:"),
    ("tex", "E=(0{,}8;\\,0{,}2),\\quad M=(0{,}5;\\,0{,}6),\\quad W=(0{,}3;\\,0{,}6),\\quad S=(0{,}5;\\,1{,}0)"),
    ("md", "**Regeln.** Zur Zeit $t$ warten die Aufträge $U$; $s_j=d_j-t-p_j$ ist der Schlupf, $\\bar p=\\frac{1}{|U|}\\sum_{i\\in U}p_i$ die mittlere Dauer der wartenden Aufträge. Als Nächster kommt der Auftrag mit dem kleinsten Prioritätswert $\\rho_j$ (Gleichstand: kleinster Index; nicht endliche Werte zählen als $10^{300}$):"),
    ("tex", "\\rho^{\\mathrm{EDD}}_j=d_j,\\qquad \\rho^{\\mathrm{WSPT}}_j=\\frac{p_j}{w_j},\\qquad \\rho^{\\mathrm{SD}}_j=\\frac{\\max\\{p_j,\\,s_j\\}}{w_j}"),
    ("tex", "\\rho^{\\mathrm{ATC}(k)}_j=-\\frac{w_j}{p_j}\\exp\\!\\Big(-\\frac{\\max\\{s_j,0\\}}{k\\,\\bar p}\\Big),\\qquad k\\in\\{0{,}1;\\ 0{,}2;\\ 0{,}3;\\ 0{,}5;\\ 0{,}75;\\ 1;\\ 1{,}5;\\ 2;\\ 3;\\ 4;\\ 6\\}"),
    ("md", "**ATC(k gelernt):** das $k$ des Gitters mit der kleinsten Summe der Kosten auf der Trainingsmenge des Laufs (Gleichstand: kleinstes $k$), 11 Auswertungen. **Erzeugte Regel:** ein Ausdrucksbaum mit den Blättern $p, w, d, s, t, \\bar p$ und Konstanten aus $[0{,}1;\\,5]$ und den Operatoren $+,-,\\times,\\div$ (geschützt: bei $|\\text{Nenner}|\\le 10^{-6}$ ist das Ergebnis 1), min, max, Tiefe höchstens 6; der Baum liefert $\\rho_j$. **Suche (nur Skizze):** Genetische Programmierung mit Population 50, Turnier der Größe 3, Kreuzung mit Wahrscheinlichkeit 0,8, Teilbaum-Mutation 0,15, Kopie 0,05, der beste Baum bleibt erhalten; Fitness = Summe der Kosten über die Trainingsinstanzen; eine Auswertung = eine Regel auf der Trainingsmenge. Einzelheiten stehen in der Demo „Prioritätsregeln erzeugen“."),
    ("md", "**Maße.** Für eine Menge $Z$ von Testinstanzen mit Referenzkosten $\\mathrm{ref}_i$ (exaktes Optimum bei $n\\le 12$, beste bekannte Folge bei $n\\ge 30$) und eine Regel $A$:"),
    ("tex", "\\mathrm{Regret}(A,Z)=\\frac{\\sum_{i\\in Z}\\mathrm{Kosten}_A(i)}{\\sum_{i\\in Z}\\mathrm{ref}_i}-1"),
    ("md", "Lauf $\\ell=1,\\dots,20$ hat eine eigene Trainingsmenge und einen eigenen Zufalls-Seed der Suche; $A_\\ell$ ist seine erzeugte Regel, $k_\\ell$ das auf derselben Trainingsmenge gelernte $k$:"),
    ("tex", "\\Delta_\\ell=\\mathrm{Regret}(A_\\ell,Z)-\\mathrm{Regret}(\\mathrm{ATC}(k_\\ell),Z)"),
    ("tex", "Q_\\ell(Z)=\\frac{\\sum_{i\\in Z}\\mathrm{Kosten}_{A_\\ell}(i)}{\\sum_{i\\in Z}\\mathrm{Kosten}_{\\mathrm{ATC}(k_\\ell)}(i)},\\qquad \\mathrm{Ov}_\\ell=Q_\\ell(\\mathrm{Test})-Q_\\ell(\\mathrm{Training})"),
    ("md", "**Urteil D1:** „besser“, wenn $\\frac{1}{20}\\#\\{\\ell:\\Delta_\\ell<0\\}\\ge 0{,}75$, der Median von $\\Delta_\\ell$ höchstens $-0{,}01$ ist und der exakte zweiseitige Wilcoxon-Vorzeichen-Rang-Test $p<0{,}01$ gibt; „schlechter“ spiegelbildlich; sonst „gleich“. Alle Läufe einer Zelle teilen die Testinstanzen; keine Korrektur für viele Vergleiche."),
    ("md", "**Packen.** Kapazität $K=100$, Größen $b_1,\\dots,b_n\\in\\{1,\\dots,100\\}$ in fester Reihenfolge, jede Platzierung sofort und endgültig. Für den Gegenstand $b$ bekommt jeder offene Behälter $j\\in\\{0,\\dots,m-1\\}$ mit Rest $u_j\\ge b$ und der leere Behälter ($j=m$) eine Bewertung aus der Lücke $g=(u_j-b)/K$, der relativen Position $q=j/(m+1)$ und dem Kennzeichen $e$ ($e=1$ nur für den leeren Behälter). Gewählt wird der zulässige Behälter mit der höchsten Bewertung, bei Gleichstand der kleinste Index:"),
    ("tex", "\\mathrm{BF}=-g,\\qquad \\mathrm{FF}=-q,\\qquad \\mathrm{PR}(a)=-|g-a|,\\qquad \\mathrm{PR2}(\\lambda,\\mu)=-g-\\lambda\\,[\\,0<g<\\mu\\,]"),
    ("md", "Der Abstand $|g-a|$ wird auf 12 Nachkommastellen gerundet, damit gleiche Abstände gleich bleiben. **Erzeugte Regeln** des Packens sind Gewichtssummen über acht Bausteine, Ausdrucksbäume über $b/K$, $u/K$, $g$, $q$, $e$ oder Schablonen mit Einstellwerten (nur Skizze; Einzelheiten in der Demo „Platzierungsfunktionen erzeugen“). **Überschuss** einer Regel $A$ auf der Menge $Z$ und Differenz zu Best Fit in Prozentpunkten:"),
    ("tex", "\\mathrm{Ues}(A)=\\frac{100}{|Z|}\\sum_{i\\in Z}\\Big(\\frac{\\beta_A(i)}{\\lceil\\sum_{l}b_l^{(i)}/K\\rceil}-1\\Big),\\qquad \\delta_\\ell=\\mathrm{Ues}(A_\\ell)-\\mathrm{Ues}(\\mathrm{BF})"),
    ("md", "**Urteil beim Packen:** „besser“, wenn der Median von $\\delta_\\ell$ höchstens $-0{,}2$ ist und $\\delta_\\ell<0$ in mindestens 15 von 20 Läufen gilt (einseitiger Vorzeichentest: $P(X\\ge 15)=0{,}0207$ für $X\\sim\\mathrm{Bin}(20;\\,0{,}5)$); „schlechter“ spiegelbildlich; sonst „gleich“. **Familien:** gleichverteilt auf $\\{20,\\dots,70\\}$; drei Häufungen um 20, 35 und 55 (gleich wahrscheinlich, Normalstreuung 2); breit gestreut nach Normal(40; 22); jeweils auf ganze Zahlen gerundet und auf $\\{1,\\dots,100\\}$ begrenzt."),
    ("md", "**Literatur (mit Belegstufe).** Die ATC-Formel ist die verbreitete Einmaschinenform (Vepsalainen und Morton 1987; Rachamadugu und Morton 1982); die Primärtexte wurden nicht gelesen. Trennung von Trainings- und Testinstanzen, Overfitting (Überanpassung) bei kleiner Trainingsmenge und begrenzte Gültigkeit gleicher Auswertungszahl: Branke, Nguyen, Pickardt und Zhang 2016, „Automated design of production scheduling heuristics: a review“ (Übersichtsarbeit, angenommene Fassung gelesen). Dieselbe Übersicht berichtet beim Wechsel der Instanzen beides: sinkende Leistung mit wachsendem Abstand zum Training, unter anderem bei der Fristensetzung, und in einigen Studien recht robuste Regeln, auch gegenüber geänderter Fristensetzung (darunter dynamische Werkstattfertigung). Packen: Burke, Hyde, Kendall und Woodward 2007 (GECCO, im Wortlaut gelesen) beschreiben die Abwägung zwischen Leistung auf der Trainingsklasse der Stückgrößen und Allgemeinheit der Regel. Einordnung „Heuristiken erzeugen“: Burke u. a. 2013 (Übersichtsarbeit). Kein Literaturwert wird in dieser Demo nachgerechnet."),
]
