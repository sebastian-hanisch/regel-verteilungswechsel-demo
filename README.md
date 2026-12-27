# Auf fremden Instanzen: Was bleibt von einer erzeugten Regel? – Streamlit-Demo

<!-- Nach dem Deploy direkt hierher den Live-Link setzen (Leerzeile davor und danach):
**[→ Demo live ausprobieren](https://sebastianhanisch-regel-verteilungswechsel-demo.streamlit.app/)** -->

Teil der Reihe **„Hyperheuristiken erklärt“** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Die Reihe hat zwei Äste: Heuristiken **auswählen** und Heuristiken **erzeugen**. Diese Demo gehört zum zweiten Ast und folgt auf die Demos „Prioritätsregeln erzeugen“ (Einplanung) und „Platzierungsfunktionen erzeugen“ (Online-Packen). Beide testen ihre erzeugten Regeln auf frischen Instanzen **derselben Verteilung** wie im Training. Diese Demo hebt genau diese Annahme auf: Sie nimmt die Endregeln derselben Suchläufe und bewertet sie auf einer anderen Instanzfamilie, bei anderer Größe und nach einem Training mit weniger, mehr oder gemischten Instanzen.

Die beiden Aufgaben sind die Einplanung auf einer Maschine mit gewichteter Verspätung (1‖ΣwⱼTⱼ) und das eindimensionale Online-Packen. Alle Instanzen sind erzeugte Modelle, keine echten Daten; ein Nutzen in Logistik, Lager oder Fertigung ist damit nicht belegt. Neu gegenüber den Vorgängern ist nur die Auswertung auf fremden Testzellen und das Training mit anderer Trainingsmenge; die Suchverfahren selbst sind dieselben.

## Kernfrage

**Was bleibt von einer erzeugten Regel, wenn die Instanzen anders sind als im Training?**

Beim Wechsel der Familie in dieser Messung kein belegter Vorsprung gegenüber einer einfachen, eingestellten Regel. Voraussetzungen: eigene Umsetzungen der Suche (kein irace, kein HyFlex, kein Sprachmodell), kleine Maßstäbe, 20 Läufe je Zelle, Zähleinheit **Auswertung** (eine Regel auf der Trainingsmenge des Laufs). Dann gilt:

* **Einplanung, Wechsel der Familie.** Die Suche (Genetische Programmierung, 16 000 Auswertungen) wird auf einer von vier Instanzfamilien trainiert und auf einer anderen getestet; der Gegner ist ATC(k) mit einem auf derselben Trainingsfamilie eingestellten k (11 Auswertungen). In **54 von 72** Familienwechsel-Zellen ist die erzeugte Regel schlechter als ATC(k), in 18 gleich, **in keiner besser** (Regime klein 0 / 6 / 30, Regime groß 0 / 12 / 24 für besser / gleich / schlechter; Urteil nach Regel D1 über 20 Läufe). Auf der eigenen Familie (8 Zellen) ist sie in 2 Zellen besser, in 3 gleich und in 3 schlechter.
* **Packen, Wechsel der Familie.** Fünf Suchverfahren über Bäume und Schablonen (1 000 Auswertungen), trainiert auf einer von drei Familien und auf einer anderen getestet: in **13 von 30** Zellen schlechter als Best Fit, in 17 gleich, in keiner besser (Regel: Median 0,2 Prozentpunkte Überschuss und 15 von 20 Läufen).
* **Auch die einfache Regel hängt an der Verteilung:** Das beste k von ATC hängt von Familie und Auftragszahl ab (in Familie M bei n = 40 liegt ATC mit k = 1 bei 28,4 % Regret, mit k = 2 bei 17,9 %).

Das ist eine Aussage über diese Regelräume, diese Budgets, diese Familien und diese Entscheidungsregeln. Sie sagt nichts über Hyperheuristiken im Allgemeinen und nichts über Verfahren, die hier nicht gemessen sind.

## Befunde und Korrekturen gegenüber der Vormessung

Die Planung beruhte auf einer Vormessung mit einem anderen Zufallsgenerator (numpy) und beim Packen mit einem Fehler bei Gleichständen (Abstände in Gleitkommazahlen, in der Demo „Platzierungsfunktionen erzeugen“ behoben). Alle Zahlen dieser README stammen aus der Messung dieser Demo (SplitMix64, korrigierte Gleichstände). Es ist **eine** Messung mit den Zufalls-Seeds 0 bis 19 je Zelle, keine Wiederholung mit anderen Seeds: Die Zahlen sind Punktwerte. Verschoben hat sich:

| Aussage der Vormessung | Neumessung dieser Demo |
|---|---|
| Familienwechsel der Einplanung bei 16 000 Auswertungen: klein 0 / 0 / 36, groß 0 / 11 / 25, zusammen 61 von 72 schlechter | klein **0 / 6 / 30**, groß **0 / 12 / 24**, zusammen **54 von 72** schlechter; „keine besser“ hält. Bei 4 000 Auswertungen 62 von 72 (klein 0 / 1 / 35, groß 0 / 9 / 27), bei 1 000 Auswertungen 70 von 72 (klein 0 / 0 / 36, groß 0 / 2 / 34) |
| „Im Regime klein ist jede Familienwechsel-Zelle schlechter, bei jedem Budget“ | gilt nur bei 1 000 Auswertungen; bei 16 000 sind 6 Zellen „gleich“, alle zwischen den Familien M, S und W (M → W bei n = 8 und 10, M → S bei n = 8, S → M bei n = 8 und 12, S → W bei n = 10) |
| Eigene Familie mit anderer Auftragszahl (8 Zellen je Regime): klein 0 / 4 / 4, groß 3 / 3 / 2 | klein 0 / 5 / 3, groß 3 / 4 / 1 |
| Kippen (eigene Familie nicht schlechter, fremde Familie schlechter, gleiche Auftragszahl): klein 6, groß 5 | klein 3 (nur aus E, denn nur dort ist die eigene Zelle nicht schlechter), groß 7 |
| E → M klein: 14,2 % gegen 7,2 % Regret; E → W groß: 395 % gegen 81 % | E → M klein: 11,9 % gegen 7,3 %; E → W groß: 309 % gegen 79 % |
| ATC in Familie M bei n = 40: k = 1 etwa 25 %, k = 2 etwa 16 % | 28,4 % und 17,9 % |
| „Bestes k wächst mit n nur in E und M“ | Das im Nachhinein beste k wächst in E und M (1 bei n = 8 bis 12, 2 bis 3 bei n = 30 bis 60), in S nur am Ende (1,5 bei n = 60), in W nicht (0,75 bis 1). Das im Training **gelernte** k ist bei n = 40 in allen vier Familien größer als bei n = 10 (häufigster Wert 1 / 1 / 0,75 / 0,75 gegen 2 / 2 / 1 / 1), wie in der Demo „Prioritätsregeln erzeugen“ |
| Sprung der Auftragszahl, klein → groß: eigene Familie 0 / 7 / 5, fremde Familie 0 / 5 / 31; groß → klein: 0 / 12 / 0 und 1 / 17 / 18 | klein → groß: 0 / 8 / 4 und 0 / 10 / 26; groß → klein: 0 / 12 / 0 und 0 / 16 / 20 |
| Overfitting in Familie W bei 5 / 20 / 80 Trainingsinstanzen: +0,492 / +0,112 / +0,025 | +0,369 / +0,170 / +0,048 (der Wert bei 20 Instanzen ist derselbe Lauf wie in der Demo „Prioritätsregeln erzeugen“) |
| Gemischtes Training: nicht gemessen | gemessen (Abschnitt Befunde): es schützt in 9 von 12 (klein) und 11 von 12 (groß) Zellen gegenüber einer fremd trainierten Regel und kostet in 10 bzw. 11 von 12 Zellen gegenüber einer eigen trainierten |
| Packen, Räume Baum und Schablone, sieben Verfahren, 42 Fremdfamilien-Zellen: 0 / 18 / 24, größtes Delta +1,21 | Diese Demo hat in diesen Räumen **fünf** Suchverfahren (30 Zellen): **0 / 17 / 13**, größtes Median-Delta +1,23. Alle sieben Suchverfahren samt Gewichtsvektoren (42 Zellen): 0 / 19 / 23, größtes +1,80 |
| Packen bei n = 120: 21 mal gleich, Median −0,18 bis +0,12, in 7 von 21 Zellen negativ | 15 mal gleich, Median −0,11 bis +0,09, in 2 von 15 Zellen negativ |
| Familienscan: First Fit und Best Fit gleich auf 96 von 100 Folgen (Häufungen), 57 (gleichverteilt), 76 (breit gestreut) | auf den 200 Testfolgen 192, 129 und 143; auf den 400 Trainingsfolgen 386, 261 und 281 |

Weitere Abweichungen vom Plan: Die Regler der Kernfragen 2, 3 und 5 stehen in ihren Abschnitten, nicht in der Seitenleiste, und es gibt keinen Umschalter zwischen Einplanung und Packen (jede Kernfrage zeigt ihre Aufgabe). Die Standardwerte der Kernfragen 2 und 3 sind so gewählt, dass jedes Preset sich vom Standard unterscheidet. Die Heatmap folgt der gewählten Auftragszahl. Beim Packen sind neun statt sechs Testmengen gemessen (jede Familie mit 30, 60 und 120 Gegenständen). Der Regret der Läufe auf den Testzellen ist eingefroren und wird nicht bei jedem Klick neu gerechnet; ein Test rechnet Ausschnitte nach.

## Modell

- **Einplanung:** n Aufträge mit Dauer pⱼ (1 bis 100), Gewicht wⱼ (1 bis 10), Frist dⱼ auf einer Maschine, keine Freigabezeiten. Kosten einer Reihenfolge: Σ wⱼ·max(0, Cⱼ − dⱼ). Eine Regel gibt jedem wartenden Auftrag einen Wert, der kleinste kommt zuerst, bei Gleichstand der kleinste Index.
- **Vier Familien** aus Enge τ und Spanne β der Fristen (Fristen gleichverteilt zwischen P(1 − τ − β/2) und P(1 − τ + β/2), P = Summe der Dauern): E (0,8; 0,2) enge Fristen, M (0,5; 0,6), W (0,3; 0,6) weite Fristen, S (0,5; 1,0) breite Spanne.
- **Zwei Regime:** klein (Training n = 10, Test n = 8, 10, 12 mit je 200 Instanzen, Referenz = exaktes Optimum) und groß (Training n = 40, Test n = 30, 40, 60 mit je 80 Instanzen, Referenz = beste bekannte Folge, nicht bewiesen optimal). Je Lauf 20 eigene Trainingsinstanzen; die Testinstanzen einer Zelle sind fest und nie Teil eines Trainings.
- **Erzeugte Regel:** Ausdrucksbaum über p, w, d, Schlupf s = d − t − p, Zeit t, mittlere Dauer p̄ der wartenden Aufträge und Konstanten, Operatoren +, −, ×, geschützte Division, min, max, Tiefe höchstens 6; gesucht mit Genetischer Programmierung (Population 50). **Gegner:** ATC(k), k aus 11 Werten auf derselben Trainingsmenge gewählt.
- **Regret** (auch Reue genannt): Summe der Kosten über die Testinstanzen, geteilt durch die Summe der Referenz, minus 1. **Q:** Kosten der Regel geteilt durch Kosten von ATC(k). **Overfitting (Überanpassung):** Q auf dem Test minus Q auf dem Training.
- **Packen:** Kapazität 100, Gegenstände nacheinander, jeder sofort und endgültig. Eine Platzierungsfunktion bewertet jeden offenen Behälter, in den der Gegenstand passt, und den leeren; die höchste Bewertung gewinnt. Drei Familien: gleichverteilt (20 bis 70), drei Häufungen (um 20, 35, 55), breit gestreut (Normal mit Mittel 40 und Streuung 22). Training auf 20 Folgen mit 60 Gegenständen. **Maß:** Überschuss über die untere Schranke (Summe der Größen durch 100, aufgerundet), Delta gegen Best Fit in Prozentpunkten; negativ heißt weniger Behälter als Best Fit.

Die Formeln stehen in der App im Expander „📐 Mathematische Formulierung“.

## Methodik

- **Zwei Entscheidungsregeln, je Aufgabe eine, nie in einer Zählung gemischt.** Einplanung, Regel D1: Delta = Regret der erzeugten Regel minus Regret von ATC(k), gepaart je Lauf; „besser“, wenn mindestens 75 % der 20 Läufe Delta < 0 haben, der Median höchstens −1 Prozentpunkt ist und der exakte zweiseitige Wilcoxon-Vorzeichen-Rang-Test p < 0,01 gibt; „schlechter“ spiegelbildlich, sonst „gleich“. Packen: „besser“, wenn der Median des Deltas höchstens −0,2 Punkte ist und mindestens 15 von 20 Läufen Delta < 0 haben (einseitiger Vorzeichentest: 0,0207); „schlechter“ spiegelbildlich.
- **Zellen der Einplanung:** Trainingsfamilie mal Testfamilie mal Auftragszahl. Je Regime 36 Familienwechsel-Zellen (4 Trainingsfamilien, 3 fremde Familien, 3 Auftragszahlen), 8 Zellen mit eigener Familie und anderer Auftragszahl, 4 eigene Zellen.
- **Eingefroren** (`rvw_precomputed.json`, erzeugt von `generate_precomputed.py`): die Endregeln der Suchläufe, das je Lauf gelernte k und den Regret jeder Regel auf jeder Testzelle. Die Endregeln der Familienwechsel-Läufe und der Packläufe sind dieselben wie in den beiden Vorgänger-Demos (derselbe Code, dieselben Zufallsströme); neu gesucht wurde für die Trainingsmengen 5 und 80 (160 Läufe mit 4 000 Auswertungen; die 80 Läufe mit 20 Instanzen sind die Läufe der Vorgänger-Demo) und für das gemischte Training (40 Läufe mit 16 000 Auswertungen). **Live** rechnet die App die Beispielinstanz der Primäransicht und jedes Urteil aus den 20 Einzelwerten.
- **Größe der Messung:** Einplanung 160 Läufe (2 Regime, 4 Familien, 20 Läufe) mit je drei Kontrollpunkten (1 000, 4 000, 16 000 Auswertungen), jede Endregel auf allen 24 Testzellen bewertet; 240 Läufe zur Trainingsmenge; 40 Läufe mit gemischter Trainingsmenge. Packen 540 Endregeln (9 Verfahren, 3 Familien, 20 Läufe) auf neun Testmengen (200 Folgen, bei 120 Gegenständen 100 Folgen).
- **Zufall:** SplitMix64 mit je eigenem Strom für Test, Training, Suche und Beispielinstanz; kein `numpy.random`.

## Befunde (gemessen, keine Behauptungen)

Alle Zeilen: 20 Läufe je Zelle, Median über die Läufe, Einplanung mit 16 000 Auswertungen der Suche gegen 11 für ATC(k), wenn nicht anders genannt.

| Frage | Befund | Test |
|---|---|---|
| Gilt die Regel auf einer anderen Familie? | Familienwechsel-Zellen besser / gleich / schlechter: klein 0 / 6 / 30, groß 0 / 12 / 24. Bei 4 000 Auswertungen 0 / 1 / 35 und 0 / 9 / 27, bei 1 000 Auswertungen 0 / 0 / 36 und 0 / 2 / 34. In keiner der 216 Zählungen (72 Zellen, 3 Budgets) ist die erzeugte Regel besser | `test_familienwechsel` |
| Und auf der eigenen Familie? | Eigene Zelle: klein 0 / 1 / 3, groß 2 / 2 / 0. Eigene Familie mit anderer Auftragszahl: klein 0 / 5 / 3, groß 3 / 4 / 1 | `test_eigene_familie` |
| Wie groß ist der Verlust? | Regret der erzeugten Regel gegen ATC(k), Regime klein, n = 10: E → E 1,2 % gegen 1,2 %; E → M 11,9 % gegen 7,3 %; E → W 59,0 % gegen 17,4 %; E → S 15,5 % gegen 7,2 %; W → E 15,6 % gegen 2,2 %. Regime groß, n = 40: E → E 0,8 % gegen 1,9 %; E → M 17,1 % gegen 17,9 % (gleich); E → W 309 % gegen 79 %. In W groß ist die Summe der Referenz über 80 Instanzen nur 28 922, einzelne Instanzen bestimmen die Prozentwerte | `test_groessenordnung` |
| Kippt das Urteil beim Wechsel? | Paare, bei denen die Regel auf der eigenen Familie nicht schlechter, auf der fremden schlechter ist (gleiche Auftragszahl): klein 3 von 12 (E → M, E → W, E → S), groß 7 von 12 | `test_kippen` |
| Verliert auch ATC(k)? | Bestes k im Nachhinein bei n = 8 / 10 / 12 / 30 / 40 / 60: E 1 / 1 / 1 / 2 / 2 / 3; M 1 / 1 / 1 / 2 / 2 / 3; W 0,75 / 1 / 0,75 / 0,75 / 1 / 1; S 0,75 / 1 / 1 / 1 / 1 / 1,5. In M bei n = 40: k = 1 gibt 28,4 % Regret, k = 2 gibt 17,9 % | `test_atc_k` |
| Was passiert beim Sprung der Auftragszahl? | Regeln und k von n = 10, getestet bei n = 30, 40, 60: eigene Familie 0 / 8 / 4, fremde Familie 0 / 10 / 26. Regeln und k von n = 40, getestet bei n = 8, 10, 12: eigene Familie 0 / 12 / 0, fremde Familie 0 / 16 / 20. Bei n = 40 mit Regeln von n = 10: E 1,9 % gegen 3,0 % (gleich), M 25,3 % gegen 28,4 % (gleich), W 66,5 % gegen 34,2 % (schlechter), S 19,3 % gegen 20,3 % (gleich). In E, M und S liegt der Median der erzeugten Regel unter dem von ATC(k von n = 10); nach Regel D1 ist der Unterschied nirgends belegt | `test_n_sprung` |
| Hilft mehr Training? | Overfitting bei 5 / 20 / 80 Trainingsinstanzen (klein, 4 000 Auswertungen): E +0,015 / +0,004 / +0,002; M +0,109 / +0,039 / +0,019; W +0,369 / +0,170 / +0,048; S +0,077 / +0,034 / −0,001. Auf dem Test kostet die Regel in W das 1,346- / 1,215- / 1,041-Fache von ATC(k): auch mit 80 Instanzen bleibt sie im Median dahinter | `test_trainingsmenge` |
| Schützt gemischtes Training? | Je 5 Instanzen aus allen vier Familien, 12 Testzellen je Regime: Die gemischt trainierte Regel liegt in 9 (klein) und 11 (groß) Zellen mindestens einen Prozentpunkt unter dem Median der fremd trainierten Regeln und in 10 (klein) und 11 (groß) Zellen mindestens einen Prozentpunkt über der eigen trainierten. Die gemischte Menge enthält 5 Instanzen der Testfamilie, die fremd trainierten Regeln keine. Gegen ATC(k), auf derselben Mischung eingestellt: klein 0 / 5 / 7, groß 2 / 5 / 5 | `test_mix` |
| Packen: andere Familie | Fünf Suchverfahren über Bäume und Schablonen, 30 Zellen: 0 / 17 / 13, Median-Delta von 0,00 bis +1,23 Punkten. Median der Zellen je Trainingsfamilie: gleichverteilt +0,32, Häufungen +1,09, breit gestreut +0,15. Zwei Suchverfahren über Gewichtsvektoren, 12 Zellen: 0 / 2 / 10, bis +1,80. Regeln mit einem und zwei Einstellwerten (21 und 64 Auswertungen): je 6 von 6 Zellen gleich; bei den zwei Einstellwerten ist das größte Median-Delta +0,33, „gleich“ gilt dort, weil weniger als 15 von 20 Läufen schlechter sind | `test_packen_fremd` |
| Packen: andere Länge | Eigene Familie, fünf Suchverfahren, je 15 Zellen: mit 30 Gegenständen 0 / 9 / 6 (Median-Delta bis +0,39), mit 120 Gegenständen 0 / 15 / 0 (Median-Delta von −0,11 bis +0,09, in 2 Zellen negativ, nie „besser“). Mit 60 Gegenständen (die Lage der Vorgänger-Demo) 0 / 13 / 2 | `test_packen_laenge` |
| Warum verliert das Training auf den Häufungen am stärksten? | Beobachtung: Auf dieser Familie packen First Fit und Best Fit in 386 von 400 Trainingsfolgen gleich viele Behälter (gleichverteilt 261, breit gestreut 281). 9 der 20 Endregeln der Genetischen Programmierung haben dort auf beiden fremden Familien dasselbe Delta wie First Fit (+1,14 und +1,09 Punkte), bei der (1+1)-Suche über Bäume 7, bei der Zufallssuche über Bäume 2; nach einem Training auf den beiden anderen Familien keine. Dass das Training die Regeln deshalb nicht unterscheiden kann, ist eine Deutung, kein gemessener Ursachenbeleg | `test_scan_und_first_fit` |

**Lesart.** Ein Gewinn der erzeugten Regel auf ihrer Trainingsfamilie (im Regime groß in 2 von 4 eigenen Zellen) bleibt in dieser Messung auf einer anderen Familie nicht erhalten: Bei 16 000 Auswertungen ist sie in keiner Familienwechsel-Zelle besser als die einfache Regel und in 54 von 72 Zellen schlechter. Mit mehr Budget sinkt die Zahl der schlechteren Zellen (70, 62, 54 von 72 Zellen schlechter bei 1 000, 4 000, 16 000 Auswertungen), mit mehr Trainingsinstanzen sinkt in allen vier Familien das Overfitting (in E schon mit 5 Instanzen nur +0,015), und die gemischt trainierte Regel liegt in 9 bzw. 11 von 12 Zellen unter der fremd trainierten und in 10 bzw. 11 von 12 Zellen über der eigen trainierten. Beim Wechsel nur der Auftragszahl (Gegner mit dem k der Trainingsgröße) überwiegt „schlechter“ nicht (eigene Familie, andere Auftragszahl desselben Regimes: 3 und 1 von 8 Zellen; Sprung zwischen den Regimen: 4 und 0 von 12 Zellen); zusammen mit einem Familienwechsel überwiegt es (26 und 20 von 36 Zellen). Beim Packen gibt es auch auf der eigenen Familie keinen belegten Vorsprung: Mit 60 Gegenständen ist in den 27 Zellen aller neun Suchverfahren keines besser als Best Fit, in 21 gleich, in 6 schlechter. Wechselt die Verteilung, wäre ein erneutes Training zu prüfen; ob es sich lohnt, ist hier nicht gemessen. Die Kostenrechnung dazu gehört in die Demo zur Kostenfrage der Meta-Ebene, nicht hierher.

### Zahl gegen Test

| Zahl der README | Test in `tests/test_claims.py` | Art |
|---|---|---|
| Zählungen der Familienwechsel-, eigenen und n-Wechsel-Zellen, Kippen, Sprung der Auftragszahl, gemischtes Training | `test_familienwechsel`, `test_eigene_familie`, `test_kippen`, `test_n_sprung`, `test_mix` | exakt aus den eingefrorenen Läufen |
| Mediane des Regrets, Overfitting, Q | `test_groessenordnung`, `test_n_sprung`, `test_trainingsmenge` | exakt aus den eingefrorenen Läufen, auf die gedruckte Stelle gerundet |
| Bestes k, Regret von ATC je k | `test_atc_k` | exakt aus den eingefrorenen Tabellen; `tests/test_frozen.py` rechnet die Tabellen als Band neu |
| Zählungen und Deltas des Packens (auch eigene Familie, alle neun Verfahren), First Fit gegen Best Fit | `test_packen_fremd`, `test_packen_laenge`, `test_scan_und_first_fit` | exakt aus den eingefrorenen Läufen; der Scan wird neu gezählt |
| Handbeispiele (Kosten 28, 14, 8 …, Behälter 3, 2, 3 …, Delta −25 und +29,2 Punkte) | `tests/test_oracle_schedule.py`, `tests/test_oracle_packing.py` | exakt, gegen eine Rechnung mit Brüchen |
| Größe der Messung, Testzahl | `test_groesse_der_messung`, `test_testzahl_der_readme` | exakt |
| Zahlen der Vormessung (linke Spalte der Korrekturtabelle) | kein Test | Angaben der Planung, nicht dieser Messung |

Die eingefrorenen Läufe selbst prüft `tests/test_frozen.py`: Jede gespeicherte Trainingssumme und jedes k wird aus der neu erzeugten Trainingsmenge wiedergerechnet (160 Läufe, 480 Bäume), je Regime läuft eine Suche bis 1 000 Auswertungen neu und gibt den gespeicherten Baum, der Regret ausgewählter Regeln wird als Band neu gerechnet (relativ 10⁻⁶, weil ATC mit exp rechnet), ein Packlauf wird neu gesucht.

## Handbeispiel

Das kleinste Beispiel für „im Training die beste Regel, auf fremden Instanzen schlecht“ steht in der App unter „So funktioniert der Wechsel“. Einplanung, vier Aufträge, drei Regeln (EDD, WSPT und SD = max(p, s) / w): Auf den zwei Trainingsinstanzen kosten sie 52, 26 und 20 (Optimum 20), die Auswahl nimmt SD mit 0 % Regret. Auf den zwei Testinstanzen mit weiteren Fristen kosten sie 3, 6 und 6 (Optimum 2): SD hat 200 % Regret, EDD 50 %. Packen mit Kapazität 10: Auf den Trainingsfolgen braucht ein Lückenziel von 2 zusammen 5 Behälter, Best Fit 6 (Delta −25 Punkte Überschuss); auf den Testfolgen 9 gegen 7 (Delta +29,2 Punkte). Das Beispiel ist gesucht, nicht gezogen, und übertreibt die Wirkung; es ist eine Rechenhilfe, kein Beleg für die Größe des Effekts.

## Ehrliche Grenzen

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

Dazu:

- **Eine Messung, keine Wiederholung.** Jede Zelle hat 20 Läufe mit den Zufalls-Seeds 0 bis 19. Welche einzelne Zelle „gleich“ oder „schlechter“ ist, hängt an diesen Seeds; die Vormessung mit anderem Zufallsgenerator zählte 61 statt 54 von 72.
- **Dieselben Läufe wie die Vorgänger.** Die Familienwechsel-Zellen sind keine neuen Suchläufe, sondern die Endregeln der Demo „Prioritätsregeln erzeugen“ auf anderen Testzellen; ebenso beim Packen. Die Zählungen dieser Demo und der Vorgänger sind deshalb nicht unabhängig.
- **Beim Sprung der Auftragszahl ist auch der Gegner falsch eingestellt** (k von der anderen Auftragszahl). Ein Vergleich mit einem passend eingestellten k ist nicht gemessen.
- **Die Ursache der Verluste ist nicht gemessen.** Warum E → W im Regime groß am stärksten verliert und warum das gemischte Training in W weit hinter der eigen trainierten Regel bleibt, zeigt die Messung nicht.
- **Literatur.** Die ATC-Formel ist die verbreitete Einmaschinenform (Vepsalainen und Morton 1987; Rachamadugu und Morton 1982); die Primärtexte wurden nicht gelesen. Dass die Verteilung der Gegenstandsgrößen bestimmt, wie allgemein eine erzeugte Packregel ist, ist seit Burke, Hyde, Kendall und Woodward 2007 beschrieben (GECCO 2007, im Wortlaut gelesen, hier nicht nachgerechnet: Regeln für gleichverteilte Größenklassen, Abwägung zwischen Leistung auf der Trainingsklasse und Allgemeinheit). Die Übersicht von Branke u. a. 2016 (angenommene Fassung gelesen) berichtet aus der Literatur beides: Die Leistung erzeugter Regeln sinkt mit wachsendem Abstand zwischen Trainings- und Testinstanzen, unter anderem bei der Fristensetzung; einige Studien fanden die Regeln dagegen recht robust, auch gegenüber geänderter Fristensetzung (darunter dynamische Werkstattfertigung). Diese Demo misst statische Einplanung auf einer Maschine. Kein Literaturwert wird in dieser Demo geprüft.

## Bewusst nicht enthalten

- Kein Training in der App: alle Suchläufe sind eingefroren.
- Kein Wechsel der Aufgabe (eine Regel der Einplanung auf das Packen anwenden), kein Wechsel der Zielfunktion, keine stochastischen oder dynamischen Instanzen.
- Keine Suche mit ATC als Startbaum und kein Operatorsatz mit exp (beides in der Demo „Prioritätsregeln erzeugen“, dort ohne Wechsel der Familie).
- Budgets über 16 000 (Einplanung) und über 1 000 Auswertungen (Packen), größere Populationen, andere Operatoren.
- Die Wahl aus einer Menge von Regeln beim Wechsel der Verteilung und Regeln aus einem Sprachmodell.
- Keine Kostenrechnung der Meta-Ebene (was das erneute Training kostet), kein Vergleich mit irace oder HyFlex, kein Nachweis von Nutzen in der Praxis.
- Kein PDF-Export.

## Tests

220 Tests (pytest), darunter drei Orakel-Dateien mit unabhängigem Rechenweg (`test_oracle_schedule.py`: Einplanen gegen eine Schleife mit Brüchen, exakte Rekursion gegen Aufzählung, Baum-Auswerter gegen skalaren Interpreter; `test_oracle_packing.py`: Simulator gegen Schleife mit Brüchen, Optimum auf drei Wegen; `test_oracle_verdicts.py`: exakter Wilcoxon-Test gegen die Verteilung der Rangsumme und gegen scipy), Eigenschaften (`test_eigenschaften_rvw.py`), Kopier-Tests (`test_copies.py`), eingefrorene Läufe (`test_frozen.py`), Verdikte je Zweig und je Preset (`test_verdicts.py`), Zahlen dieser README (`test_claims.py`), Randfälle, Presets, Layout, AppTest für jeden Knopf, jeden Regler an beiden Grenzen und jede Auswahl jedes Auswahlfelds, Footer und Laufzeit-Importe. Nicht geprüft: die Darstellung im Browser (Plotly, fester Kopf) und die Tests unter Linux.

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

## Dateistruktur

| Datei | Inhalt |
|---|---|
| `app.py` | Seite: Einleitung, Handbeispiele, Beispielinstanz, fünf Kernfragen, vollständiger Vergleich, Annahmen, Formeln |
| `rvw_constants.py` | Auswahlwerte der Regler, Schwellen, Presets, Farben |
| `rvw_presets.py`, `rvw_layout.py` | Permalink, Presets mit Hervorhebung; fester Kopf |
| `rvw_texts.py` | feste Texte der App (die Annahmen-Tabelle steht wortgleich in dieser README) |
| `rvw_scenario.py` | Handbeispiele, Beispielinstanz |
| `rvw_evaluation.py` | Regret, Q, Überschuss; Handbeispiele und Beispielinstanz gerechnet |
| `rvw_verdicts.py` | Entscheidungsregeln und Verdikt-Sätze als reine Funktionen |
| `rvw_frozen.py` | eingefrorene Läufe laden, Zellen, Zählungen, Zusammenfassung |
| `rvw_measure.py` | Messblöcke (Bewertung auf allen Testzellen, Trainingsmenge, gemischtes Training, Packen) |
| `rvw_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `rvw_rng.py` | SplitMix64 (wörtliche Kopie der Vorlage) |
| `rvw_e_*.py`, `data/rvw_e_referenz.json` | Kern der Einplanung, kopiert aus der Demo „Prioritätsregeln erzeugen“ (Präfix ersetzt, sonst bytegleich) |
| `rvw_p_*.py` | Kern des Packens, kopiert aus der Demo „Platzierungsfunktionen erzeugen“ |
| `generate_precomputed.py` | erzeugt `rvw_precomputed.json` blockweise und die Zusammenfassung `rvw_tabellen.json` |
| `rvw_precomputed.json`, `rvw_tabellen.json` | eingefrorene Läufe; alle Zählungen und Mediane als kleine Tabelle |
| `messungen/` | Rohdateien je Block, Ausgaben der Läufe, `auswertung.py` mit allen Tabellen der Neumessung |
| `tools/rvw_kopien.py` | Liste der Kopien und ihre Ersetzungen (Grundlage des Kopier-Tests) |
| `tests/` | siehe Abschnitt Tests; `referenz.py` enthält die unabhängigen Rechenwege |

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Gebaut mit Streamlit, Plotly, pandas und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Hyperheuristiken: Auswählen und Erzeugen](https://sebastianhanisch.net/konzepte-hyperheuristiken.html).
