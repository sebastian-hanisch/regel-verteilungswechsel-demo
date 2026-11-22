"""Auf fremden Instanzen: Was bleibt von einer erzeugten Regel? - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Die Suchläufe (Endregeln, eingestelltes k) und ihre Bewertung auf den Testzellen sind eingefroren (`rvw_precomputed.json`, erzeugt von
`generate_precomputed.py`); live gerechnet wird die Beispielinstanz der Primäransicht und jedes Urteil aus den Einzelwerten der 20 Läufe.

Lauffähig mit: streamlit run app.py
"""

import pandas as pd
import streamlit as st

import rvw_constants as C
import rvw_evaluation as EV
import rvw_frozen as F
import rvw_texts as TX
import rvw_verdicts as V
import rvw_visualization as VIS
from rvw_e_algorithm import K_GRID
from rvw_layout import dunkles_design, kopf_css
from rvw_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    options,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)

st.set_page_config(page_title="Auf fremden Instanzen – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _beispiel(regime, train_fam, test_fam, n, lauf, budget, seed):
    return EV.beispiel(regime, train_fam, test_fam, n, lauf, budget, seed)


@st.cache_data(show_spinner=False)
def _hand():
    return EV.hand_einplanung(), EV.hand_packen()


@st.cache_data(show_spinner=False)
def _tabelle_einplanung(regime, budget):
    """Alle 48 Paare (Training, Test, n) des Regimes als Tabelle."""
    rows = []
    for a in C.FAMILIES:
        for b in C.FAMILIES:
            for n in F.N_TESTS[regime]:
                z = F.zelle(regime, budget, a, b, n)
                rows.append({"Training": a, "Test": b, "n": n, "Art": "eigene Familie" if a == b else "Familienwechsel",
                             "Regret erzeugte Regel (Median, %)": 100.0 * z["gp_med"], "Regret ATC(k) (Median, %)": 100.0 * z["atc_med"],
                             "Läufe mit kleinerem Regret": int(round(z["urteil"]["share_neg"] * C.RUNS)), "Urteil": z["urteil"]["urteil"],
                             "Summe der Referenz": z["ref_sum"]})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def _tabelle_packen(test_art):
    """Alle Verfahren mal Trainingsfamilie für eine Art von Testmenge."""
    rows = []
    for m in C.PACK_METHODS:
        for a in C.PACK_FAMILIES:
            if test_art == "andere Familie, n = 60":
                ziele = [(b, 60) for b in C.PACK_FAMILIES if b != a]
            else:
                ziele = [(a, int(test_art.split("= ")[1]))]
            for b, n in ziele:
                p = F.packen(m, a, b, n)
                rows.append({"Verfahren": m, "Training": C.PACK_FAMILY_LABEL[a], "Test": f"{C.PACK_FAMILY_LABEL[b]}, n = {n}",
                             "Delta Training (Median)": p["train_median"], "Delta Test (Median)": p["median"], "Läufe mit Delta < 0": p["n_neg"],
                             "Urteil": p["urteil"]})
    return pd.DataFrame(rows)


def zeige(verdikt):
    art, text = verdikt
    getattr(st, art)(text)


def zaehlsatz(z) -> str:
    return f"{z[0]} besser, {z[1]} gleich, {z[2]} schlechter"


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in rvw_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title(TX.TITEL)
st.markdown(TX.EINLEITUNG)

with st.expander("💬 In einfachen Worten"):
    st.markdown(TX.EINFACH)

with st.expander("So funktioniert der Wechsel", expanded=True):
    st.markdown(TX.SO_FUNKTIONIERT)
    hand_e, hand_p = _hand()
    st.markdown(TX.HAND_KOPF)
    st.dataframe(pd.DataFrame([
        {"Instanz": name, "Rolle": "Training" if name in ("I1", "I2") else "Test", "Dauern p": str(list(r["p"])), "Gewichte w": str(list(r["w"])),
         "Fristen d": str(list(r["d"])), **{f"{k} (Folge, Kosten)": f"{' '.join(map(str, v['folge']))}, {v['kosten']}" for k, v in r["regeln"].items()},
         "Optimum": r["optimum"]} for name, r in hand_e["instanzen"].items()]), hide_index=True, width="stretch")
    tr, te = hand_e["training"], hand_e["test"]
    st.info(
        f"Training (I1, I2): Summe der Kosten EDD {tr['summe']['EDD']}, WSPT {tr['summe']['WSPT']}, SD {tr['summe']['SD']}, Optimum {tr['referenz']}. "
        f"Die Auswahl nimmt {hand_e['gewaehlt']} mit {V.de(100 * tr['reue'][hand_e['gewaehlt']], 0)} % Regret. "
        f"Test (I3, I4, weitere Fristen): EDD {te['summe']['EDD']}, WSPT {te['summe']['WSPT']}, SD {te['summe']['SD']}, Optimum {te['referenz']}. "
        f"Die gewählte Regel hat dort {V.de(100 * te['reue']['SD'], 0)} % Regret, EDD {V.de(100 * te['reue']['EDD'], 0)} %: "
        f"die im Training schlechteste Regel ist auf dem Test die beste der drei.")
    st.markdown(TX.HAND_PACKEN_KOPF)
    st.dataframe(pd.DataFrame([
        {"Folge": name, "Rolle": "Training" if name in ("B1", "B2") else "Test", "Größen": str(list(r["folge"])), "untere Schranke": r["schranke"],
         "Optimum": r["optimum"], **{k: v["behaelter"] for k, v in r["regeln"].items()}} for name, r in hand_p["folgen"].items()]),
        hide_index=True, width="stretch")
    ptr, pte = hand_p["training"], hand_p["test"]
    st.info(
        f"Training (B1, B2): Best Fit {ptr['behaelter']['Best Fit']} Behälter, Lückenziel {ptr['behaelter']['Lückenziel a = 2']}, First Fit "
        f"{ptr['behaelter']['First Fit']}. Die Auswahl nimmt das Lückenziel (Delta gegen Best Fit {V.de_pm(ptr['delta']['Lückenziel a = 2'], 1)} Punkte Überschuss). "
        f"Test (B3, B4): Best Fit {pte['behaelter']['Best Fit']}, Lückenziel {pte['behaelter']['Lückenziel a = 2']}, First Fit {pte['behaelter']['First Fit']}: "
        f"Delta {V.de_pm(pte['delta']['Lückenziel a = 2'], 1)} Punkte. In B4 zieht das Lückenziel für die ersten beiden 7 den leeren Behälter vor, obwohl sie in einen offenen passt; die dritte 7 passt in keinen offenen Behälter.")

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einplanung")
    st.caption("Diese Regler gelten für das Beispiel an einer Instanz und die Kernfragen 1, 3 (Budget) und 4. Die Regler der Kernfragen 2, 3 und 5 stehen in deren Abschnitten.")
    regime = st.radio("Regime (Auftragszahl)", options("regime_radio"), key="regime_radio", format_func=C.REGIME_LABEL.get,
                      help="Regime klein: Referenz ist das exakte Optimum. Regime groß: Referenz ist die beste bekannte Folge.")
    budget = st.select_slider("Budget der Suche (Auswertungen)", options("budget_slider"), key="budget_slider", format_func=V.ganz,
                              help="So viele Regeln hat die Suche auf den 20 Trainingsinstanzen bewertet. ATC(k) braucht 11 Auswertungen.")
    train_fam = st.selectbox("Trainingsfamilie", options("train_fam_select"), key="train_fam_select", format_func=C.FAMILY_LABEL.get,
                             help="Aus dieser Familie stammen die 20 Trainingsinstanzen jedes Laufs; darauf wird auch k eingestellt.")
    test_fam = st.selectbox("Testfamilie", options("test_fam_select"), key="test_fam_select", format_func=C.FAMILY_LABEL.get,
                            help="Aus dieser Familie stammen die Testinstanzen (200 im Regime klein, 80 im Regime groß).")
    lage = st.select_slider("Auftragszahl im Test", options("lage_slider"), key="lage_slider",
                            help="Kleiner, gleich oder größer als im Training: n = 8, 10, 12 im Regime klein, n = 30, 40, 60 im Regime groß.")
    lauf = st.slider("Lauf (für das Beispiel)", *bounds("lauf_slider"), key="lauf_slider",
                     help="Welcher der 20 Läufe seine Regel für das Beispiel an einer Instanz hergibt.")
    seed = st.number_input("Zufalls-Seed der Beispielinstanz", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neue Beispielinstanz generieren", width="stretch", on_click=randomize_seed)

n_test = F.n_for(regime, lage)
n_train = F.N_TRAIN[regime]

# --- Ergebnis: eine Regel, eine Instanz ------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis: eine Regel, eine Instanz")
bsp = _beispiel(regime, train_fam, test_fam, n_test, int(lauf), int(budget), int(seed))
st.caption(
    f"Erzeugte Regel aus Lauf {lauf} (Training: Familie {train_fam}, n = {n_train}, {V.ganz(budget)} Auswertungen) und ATC mit dem in diesem Lauf "
    f"gelernten k = {V.de(bsp['k'], 2)}, angewendet auf eine frische Instanz der Familie {test_fam} mit n = {n_test} Aufträgen.")
kosten_regel = bsp["spuren"]["Erzeugte Regel"]["kosten"]
kosten_atc = bsp["spuren"]["ATC(k)"]["kosten"]
m1, m2, m3 = st.columns(3)
# Delta immer als „mein Wert minus Referenz“; die Farbe regelt delta_color="inverse".
m1.metric("Kosten der erzeugten Regel", V.ganz(kosten_regel), delta=f"{kosten_regel - kosten_atc:+.0f} gegen ATC(k)", delta_color="inverse")
m2.metric("Kosten von ATC(k)", V.ganz(kosten_atc), delta="Gegner", delta_color="off")
m3.metric("Optimum", V.ganz(bsp["optimum"]) if bsp["optimum"] is not None else "nicht berechnet",
          delta="exakt (n bis 12)" if bsp["optimum"] is not None else "n ab 30: keine Referenz für eine frische Instanz", delta_color="off")
if regime == "klein":
    schritt = st.slider("Eingeplante Aufträge", 0, C.SCHRITT_MAX, C.SCHRITT_MAX, key="schritt_slider",
                        help="Zeigt die ersten Aufträge jeder Reihenfolge; ab der Auftragszahl der Instanz ist die Reihenfolge vollständig.")
    st.plotly_chart(VIS.build_gantt(bsp, int(schritt)), width="stretch", key="gantt_chart")
    st.caption("Je Zeile eine Reihenfolge; die Zahl im Balken ist die Auftragsnummer. Grün: pünktlich fertig, rot: verspätet.")
else:
    st.caption("Im Regime groß (30 bis 60 Aufträge) ist die Reihenfolge als Balkenbild nicht lesbar; es stehen nur die Kosten da.")
st.markdown(f"**Erzeugte Regel dieses Laufs** ({bsp['knoten']} Knoten, Tiefe {bsp['tiefe']}; kleinster Wert zuerst):")
st.code(bsp["baum"], language=None)
zeige(V.verdikt_beispiel(kosten_regel, kosten_atc, bsp["optimum"]))

st.markdown("---")

# --- Kernfrage 1 -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfragen")
st.subheader("🔬 Kernfrage 1: Gilt die Regel auch für eine andere Familie von Instanzen?")
st.caption(
    f"Eingefroren: 20 Läufe je Trainingsfamilie, Regime {C.REGIME_KURZ[regime]}, {V.ganz(budget)} Auswertungen; Test bei n = {n_test} auf "
    f"{F.zelle(regime, budget, train_fam, test_fam, n_test)['m_test']} Instanzen je Familie. Zeile = Trainingsfamilie, Spalte = Testfamilie; die "
    "Diagonale ist die eigene Familie. Die Farbe folgt dem Regret (logarithmisch), der Rahmen markiert die gewählte Zelle.")
st.plotly_chart(VIS.build_heatmaps(F.heatmap(regime, budget, n_test), (train_fam, test_fam)), width="stretch", key="heat_chart")
z = F.zelle(regime, budget, train_fam, test_fam, n_test)
z_eigen = F.zelle(regime, budget, train_fam, train_fam, n_test)
zeile = F.zaehlung_familienwechsel(regime, budget, train_fam)
zeige(V.verdikt_wechsel(regime, n_test, budget, train_fam, test_fam, z_eigen["gp_med"], z_eigen["atc_med"], z["gp_med"], z["atc_med"],
                        z["urteil"]["urteil"], z["urteil"]["n"], zeile[2], sum(zeile), z["ref_sum"]))
st.plotly_chart(VIS.build_laeufe(z), width="stretch", key="laeufe_chart")
fw = F.zaehlung_familienwechsel(regime, budget)
st.caption(
    f"Die 20 Läufe der gewählten Zelle ({train_fam} → {test_fam}, n = {n_test}); Summe der Referenzkosten der Testinstanzen: {V.ganz(z['ref_sum'])}. "
    f"Zählung über alle 36 Familienwechsel-Zellen dieses Regimes und Budgets (4 Trainingsfamilien, 3 fremde Familien, 3 Auftragszahlen): {zaehlsatz(fw)}. "
    f"Eigene Familie mit anderer Auftragszahl (8 Zellen): {zaehlsatz(F.zaehlung_n_wechsel(regime, budget))}; "
    f"eigene Zelle (4 Zellen): {zaehlsatz(F.zaehlung_eigene_zelle(regime, budget))}.")

st.markdown("---")

# --- Kernfrage 2 -----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Kernfrage 2: Hilft es, mehr Instanzen zum Trainieren zu nehmen?")
c1, c2 = st.columns(2)
menge = c1.select_slider("Trainingsinstanzen je Lauf", options("menge_slider"), key="menge_slider",
                         help="Die 5 Instanzen sind die ersten 5 der 20, die 20 die ersten 20 der 80 (derselbe Zufallsstrom).")
menge_fam = c2.selectbox("Familie (Training und Test)", options("menge_fam_select"), key="menge_fam_select", format_func=C.FAMILY_LABEL.get)
st.caption("Eingefroren: Regime klein (n = 10), 4 000 Auswertungen, Tiefengrenze 6, 20 Läufe je Trainingsmenge; Test auf 200 frischen Instanzen "
           "derselben Familie. Balken: Median, Striche: Q25 bis Q75 über die Läufe.")
menge_stats = {m: F.menge(menge_fam, m) for m in C.MENGEN}
st.plotly_chart(VIS.build_menge(menge_stats, menge_fam, int(menge)), width="stretch", key="menge_chart")
ms = menge_stats[int(menge)]
zeige(V.verdikt_trainingsmenge(int(menge), menge_fam, ms["ueber_med"], ms["q_test_q"][1], ms["laeufe"]))

st.markdown("---")

# --- Kernfrage 3 -----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Kernfrage 3: Und wenn nur die Auftragszahl wechselt?")
c1, c2 = st.columns(2)
n_fam = c1.selectbox("Familie (Training und Test)", options("n_fam_select"), key="n_fam_select", format_func=C.FAMILY_LABEL.get)
richtung = c2.radio("Richtung", options("richtung_radio"), key="richtung_radio", horizontal=True,
                    help="klein → groß: bei n = 10 trainiert, bei n = 30, 40, 60 getestet. groß → klein: bei n = 40 trainiert, bei n = 8, 10, 12 getestet.")
r_train = C.RICHTUNG_REGIME[richtung]
r_test = "gross" if r_train == "klein" else "klein"
k_train = F.k_gelernt(r_train, n_fam)
st.caption(f"Regret von ATC über k auf den sechs Testgrößen der Familie {n_fam} (eingefroren, 200 bzw. 80 Testinstanzen). Stern: bestes k im Nachhinein; "
           f"gestrichelt: das bei n = {F.N_TRAIN[r_train]} am häufigsten gelernte k.")
st.plotly_chart(VIS.build_k_kurven({n: F.k_kurve(n_fam, n) for r in C.REGIMES for n in F.N_TESTS[r]}, K_GRID, k_train, F.N_TRAIN[r_train]),
                width="stretch", key="k_chart")
sprung = []
for n in F.N_TESTS[r_test]:
    zz = F.zelle(r_train, budget, n_fam, n_fam, n)
    sprung.append({"n": n, "gp": zz["gp_med"], "atc": zz["atc_med"], "urteil": zz["urteil"]["urteil"], "median": zz["urteil"]["median"]})
st.plotly_chart(VIS.build_n_sprung(sprung), width="stretch", key="sprung_chart")
mitte = sprung[1]
k_star, r_star = F.k_rueckblick(n_fam, mitte["n"])
zeige(V.verdikt_n(n_fam, F.N_TRAIN[r_train], mitte["n"], k_train, k_star, F.reue_fest(n_fam, mitte["n"], k_train), r_star, mitte["gp"], mitte["atc"],
                  mitte["urteil"], mitte["median"]))
st.caption(
    f"Regeln und k aus dem Regime {C.REGIME_KURZ[r_train]} mit {V.ganz(budget)} Auswertungen (Budget aus der Seitenleiste). Zählung über alle Familien: "
    f"eigene Familie (12 Zellen) {zaehlsatz(F.zaehlung_n_sprung(r_train, budget, True))}; fremde Familie und andere Auftragszahl (36 Zellen) "
    f"{zaehlsatz(F.zaehlung_n_sprung(r_train, budget, False))}. Auch das k von ATC stammt aus dem Training bei der anderen Auftragszahl.")

st.markdown("---")

# --- Kernfrage 4 -----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Kernfrage 4: Schützt ein gemischtes Training?")
st.caption(
    f"Eingefroren: 20 Läufe mit je 5 Trainingsinstanzen aus E, M, W und S (zusammen 20, wie in den anderen Läufen), Regime {C.REGIME_KURZ[regime]}, "
    f"{V.ganz(budget)} Auswertungen; Testfamilie {test_fam} und n = {n_test} aus der Seitenleiste. „Fremd trainiert“ ist der Median der drei Mediane "
    "der auf je einer anderen Familie trainierten Regeln. Die gemischte Menge enthält 5 Instanzen der Testfamilie, "
    "die fremd trainierten Regeln keine.")
mx = F.mix(regime, budget, test_fam, n_test)
st.plotly_chart(VIS.build_mix([
    {"name": f"auf {test_fam} trainiert", "wert": mx["eigen_med"], "q": F.quartile(mx["eigen"]), "farbe": C.FARBE_REGEL},
    {"name": "gemischt trainiert", "wert": mx["mix_med"], "q": F.quartile(mx["mix"]), "farbe": C.FARBE_MIX},
    {"name": "fremd trainiert (Median der drei)", "wert": mx["fremd_med"], "q": None, "farbe": C.FARBE_GRAU},
    {"name": "ATC(k), auf der Mischung eingestellt", "wert": mx["atc_med"], "q": F.quartile(mx["atc"]), "farbe": C.FARBE_ATC},
]), width="stretch", key="mix_chart")
zeige(V.verdikt_mix(test_fam, n_test, regime, mx["mix_med"], mx["eigen_med"], mx["fremd_med"], mx["urteil"]["urteil"], mx["atc_med"]))
zm = F.zaehlung_mix(regime, budget)
st.caption(
    f"Zählung über die {zm['zellen']} Testzellen dieses Regimes und Budgets: Das gemischte Training liegt in {zm['schuetzt']} Zellen mindestens einen "
    f"Prozentpunkt unter der fremd trainierten Regel und in {zm['kostet']} Zellen mindestens einen Prozentpunkt über der eigen trainierten. "
    f"Gegen ATC(k) der Mischung nach Regel D1: {zaehlsatz(zm['d1'])}.")

st.markdown("---")

# --- Kernfrage 5 -----------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Kernfrage 5: Gilt das auch beim Packen?")
c1, c2, c3, c4 = st.columns(4)
pack_methode = c1.selectbox("Verfahren", options("pack_methode_select"), key="pack_methode_select", format_func=C.PACK_METHOD_LABEL.get)
pack_fam = c2.selectbox("Trainingsfamilie", options("pack_fam_select"), key="pack_fam_select", format_func=C.PACK_FAMILY_LABEL.get)
pack_test_fam = c3.selectbox("Testfamilie", options("pack_test_fam_select"), key="pack_test_fam_select", format_func=C.PACK_FAMILY_LABEL.get)
pack_test_n = c4.select_slider("Gegenstände je Testfolge", options("pack_test_n_slider"), key="pack_test_n_slider")
sc = F.scan(pack_fam)
st.caption(
    f"Eingefroren: Online-Packen in Behälter der Kapazität 100, Training auf 20 Folgen mit 60 Gegenständen, "
    f"{V.ganz(C.PACK_EVALS.get(pack_methode, C.PACK_BUDGET))} Auswertungen, 20 Läufe. Balken: Delta der Endregel gegen Best Fit (Median, Striche Q25 bis Q75) "
    f"auf neun Testmengen; gestrichelte Linien bei ±0,2 Punkten. Auf der Trainingsfamilie packen First Fit und Best Fit in {sc['train_gleich']} von "
    f"{sc['train_n']} Trainingsfolgen gleich viele Behälter (Testfolgen: {sc['test_gleich']} von {sc['test_n']}).")
pack_zeilen = []
for b in C.PACK_FAMILIES:
    for n in C.PACK_NS:
        pz = F.packen(pack_methode, pack_fam, b, n)
        pack_zeilen.append({"name": f"{C.PACK_FAMILY_KURZ[b]}, n = {n}", "median": pz["median"], "q1": pz["q1"], "q3": pz["q3"], "urteil": pz["urteil"]})
st.plotly_chart(VIS.build_packen(pack_zeilen, f"{C.PACK_FAMILY_KURZ[pack_test_fam]}, n = {pack_test_n}"), width="stretch", key="pack_chart")
pw = F.packen(pack_methode, pack_fam, pack_test_fam, int(pack_test_n))
zeige(V.verdikt_packen(pack_methode, C.PACK_FAMILY_KURZ[pack_fam], C.PACK_FAMILY_KURZ[pack_test_fam], int(pack_test_n), pw["median"], pw["q1"], pw["q3"], pw["n_neg"], pw["urteil"],
                       F.load()["meta"]["pack_k_test"][str(pack_test_n)]))
st.caption(
    f"Zählung über die fünf Suchverfahren der Räume Baum und Schablone: andere Familie bei n = 60 (30 Zellen) "
    f"{zaehlsatz(F.zaehlung_packen(C.PACK_BAUM_SCHABLONE, 'fremd'))}; eigene Familie bei n = 30 (15 Zellen) "
    f"{zaehlsatz(F.zaehlung_packen(C.PACK_BAUM_SCHABLONE, 'n30'))}; eigene Familie bei n = 120 (15 Zellen) "
    f"{zaehlsatz(F.zaehlung_packen(C.PACK_BAUM_SCHABLONE, 'n120'))}. "
    f"Beobachtung zum gewählten Verfahren: {F.wie_first_fit(pack_methode, pack_fam)} der 20 Endregeln haben auf beiden fremden Familien (n = 60) "
    "dasselbe Delta wie First Fit.")

sync_query_params({
    "regime_radio": regime, "budget_slider": int(budget), "train_fam_select": train_fam, "test_fam_select": test_fam, "lage_slider": lage,
    "lauf_slider": int(lauf), "seed_input": int(seed), "menge_slider": int(menge), "menge_fam_select": menge_fam, "n_fam_select": n_fam,
    "richtung_radio": richtung, "pack_methode_select": pack_methode, "pack_fam_select": pack_fam, "pack_test_fam_select": pack_test_fam,
    "pack_test_n_slider": int(pack_test_n),
})

st.markdown("---")

# --- Vollständiger Vergleich -----------------------------------------------------------------------------------------------------------------

with st.expander("🔧 Wie wir das erreichen – vollständiger Vergleich"):
    tab_e, tab_p, tab_r, tab_v = st.tabs(["Alle Paare der Einplanung", "Alle Verfahren des Packens", "Referenz und Zählweise", "Die Verfahren in einem Satz"])
    with tab_e:
        st.caption(f"Regime {C.REGIME_KURZ[regime]}, {V.ganz(budget)} Auswertungen (Seitenleiste): alle 48 Paare aus Trainingsfamilie, Testfamilie und Auftragszahl.")
        st.dataframe(_tabelle_einplanung(regime, int(budget)), hide_index=True, width="stretch", column_config={
            "Regret erzeugte Regel (Median, %)": st.column_config.NumberColumn(format="%.1f %%"),
            "Regret ATC(k) (Median, %)": st.column_config.NumberColumn(format="%.1f %%")})
    with tab_p:
        test_art = st.radio("Testmenge", ["andere Familie, n = 60", "eigene Familie, n = 30", "eigene Familie, n = 60", "eigene Familie, n = 120"],
                            key="pack_tab_radio", horizontal=True)
        st.caption("Delta gegen Best Fit in Prozentpunkten Überschuss, Median über 20 Läufe; negativ heißt weniger Behälter als Best Fit.")
        st.dataframe(_tabelle_packen(test_art), hide_index=True, width="stretch", column_config={
            "Delta Training (Median)": st.column_config.NumberColumn(format="%.2f"), "Delta Test (Median)": st.column_config.NumberColumn(format="%.2f")})
    with tab_r:
        st.markdown(
            "- **Eingefroren** sind die Endregeln der Suchläufe, das je Lauf gelernte k und den Regret jeder Regel auf jeder Testzelle; "
            "**live** gerechnet werden die Beispielinstanz oben und jedes Urteil aus den 20 Einzelwerten.\n"
            "- **Referenz:** bei n = 8, 10, 12 das exakte Optimum (Rekursion über Teilmengen), bei n = 30, 40, 60 die beste bekannte Folge "
            "(Abstieg mit Einfügen und Tauschen und Störungen), nicht bewiesen optimal.\n"
            "- **Testinstanzen** einer Zelle sind fest und nie Teil eines Trainings; alle 20 Läufe einer Zelle teilen sie.\n"
            "- **Zwei Entscheidungsregeln**, je Aufgabe eine: Regel D1 für die Einplanung, die Regel mit 0,2 Punkten und 15 von 20 Läufen für das Packen. "
            "Ihre Zählungen werden nie zusammengezählt.\n"
            "- **Zähleinheit:** eine Auswertung ist eine Regel auf der Trainingsmenge des Laufs. Verglichen werden fertige Regeln, nicht gleicher Aufwand.")
    with tab_v:
        st.markdown(TX.VERFAHREN)

# --- Grenzen ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(TX.ANNAHMEN)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(TX.FORMELN_LESEHILFE)
    for art, inhalt in TX.FORMELN:
        if art == "tex":
            st.markdown("$$\n" + inhalt + "\n$$")
        else:
            st.markdown(inhalt)

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Hyperheuristiken: Auswählen und Erzeugen](https://sebastianhanisch.net/konzepte-hyperheuristiken.html)."
)
