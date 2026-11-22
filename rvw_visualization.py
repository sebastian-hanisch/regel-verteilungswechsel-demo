"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import math

import plotly.graph_objects as go
from plotly.subplots import make_subplots

import rvw_constants as C
from rvw_verdicts import de


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_gantt(bsp: dict, schritt: int):
    """Die ersten `schritt` Aufträge jeder Spur als Balken über der Zeit: grün pünktlich, rot verspätet; Beschriftung = Auftragsnummer."""
    fig = go.Figure()
    namen = list(bsp["spuren"])
    gesamt = float(sum(bsp["p"]))
    for name in namen:
        for s in bsp["spuren"][name]["schritte"][:schritt]:
            spaet = s["verspaetung"] > 0
            fig.add_trace(go.Bar(
                y=[name], x=[s["ende"] - s["start"]], base=[s["start"]], orientation="h", showlegend=False,
                marker=dict(color=C.FARBE_SPAET if spaet else C.FARBE_PUENKTLICH, line=dict(color="white", width=1)),
                text=[str(s["auftrag"])], textposition="inside", insidetextanchor="middle",
                hovertemplate=(f"Auftrag {s['auftrag']}: Ende {s['ende']:.0f}, Frist {s['frist']:.0f}, Gewicht {s['gewicht']:.0f}, "
                               f"Kosten {s['kosten']:.0f}<extra>{name}</extra>")))
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="Zeit", range=[0, gesamt * 1.02])
    fig.update_yaxes(categoryorder="array", categoryarray=namen[::-1])
    return _base(fig, 120 + 60 * len(namen))


def _heat(fig, col, werte, urteile, wahl, titel_x):
    z = [[math.log10(max(100.0 * v, 0.1)) for v in zeile] for zeile in werte]
    fig.add_trace(go.Heatmap(z=z, x=list(C.FAMILIES), y=list(C.FAMILIES), colorscale="YlOrRd", zmin=-0.5, zmax=2.7, showscale=False,
                             hoverinfo="skip"), row=1, col=col)
    for i, a in enumerate(C.FAMILIES):
        for j, b in enumerate(C.FAMILIES):
            text = de(100.0 * werte[i][j]) + " %"
            if urteile is not None:
                text += "<br>" + urteile[i][j]
            fig.add_annotation(x=b, y=a, text=text, showarrow=False, font=dict(size=12, color="black"), row=1, col=col)
    if wahl is not None:
        i, j = C.FAMILIES.index(wahl[0]), C.FAMILIES.index(wahl[1])
        fig.add_shape(type="rect", x0=j - 0.5, x1=j + 0.5, y0=i - 0.5, y1=i + 0.5, line=dict(color="#1f3a93", width=4), row=1, col=col)
    fig.update_xaxes(title_text=titel_x, side="bottom", row=1, col=col)


def build_heatmaps(hm: dict, wahl: tuple[str, str]):
    """Zwei 4 × 4-Karten (Zeile Trainingsfamilie, Spalte Testfamilie): Median-Reue der erzeugten Regel (mit Urteil) und von ATC(k)."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Erzeugte Regel: Median-Regret und Urteil gegen ATC(k)", "ATC(k), k auf der Zeilenfamilie eingestellt"),
                        horizontal_spacing=0.08)
    _heat(fig, 1, hm["gp"], hm["urteil"], wahl, "Testfamilie")
    _heat(fig, 2, hm["atc"], None, wahl, "Testfamilie")
    fig.update_yaxes(title_text="Trainingsfamilie", autorange="reversed", row=1, col=1)
    fig.update_yaxes(autorange="reversed", row=1, col=2)
    return _base(fig, 420)


def build_laeufe(z: dict):
    """Die 20 Läufe der gewählten Zelle: Reue der erzeugten Regel und von ATC(k) in Prozent, als Kästen mit allen Punkten."""
    fig = go.Figure()
    for name, key, farbe in (("Erzeugte Regel", "gp", C.FARBE_REGEL), ("ATC(k)", "atc", C.FARBE_ATC)):
        fig.add_trace(go.Box(x=[100.0 * v for v in z[key]], name=name, boxpoints="all", jitter=0.5, pointpos=0, marker=dict(color=farbe, size=6),
                             line=dict(color=farbe), hovertemplate="%{x:.1f} %<extra>" + name + "</extra>", showlegend=False))
    fig.update_xaxes(title_text="Regret in % (je Lauf)", rangemode="tozero")
    return _base(fig, 240)


def build_menge(stats: dict, fam: str, wahl: int):
    """Q auf Training und Test je Trainingsmenge (Median, Q25 bis Q75 über 20 Läufe); Linie Q = 1 heißt gleich ATC(k)."""
    fig = go.Figure()
    xs = [f"{m} Instanzen" for m in C.MENGEN]
    for name, key, farbe in (("Q auf dem Training", "q_train_q", C.FARBE_GRAU), ("Q auf dem Test", "q_test_q", C.FARBE_REGEL)):
        med = [stats[m][key][1] for m in C.MENGEN]
        fig.add_trace(go.Bar(
            x=xs, y=med, name=name, marker=dict(color=farbe, line=dict(color=["#1f3a93" if m == wahl else farbe for m in C.MENGEN], width=3)),
            error_y=dict(type="data", symmetric=False, array=[stats[m][key][2] - stats[m][key][1] for m in C.MENGEN],
                         arrayminus=[stats[m][key][1] - stats[m][key][0] for m in C.MENGEN], color="#444"),
            hovertemplate="%{x}: Q = %{y:.3f}<extra>" + name + "</extra>"))
    fig.add_hline(y=1.0, line=dict(color=C.FARBE_ATC, dash="dash"), annotation_text="Q = 1: gleich ATC(k)", annotation_position="top left")
    fig.update_layout(barmode="group", title_text=f"Familie {fam}, n = 10, 4 000 Auswertungen")
    fig.update_yaxes(title_text="Q = Kosten der Regel / Kosten von ATC(k)", rangemode="tozero")
    return _base(fig, 400)


def build_k_kurven(kurven: dict, k_grid, k_train: float, n_train: int):
    """Reue von ATC über k je Test-n (logarithmische Hochachse); Stern = bestes k im Nachhinein, senkrechte Linie = häufigstes gelerntes k."""
    fig = go.Figure()
    xs = [de(k, 2) for k in k_grid]
    farben = ("#c6dbef", "#6baed6", "#2171b5", "#fdbe85", "#fd8d3c", "#d94701")
    for (n, kurve), farbe in zip(kurven.items(), farben):
        ys = [max(100.0 * v, 0.05) for v in kurve]
        best = min(range(len(ys)), key=lambda i: (ys[i], i))
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines+markers", name=f"n = {n}", line=dict(color=farbe, width=2), marker=dict(size=5),
                                 hovertemplate="k = %{x}: %{y:.1f} %<extra>n = " + str(n) + "</extra>"))
        fig.add_trace(go.Scatter(x=[xs[best]], y=[ys[best]], mode="markers", marker=dict(symbol="star", size=15, color=farbe, line=dict(color="black", width=1)),
                                 showlegend=False, hovertemplate="bestes k im Nachhinein: %{x}<extra>n = " + str(n) + "</extra>"))
    fig.add_vline(x=list(k_grid).index(k_train), line=dict(color="#1f3a93", dash="dash"),
                  annotation_text=f"gelernt bei n = {n_train}: k = {de(k_train, 2)}", annotation_position="top")
    fig.update_xaxes(title_text="k (Gitter von 11 Werten)", type="category")
    fig.update_yaxes(title_text="Regret von ATC(k) in %", type="log")
    return _base(fig, 420)


def build_n_sprung(zeilen: list[dict]):
    """Je Test-n: Median-Reue der erzeugten Regel und von ATC(k aus dem Trainings-n), Beschriftung = Urteil."""
    fig = go.Figure()
    xs = [f"n = {z['n']}" for z in zeilen]
    fig.add_trace(go.Bar(x=xs, y=[100.0 * z["gp"] for z in zeilen], name="Erzeugte Regel", marker_color=C.FARBE_REGEL, text=[z["urteil"] for z in zeilen],
                         textposition="outside", hovertemplate="%{x}: %{y:.1f} %<extra>Erzeugte Regel</extra>"))
    fig.add_trace(go.Bar(x=xs, y=[100.0 * z["atc"] for z in zeilen], name="ATC(k aus dem Training)", marker_color=C.FARBE_ATC,
                         hovertemplate="%{x}: %{y:.1f} %<extra>ATC(k)</extra>"))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Median-Regret in % (20 Läufe)", rangemode="tozero")
    return _base(fig, 360)


def build_mix(balken: list[dict]):
    """Vier Balken (Median, Q25 bis Q75 soweit vorhanden) für eine Testzelle."""
    fig = go.Figure()
    for b in balken:
        err = None
        if b.get("q") is not None:
            err = dict(type="data", symmetric=False, array=[100.0 * (b["q"][2] - b["q"][1])], arrayminus=[100.0 * (b["q"][1] - b["q"][0])], color="#444")
        fig.add_trace(go.Bar(x=[b["name"]], y=[100.0 * b["wert"]], marker_color=b["farbe"], error_y=err, showlegend=False,
                             hovertemplate="%{x}: %{y:.1f} %<extra></extra>"))
    fig.update_yaxes(title_text="Median-Regret in % (20 Läufe)", rangemode="tozero")
    return _base(fig, 380)


def build_packen(zeilen: list[dict], wahl: str):
    """Delta gegen Best Fit je Testmenge (Median, Q25 bis Q75 über 20 Läufe), Farbe nach Urteil; die gewählte Testmenge ist umrandet."""
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[z["name"] for z in zeilen], y=[z["median"] for z in zeilen],
        marker=dict(color=[C.FARBE_URTEIL[z["urteil"]] for z in zeilen], line=dict(color=["#1f3a93" if z["name"] == wahl else "rgba(0,0,0,0)" for z in zeilen], width=4)),
        error_y=dict(type="data", symmetric=False, array=[z["q3"] - z["median"] for z in zeilen], arrayminus=[z["median"] - z["q1"] for z in zeilen], color="#444"),
        text=[z["urteil"] for z in zeilen], textposition="outside", showlegend=False, hovertemplate="%{x}: %{y:+.2f} Punkte<extra></extra>"))
    fig.add_hline(y=0.0, line=dict(color=C.FARBE_ATC, dash="dash"), annotation_text="Best Fit", annotation_position="bottom left")
    for y in (-C.PACK_TOL, C.PACK_TOL):
        fig.add_hline(y=y, line=dict(color=C.FARBE_GRAU, dash="dot", width=1))
    fig.update_yaxes(title_text="Delta gegen Best Fit (Prozentpunkte Überschuss)")
    fig.update_xaxes(tickangle=-30)
    return _base(fig, 440)
