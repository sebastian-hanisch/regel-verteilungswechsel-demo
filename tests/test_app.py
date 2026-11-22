"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


# --- Ergänzt für diese Demo: jede Auswahl jedes Auswahlfelds, Presets mit Verdikt, Permalink --------------------------------------------------

import pytest  # noqa: E402

import rvw_constants as C  # noqa: E402
import rvw_frozen as F  # noqa: E402
import rvw_presets as P  # noqa: E402

AUSWAHL = [(key, wert) for key, spec in P.SETTING_SPECS.items() if spec.options is not None for wert in spec.options]


def _regler(at, key):
    for art in ("selectbox", "radio", "select_slider", "slider", "number_input"):
        try:
            return getattr(at, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(key)


def _meldungen(at) -> list[str]:
    return [m.value for art in ("success", "info", "warning") for m in getattr(at, art)]


@pytest.mark.parametrize("key,wert", AUSWAHL)
def test_jede_auswahl_jedes_auswahlfelds_laeuft(key, wert):
    at = _fresh_app()
    _regler(at, key).set_value(wert).run(timeout=TIMEOUT)
    assert not at.exception, (key, wert, [str(e) for e in at.exception])
    assert at.session_state[key] == wert


def test_zahlenfeld_an_beiden_grenzen():
    for wert in (0, C.SEED_MAX):
        at = _fresh_app()
        at.number_input(key="seed_input").set_value(wert).run(timeout=TIMEOUT)
        assert not at.exception


def test_regime_gross_an_allen_lagen_und_budgets():
    """Ungünstigster Fall der Anzeige: Regime groß, jede Lage, jedes Budget (Timeout als Netz, keine Zeitprüfung)."""
    at = _fresh_app()
    at.radio(key="regime_radio").set_value("gross").run(timeout=TIMEOUT)
    for lage in C.LAGEN:
        for budget in C.BUDGETS:
            at.select_slider(key="lage_slider").set_value(lage)
            at.select_slider(key="budget_slider").set_value(budget).run(timeout=TIMEOUT)
            assert not at.exception, (lage, budget)
    assert "schritt_slider" not in {s.key for s in at.slider}        # kein Balkenbild im Regime groß


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_preset_zeigt_die_verdikte_aus_den_eingefrorenen_laeufen(name):
    at = _fresh_app()
    at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
    assert not at.exception
    s = dict(C.DEFAULTS, **C.PRESETS[name])
    texte = " ".join(_meldungen(at))
    n = F.n_for(s["regime"], s["lage"])
    z = F.zelle(s["regime"], s["budget"], s["train_fam"], s["test_fam"], n)
    kopf = f"Auf der eigenen Familie {s['train_fam']} (n = {n})" if s["train_fam"] == s["test_fam"] else f"Beim Wechsel von {s['train_fam']} nach {s['test_fam']} (n = {n})"
    assert kopf in texte
    from rvw_verdicts import URTEILSWORT, URTEILSWORT_PACKEN, band_overfitting
    assert URTEILSWORT[z["urteil"]["urteil"]] in texte
    m = F.menge(s["menge_fam"], s["menge"])
    assert f"Mit {s['menge']} Trainingsinstanzen" in texte and f": {band_overfitting(m['ueber_med'])}." in texte
    assert "Das gemischte Training" in texte and f"auf {s['test_fam']} (n = {n})" in texte
    p = F.packen(s["pack_methode"], s["pack_fam"], s["pack_test_fam"], s["pack_test_n"])
    assert f"auf „{C.PACK_FAMILY_KURZ[s['pack_test_fam']]}“ mit {s['pack_test_n']} Gegenständen getestet" in texte and URTEILSWORT_PACKEN[p["urteil"]] in texte


def test_permalink_setzt_die_regler_und_verwirft_unerlaubte_werte():
    at = AppTest.from_file(APP_PATH)
    at.query_params["regime"] = "gross"
    at.query_params["b"] = "4000"
    at.query_params["test"] = "X"          # keine Familie: Standard bleibt
    at.query_params["lauf"] = "99"         # wird auf 19 begrenzt
    at.query_params["pn"] = "120"
    at.run(timeout=TIMEOUT)
    assert not at.exception
    assert at.session_state["regime_radio"] == "gross" and at.session_state["budget_slider"] == 4000
    assert at.session_state["test_fam_select"] == C.DEFAULTS["test_fam"] and at.session_state["lauf_slider"] == 19
    assert at.session_state["pack_test_n_slider"] == 120


def test_seitengeruest_expander_und_abschnitte():
    at = _fresh_app()
    titel = [e.label for e in at.expander]
    for erwartet in ("💬 In einfachen Worten", "So funktioniert der Wechsel", "🔧 Wie wir das erreichen – vollständiger Vergleich", "📐 Mathematische Formulierung"):
        assert erwartet in titel
    assert titel.index("💬 In einfachen Worten") == 0 and titel.index("📐 Mathematische Formulierung") == len(titel) - 1
    koepfe = [s.value for s in at.subheader]
    assert sum(k.startswith("🔬 Kernfrage") for k in koepfe) == 5 and any(k.startswith("🚧 Wo die Annahmen enden") for k in koepfe)
