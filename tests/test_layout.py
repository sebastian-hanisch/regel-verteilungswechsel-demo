"""Layout (DEMO-PLAYBOOK §2): fester Kopf, Schnellstart oben in der Seitenleiste, aktives Preset hervorgehoben.

Die Hervorhebung ist zustandslos (`aktives_preset` vergleicht jeden Regler aus SETTING_SPECS mit dem Preset). Die Regler der Kernfragen 2, 3
und 5 stehen in deren Abschnitten im Hauptbereich; auch sie gehören zu SETTING_SPECS und heben die Markierung auf. Nur zwei Regler sind reine
Ansichtsregler ohne Eintrag: der Schritt-Regler des Balkenbilds und die Auswahl der Tabelle im Vergleichs-Expander."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import rvw_constants as C
import rvw_presets as P

APP = str(Path(__file__).resolve().parent.parent / "app.py")
REGLER_ARTEN = ("slider", "number_input", "select_slider", "selectbox", "radio", "toggle", "checkbox", "text_input")
ANSICHT = {"schritt_slider", "pack_tab_radio"}


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _typen(at) -> dict:
    """Button-Typ je Preset-Name (die Preset-Buttons der Seitenleiste)."""
    return {b.label: b.proto.type for b in at.sidebar.button if b.label in C.PRESETS}


def _regler(at, key):
    for art in REGLER_ARTEN:
        try:
            return getattr(at, art)(key=key)
        except KeyError:
            continue
    raise AssertionError(f"Regler {key} steht nicht auf der Seite")


def _treffer(stand) -> list:
    """Presets, die genau dieser Einstellung entsprechen."""
    return [name for name, preset in C.PRESETS.items() if all(preset.get(k, C.DEFAULTS[k]) == stand[k] for k in C.DEFAULTS)]


def _anderer_wert(state_key, spec, wert):
    """Ein anderer erlaubter Wert und die Presets, die der Einstellung dann entsprechen (möglichst keines)."""
    key = next(k for k, s in P.PRESET_KEYS.items() if s == state_key)
    kandidaten = [o for o in spec.options if o != wert] if spec.options is not None else [v for v in (spec.hi, spec.lo) if v != wert]
    kandidaten.sort(key=lambda v: len(_treffer(dict(C.DEFAULTS, **{key: v}))))
    return kandidaten[0], _treffer(dict(C.DEFAULTS, **{key: kandidaten[0]}))


def test_presets_stehen_in_der_seitenleiste_und_nicht_im_hauptbereich():
    at = _app()
    assert [b.label for b in at.sidebar.button][: len(C.PRESETS)] == list(C.PRESETS)  # die ersten Buttons der Seitenleiste
    assert not [b for b in at.main.button if b.label in C.PRESETS]


def test_titel_steht_im_festen_kopf():
    at = _app()
    assert "st-key-kopf" in " ".join(h.proto.body for h in at.get("html"))  # das Stylesheet setzt an der Klasse des Containers an
    assert at.title[0].value


def test_beim_start_ist_genau_das_standard_preset_hervorgehoben():
    typen = _typen(_app())
    assert [name for name, typ in typen.items() if typ == "primary"] == [next(iter(C.PRESETS))]


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_angeklicktes_preset_ist_hervorgehoben_und_bleibt_es_im_naechsten_lauf(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    at.run()
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == [name]
    for key, state_key in P.PRESET_KEYS.items():          # jeder Regler zeigt den Wert des Presets bzw. den Standard
        assert _regler(at, state_key).value == C.PRESETS[name].get(key, C.DEFAULTS[key]), (name, key)


def test_jeder_regler_der_seite_steht_in_setting_specs():
    at = _app()
    schluessel = {w.key for art in REGLER_ARTEN for w in getattr(at, art) if w.key}
    assert schluessel - ANSICHT == set(P.SETTING_SPECS), "jeder Regler braucht seinen Eintrag in SETTING_SPECS, sonst hebt seine Änderung das aktive Preset nicht auf"
    assert {w.key for art in REGLER_ARTEN for w in getattr(at.sidebar, art) if w.key} <= set(P.SETTING_SPECS)


@pytest.mark.parametrize("state_key", list(P.SETTING_SPECS))
def test_jede_aenderung_eines_reglers_hebt_die_hervorhebung_auf(state_key):
    at = _app()
    spec = P.SETTING_SPECS[state_key]
    regler = _regler(at, state_key)
    wert, treffer = _anderer_wert(state_key, spec, regler.value)
    regler.set_value(wert).run()
    assert not at.exception
    name = next(iter(C.PRESETS))
    # das Standard-Preset ist nicht mehr markiert; markiert ist höchstens das Preset, das genau diesen Wert setzt (Trainingsmenge 5 oder 80)
    assert [n for n, typ in _typen(at).items() if typ == "primary"] == treffer and name not in treffer
    # erneutes Anklicken markiert wieder
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert _typen(at)[name] == "primary"
