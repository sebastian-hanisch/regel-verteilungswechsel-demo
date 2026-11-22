"""Permalink (Einrasten auf erlaubte Werte), Presets und Zufalls-Seed-Button.

Jeder Regler der Demo hat feste Auswahlwerte (`options`) oder einen festen ganzzahligen Bereich (`lo`, `hi`); es gibt keine berechneten Grenzen
und keinen ausblendbaren Regler aus dieser Liste (alle stehen in jedem Lauf auf der Seite)."""

import random
from dataclasses import dataclass

import streamlit as st

import rvw_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    options: tuple | None = None
    lo: int | None = None
    hi: int | None = None


SETTING_SPECS = {
    "regime_radio": SettingSpec("regime", str, C.DEFAULTS["regime"], options=C.REGIMES),
    "budget_slider": SettingSpec("b", int, C.DEFAULTS["budget"], options=C.BUDGETS),
    "train_fam_select": SettingSpec("train", str, C.DEFAULTS["train_fam"], options=C.FAMILIES),
    "test_fam_select": SettingSpec("test", str, C.DEFAULTS["test_fam"], options=C.FAMILIES),
    "lage_slider": SettingSpec("lage", str, C.DEFAULTS["lage"], options=C.LAGEN),
    "lauf_slider": SettingSpec("lauf", int, C.DEFAULTS["lauf"], lo=0, hi=C.RUNS - 1),
    "seed_input": SettingSpec("seed", int, C.DEFAULTS["seed"], lo=0, hi=C.SEED_MAX),
    "menge_slider": SettingSpec("menge", int, C.DEFAULTS["menge"], options=C.MENGEN),
    "menge_fam_select": SettingSpec("mfam", str, C.DEFAULTS["menge_fam"], options=C.FAMILIES),
    "n_fam_select": SettingSpec("nfam", str, C.DEFAULTS["n_fam"], options=C.FAMILIES),
    "richtung_radio": SettingSpec("richtung", str, C.DEFAULTS["richtung"], options=C.RICHTUNGEN),
    "pack_methode_select": SettingSpec("pm", str, C.DEFAULTS["pack_methode"], options=C.PACK_METHODS),
    "pack_fam_select": SettingSpec("pfam", str, C.DEFAULTS["pack_fam"], options=C.PACK_FAMILIES),
    "pack_test_fam_select": SettingSpec("ptest", str, C.DEFAULTS["pack_test_fam"], options=C.PACK_FAMILIES),
    "pack_test_n_slider": SettingSpec("pn", int, C.DEFAULTS["pack_test_n"], options=C.PACK_NS),
}
PRESET_KEYS = {
    "regime": "regime_radio", "budget": "budget_slider", "train_fam": "train_fam_select", "test_fam": "test_fam_select", "lage": "lage_slider",
    "lauf": "lauf_slider", "seed": "seed_input", "menge": "menge_slider", "menge_fam": "menge_fam_select", "n_fam": "n_fam_select",
    "richtung": "richtung_radio", "pack_methode": "pack_methode_select", "pack_fam": "pack_fam_select", "pack_test_fam": "pack_test_fam_select",
    "pack_test_n": "pack_test_n_slider",
}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def options(state_key):
    return list(SETTING_SPECS[state_key].options)


def snap_value(spec: SettingSpec, raw):
    """Wert aus der Adresszeile auf einen erlaubten Wert bringen: Auswahl = nur exakte Treffer, Bereich = begrenzen. None, wenn unbrauchbar."""
    try:
        value = spec.caster(raw)
    except (ValueError, TypeError):
        return None
    if spec.options is not None:
        return value if value in spec.options else None
    return min(spec.hi, max(spec.lo, value))


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen (nur erlaubte Werte)."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            value = snap_value(spec, qp[spec.url_param])
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Setzt jeden Regler: genannte Werte aus dem Preset, alle übrigen auf den Standard."""
    preset = C.PRESETS[name]
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = preset.get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None (zustandslos: jeder Regler aus SETTING_SPECS
    wird mit dem Preset verglichen; ein Preset ohne Eintrag für einen Regler meint dessen Standardwert)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden (setzt alle Regler, auch die in den Abschnitten der Kernfragen):")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
