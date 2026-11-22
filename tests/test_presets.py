"""Presets und Permalink: erlaubte Werte, Einrasten, paarweise verschiedene Presets (sonst kann die Hervorhebung sie nicht unterscheiden)."""

import rvw_constants as C
import rvw_presets as P


def test_jeder_regler_hat_einen_erlaubten_standardwert_und_eindeutigen_url_parameter():
    params = [spec.url_param for spec in P.SETTING_SPECS.values()]
    assert len(params) == len(set(params))
    for key, spec in P.SETTING_SPECS.items():
        if spec.options is not None:
            assert spec.default in spec.options, key
        else:
            assert spec.lo <= spec.default <= spec.hi, key
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)
    assert set(P.PRESET_KEYS) == set(C.DEFAULTS)


def test_presets_nennen_nur_erlaubte_werte_und_haben_hilfetexte():
    assert set(C.PRESET_HELP) == set(C.PRESETS)
    for name, preset in C.PRESETS.items():
        for key, value in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            assert value in spec.options if spec.options is not None else spec.lo <= value <= spec.hi, (name, key)


def test_presets_sind_paarweise_verschieden_und_das_erste_ist_der_standard():
    voll = {name: tuple(preset.get(k, C.DEFAULTS[k]) for k in C.DEFAULTS) for name, preset in C.PRESETS.items()}
    assert len(set(voll.values())) == len(voll)
    assert C.PRESETS[next(iter(C.PRESETS))] == {}


def test_einrasten_der_adresszeile():
    spec = P.SETTING_SPECS["budget_slider"]
    assert P.snap_value(spec, "4000") == 4000
    assert P.snap_value(spec, "5000") is None            # kein erlaubter Wert: der Standard bleibt
    assert P.snap_value(spec, "abc") is None
    lauf = P.SETTING_SPECS["lauf_slider"]
    assert P.snap_value(lauf, "99") == C.RUNS - 1 and P.snap_value(lauf, "-3") == 0
    assert P.snap_value(P.SETTING_SPECS["train_fam_select"], "W") == "W" and P.snap_value(P.SETTING_SPECS["train_fam_select"], "X") is None


def test_keine_verbotenen_zeichenfolgen_in_dateinamen():
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    for path in list(root.glob("*.py")) + list(root.glob("tests/*.py")) + list(root.glob("tools/*.py")) + list(root.glob("data/*")):
        for wort in ("hub", "sso", "prod", "ass", "qa"):
            assert wort not in path.name.lower(), path.name
