"""Erzeugt die eingefrorenen Messreihen `rvw_precomputed.json`, blockweise (Rohdateien unter `messungen/roh/`).

Aufruf (Python des Test-venv, vom Ordner der Demo):
    python generate_precomputed.py wechsel:klein wechsel:gross      Läufe der Suche, Reue auf allen 24 Testzellen
    python generate_precomputed.py menge:E menge:M menge:W menge:S  5, 20 und 80 Trainingsinstanzen (klein, 4 000 Auswertungen)
    python generate_precomputed.py mix:klein mix:gross              gemischte Trainingsmenge (16 000 Auswertungen)
    python generate_precomputed.py packen:gl_20_70 packen:clu3 packen:stark
    python generate_precomputed.py fest merge tabellen              Tabellen der festen Regeln, Zusammenführen, Zusammenfassung

Die Blöcke `wechsel` und `packen` übernehmen die Endregeln (Baum, eingestelltes k, Individuum) aus den eingefrorenen Dateien der beiden
Vorgänger-Demos, wenn deren Ordner neben diesem liegt, und rechnen nur die Bewertung auf den fremden Testzellen neu. Mit `--neu` laufen auch
die Suchen neu (derselbe Code, dieselben Zufallsströme, dasselbe Ergebnis; `tests/test_frozen.py` rechnet je Regime einen Lauf nach).
Rechenzeit beim Bau: rund 30 Minuten in zwei Prozessen nebeneinander (nur Planungshilfe, keine Messgröße der Demo). Mit `--neu` sind die Blöcke beim Bau
nicht als Ganzes gelaufen; die Funktionen dahinter rechnet der Test für einzelne Läufe nach."""

import json
import sys
import time
from pathlib import Path

import rvw_e_scenario as ES
import rvw_e_tree as T
import rvw_measure as M

ROOT = Path(__file__).resolve().parent
ROH = ROOT / "messungen" / "roh"
ZIEL = ROOT / "rvw_precomputed.json"
STUECK5 = ROOT.parent / "prioritaetsregel-evolution-demo" / "data"
STUECK6 = ROOT.parent / "platzierungsfunktion-demo" / "plf_precomputed.json"


def _write(name: str, data) -> None:
    ROH.mkdir(parents=True, exist_ok=True)
    (ROH / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", newline="\n")
    print("geschrieben:", name, flush=True)


def _read(name: str):
    return json.loads((ROH / f"{name}.json").read_text(encoding="utf-8"))


def block_wechsel(regime: str, neu: bool) -> None:
    t0 = time.time()
    runs = []
    quelle = None
    if not neu:
        quelle = json.loads((STUECK5 / f"prg_laeufe_{regime}.json").read_text(encoding="utf-8"))
    for fam in M.FAMILIES:
        for lauf in range(M.RUNS):
            if neu:
                row = M.wechsel_run(regime, fam, lauf)
            else:
                src = next(r for r in quelle["runs"] if r["fam"] == fam and r["lauf"] == lauf)
                trees = {}
                for e in src["res"]:
                    if e["v"] == "gp" and e["B"] in M.BUDGETS:
                        trees[e["B"]] = (T.tree_from_json(e["tree"]), e["train"])
                row = M.wechsel_run_from_trees(regime, fam, lauf, src["k"], src["atc_train"], trees)
                for e in src["res"]:                       # Gegenprobe: die übernommene Reue der Quelle stimmt mit der neu gerechneten überein
                    if e["v"] == "gp" and e["B"] in M.BUDGETS:
                        for cell, r in e["test"].items():
                            assert abs(row["res"][str(e["B"])]["test"][cell] - r) < 1e-7, (fam, lauf, cell)
                for cell, r in src["atc_test"].items():
                    assert abs(row["atc"][cell] - r) < 1e-7, (fam, lauf, cell)
            runs.append(row)
            print(f"wechsel {regime} {fam} Lauf {lauf}: {time.time() - t0:.0f} s", flush=True)
    _write(f"wechsel_{regime}", {"regime": regime, "quelle": "neu gerechnet" if neu else "Endbäume aus prg_laeufe_" + regime + ".json", "runs": runs})


def block_menge(fam: str) -> None:
    t0 = time.time()
    rows = []
    for m in M.MENGEN:
        for lauf in range(M.RUNS):
            rows.append(M.menge_run(fam, lauf, m))
            print(f"menge {fam} m = {m} Lauf {lauf}: {time.time() - t0:.0f} s", flush=True)
    _write(f"menge_{fam}", {"fam": fam, "rows": rows})


def block_mix(regime: str) -> None:
    t0 = time.time()
    runs = []
    for lauf in range(M.RUNS):
        runs.append(M.mix_run(regime, lauf))
        print(f"mix {regime} Lauf {lauf}: {time.time() - t0:.0f} s", flush=True)
    _write(f"mix_{regime}", {"regime": regime, "runs": runs})


def block_packen(fam: str, neu: bool) -> None:
    t0 = time.time()
    quelle = None if neu else json.loads(STUECK6.read_text(encoding="utf-8"))
    out = {}
    for method in M.PACK_METHODS:
        rows = []
        for lauf in range(M.RUNS):
            if method in M.PACK_PARAM:
                if neu:
                    ind, train = M.pack_param_ind(method, fam, lauf)
                else:
                    src = quelle["m2"][fam][lauf][method]
                    ind = [src["a"]] if method == "PR" else [src["lam"], src["m"]]
                    train = src["train"]
            elif neu:
                ind, train = M.pack_search_ind(method, fam, lauf)
            else:
                src = quelle["m1"][fam][method][lauf]
                ind, train = src["ind"], src["train"]
            row = M.pack_record(method, fam, lauf, ind, train)
            if not neu:                                    # Gegenprobe: eigene Familie, n = 60 ist die Testmenge der Quelle
                assert abs(row["test"][M.pack_key(fam, 60)] - src["test"]) < 1e-7, (method, fam, lauf)
            rows.append(row)
        out[method] = rows
        print(f"packen {fam} {method}: {time.time() - t0:.0f} s", flush=True)
    _write(f"packen_{fam}", {"fam": fam, "quelle": "neu gerechnet" if neu else "Endregeln aus plf_precomputed.json", "methods": out,
                             "scan": M.pack_scan(fam)})


def block_fest() -> None:
    _write("fest", M.fixed_tables())
    _write("packfest", M.pack_fixed())


def merge() -> None:
    data = {
        "meta": {
            "zufall": "SplitMix64 (rvw_rng.py)", "erzeugt_mit": "generate_precomputed.py",
            "laeufe": M.RUNS, "budgets": list(M.BUDGETS), "regime": {r: dict(ES.REGIMES[r], n_tests=list(ES.REGIMES[r]["n_tests"])) for r in M.REGIMES},
            "familien": {f: list(ES.FAMILIES[f]) for f in M.FAMILIES}, "mengen": list(M.MENGEN), "menge_budget": M.MENGE_BUDGET,
            "mix_je_familie": M.MIX_JE_FAMILIE, "pack_familien": list(M.PACK_FAMILIES), "pack_ns": list(M.PACK_NS),
            "pack_k_test": {str(n): k for n, k in M.PACK_K_TEST.items()}, "pack_budget": 1000,
            "reue": "Summe Kosten / Summe Referenz - 1 (Anteil)", "delta_packen": "Prozentpunkte Überschuss gegen Best Fit, positiv = schlechter",
            "quelle_wechsel": {r: _read(f"wechsel_{r}")["quelle"] for r in M.REGIMES},
            "quelle_packen": {f: _read(f"packen_{f}")["quelle"] for f in M.PACK_FAMILIES},
        },
        "fest": _read("fest"),
        "wechsel": {r: _read(f"wechsel_{r}")["runs"] for r in M.REGIMES},
        "menge": {f: _read(f"menge_{f}")["rows"] for f in M.FAMILIES},
        "mix": {r: _read(f"mix_{r}")["runs"] for r in M.REGIMES},
        "packen_fest": _read("packfest"),
        "packen": {f: {"methods": _read(f"packen_{f}")["methods"], "scan": _read(f"packen_{f}")["scan"]} for f in M.PACK_FAMILIES},
    }
    ZIEL.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", newline="\n")
    print("geschrieben:", ZIEL.name, ZIEL.stat().st_size, "Bytes")


def tabellen() -> None:
    """Kleine Zusammenfassung aller Zählungen (`rvw_tabellen.json`), gerechnet aus `rvw_precomputed.json`."""
    import rvw_frozen as F
    ziel = ROOT / "rvw_tabellen.json"
    ziel.write_text(json.dumps(F.tabellen(), ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print("geschrieben:", ziel.name, ziel.stat().st_size, "Bytes")


def main(argv) -> None:
    neu = "--neu" in argv
    for arg in [a for a in argv if not a.startswith("--")]:
        name, _, param = arg.partition(":")
        if name == "wechsel":
            block_wechsel(param, neu)
        elif name == "menge":
            block_menge(param)
        elif name == "mix":
            block_mix(param)
        elif name == "packen":
            block_packen(param, neu)
        elif name == "fest":
            block_fest()
        elif name == "merge":
            merge()
        elif name == "tabellen":
            tabellen()
        else:
            raise SystemExit(f"unbekannter Block: {arg}")


if __name__ == "__main__":
    main(sys.argv[1:])
