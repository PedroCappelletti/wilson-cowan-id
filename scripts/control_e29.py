#!/usr/bin/env python3
# Lazo cerrado con los e29: backbone expandido sobre el actuador con recorte con
# una pieza de la forma cambiada (tanh en lugar del recorte, τ̂ fijo en 2 o en
# 0,5 ms). Mismas referencias y distancia entre lazos que control_amplitud.py,
# para comparar contra el backbone expandido con la forma correcta (e25 lag_wrm).
#
#   python scripts/control_e29.py [procesos]   -> results/control_e29.json

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))

from control_distancia_y_rango import una, distancias, REFS, SUFIJO  # noqa: E402
from control_paper_modelos import NIVELES, SEMILLAS, RES  # noqa: E402

OUT = RAIZ / "results" / f"control_e29{SUFIJO}.json"
MODELOS = {
    "actc": [("backbone expandido, tanh", "e29_lagtanh_wrm"),
             ("backbone expandido, τ̂ 2 ms", "e29_lagtau2_wrm"),
             ("backbone expandido, τ̂ 0,5 ms", "e29_lagtau05_wrm")],
}


def tareas():
    out = []
    for ref in REFS:
        for planta, mods in MODELOS.items():
            out.append((ref, planta, "simulador", None, "", -1))
            for suf in NIVELES:
                for k in SEMILLAS:
                    for nombre, pre in mods:
                        tag = f"{pre}{suf}_s{k}"
                        if (RES / "models" / f"{tag}.pt").exists():
                            out.append((ref, planta, nombre, tag, suf, k))
    return out


if __name__ == "__main__":
    if "--probar" in sys.argv:
        fila, _ = una(("gamma50", "actc", "backbone expandido, tanh", "e29_lagtanh_wrm_n01_s0", "_n01", 0))
        print(fila)
        sys.exit()
    procesos = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    ts = tareas()
    print(f"{len(ts)} simulaciones, {procesos} procesos", flush=True)
    filas, trazas = [], []
    with Pool(procesos) as pool:
        for fila, traza in pool.imap_unordered(una, ts):
            filas.append(fila)
            trazas.append(traza)
            print(f"  {fila['referencia']:11} {fila['perturbacion']:6} {fila['planta']:32} "
                  f"{fila['ruido']:5} s{fila['semilla']:>2}  RMSE {fila['rmse']:.4f}", flush=True)
    distancias(filas, trazas)
    OUT.write_text(json.dumps(filas, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"-> {OUT}")
