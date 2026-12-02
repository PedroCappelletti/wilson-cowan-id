#!/usr/bin/env python3
# Figuras de comparación de modelos para el Informe Final, versión actualizada
# de las figuras 2 y 3 del póster de la Jornada con los datos de amplitud
# grande (e25, e27).
#
#  - comparacion_lazo_abierto.pdf: NRMSE, error de β̂ y R² de la corrección por
#    modelo, en las dos plantas. Lee results/resumen_amplitud.json, el mismo de
#    las tablas act_grande y refrac_grande, así que los números coinciden.
#  - corrida_libre_chirp.pdf: un chirp de test integrado libre, planta
#    con actuador, semilla 0 y σ = 0,01.
#
#   python scripts/figuras_comparacion_informe.py

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
sys.path.insert(0, str(RAIZ))
OUT = RAIZ / "docs" / "informe_final" / "figuras"
RES = RAIZ / "results" / "escalado"

TINTA, TINTA2, GRILLA = "#1f1f1e", "#5c5c58", "#e4e3df"
# Una rampa de un solo tono para el ruido, y además un marcador por nivel para
# que se distingan sin color.
NIVELES = [("_n01", "σ = 0,01", "#5b9be0", "s"), ("_n05", "σ = 0,05", "#163f75", "^")]

plt.rcParams.update({
    "font.family": "Arial", "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9.5, "legend.fontsize": 9.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA,
    "ytick.major.size": 0, "axes.grid": True, "grid.color": GRILLA, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "pdf.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
})


def coma(v, _=None):
    return f"{v:.10g}".replace(".", ",").replace("-", "−")


# Por planta: rótulo de la fila, modelo en resumen_amplitud.json desde cero y
# con warm start. None donde esa combinación no se corrió.
FILAS = {
    "refractaria": [
        ("white-box", "white-box", None),
        ("sin memoria, ventana de 5 ms", "agnóstica 5 ms, desde cero", "agnóstica 5 ms, warm start"),
        ("sin memoria, ventana de 20 ms", "agnóstica 20 ms, desde cero", "agnóstica 20 ms, warm start"),
        ("backbone expandido", None, "forma exacta, warm start"),
        ("black-box", "black-box", None),
        ("black-box con historia", "black-box con historia", None),
    ],
    "actuador": [
        ("white-box", "white-box", None),
        ("corrección sin memoria", "agnóstica, desde cero", "agnóstica, warm start"),
        ("historia con comando actual", "historia con comando actual, desde cero",
         "historia con comando actual, warm start"),
        ("banco de filtros FIR", "filtro 8 canales, desde cero", "filtro 8 canales, warm start"),
        ("backbone expandido", "estado de filtro, desde cero", "estado de filtro, warm start"),
        ("black-box", "black-box", None),
        ("black-box con historia", "black-box con historia", None),
    ],
}
TITULO_PLANTA = {"refractaria": "Planta refractaria", "actuador": "Planta con actuador"}
METRICAS = [("nrmse_nuevo", "NRMSE (%)", "reproducción"),
            ("beta", "error de $\\hat\\beta$ (%)", "identificación"),
            ("r2", "$R^2$ de la corrección", "término omitido")]


def lazo_abierto():
    res = json.loads((RAIZ / "results" / "resumen_amplitud.json").read_text(encoding="utf-8"))

    def valor(planta, modelo, suf, clave):
        if modelo is None:
            return None
        for f in res[planta]:
            if f["modelo"] == modelo and f["ruido"] == suf and f["amplitud"]:
                return f["amplitud"][clave]
        raise KeyError(f"{planta}: {modelo}{suf}")

    # filas de abajo hacia arriba, con un renglón de título por planta
    filas, titulos = [], []
    for planta in ("refractaria", "actuador"):
        titulos.append(len(filas))
        filas.append(None)
        filas += [(planta, *f) for f in FILAS[planta]]
    n = len(filas)

    fig, axs = plt.subplots(1, 3, figsize=(6.5, 4.6), sharey=True,
                            gridspec_kw={"width_ratios": [1, 1, 0.9], "wspace": 0.08})
    for k, (clave, xlab, titulo) in enumerate(METRICAS):
        ax = axs[k]
        for i, fila in enumerate(filas):
            if fila is None:
                continue
            planta, rot, cero, warm = fila
            y = n - 1 - i
            xs = []
            for suf, _, color, mk in NIVELES:
                for modelo, hueco in ((cero, False), (warm, True)):
                    v = valor(planta, modelo, suf, clave)
                    # El white-box no tiene corrección: su R² es el de una
                    # corrección nula y no se dibuja.
                    if v is None or (clave == "r2" and rot == "white-box"):
                        continue
                    xs.append(v)
                    ax.scatter(v, y, s=34, marker=mk, zorder=3, linewidth=1.2,
                               facecolor="white" if hueco else color, edgecolor=color)
            if len(xs) > 1:
                ax.plot([min(xs), max(xs)], [y, y], color=GRILLA, lw=2.2, zorder=1)
            if not xs:
                txt = "sin $\\hat\\beta$" if rot.startswith("black-box") else "sin corrección"
                x0 = 0.03 if clave != "r2" else 0.03
                ax.text(x0, y, txt, transform=ax.get_yaxis_transform(), va="center",
                        fontsize=8.5, color="#9a9a96")
        ax.grid(axis="y", visible=False)
        ax.set_title(titulo, loc="left", fontweight="bold", fontsize=10)
        ax.set_xlabel(xlab)
        for i in titulos[1:]:
            ax.axhline(n - 1 - i + 0.5, color="#b9b8b3", lw=0.8)

    for ax in axs[:2]:
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(coma))
    axs[0].set_xlim(0.25, 14)
    axs[0].xaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10]))
    axs[1].set_xlim(0.06, 300)
    axs[1].xaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100]))
    axs[2].set_xlim(-0.35, 1.08)
    axs[2].xaxis.set_major_locator(FixedLocator([0, 0.5, 1]))
    axs[2].xaxis.set_major_formatter(FuncFormatter(coma))
    axs[2].axvline(0, color=TINTA2, lw=0.8, zorder=0)

    axs[0].set_yticks([n - 1 - i for i, f in enumerate(filas) if f],
                      [f[1] for f in filas if f])
    for i in titulos:
        axs[0].text(-0.02, n - 1 - i, TITULO_PLANTA[filas[i + 1][0]],
                    transform=axs[0].get_yaxis_transform(), ha="right", va="center",
                    fontweight="bold", color=TINTA2)
    axs[0].set_ylim(-0.6, n - 0.4)

    manijas = [Line2D([], [], ls="", marker=mk, markerfacecolor=c, markeredgecolor=c,
                      markersize=6) for _, _, c, mk in NIVELES]
    manijas += [Line2D([], [], ls="", marker="o", markerfacecolor=TINTA2,
                       markeredgecolor=TINTA2, markersize=6),
                Line2D([], [], ls="", marker="o", markerfacecolor="white",
                       markeredgecolor=TINTA2, markersize=6)]
    fig.legend(manijas, [t for _, t, _, _ in NIVELES] + ["desde cero", "warm start"],
               loc="upper center", ncol=4, bbox_to_anchor=(0.55, 1.03))
    fig.savefig(OUT / "comparacion_lazo_abierto.pdf", bbox_inches="tight")
    fig.savefig(OUT / "comparacion_lazo_abierto.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("escrita: comparacion_lazo_abierto.pdf")


# Integración libre: planta con actuador, σ = 0,01, semilla 0.
LIBRE = [("white-box", "e25_e2wb_n01_s0", "#9a9a96"),
         ("corrección sin memoria, warm start", "e25_e2B_wrm_n01_s0", "#1baf7a"),
         ("banco de filtros FIR, desde cero", "e25_K400f8_n01_s0", "#6250d6"),
         ("backbone expandido, warm start", "e25_lag_wrm_n01_s0", "#2a78d6")]
ESCENARIO = "chirp_A8.5_test"
ZOOM = (1750, 1900)


def corrida_libre():
    import torch
    from esc_eval import _rollout_traj, cargar
    from scipy.signal import find_peaks

    datos = RAIZ / "data" / "processed" / "uncertain"
    limpio = np.load(datos / "actc_amp_2s.npz", allow_pickle=True)
    ruido = np.load(datos / "actc_amp_2s_n01.npz", allow_pickle=True)
    labs_r = [str(x) for x in ruido["labels"]]
    labs_l = [str(x) for x in limpio["labels"]]
    i, j = labs_r.index(ESCENARIO), labs_l.index(ESCENARIO)
    t, dt = ruido["t"], float(ruido["dt"])
    verdad = limpio["E"][j]

    fig, axs = plt.subplots(len(LIBRE), 2, figsize=(6.5, 1.25 * len(LIBRE) + 0.4),
                            sharey=True, gridspec_kw={"width_ratios": [2.3, 1], "wspace": 0.1})
    for fila, (nom, tag, color) in zip(axs, LIBRE):
        m = cargar(RES / "models" / f"{tag}.pt")[0]
        with torch.no_grad():
            pred = _rollout_traj(m, ruido["I"][i][0], ruido["E"][i][0],
                                 ruido["P"][i], ruido["Q"][i], dt)
        d = json.loads((RES / f"{tag}.json").read_text(encoding="utf-8"))
        nr = next(e["nrmse"] for e in d["por_escenario"] if e["label"] == ESCENARIO)
        # Con el escenario entero las oscilaciones se tapan entre sí: se dibuja
        # la envolvente (picos y valles) del simulador y del modelo.
        ax = fila[0]
        for serie, c, lw in ((verdad, TINTA, 1.1), (pred[:, 1], color, 1.1)):
            for signo in (1, -1):
                pk, _ = find_peaks(signo * serie, prominence=0.02)
                ax.plot(t[pk], serie[pk], color=c, lw=lw)
        ax.set_xlim(0, 2000)
        ax.set_xticks([0, 500, 1000, 1500, 2000])
        ax.axvspan(*ZOOM, color="#f1f0ec", zorder=0, lw=0)
        ax = fila[1]
        ax.plot(t, verdad, color=TINTA, lw=1.2)
        ax.plot(t, pred[:, 1], color=color, lw=1.3, ls=(0, (3, 1.5)))
        ax.set_xlim(*ZOOM)
        ax.set_xticks([1760, 1800, 1840, 1880])
        for ax in fila:
            ax.xaxis.set_major_formatter(FuncFormatter(coma))
            ax.yaxis.set_major_formatter(FuncFormatter(coma))
            ax.grid(axis="x", visible=False)
            ax.spines["left"].set_visible(True)
            ax.tick_params(axis="y", length=3)
        fila[0].set_title(f"{nom}, NRMSE {f'{nr:.2f}'.replace('.', ',')} %", loc="left", pad=2)
        fila[0].set_ylabel("$E$")
    for fila in axs[:-1]:
        for ax in fila:
            ax.tick_params(labelbottom=False)
    axs[-1][0].set_xlabel("tiempo (ms)")
    axs[-1][1].set_xlabel("tiempo (ms)")
    fig.legend([Line2D([], [], color=TINTA, lw=1.2),
                Line2D([], [], color=TINTA2, lw=1.3, ls=(0, (3, 1.5)))],
               ["simulador, sin ruido", "modelo en simulación libre (color del panel)"],
               loc="upper center",
               ncol=2, bbox_to_anchor=(0.5, 1.02))
    fig.savefig(OUT / "corrida_libre_chirp.pdf", bbox_inches="tight")
    fig.savefig(OUT / "corrida_libre_chirp.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("escrita: corrida_libre_chirp.pdf")


if __name__ == "__main__":
    lazo_abierto()
    corrida_libre()
