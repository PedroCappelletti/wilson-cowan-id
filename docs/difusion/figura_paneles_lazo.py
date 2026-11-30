# Paneles de la comparación en lazo cerrado del esquema de difusión
# (figura_difusion.tex): actividad E con la referencia theta-gamma, tramo
# 1220-1370 ms, lazo con el simulador con actuador y recorte y lazo con el
# backbone expandido (σ = 0,01, semilla 0). Mismas trazas que theta2s_E del informe.
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

AQUI = Path(__file__).resolve().parent
REPO = AQUI.parents[1]
TINTA, GRIS, AZUL = "#1f1f1e", "#5c5c58", "#1F5F99"
A0, B0 = 1220, 1370
plt.rcParams.update({
    "font.family": "Arial", "font.size": 17, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GRIS, "xtick.color": GRIS, "ytick.color": GRIS, "axes.labelcolor": GRIS,
    "pdf.fonttype": 42,
})

z = np.load(REPO / "results" / "trazas_lazo_referencias_amplitud.npz")
nombres = [str(n) for n in z["nombres"]]
i = [str(r) for r in z["refs"]].index("theta2s")
for archivo, clave, color in (("panel_lazo_simulador.pdf", "simulador", GRIS),
                              ("panel_lazo_modelo.pdf", "estado de filtro", AZUL)):
    j = nombres.index(clave)
    t = z[f"{i}_{j}_t"]
    a, b = np.searchsorted(t, A0), np.searchsorted(t, B0)
    fig, ax = plt.subplots(figsize=(12.5 / 2.54, 5.6 / 2.54))
    ax.plot(t[a:b], z[f"{i}_{j}_E"][a:b], color=color, lw=1.6)
    ax.plot(t[a:b], z[f"{i}_{j}_rE"][a:b], color=TINTA, lw=1.3, ls=(0, (1.2, 1.6)))
    ax.set_xlim(A0, B0)
    ax.set_xticks([1250, 1300, 1350])
    ax.set_ylim(-0.08, 1.0)
    ax.set_yticks([0, 0.5, 1])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.10g}".replace(".", ",")))
    ax.set_xlabel("tiempo (ms)", labelpad=1)
    ax.set_ylabel("E", labelpad=2)
    fig.tight_layout(pad=0.2)
    fig.savefig(AQUI / archivo)
    plt.close(fig)
    print(archivo, "E entre", z[f"{i}_{j}_E"][a:b].min().round(3), z[f"{i}_{j}_E"][a:b].max().round(3))
