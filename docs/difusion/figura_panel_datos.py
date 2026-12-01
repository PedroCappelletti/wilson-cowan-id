# Panel de la caja de datos del esquema de difusión (figura_difusion.tex):
# un escenario de entrenamiento de la planta con actuador y recorte
# (aprbs_A6, σ = 0,01), tramo de 100 a 500 ms: comandos P y Q arriba y
# respuesta I y E abajo.
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

AQUI = Path(__file__).resolve().parent
REPO = AQUI.parents[1]
GRIS = "#5c5c58"
COL = {"P": "#C8590E", "Q": "#7a3d12", "E": "#1F5F99", "I": "#7fa7cf"}
plt.rcParams.update({
    "font.family": "Arial", "font.size": 16, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GRIS, "xtick.color": GRIS, "ytick.color": GRIS, "axes.labelcolor": GRIS,
    "pdf.fonttype": 42,
})
coma = FuncFormatter(lambda v, _: f"{v:.10g}".replace(".", ",").replace("-", "−"))

z = np.load(REPO / "data" / "processed" / "uncertain" / "actc_amp_2s_n01.npz")
k = list(z["labels"]).index("aprbs_A6")
t = z["t"]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.5 / 2.54, 5.6 / 2.54), sharex=True)
for v in ("P", "Q"):
    a1.plot(t, z[v][k], color=COL[v], lw=1.3)
for v in ("I", "E"):
    a2.plot(t, z[v][k], color=COL[v], lw=1.1)
# nombres al final de cada curva en lugar de leyenda y de rótulo del eje y
a1.text(1.02, 0.75, "P", color=COL["P"], transform=a1.transAxes, va="center")
a1.text(1.02, 0.30, "Q", color=COL["Q"], transform=a1.transAxes, va="center")
a2.text(1.02, 0.75, "E", color=COL["E"], transform=a2.transAxes, va="center")
a2.text(1.02, 0.30, "I", color=COL["I"], transform=a2.transAxes, va="center")
a2.set_xlabel("tiempo (ms)", labelpad=1)
a2.set_xlim(100, 500)  # tramo de 400 ms del escenario de 2 s
for a in (a1, a2):
    a.yaxis.set_major_formatter(coma)
    a.locator_params(axis="y", nbins=3)
fig.tight_layout(pad=0.2, h_pad=0.3)
fig.savefig(AQUI / "panel_datos.pdf")
print("t de", t[0], "a", t[-1], "P en", z["P"][k].min().round(2), z["P"][k].max().round(2),
      "E en", z["E"][k].min().round(2), z["E"][k].max().round(2))
