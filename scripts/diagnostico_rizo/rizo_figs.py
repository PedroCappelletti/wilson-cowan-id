import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import rizo_diag as R

# rizo/ es relativo al directorio desde el que se ejecuta, y no se versiona.
os.makedirs("rizo", exist_ok=True)

TINTA, TINTA2 = "#1f1f1e", "#5c5c58"
plt.rcParams.update({"font.family": "Arial", "font.size": 11, "axes.titlesize": 11, "xtick.labelsize": 10,
    "ytick.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TINTA2,
    "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.grid": True, "grid.color": "#e4e3df",
    "grid.linewidth": 0.6, "legend.frameon": False, "pdf.fonttype": 42})
coma = FuncFormatter(lambda v, _: f"{v:.10g}".replace(".", ",").replace("-", "−"))

casos = [("planta nominal", dict(tau=0.0, A=None), 6, "#9a9a96"),
         ("filtro de 0,5 ms", dict(tau=0.5, A=None), 6, "#1baf7a"),
         ("filtro de 1 ms y saturación dura en ±3 (planta del informe)", dict(tau=1.0, A=3.0), 6, "#e34948"),
         ("filtro de 1 ms y saturación dura, controlador con adelanto", dict(tau=1.0, A=3.0, lead=0.1), 8, "#2a78d6")]
tramos = [(0, 15), (35, 50)]
fig, axs = plt.subplots(len(casos), 2, figsize=(8, 7.4), sharey=True)
for fila, (tit, kw, n, col) in zip(axs, casos):
    T, X = R.run(R.make_rhs(**kw), n)
    rE = np.array([R.refs(t)[1] for t in T])
    for ax, (a, b) in zip(fila, tramos):
        m = (T >= a) & (T <= b)
        ax.plot(T[m], X[m, 3], color=col, lw=1.4)
        ax.plot(T[m], rE[m], color=TINTA, lw=1.0, ls=(0, (3, 2)))
        ax.set_xlim(a, b); ax.xaxis.set_major_formatter(coma); ax.yaxis.set_major_formatter(coma)
    fila[0].set_title(tit, loc="left", pad=3); fila[0].set_ylabel("E")
for fila in axs[:-1]:
    for ax in fila: ax.tick_params(labelbottom=False)
for ax in axs[-1]: ax.set_xlabel("tiempo (ms)")
fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.4, w_pad=2)
fig.legend([Line2D([], [], color=TINTA, lw=1, ls=(0, (3, 2))), Line2D([], [], color=TINTA2, lw=1.4)],
           ["referencia", "E del lazo del panel"], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
fig.savefig("rizo/rizo_trazas.pdf", bbox_inches="tight"); fig.savefig("rizo/rizo_trazas.png", dpi=110, bbox_inches="tight")

# umbral analítico del lazo de E: inestable si g*wEE > 1 + (1 + kp)/tau ... ver nota
g = np.linspace(0, 0.3, 301)
kp, ki, te = 5.0, 5.0, 1.0
fig, ax = plt.subplots(figsize=(5.6, 3.6))
den = (g * R.wEE - 1) * (1 + kp) + ki * te
tau_c = np.where(den > 0, te * (1 + kp) / np.where(den > 0, den, 1), np.nan)
sig = np.linspace(0.001, 0.999, 999)
gg = R.ae * sig * (1 - sig)
den = (gg * R.wEE - 1) * (1 + kp) + ki * te
tc = np.where(den > 0, te * (1 + kp) / np.where(den > 0, den, 1), np.nan)
tc = np.where(tc < 3, tc, np.nan)
ax.plot(sig, tc, color="#e34948", lw=1.6)
ax.fill_between(sig, np.nan_to_num(tc, nan=3), 3, where=np.isfinite(tc), color="#f6d5d4", lw=0)
ax.axhline(1.0, color=TINTA, lw=1.0, ls=(0, (3, 2)))
ax.text(0.02, 1.04, "filtro del actuador, 1 ms", fontsize=10, color=TINTA, va="bottom")
ax.text(0.5, 2.3, "inestable", ha="center", fontsize=10, color="#a32b2a")
ax.set_ylim(0, 3); ax.set_xlim(0, 1)
ax.set_xlabel("salida de la sigmoidea de E en el punto de trabajo")
ax.set_ylabel("constante del filtro crítica (ms)")
ax.xaxis.set_major_formatter(coma); ax.yaxis.set_major_formatter(coma)
fig.tight_layout(); fig.savefig("rizo/rizo_umbral.pdf", bbox_inches="tight"); fig.savefig("rizo/rizo_umbral.png", dpi=110, bbox_inches="tight")
print("ok")
