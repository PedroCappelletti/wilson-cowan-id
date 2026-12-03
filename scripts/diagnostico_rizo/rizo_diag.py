# Diagnóstico del rizo de ~470 Hz en el lazo cerrado con el actuador.
# Reimplementa el lazo del MATLAB del paper (controlador continuo, como en ode45)
# y agrega el actuador de la planta (filtro de primer orden + recorte), para
# aislar qué produce la onda superpuesta.
import json
import math
import sys

import numpy as np

te, ti = 1.0, 2.0
wEE, wEI, wIE, wII = 6.4, 4.8, 6.0, 1.2
ae, ai = 1.2, 1.0
the, thi = 2.8, 4.0
ki_c = 1 / (1 + math.exp(ai * thi))
ke_c = 1 / (1 + math.exp(ae * the))
argmin, argmax = -100.0, 100.0
fim = 0.99999 * (1 / (1 + math.exp(-ai * (argmin - thi))) - ki_c)
fiM = 0.99999 * (1 / (1 + math.exp(-ai * (argmax - thi))) - ki_c)
fem = 0.99999 * (1 / (1 + math.exp(-ae * (argmin - the))) - ke_c)
feM = 0.99999 * (1 / (1 + math.exp(-ae * (argmax - the))) - ke_c)


def sig(z):
    return 1 / (1 + math.exp(-z))


def refs(t, f=120.0):
    w = 2 * math.pi * f / 1000
    return 0.2 * math.sin(w * t - 0.94) + 0.25, 0.3 * math.sin(w * t) + 0.45


def control(Z1, Z2, I, E, rI, rE, kpI=10.0, kiI=5.0, kpE=5.0, kiE=5.0):
    U1 = min(max(kiI * Z1 + kpI * (rI - I), fim), fiM)
    U2 = min(max(kiE * Z2 + kpE * (rE - E), fem), feM)
    uq = (-1 / ai) * math.log(-1 + 1 / (U1 + ki_c)) + thi
    up = (-1 / ae) * math.log(-1 + 1 / (U2 + ke_c)) + the
    return up - (wEE * E - wEI * I), uq - (wIE * E - wII * I)


def make_rhs(tau=1.0, A=3.0, f=120.0, gains=None, lead=None):
    """Estado: [Z1, Z2, I, E, Pf, Qf, (Pd, Qd)]. tau=0: sin filtro. A=None: sin recorte.
    lead=tau_f: el controlador manda P + tau*dP/dt con un derivador filtrado (tau_f)."""
    g = gains or {}

    def rhs(s, t):
        Z1, Z2, I, E, Pf, Qf = s[:6]
        rI, rE = refs(t, f)
        P, Q = control(Z1, Z2, I, E, rI, rE, **g)
        d = np.zeros(len(s))
        if lead is not None:
            # (1 + tau s)/(1 + tau_f s): salida = P_d + (tau/tau_f)(P - P_d)
            Pd, Qd = s[6], s[7]
            d[6], d[7] = (P - Pd) / lead, (Q - Qd) / lead
            P = Pd + (tau / lead) * (P - Pd)
            Q = Qd + (tau / lead) * (Q - Qd)
        if tau > 0:
            d[4], d[5] = (P - Pf) / tau, (Q - Qf) / tau
            Pe, Qe = Pf, Qf
        else:
            Pe, Qe = P, Q
        if A is not None:
            Pe, Qe = min(A, max(-A, Pe)), min(A, max(-A, Qe))
        d[0], d[1] = rI - I, rE - E
        d[2] = (-I + sig(ai * (wIE * E - wII * I + Qe - thi)) - ki_c) / ti
        d[3] = (-E + sig(ae * (wEE * E - wEI * I + Pe - the)) - ke_c) / te
        return d
    return rhs


def run(rhs, n_estados=6, tf=50.0, dt=0.005):
    n = int(round(tf / dt))
    s = np.zeros(n_estados)
    T = np.arange(n + 1) * dt
    X = np.zeros((n + 1, n_estados))
    for i in range(n + 1):
        X[i] = s
        t = T[i]
        k1 = rhs(s, t); k2 = rhs(s + dt / 2 * k1, t + dt / 2)
        k3 = rhs(s + dt / 2 * k2, t + dt / 2); k4 = rhs(s + dt * k3, t + dt)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return T, X


def rizo(T, E, t0=10.0, fc=0.2):
    """Parte de E por encima de fc kHz (200 Hz) sobre t > t0: RMS y frecuencia pico."""
    m = T >= t0
    e = E[m] - E[m].mean()
    dt = T[1] - T[0]
    F = np.fft.rfft(e)
    fr = np.fft.rfftfreq(len(e), dt)          # kHz
    alto = fr > fc
    rms = math.sqrt(2 * np.sum(np.abs(F[alto]) ** 2)) / len(e)
    fpk = fr[alto][np.argmax(np.abs(F[alto]))] * 1000
    return rms, fpk


def rmse_ref(T, X, f=120.0, t0=10.0):
    m = T >= t0
    r = np.array([refs(t, f)[1] for t in T[m]])
    return float(np.sqrt(np.mean((X[m, 3] - r) ** 2)))


out = {}
def caso(nombre, **kw):
    tf = kw.pop("tf", 50.0)
    dt = kw.pop("dt", 0.005)
    f = kw.get("f", 120.0)
    n = 8 if kw.get("lead") is not None else 6
    T, X = run(make_rhs(**kw), n, tf, dt)
    if not np.all(np.isfinite(X)):
        print(f"{nombre:55s} DIVERGE")
        return T, X
    r, fp = rizo(T, X[:, 3])
    Prango = (X[T >= 10, 4].min(), X[T >= 10, 4].max()) if kw.get("tau", 1.0) > 0 else (np.nan, np.nan)
    print(f"{nombre:55s} rizo RMS {r:.4f}  pico {fp:5.0f} Hz  RMSE E {rmse_ref(T, X, f):.4f}  Pf [{Prango[0]:.1f}, {Prango[1]:.1f}]")
    out[nombre] = {"rizo": r, "f": fp}
    return T, X


if __name__ == "__main__":
    print("== qué parte de la planta lo produce (gamma 120 Hz, 50 ms) ==")
    caso("planta nominal (sin filtro, sin recorte)", tau=0, A=None)
    caso("solo recorte ±3, sin filtro", tau=0, A=3.0)
    caso("solo filtro 1 ms, sin recorte", tau=1.0, A=None)
    caso("filtro 1 ms + recorte ±3 (planta del informe)", tau=1.0, A=3.0)
    print("== paso de integración ==")
    caso("filtro + recorte, dt 0,001 ms", tau=1.0, A=3.0, dt=0.001)
    print("== constante del filtro (sin recorte) ==")
    for tau in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0):
        caso(f"filtro {tau} ms, sin recorte", tau=tau, A=None)
    print("== ganancias del PI (filtro 1 ms + recorte) ==")
    for esc in (1.0, 0.5, 0.25, 0.1):
        caso(f"kp e ki x{esc}", tau=1.0, A=3.0,
             gains=dict(kpI=10 * esc, kiI=5 * esc, kpE=5 * esc, kiE=5 * esc))
    print("== frecuencia de la referencia ==")
    caso("100 Hz, filtro + recorte", tau=1.0, A=3.0, f=100.0)
    print("== controlador que compensa el filtro (adelanto (1+tau s)/(1+0,1 s)) ==")
    caso("filtro + recorte, con adelanto", tau=1.0, A=3.0, lead=0.1)
    caso("filtro sin recorte, con adelanto", tau=1.0, A=None, lead=0.1)
    json.dump(out, open("rizo_diag.json", "w"), indent=1)
