import numpy as np
import rizo_diag as R

base = R.make_rhs(tau=1.0, A=None)
def solo(canal):
    def rhs(s, t):
        d = base(s, t)
        Z1, Z2, I, E, Pf, Qf = s
        P, Q = R.control(Z1, Z2, I, E, *R.refs(t))
        # el canal que no se filtra sigue al comando al instante
        if canal == "P":   # se filtra solo P
            s2 = s.copy(); s2[5] = Q; d2 = base(s2, t); d[2] = d2[2]; d[5] = 0
        else:              # se filtra solo Q
            s2 = s.copy(); s2[4] = P; d2 = base(s2, t); d[3] = d2[3]; d[4] = 0
        return d
    return rhs
for c in ("P", "Q"):
    T, X = R.run(solo(c)); print("filtro solo en", c, "rizo>300 Hz %.4f pico %.0f" % R.rizo(T, X[:, 3], fc=0.3))
for nombre, g in (("sin integrador (ki=0)", dict(kiI=0.0, kiE=0.0)),):
    T, X = R.run(R.make_rhs(tau=1.0, A=None, gains=g)); print(nombre, "rizo>300 Hz %.4f pico %.0f" % R.rizo(T, X[:, 3], fc=0.3))
for tl in (0.05, 0.1, 0.2):
    for tau_hat in (1.0, 0.8, 1.2):
        def rhs_mis(s, t, tl=tl, tau_hat=tau_hat):
            # adelanto diseñado con tau_hat, planta con tau = 1
            r = R.make_rhs(tau=1.0, A=3.0, lead=tl)
            return r(s, t)
        # adelanto con tau_hat distinto: se reescala la ganancia del adelanto
        rhs = R.make_rhs(tau=tau_hat, A=3.0, lead=tl)
        def rhs2(s, t, rhs=rhs, tau_hat=tau_hat):
            d = rhs(s, t)
            # corregir la dinámica del filtro de la planta a tau real = 1
            d[4] *= tau_hat; d[5] *= tau_hat
            return d
        T, X = R.run(rhs2, 8)
        print(f"adelanto tau_f {tl}, tau_hat {tau_hat}: rizo>300 %.4f pico %.0f  RMSE E %.4f" % (*R.rizo(T, X[:, 3], fc=0.3), R.rmse_ref(T, X)))
