# Autovalores del lazo linealizado (controlador del paper + filtro de tau, sin recorte)
# a lo largo de la trayectoria deseada (la del lazo con la planta nominal).
import numpy as np
from rizo_diag import make_rhs, run, rizo, wEE, ae

T, X = run(make_rhs(tau=0.0, A=None))      # trayectoria de referencia, planta nominal
idx = np.arange(int(10/0.005), len(T), 40)

def jac(rhs, s, t, h=1e-6):
    f0 = rhs(s, t); J = np.zeros((len(s), len(s)))
    for k in range(len(s)):
        d = np.zeros(len(s)); d[k] = h
        J[:, k] = (rhs(s + d, t) - rhs(s - d, t)) / (2*h)
    return J

print("tau  max Re(lambda) [1/ms]  frac. del tiempo inestable  f del par dominante (Hz)")
for tau in (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.5, 2.0):
    rhs = make_rhs(tau=tau, A=None)
    res = []
    for i in idx:
        Z1, Z2, I, E = X[i, :4]
        # estado del filtro en equilibrio con el comando actual
        from rizo_diag import control, refs
        P, Q = control(Z1, Z2, I, E, *refs(T[i]))
        s = np.array([Z1, Z2, I, E, P, Q])
        lam = np.linalg.eigvals(jac(rhs, s, T[i]))
        k = np.argmax(lam.real)
        res.append((lam.real.max(), abs(lam[np.argmax(np.where(np.abs(lam.imag) > 1e-6, lam.real, -1e9))].imag)/(2*np.pi)*1000))
    res = np.array(res)
    print(f"{tau:4.1f}  {res[:,0].max():+.3f}   {np.mean(res[:,0] > 0):.2f}   {np.median(res[:,1]):.0f} (rango {res[:,1].min():.0f}-{res[:,1].max():.0f})")

print("\nrizo por encima de 300 Hz:")
for tau in (0.0, 0.5, 0.7, 0.8, 0.9, 1.0):
    Tt, Xt = run(make_rhs(tau=tau, A=None), 6)
    r, f = rizo(Tt, Xt[:, 3], fc=0.3)
    print(f"tau {tau}: RMS {r:.4f}, pico {f:.0f} Hz")
