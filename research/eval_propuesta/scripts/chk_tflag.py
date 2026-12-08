# Bandera cubica de P2.2(ii) en distribuciones tipo LM: KL(sm(z)||sm(z+d)) = F/2 + T/6 + O(d^4).
# Pregunta: (1) en que escala de perturbacion el costo cuadratico se equivoca >20%;
# (2) si T/(3F) predice el error real ahi; (3) si aporta algo mas que la entropia de p.
import numpy as np
rng = np.random.default_rng(1)
V = 50000
def softmax(z): z = z - z.max(); e = np.exp(z); return e / e.sum()
def kl(p, q): m = p > 0; return float(np.sum(p[m] * (np.log(p[m]) - np.log(q[m]))))
def FT(p, d):
    m = p @ d; c = d - m
    return float(p @ c**2), float(p @ c**3)
# distribuciones: zipf con distintos exponentes y temperatura (de plana a muy picuda)
cases = []
for s_exp in [0.8, 1.0, 1.2]:
    for tau in [1.5, 1.0, 0.6]:
        z = -s_exp * np.log(np.arange(1, V+1)) / tau
        z = z + rng.normal(0, 0.3, V)
        cases.append((s_exp, tau, softmax(z)))
rows = []
for (s_exp, tau, p) in cases:
    H = -np.sum(p * np.log(p))
    for scale in [0.1, 0.3, 1.0, 2.0]:
        for kind in ["iso", "top"]:
            for rep in range(20):
                if kind == "iso":
                    d = rng.normal(0, scale, V)
                else:  # perturbacion concentrada en los 50 tokens mas probables (tipo poda de una cabeza)
                    d = np.zeros(V); idx = np.argsort(-p)[:50]; d[idx] = rng.normal(0, scale, 50)
                q = softmax(np.log(p) + d)
                F, Tc = FT(p, d)
                ex = kl(p, q); quad = F / 2; cub = quad + Tc / 6
                rows.append((s_exp, tau, H, scale, kind, ex, quad, cub, Tc / (3 * F)))
R = np.array([(r[2], r[3], r[5], r[6], r[7], r[8]) for r in rows])
kinds = np.array([r[4] for r in rows])
H, sc, ex, quad, cub, pred = R.T
relerr_q = (quad - ex) / ex      # error relativo del costo cuadratico
relerr_c = (cub - ex) / ex       # error relativo con la correccion cubica
print("error relativo del costo cuadratico (mediana |.|) y con correccion cubica, por escala y tipo:")
for k in ["iso", "top"]:
    for s in [0.1, 0.3, 1.0, 2.0]:
        m = (sc == s) & (kinds == k)
        print(f"  {k} escala={s:3}: |err cuad| mediana={np.median(np.abs(relerr_q[m])):.3f}  p90={np.percentile(np.abs(relerr_q[m]),90):.3f}"
              f"   |err cuad+cub| mediana={np.median(np.abs(relerr_c[m])):.3f}   corr(pred T/3F, err real)={np.corrcoef(pred[m], -relerr_q[m])[0,1]:.2f}")
# (3) ¿la bandera explica el error mas alla de la entropia? regresion de |err| sobre H y sobre |pred|
from numpy.linalg import lstsq
for s in [0.3, 1.0]:
    m = (sc == s)
    y = np.abs(relerr_q[m])
    X1 = np.c_[np.ones(m.sum()), H[m]]; X2 = np.c_[X1, np.abs(pred[m])]
    r2 = lambda X: 1 - np.sum((y - X @ lstsq(X, y, rcond=None)[0])**2) / np.sum((y - y.mean())**2)
    print(f"escala={s}: R2(|err| ~ H)={r2(X1):.2f}  R2(|err| ~ H + |T/3F|)={r2(X2):.2f}")

# ---- Agregado en la verificación del 8-dic-2026 (no es del revisor) ----
# Con numpy >= 2 (probado con 2.5.5) este script reproduce exactamente la tabla B4 de r2_marco_adv.md.
# OJO: con el venv del repo (Python 3.14 + numpy 1.26.4) da cifras FALSAS (correlaciones de -0.37 a 0.27):
# numpy 1.26 no conoce las referencias prestadas de Python 3.14 y su "elisión de temporales" sobrescribe en el
# lugar arrays locales grandes (>= 256 KiB). Acá, en FT, `p @ c**2` deja c = c**2, y `c**3` calcula c**6.
# El diagnóstico de abajo (una sola distribución) muestra el régimen en el que la bandera funciona.
print("\n[verificación 8-dic] una sola distribución (Zipf s=1, tau=1), perturbación isotrópica, 40 repeticiones:")
rng2 = np.random.default_rng(1)
z0 = -1.0 * np.log(np.arange(1, V + 1)) + rng2.normal(0, 0.3, V); p0 = softmax(z0)
for scale in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
    eq, ec, pr, er = [], [], [], []
    for _ in range(40):
        d = rng2.normal(0, scale, V); q = softmax(np.log(p0) + d)
        ex = kl(p0, q); F, Tc = FT(p0, d)
        eq.append(abs(F / 2 - ex) / ex); ec.append(abs(F / 2 + Tc / 6 - ex) / ex); pr.append(Tc / (3 * F)); er.append((ex - F / 2) / ex)
    print(f"  escala={scale}: mediana |err cuad|={np.median(eq):.1e}  mediana |err cuad+cub|={np.median(ec):.1e}  corr(T/3F, err)={np.corrcoef(pr, er)[0, 1]:.2f}")
