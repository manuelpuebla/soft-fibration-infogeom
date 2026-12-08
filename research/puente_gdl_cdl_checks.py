"""Chequeos numéricos de research/puente_gdl_cdl.md (Apéndice A).

Correr con el venv del repo:  .venv/bin/python -I research/puente_gdl_cdl_checks.py
Cada bloque imprime una línea con el ID de la proposición que verifica.
"""
import numpy as np
from scipy.linalg import expm

rng = np.random.default_rng(0)
N = lambda q: q / q.sum()
KL = lambda x, y: float(np.sum(x * np.log(x / y)))
dH = lambda p, q: float(np.sqrt(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2)))   # Hellinger sin 1/sqrt2


def pmean(ps, ws, a):
    """Media de potencia normalizada (= centroid_power de gdl_info); a=0 -> geométrica."""
    ps, ws = np.array(ps), np.array(ws) / np.sum(ws)
    if a == 0:
        return N(np.exp((ws[:, None] * np.log(ps)).sum(0)))
    return N(((ws[:, None] * ps ** a).sum(0)) ** (1 / a))


def escort(ps, ws, a):
    """Media de potencia con escort: N((sum w_i N(p_i^a))^(1/a)) = xi_m transportada por p -> N(p^a)."""
    ps, ws = np.array(ps), np.array(ws) / np.sum(ws)
    if a == 0:
        return pmean(ps, ws, 0)
    E = np.array([N(p ** a) for p in ps])
    lg = np.log((ws[:, None] * E).sum(0)) / a          # dominio log: evita under/overflow cuando a -> 0
    return N(np.exp(lg - lg.max()))


# ---------- P1.A  levantamiento por una fibración aleatoria con un Agg no lineal arbitrario ----------
nb, d = 4, 3
base_arcs = [(int(rng.integers(nb)), int(rng.integers(nb)), float(rng.random() + .5)) for _ in range(9)]  # (src, tgt, w)
sizes = rng.integers(1, 4, nb); fib = []; owner = []
for b in range(nb):
    fib.append(list(range(len(owner), len(owner) + sizes[b]))); owner += [b] * sizes[b]
G_arcs = [(int(rng.choice(fib[s])), v, w) for (s, t, w) in base_arcs for v in fib[t]]   # levantamiento único de cada arco
Agg = lambda ms: np.tanh(sum(w * np.sin(x) for w, x in ms)) + (max(w * x.sum() for w, x in ms) if ms else 0.0)


def layer(n, arcs, x, p1=.7, p2=1.3):
    out = []
    for v in range(n):
        ms = [(w, x[u]) for (u, t, w) in arcs if t == v]
        out.append(np.tanh(p1 * x[v] + p2 * (Agg(ms) if ms else 0.0)))
    return np.array(out)


y = rng.normal(size=(nb, d)); lift = lambda z: z[owner]
err = np.abs(layer(len(owner), G_arcs, lift(y)) - lift(layer(nb, base_arcs, y))).max()
print(f"P1.A  |L_G(phi* y) - phi* L_B(y)| = {err:.1e}")

# ---------- P1.1  Pitágoras del cociente (KL, pesos arbitrarios) y dual (KL inverso, centroide geométrico) ----------
n, d, K = 12, 5, 3
X = rng.dirichlet(np.ones(d), n); w = rng.random(n); c = rng.integers(0, K, n); c[:K] = range(K)
Y = rng.dirichlet(np.ones(d), K); W = np.array([w[c == b].sum() for b in range(K)])
mu = np.array([(w[c == b, None] * X[c == b]).sum(0) / W[b] for b in range(K)])
g = np.array([pmean(X[c == b], w[c == b], 0) for b in range(K)])
lhs = sum(w[v] * KL(X[v], Y[c[v]]) for v in range(n))
rhs = sum(w[v] * KL(X[v], mu[c[v]]) for v in range(n)) + sum(W[b] * KL(mu[b], Y[b]) for b in range(K))
lhs2 = sum(w[v] * KL(Y[c[v]], X[v]) for v in range(n))
rhs2 = sum(W[b] * KL(Y[b], g[b]) for b in range(K)) + sum(w[v] * KL(g[c[v]], X[v]) for v in range(n))
print(f"P1.1  m: {abs(lhs-rhs):.1e}   e (dual): {abs(lhs2-rhs2):.1e}")

# ---------- P1.2  cota de Hellinger t*eps_H en grafos casi equitativos (casos no vacuos) + teleportación ----------
worst, worst_tp, informative, total = 0.0, 0.0, 0, 0
gam = 0.3
for trial in range(150):
    nB, Kc, dsym = 24, 3, 5
    cv = np.arange(nB) % Kc
    Adj = np.zeros((nB, nB))
    for v in range(nB):                       # cada nodo: 2 in-vecinos en cada clase (equitativo)...
        for b in range(Kc):
            Adj[v, rng.choice(np.where(cv == b)[0], 2, replace=False)] = 1
    for _ in range(2):                        # ...y luego 2 rewires para romper un poco la equitatividad
        v = rng.integers(nB); u_old = rng.choice(np.where(Adj[v] > 0)[0]); u_new = rng.choice(np.where(Adj[v] == 0)[0])
        Adj[v, u_old], Adj[v, u_new] = 0, 1
    rho = np.array([np.bincount(cv[Adj[v] > 0], minlength=Kc) / Adj[v].sum() for v in range(nB)])
    rep = [int(np.where(cv == b)[0][0]) for b in range(Kc)]
    eps = max(dH(rho[v], rho[rep[cv[v]]]) for v in range(nB))
    if eps == 0:
        continue
    kap = np.array([N(r) for r in rng.random((dsym, dsym))])          # núcleo de Markov común (filas)
    M = Adj / Adj.sum(1, keepdims=True); nu = N(rng.random(dsym))
    y0 = rng.dirichlet(np.ones(dsym), Kc)
    x, yb, xt, ybt = y0[cv].copy(), y0.copy(), y0[cv].copy(), y0.copy()
    for t in range(1, 9):
        x, yb = (M @ x) @ kap, (rho[rep] @ yb) @ kap
        xt, ybt = ((1 - gam) * (M @ xt) + gam * nu) @ kap, ((1 - gam) * (rho[rep] @ ybt) + gam * nu) @ kap
        dev = max(dH(x[v], yb[cv[v]]) for v in range(nB)); total += 1
        if t * eps < np.sqrt(2):
            informative += 1; worst = max(worst, dev / (t * eps))
        dev_t = max(dH(xt[v], ybt[cv[v]]) for v in range(nB))
        worst_tp = max(worst_tp, dev_t / (np.sqrt(1 - gam) / (1 - np.sqrt(1 - gam)) * eps))
print(f"P1.2  casos no vacuos (t*eps_H < sqrt2): {informative}/{total}   max dev/(t eps_H) = {worst:.3f}   "
      f"max dev/cota_teleport = {worst_tp:.3f}  (ambos <= 1)")

# ---------- P2.1  naturalidad laxa del gradiente natural ----------
m, mp = 6, 3
A = rng.normal(size=(m, m)); F = A @ A.T + 0.1 * np.eye(m); gL = rng.normal(size=m); J = rng.normal(size=(m, mp))
gn = np.linalg.solve(F, gL); Fp = J.T @ F @ J; gp = np.linalg.solve(Fp, J.T @ gL); Pi = J @ np.linalg.solve(Fp, J.T @ F)
print(f"P2.1  |J g' - Pi g| = {np.abs(J @ gp - Pi @ gn).max():.1e}   |Pi^2 - Pi| = {np.abs(Pi @ Pi - Pi).max():.1e}")

# ---------- P2.2  KL(softmax z || softmax z+dz) = 1/2 F + 1/6 T + O(|dz|^4) ----------
z = rng.normal(size=d); p = N(np.exp(z)); Fz = np.diag(p) - np.outer(p, p); E = np.eye(d) - p
Tz = np.einsum('k,ki,kj,kl->ijl', p, E, E, E)
for e_ in [1e-1, 1e-2]:
    dz = e_ * rng.normal(size=d); kl = KL(p, N(np.exp(z + dz)))
    q2 = 0.5 * dz @ Fz @ dz; q3 = np.einsum('ijl,i,j,l->', Tz, dz, dz, dz) / 6
    print(f"P2.2  eps={e_}: |KL-quad| = {abs(kl-q2):.1e}   |KL-quad-cub| = {abs(kl-q2-q3):.1e}")

# ---------- P2.3  atar con Fisher bloque-diagonal: 2 bloques (forma cerrada) y k bloques ----------
k = 4; spd = lambda: (lambda M_: M_ @ M_.T + np.eye(k))(rng.normal(size=(k, k)))
Aa, Bb = spd(), spd(); pv, qv = rng.normal(size=k), rng.normal(size=k)
u = np.linalg.solve(Aa + Bb, Aa @ pv + Bb @ qv)
cost = 0.5 * ((pv - u) @ Aa @ (pv - u) + (qv - u) @ Bb @ (qv - u))
closed = 0.5 * (pv - qv) @ Aa @ np.linalg.solve(Aa + Bb, Bb @ (pv - qv))
As = [spd() for _ in range(5)]; ps_ = [rng.normal(size=k) for _ in range(5)]
uk = np.linalg.solve(sum(As), sum(Ai @ pi for Ai, pi in zip(As, ps_)))
gradk = sum(Ai @ (uk - pi) for Ai, pi in zip(As, ps_))
print(f"P2.3  |costo - forma cerrada| = {abs(cost-closed):.1e}   |grad en u* (k=5)| = {np.abs(gradk).max():.1e}")

# ---------- P3.1  ley de multiplicación y de unidad: medias normalizadas (fallan) vs escort (cumplen) ----------
for a in [1.0, 0.0, 0.75, 0.5, -0.25, -1.0]:
    e_pm = e_es = e_unit = 0.0
    for _ in range(1000):
        x_, y_, r_ = (rng.dirichlet(np.ones(4)) for _ in range(3))
        e_pm = max(e_pm, np.abs(pmean([pmean([x_, y_], [.5, .5], a), r_], [.5, .5], a) - pmean([x_, y_, r_], [.25, .25, .5], a)).max())
        e_es = max(e_es, np.abs(escort([escort([x_, y_], [.5, .5], a), r_], [.5, .5], a) - escort([x_, y_, r_], [.25, .25, .5], a)).max())
        e_unit = max(e_unit, np.abs(escort([x_], [1.0], a) - x_).max())
    print(f"P3.1  a={a:5}: normalizada {e_pm:.1e}   escort {e_es:.1e}   unidad(escort) {e_unit:.1e}")
x_, y_ = rng.dirichlet(np.ones(4)), rng.dirichlet(np.ones(4))
print("P3.1  escort -> geometrica cuando a->0:",
      "  ".join(f"a={a:g}: {np.abs(escort([x_, y_], [.3, .7], a) - pmean([x_, y_], [.3, .7], 0)).max():.1e}" for a in [1e-2, 1e-3, 1e-4]))

# ---------- P3.2  (i) torre de dos niveles; (ii) dos rondas de message passing = una agregación sobre caminatas de 2 pasos ----------
def agg(ps, ws, kind, a):
    return {"pm": pmean, "es": escort}[kind](ps, ws, a)

Xs = rng.dirichlet(np.ones(4), 9); ws9 = rng.random(9); c1 = np.array([0, 0, 1, 1, 1, 2, 3, 3, 4]); h = np.array([0, 0, 1, 1, 1])
nn = 10; Adj = (rng.random((nn, nn)) < 0.3).astype(float); np.fill_diagonal(Adj, 1)   # vecindario cerrado (como messagepass)
X0 = rng.dirichlet(np.ones(4), nn); Mw = Adj / Adj.sum(1, keepdims=True); M2 = Mw @ Mw
for kind, a in [("pm", 1.0), ("pm", 0.0), ("pm", -0.25), ("pm", 0.75), ("es", -0.25), ("es", 0.75)]:
    fine = [agg(Xs[c1 == b], ws9[c1 == b], kind, a) for b in range(5)]; Wf = [ws9[c1 == b].sum() for b in range(5)]
    tower = [agg([fine[b] for b in range(5) if h[b] == e], [Wf[b] for b in range(5) if h[b] == e], kind, a) for e in range(2)]
    direct = [agg(Xs[h[c1] == e], ws9[h[c1] == e], kind, a) for e in range(2)]
    X1 = np.array([agg(X0[Adj[v] > 0], Mw[v][Adj[v] > 0], kind, a) for v in range(nn)])
    X2 = np.array([agg(X1[Adj[v] > 0], Mw[v][Adj[v] > 0], kind, a) for v in range(nn)])
    X2w = np.array([agg(X0[M2[v] > 0], M2[v][M2[v] > 0], kind, a) for v in range(nn)])
    print(f"P3.2  {'normalizada' if kind=='pm' else 'escort':11} a={a:5}: torre {max(np.abs(t_-d_).max() for t_, d_ in zip(tower, direct)):.1e}"
          f"   profundidad {np.abs(X2 - X2w).max():.1e}")

# ---------- P3.3  consulta -> fila es e-afín; fila -> salida es lineal (m-afín) ----------
WK, V = rng.normal(size=(6, 3)), rng.normal(size=(6, 2)); q1, q2 = rng.normal(size=3), rng.normal(size=3); t_ = 0.3
row = lambda q: N(np.exp(WK @ q))
print(f"P3.3  e-afín: {np.abs(row(t_*q1+(1-t_)*q2) - pmean([row(q1), row(q2)], [t_, 1-t_], 0)).max():.1e}   "
      f"m-afín: {np.abs(V.T @ (t_*row(q1)+(1-t_)*row(q2)) - (t_*V.T@row(q1)+(1-t_)*V.T@row(q2))).max():.1e}")

# ---------- P3.5  xi_e(mu) - xi_m(mu) = -1/2 sum_i w_i T(d_i,d_i,.)^# + O(|d|^3) ----------
p0 = rng.dirichlet(np.ones(5) * 3); wq = N(rng.random(4))
D0 = rng.normal(size=(4, 5)); D0 -= D0.mean(1, keepdims=True); D0 -= (wq[:, None] * D0).sum(0)   # tangentes, media ponderada 0
for s in [1e-1, 1e-2]:
    D_ = s * D0; P_ = p0 + D_
    gap = pmean(P_, wq, 0) - pmean(P_, wq, 1)
    Tsharp = sum(wi * (di ** 2 / p0 - p0 * np.sum(di ** 2 / p0)) for wi, di in zip(wq, D_))
    print(f"P3.5  spread={s}: |gap| = {np.abs(gap).max():.1e}   |gap + T#/2| = {np.abs(gap + 0.5 * Tsharp).max():.1e}")


# ---------- P4.1  partición equitativa + datos constantes por clase (con y sin aristas dentro de una clase) ----------
def rot(th):
    return np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])


def refl(th):
    return np.array([[np.cos(th), np.sin(th)], [np.sin(th), -np.cos(th)]])   # ortogonal simétrica (involución)


def sheaf_check(nG, edges, cls, Q, om, label):
    dd = 2; nC = max(cls) + 1
    L = np.zeros((nG * dd, nG * dd))
    for (u_, v_) in edges:
        kk = om[(cls[u_], cls[v_])]
        for (i, j) in [(u_, v_), (v_, u_)]:
            L[i*dd:(i+1)*dd, i*dd:(i+1)*dd] += kk * np.eye(dd); L[i*dd:(i+1)*dd, j*dd:(j+1)*dd] = -kk * Q[(cls[j], cls[i])]
    mcount = np.zeros((nC, nC))
    for (u_, v_) in edges:
        mcount[cls[v_], cls[u_]] += 1; mcount[cls[u_], cls[v_]] += 1
    nsz = np.bincount(cls); mcount = mcount / nsz[:, None]                      # m_{bb'} por nodo
    LB = np.zeros((nC * dd, nC * dd))
    for b in range(nC):
        for b2 in range(nC):
            if mcount[b, b2] > 0:
                LB[b*dd:(b+1)*dd, b*dd:(b+1)*dd] += mcount[b, b2] * om[(b, b2)] * np.eye(dd)
                LB[b*dd:(b+1)*dd, b2*dd:(b2+1)*dd] -= mcount[b, b2] * om[(b, b2)] * Q[(b2, b)]
    C = np.zeros((nG * dd, nC * dd))
    for v in range(nG):
        C[v*dd:(v+1)*dd, cls[v]*dd:(cls[v]+1)*dd] = np.eye(dd)
    print(f"P4.1  {label}: sim(Δ_G)={np.allclose(L, L.T)}  |Δ_G c* - c* Δ_B| = {np.abs(L@C - C@LB).max():.1e}   "
          f"|e^(-tΔ_G) c* - c* e^(-tΔ_B)| = {np.abs(expm(-.4*L)@C - C@expm(-.4*LB)).max():.1e}")


Q, om = {}, {}
for b in range(3):
    for b2 in range(b + 1, 3):
        R = rot(rng.random() * np.pi); Q[(b, b2)], Q[(b2, b)] = R, R.T; om[(b, b2)] = om[(b2, b)] = rng.random() + .5
sheaf_check(6, [(v, (v + 1) % 6) for v in range(6)], [v % 3 for v in range(6)], Q, om, "hexágono->triángulo")
Q2 = {(0, 0): refl(.7), (1, 1): refl(1.9)}; R = rot(1.1); Q2[(0, 1)], Q2[(1, 0)] = R, R.T
om2 = {(0, 0): .8, (1, 1): 1.3, (0, 1): 1.1, (1, 0): 1.1}
sheaf_check(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)], [0, 1, 0, 1], Q2, om2, "aristas intra-clase")

# ---------- P4.2  transportes de permutación: positividad, masa global y masa POR NODO ----------
n2, d2 = 5, 4; Kw = np.triu(rng.random((n2, n2)), 1); Kw = Kw + Kw.T; L2 = np.zeros((n2 * d2, n2 * d2))
for i in range(n2):
    L2[i*d2:(i+1)*d2, i*d2:(i+1)*d2] = Kw[i].sum() * np.eye(d2)
    for j in range(i + 1, n2):
        Pm = np.eye(d2)[rng.permutation(d2)]; L2[j*d2:(j+1)*d2, i*d2:(i+1)*d2] = -Kw[i, j] * Pm; L2[i*d2:(i+1)*d2, j*d2:(j+1)*d2] = -Kw[i, j] * Pm.T
Lsc = np.diag(Kw.sum(1)) - Kw; S = np.kron(np.eye(n2), np.ones((1, d2)))
s0 = np.concatenate([rng.dirichlet(np.ones(d2)) for _ in range(n2)])        # cada nodo, una distribución
pernode = max(np.abs(S @ expm(-t * L2) @ s0 - 1).max() for t in [0.3, 2.0, 10.0])
print(f"P4.2  min entrada e^(-tΔ): {expm(-0.7*L2).min():.1e}   |S e^(-tΔ) - e^(-tL) S| = {np.abs(S@expm(-.7*L2) - expm(-.7*Lsc)@S).max():.1e}   "
      f"max |1 - masa por nodo| = {pernode:.1e}")

# ---------- P3.4  ruido dirichlet: centroide insesgado (m) vs centroide apareado de Banerjee (t(x) = log x) ----------
from scipy.special import digamma
pD, sD = np.array([.5, .3, .2]), 0.3
Xd = rng.dirichlet(pD / sD ** 2, 200000)
ban_pop = N(np.exp(digamma(pD / sD ** 2)))
print(f"P3.4  dirichlet p={pD}, sigma={sD}:  m = {np.round(Xd.mean(0), 3)}   "
      f"Banerjee N(exp mean log x) = {np.round(N(np.exp(np.log(Xd).mean(0))), 3)}   límite N(exp psi(alpha)) = {np.round(ban_pop, 3)}")

# =====================================================================================================
# §10 Direcciones futuras: P5.1–P5.5
# =====================================================================================================
from scipy.optimize import minimize
sm = lambda z: N(np.exp(z - z.max()))

# ---------- P5.1  softmax es Lipschitz en Hellinger: d_H <= sqrt(KL) <= osc(delta)/(2 sqrt2) ----------
r1 = r2 = 0.0
for _ in range(20000):
    C = int(rng.integers(2, 30)); z = rng.normal(size=C) * rng.choice([0.3, 1, 3]); dl = rng.normal(size=C) * rng.choice([0.01, 0.3, 2])
    p, q = sm(z), sm(z + dl)
    r1 = max(r1, dH(p, q) ** 2 / KL(p, q)); r2 = max(r2, np.sqrt(KL(p, q)) / ((dl.max() - dl.min()) / (2 * np.sqrt(2))))
print(f"P5.1  max d_H^2/KL = {r1:.3f}   max sqrt(KL)/(osc/(2 sqrt2)) = {r2:.6f}  (ambos <= 1)")

# ---------- P5.2  costo métrico: cost(r) <= cost(r∘s) <= cost(r) + cost_{theta'*}(s)  (modelo softmax lineal) ----------
def best(target, R, starts=12):
    f = lambda t: dH(target, sm(A5 @ (R @ t))) ** 2
    res = [minimize(f, rng.normal(size=R.shape[1]) * 2, method="BFGS") for _ in range(starts)]
    b = min(res, key=lambda r_: r_.fun)
    return np.sqrt(max(b.fun, 0.0)), b.x
slack_max, slack_min, mono_min = -np.inf, np.inf, np.inf
for _ in range(25):
    A5 = rng.normal(size=(6, 5)); R = rng.normal(size=(5, 3)); S5 = rng.normal(size=(3, 2))
    p_th = sm(A5 @ (rng.normal(size=5) * 1.5))
    c_r, t_star = best(p_th, R)
    c_s, _ = best(sm(A5 @ (R @ t_star)), R @ S5)
    c_rs, _ = best(p_th, R @ S5)
    slack_max = max(slack_max, c_rs - c_r - c_s); slack_min = min(slack_min, c_rs - c_r - c_s); mono_min = min(mono_min, c_rs - c_r)
print(f"P5.2  max [cost(r∘s) - cost(r) - cost'(s)] = {slack_max:.1e} (<= 0)   min = {slack_min:.2f}   min [cost(r∘s) - cost(r)] = {mono_min:.1e} (>= 0)")

# ---------- P5.3  Fisher del símplex en p = w^2 es 4 x la métrica redonda de la esfera ----------
w5 = N(rng.random(7)) ** 0.5; w5 /= np.linalg.norm(w5); wd = rng.normal(size=7); wd -= (wd @ w5) * w5     # tangente a la esfera
u5 = 2 * w5 * wd
print(f"P5.3  |Fisher(u,u) - 4 |w'|^2| = {abs(np.sum(u5 ** 2 / w5 ** 2) - 4 * wd @ wd):.1e}")

# ---------- P5.4  softmax(sum mu_i g_i) = xi_e(sum mu_i delta_{softmax g_i}), y es homomorfismo desde el álgebra libre ----------
mu5 = N(rng.random(8)); G5 = rng.normal(size=(8, 10)) * 2
e1 = np.abs(sm(mu5 @ G5) - pmean([sm(g) for g in G5], mu5, 0)).max()
fx = lambda m_, Gs: sm(m_ @ Gs)                                     # f_x sobre D(Theta), con Theta = filas de G5
outer = N(rng.random(3)); inner = [N(rng.random(8) * (rng.random(8) < 0.6) + 1e-12) for _ in range(3)]
flat = sum(o * i_ for o, i_ in zip(outer, inner))                   # multiplicación de D (aplanar la mezcla anidada)
e2 = np.abs(fx(flat, G5) - pmean([fx(i_, G5) for i_ in inner], outer, 0)).max()
print(f"P5.4  identidad: {e1:.1e}   homomorfismo f(flatten M) = xi_e(D f (M)): {e2:.1e}")

# ---------- P5.5  mezcla de expertos p = K mu: la Fisher del modelo está dominada por la Fisher-Rao de mu (DPI) ----------
worst5 = 0.0
for _ in range(5000):
    k5, C5 = int(rng.integers(2, 9)), int(rng.integers(2, 12))
    Kx = rng.dirichlet(np.ones(C5) * rng.choice([0.2, 1, 5]), k5).T     # columnas = expertos (distribuciones sobre C5)
    m5 = rng.dirichlet(np.ones(k5)); v5 = rng.normal(size=k5); v5 -= v5.mean()
    worst5 = max(worst5, np.sum((Kx @ v5) ** 2 / (Kx @ m5)) / np.sum(v5 ** 2 / m5))
print(f"P5.5  max F_modelo(Kv,Kv) / F_mu(v,v) = {worst5:.3f}  (<= 1)")

# ---------- P3.6  agregadores coherentes como recurrencias: escort = scan lineal en la carta; centroid_power = lineal con ganancia escalar ----------
d6, T6 = 6, 40
xs6 = [N(rng.random(d6) + 0.05) for _ in range(T6)]
g6 = rng.uniform(0.05, 0.6, T6); g6[0] = 1.0
wflat = np.array([g6[s] * np.prod(1 - g6[s + 1:]) for s in range(T6)])          # pesos aplanados
for a6 in [0.75, -0.25]:
    he, hp = xs6[0], xs6[0]
    for t in range(1, T6):
        he = escort([he, xs6[t]], np.array([1 - g6[t], g6[t]]), a6)
        hp = pmean([hp, xs6[t]], np.array([1 - g6[t], g6[t]]), a6)
    s6 = N(xs6[0] ** a6)                                                          # (i) scan lineal en la carta eps_a
    for t in range(1, T6): s6 = (1 - g6[t]) * s6 + g6[t] * N(xs6[t] ** a6)
    u6 = xs6[0] ** a6                                                             # (ii) forma u con ganancia = norma
    for t in range(1, T6): u6 = (1 - g6[t]) * u6 + g6[t] * ((u6 ** (1 / a6)).sum() ** a6) * xs6[t] ** a6
    print(f"P3.6  a={a6:5}: escort rec-aplanada {np.abs(he - escort(xs6, wflat, a6)).max():.1e}   escort rec-scan carta {np.abs(he - N(s6 ** (1 / a6))).max():.1e}"
          f"   pot rec-aplanada {np.abs(hp - pmean(xs6, wflat, a6)).max():.1e}   pot rec-forma u {np.abs(hp - N(u6 ** (1 / a6))).max():.1e}")
