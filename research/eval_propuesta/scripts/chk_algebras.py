# Chequeos para r2_marco_adv: recurrencias de mezcla con medias escort / de potencia normalizada.
import numpy as np
rng = np.random.default_rng(0)
N = lambda q: q / q.sum()
def esc(a, ps, ws):   # media escort (algebra de D)
    return N(sum(w * N(p**a) for p, w in zip(ps, ws))**(1/a))
def pot(a, ps, ws):   # media de potencia normalizada (centroid_power)
    return N(sum(w * p**a for p, w in zip(ps, ws))**(1/a))
d, T = 6, 40
xs = [N(rng.random(d) + 0.05) for _ in range(T)]
gam = rng.uniform(0.05, 0.6, T); gam[0] = 1.0
# pesos aplanados w_{T,s} = gamma_s * prod_{r>s} (1-gamma_r)
w = np.array([gam[s] * np.prod(1 - gam[s+1:]) for s in range(T)])
print("suma pesos aplanados:", w.sum())
for a in [0.75, 0.5, -0.25, -1.0]:
    he = xs[0]; hp = xs[0]
    for t in range(1, T):
        he = esc(a, [he, xs[t]], [1-gam[t], gam[t]])
        hp = pot(a, [hp, xs[t]], [1-gam[t], gam[t]])
    flat_e = esc(a, xs, w); flat_p = pot(a, xs, w)
    # escort = scan lineal en la carta eps_a(p)=N(p^a), con lectura eps_a^{-1}
    s = N(xs[0]**a)
    for t in range(1, T): s = (1-gam[t])*s + gam[t]*N(xs[t]**a)
    lin_e = N(s**(1/a))
    # forma equivalente de pot: u_t = (1-g) u_{t-1} + g * ||u_{t-1}||_{1/a} * x_t^a ; h = N(u^{1/a})
    u = xs[0]**a
    for t in range(1, T):
        norm = (u**(1/a)).sum()**a
        u = (1-gam[t])*u + gam[t]*norm*xs[t]**a
    alt_p = N(u**(1/a))
    print(f"a={a:5}: |esc rec - esc aplanada|={np.abs(he-flat_e).max():.1e}  |esc rec - scan en carta|={np.abs(he-lin_e).max():.1e}"
          f"  |pot rec - pot aplanada|={np.abs(hp-flat_p).max():.1e}  |pot rec - forma u (ganancia=norma)|={np.abs(hp-alt_p).max():.1e}")
# autovalores de la transicion en la carta: 1-gamma en [0,1] => clase sin paridad (Grazzi et al.)
print("autovalores de transicion en la carta: min", (1-gam[1:]).min(), "max", (1-gam[1:]).max())
