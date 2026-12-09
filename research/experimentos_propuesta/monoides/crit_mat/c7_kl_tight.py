"""c7: la cota KL de p3 (B5): KL(p_z||p_zh) >= e^{-2B}/(2C) ||P(z-zh)||^2 con |z|,|zh| <= B.
¿Es casi justa en el peor caso para todo B, o solo con B chico? Caso adversario: z = (-B, B, ..., B),
zh = z + eps*(e_1 - 1/C), eps chico (zh puede salir apenas de la bola; se recorta)."""
import numpy as np
def kl(z, zh):
    p = np.exp(z - z.max()); p /= p.sum(); q = np.exp(zh - zh.max()); q /= q.sum(); return np.sum(p*np.log(p/q))
for B in [0.5, 2.0, 5.0, 10.0]:
    for C in [3, 20, 1000]:
        z = np.full(C, B); z[0] = -B
        y = np.eye(C)[0]                               # sube la coordenada chica: zh queda en la bola
        eps = 1e-3
        zh = z + eps*y
        assert np.abs(zh).max() <= B + 1e-12
        d = (z - zh) - (z - zh).mean()
        lb = np.exp(-2*B)/(2*C)*(d @ d)
        print(f"B={B:5.1f} C={C:5d}: KL/cota = {kl(z, zh)/lb:.4f}")
