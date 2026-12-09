"""Chequeo de la version KL de B5: KL(p_z||p_zh) >= e^{-2B}/(2C) ||P(z-zh)||^2 si |z|,|zh|<=B."""
import numpy as np
g = np.random.default_rng(0); worst = np.inf
for _ in range(200000):
    C = g.integers(2, 30); B = g.uniform(0.01, 5)
    z = g.uniform(-B, B, C); zh = g.uniform(-B, B, C)
    p = np.exp(z - z.max()); p /= p.sum(); q = np.exp(zh - zh.max()); q /= q.sum()
    kl = np.sum(p * np.log(p / q)); d = (z - zh) - (z - zh).mean()
    lb = np.exp(-2 * B) / (2 * C) * (d @ d)
    worst = min(worst, kl / lb)
print('min KL/cota sobre 200000 casos (debe ser >= 1):', worst)
