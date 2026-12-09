"""c3: el test de indescomponibilidad de p1 (E2) sobre R, con un solo elemento aleatorio del conmutante
y agrupando autovalores en orbitas {l, conj(l)}, NO es sano cuando el conmutante tiene un cociente M_2(R):
V = W (+) W con W absolutamente irreducible (p.ej. la misma ley duplicada: diag(A, A)).
Un elemento generico de M_2(R) tiene autovalores complejos conjugados con prob. 1 - 1/sqrt(2) ~ 0.293
(entradas gaussianas), y entonces el test dice 'INDESCOMPONIBLE'.
"""
import importlib.util
import numpy as np
P = '/private/tmp/claude-501/s/407049703035/scratchpad/monoides/p1/e2_indecomp.py'
spec = importlib.util.spec_from_file_location('e2', P); e2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e2)

rng = np.random.default_rng(0)
d, m, trials, reps = 4, 12, 5, 400
for label, conj in [("diag(A_i, A_i), DeltaNet d=4 duplicada", False), ("Q diag(A_i, A_i) Q^-1", True)]:
    res = {"INDESCOMPONIBLE": 0, "DESCOMPONIBLE": 0}
    dims = set()
    for t in range(trials):
        gens = []
        Q = e2.conj_Q(2*d); Qi = np.linalg.inv(Q)
        for _ in range(m):
            A = e2.deltanet(d)
            B = np.zeros((2*d, 2*d)); B[:d, :d] = A; B[d:, d:] = A
            gens.append(Q @ B @ Qi if conj else B)
        dim, basis, s, gap = e2.commutant(gens)
        dims.add(dim)
        for _ in range(reps):          # el azar que importa es el elemento X del conmutante
            v, det = e2.idempotent_test(gens, basis, field="R")
            res[v.split()[0]] += 1
    print(f"{label}: dim conmutante={sorted(dims)} (esperado 4 = dim M_2(R)) | veredictos sobre {trials*reps}: {res} | fraccion 'INDESCOMPONIBLE' (falso) = {res['INDESCOMPONIBLE']/(trials*reps):.3f}")
# probabilidad teorica para 2x2 gaussiana
X = rng.standard_normal((200000, 2, 2)); tr = X[:, 0, 0] + X[:, 1, 1]; dt = X[:, 0, 0]*X[:, 1, 1] - X[:, 0, 1]*X[:, 1, 0]
print(f"P(autovalores complejos) en 2x2 gaussiana (MC) = {np.mean(tr**2 - 4*dt < 0):.3f}; 1 - 1/sqrt(2) = {1-1/np.sqrt(2):.3f}")
print("Arreglo: sobre R, declarar 'indescomponible' solo si C/rad(C) es un cuerpo (R, C o H): p.ej. chequear que")
print("todo elemento no nilpotente de C sea invertible en varias muestras, o calcular dim C - dim rad C en {1,2,4}")
print("y que C/rad C sea de division (el minimo polinomio de un elemento generico es irreducible de grado <= 2).")
