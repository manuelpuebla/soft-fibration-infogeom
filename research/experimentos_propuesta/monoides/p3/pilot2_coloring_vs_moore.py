"""Piloto 2: balanced coloring (Velarde/Kamei-Cock, in-vecinos, conteos) sobre el grafo
de transiciones INVERTIDO con coloreo inicial = salida, contra minimizacion de Moore y
de Hopcroft propias, en DFAs aleatorios. Ademas:
  (b) coloreo inicial = grado de entrada (Alg. 1 de Velarde literal) -> colapsa a 1 clase
  (c) grafo SIN invertir (in-vecinos = predecesores) -> no da Nerode
  (d) estados inalcanzables: base minima != DFA minimo; monoide de la base != sintactico
  (e) NFA: el coloreo da una bisimulacion con conteos, mas fina que equivalencia de lenguajes
"""
import itertools, random, sys
from collections import defaultdict, deque

# ---------- balanced coloring generico (1-WL dirigido, in-vecinos, arcos coloreados) ----
def balanced_coloring(n, arcs, init):
    """arcs: lista (src, tgt, label). Refina init hasta la particion equitativa mas gruesa
    sobre in-vecinos: cada nodo de una clase recibe el mismo NUMERO de arcos de cada
    etiqueta desde cada clase."""
    inn = defaultdict(list)
    for s, t, l in arcs:
        inn[t].append((s, l))
    col = list(init)
    # normalizar
    def canon(c):
        m = {}
        return [m.setdefault(x, len(m)) for x in c]
    col = canon(col)
    while True:
        sig = []
        for v in range(n):
            ms = tuple(sorted((l, col[s]) for s, l in inn[v]))
            sig.append((col[v], ms))
        new = canon(sig)
        if len(set(new)) == len(set(col)):
            return new
        col = new

def same_partition(a, b):
    return len(set(a)) == len(set(zip(a, b))) == len(set(b))

# ---------- Moore y Hopcroft propios ----------
def moore(n, k, delta, F):
    col = [1 if q in F else 0 for q in range(n)]
    while True:
        sig = [(col[q],) + tuple(col[delta[q][a]] for a in range(k)) for q in range(n)]
        m = {}
        new = [m.setdefault(s, len(m)) for s in sig]
        if len(set(new)) == len(set(col)):
            return new
        col = new

def hopcroft(n, k, delta, F):
    inv = [[[] for _ in range(n)] for _ in range(k)]
    for q in range(n):
        for a in range(k):
            inv[a][delta[q][a]].append(q)
    Fs = frozenset(F); NF = frozenset(range(n)) - Fs
    P = [b for b in (Fs, NF) if b]
    W = deque([min(P, key=len)]) if len(P) == 2 else deque(P)
    while W:
        A = W.popleft()
        for a in range(k):
            X = set()
            for q in A:
                X.update(inv[a][q])
            newP = []
            for Y in P:
                i = Y & X; d = Y - X
                if i and d:
                    newP += [i, d]
                    if Y in W:
                        W.remove(Y); W.append(i); W.append(d)
                    else:
                        W.append(i if len(i) <= len(d) else d)
                else:
                    newP.append(Y)
            P = newP
    col = [0] * n
    for i, b in enumerate(P):
        for q in b:
            col[q] = i
    return col

def reachable(n, k, delta, q0):
    seen = {q0}; st = [q0]
    while st:
        q = st.pop()
        for a in range(k):
            r = delta[q][a]
            if r not in seen:
                seen.add(r); st.append(r)
    return seen

def transition_monoid(states, k, step):
    """step(q,a)->q sobre la lista 'states'. Devuelve conjunto de transformaciones (tuplas)."""
    idx = {s: i for i, s in enumerate(states)}
    gens = [tuple(idx[step(s, a)] for s in states) for a in range(k)]
    ident = tuple(range(len(states)))
    M = {ident}; fr = [ident]
    while fr:
        nf = []
        for f in fr:
            for g in gens:
                h = tuple(g[f[i]] for i in range(len(f)))  # primero f, despues g
                if h not in M:
                    M.add(h); nf.append(h)
        fr = nf
        if len(M) > 200000:
            return None
    return M

def syntactic_size(n, k, delta, q0, F):
    """|Synt(L)| como cociente de M(A) por la congruencia sintactica (independiente de
    cualquier minimizacion): f~g sii para todo x,y en M(A): q0.x f y in F <-> q0.x g y in F."""
    M = transition_monoid(list(range(n)), k, lambda q, a: delta[q][a])
    if M is None:
        return None, None
    M = list(M)
    # estados alcanzables como q0.x ; contextos de la derecha como funciones y
    R = sorted(reachable(n, k, delta, q0))
    # f ~ g sii para todo p in R, para todo y: (y o f)(p) in F <-> (y o g)(p) in F
    # equivalente: para todo p in R: f(p) y g(p) son Nerode-equivalentes (sobre todos los y)
    ner = moore(n, k, delta, F)
    keyset = set()
    for f in M:
        keyset.add(tuple(ner[f[p]] for p in R))
    return len(keyset), len(M)

def run_dfa_trials(trials=2000, seed=0):
    rng = random.Random(seed)
    stats = defaultdict(int)
    examples = {}
    for t in range(trials):
        n = rng.randint(2, 30); k = rng.randint(1, 3)
        delta = [[rng.randrange(n) for _ in range(k)] for _ in range(n)]
        F = {q for q in range(n) if rng.random() < 0.5}
        q0 = 0
        mo = moore(n, k, delta, F); ho = hopcroft(n, k, delta, F)
        stats['moore==hopcroft'] += same_partition(mo, ho)
        # (a) grafo invertido: arco q->delta(q,a) se invierte a delta(q,a)->q
        rev = [(delta[q][a], q, a) for q in range(n) for a in range(k)]
        init_out = [1 if q in F else 0 for q in range(n)]
        bc_rev = balanced_coloring(n, rev, init_out)
        stats['(a) BC(G^op, salida) == Moore'] += same_partition(bc_rev, mo)
        # (b) Alg.1 literal: coloreo inicial = grado de entrada (en G^op es k para todos)
        indeg = [sum(1 for (s, tt, l) in rev if tt == v) for v in range(n)]
        bc_lit = balanced_coloring(n, rev, indeg)
        stats['(b) BC(G^op, grado) tiene 1 clase'] += (len(set(bc_lit)) == 1)
        # (c) sin invertir
        fwd = [(q, delta[q][a], a) for q in range(n) for a in range(k)]
        bc_fwd = balanced_coloring(n, fwd, init_out)
        eq = same_partition(bc_fwd, mo)
        stats['(c) BC(G, salida) == Moore'] += eq
        if not eq and 'c' not in examples and n <= 6:
            examples['c'] = (n, k, delta, F, bc_fwd, mo)
        # base del coloreo es DFA (un arco a saliente por clase): chequeo de consistencia
        ok = True
        rep = {}
        for q in range(n):
            for a in range(k):
                key = (bc_rev[q], a)
                if key in rep and rep[key] != bc_rev[delta[q][a]]:
                    ok = False
                rep[key] = bc_rev[delta[q][a]]
        stats['base de BC(G^op) es determinista'] += ok
        # (d) inalcanzables
        R = reachable(n, k, delta, q0)
        n_min = len({bc_rev[q] for q in R})       # DFA minimo = alcanzables / Nerode
        n_base = len(set(bc_rev))                  # base minima de la fibracion
        stats['tiene inalcanzables'] += (len(R) < n)
        stats['base > DFA minimo'] += (n_base > n_min)
        stats['trials'] += 1
    return stats, examples

def monoid_trials(trials=300, seed=1):
    rng = random.Random(seed)
    out = defaultdict(int); maxsz = 0; ex = None
    for t in range(trials):
        n = rng.randint(2, 7); k = 2
        delta = [[rng.randrange(n) for _ in range(k)] for _ in range(n)]
        F = {q for q in range(n) if rng.random() < 0.5}
        q0 = 0
        rev = [(delta[q][a], q, a) for q in range(n) for a in range(k)]
        bc = balanced_coloring(n, rev, [1 if q in F else 0 for q in range(n)])
        R = sorted(reachable(n, k, delta, q0))
        # DFA minimo: clases de alcanzables
        cls_R = sorted({bc[q] for q in R})
        rep = {}
        for q in range(n):
            rep.setdefault(bc[q], q)
        stepB = lambda c, a: bc[delta[rep[c]][a]]
        M_min = transition_monoid(cls_R, k, stepB)
        M_base = transition_monoid(sorted(set(bc)), k, stepB)
        syn, mA = syntactic_size(n, k, delta, q0, F)
        if M_min is None or syn is None:
            continue
        out['trials'] += 1
        out['|M(min DFA)| == |Synt(L)|'] += (len(M_min) == syn)
        out['|M(base)| > |Synt(L)|'] += (len(M_base) > syn)
        out['|M(A)| > |Synt(L)|'] += (mA > syn)
        maxsz = max(maxsz, mA)
        if len(M_base) > syn and ex is None:
            ex = (n, delta, F, len(M_base), syn, len(cls_R), len(set(bc)))
    return out, maxsz, ex

# ---------- NFA ----------
def nfa_trials(trials=500, seed=2):
    rng = random.Random(seed)
    out = defaultdict(int)
    for t in range(trials):
        n = rng.randint(2, 7); k = 2
        trans = [[set(q2 for q2 in range(n) if rng.random() < 0.3) for a in range(k)] for q in range(n)]
        F = {q for q in range(n) if rng.random() < 0.5}
        rev = [(r, q, a) for q in range(n) for a in range(k) for r in trans[q][a]]
        bc = balanced_coloring(n, rev, [1 if q in F else 0 for q in range(n)])
        # bisimulacion booleana (existencia, no conteos)
        col = [1 if q in F else 0 for q in range(n)]
        while True:
            sig = [(col[q],) + tuple(frozenset(col[r] for r in trans[q][a]) for a in range(k)) for q in range(n)]
            m = {}; new = [m.setdefault(s, len(m)) for s in sig]
            if len(set(new)) == len(set(col)): break
            col = new
        boolbis = col
        # equivalencia de lenguajes por determinizacion (pares de subconjuntos)
        def lang_eq(p, q):
            seen = set(); st = [(frozenset([p]), frozenset([q]))]
            while st:
                X, Y = st.pop()
                if (X, Y) in seen: continue
                seen.add((X, Y))
                if bool(X & F) != bool(Y & F): return False
                for a in range(k):
                    X2 = frozenset(r for x in X for r in trans[x][a])
                    Y2 = frozenset(r for y in Y for r in trans[y][a])
                    st.append((X2, Y2))
            return True
        lang = [[lang_eq(p, q) for q in range(n)] for p in range(n)]
        for p in range(n):
            for q in range(p + 1, n):
                out['pares'] += 1
                bcq = bc[p] == bc[q]; bbq = boolbis[p] == boolbis[q]; lq = lang[p][q]
                out['BC iguala y lenguaje distinto (debe ser 0)'] += (bcq and not lq)
                out['BC separa pero lenguaje igual'] += ((not bcq) and lq)
                out['bisim booleana separa pero lenguaje igual'] += ((not bbq) and lq)
                out['BC separa pero bisim booleana iguala'] += ((not bcq) and bbq)
                out['lenguaje igual'] += lq
    return out

if __name__ == '__main__':
    s, ex = run_dfa_trials()
    print('== DFAs aleatorios (n en [2,30], |A| en [1,3]) ==')
    for kk, v in s.items():
        print(f'  {kk}: {v}/{s["trials"]}' if kk != 'trials' else f'  trials: {v}')
    if 'c' in ex:
        n, k, delta, F, bf, mo = ex['c']
        print('  ejemplo (c): n=%d k=%d delta=%s F=%s BC(G)=%s Moore=%s' % (n, k, delta, sorted(F), bf, mo))
    out, maxsz, exm = monoid_trials()
    print('== Monoides (n<=7, |A|=2) ==')
    for kk, v in out.items():
        print(f'  {kk}: {v}/{out["trials"]}' if kk != 'trials' else f'  trials: {v}')
    print('  |M(A)| maximo visto:', maxsz)
    if exm:
        print('  ejemplo: n=%d delta=%s F=%s |M(base)|=%d |Synt|=%d estados(minDFA)=%d estados(base)=%d' % exm)
    o = nfa_trials()
    print('== NFAs aleatorios (n<=7, |A|=2, p(arco)=0.3) ==')
    for kk, v in o.items():
        print(f'  {kk}: {v}')
