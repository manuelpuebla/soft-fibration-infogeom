import sys, re
from collections import Counter
def cls(name):
    for pre,c in [('units_','dimensiones (vectores de exponentes constantes)'),('identity_O','identidad de objeto (:= hx)'),
                  ('left_identity','identidad izq/der (rfl)'),('right_identity','identidad izq/der (rfl)'),
                  ('composition_associative','asociatividad (rfl)'),('nonempty_O','no vacuidad (testigo + encadenado)'),
                  ('defined_map','definición (denominadores ≠ 0)'),('defined_reference','definición (denominadores ≠ 0)'),
                  ('preserves_map','preservación de dominio'),('candidate_equals_reference','composición = referencia'),
                  ('repair_','lemas auxiliares del agente reparador')]:
        if name.startswith(pre): return c
    return 'otros'
for path in sys.argv[1:]:
    lines=open(path,encoding='utf-8').read().splitlines()
    c=Counter(); true_stmt=0; trivial_lit=0
    for i,l in enumerate(lines):
        m=re.match(r'^(?:private )?theorem ([\w\'.]+)',l)
        if not m: continue
        c[cls(m.group(1))]+=1
        if re.search(r'\)\s*:\s*True\s*:=',l): true_stmt+=1
    print('==',path.split('src/')[-1], 'total', sum(c.values()), '| statement True:', true_stmt)
    for k,v in c.most_common(): print(f'   {v:4d}  {k}')
