import sys,re
def split_top(s, sep=' ∧ '):
    out=[];depth=0;cur='';i=0
    while i<len(s):
        if s.startswith(sep,i) and depth==0: out.append(cur);cur='';i+=len(sep);continue
        c=s[i]
        if c in '([{⟨':depth+=1
        elif c in ')]}⟩':depth-=1
        cur+=c;i+=1
    out.append(cur);return out
for path in sys.argv[1:]:
    print('==',path.split('src/')[-1])
    for l in open(path,encoding='utf-8'):
        m=re.match(r'def (Valid\w+) \(p : O0\)(?: \(x : \w+\))? : Prop := (.*)$',l.strip())
        if not m: continue
        conj=split_top(m.group(2))
        eq=sum(1 for c in conj if re.search(r'\) = \(|^\(x\.c\d+ = |^\(p\.c\d+ = ',c) and '≥' not in c and '≤' not in c)
        strict=[c for c in conj if '>' in c and not re.match(r'^\((x|p)\.c\d+ > \(0 : ℝ\)\)$',c) and not re.match(r'^\((x|p)\.c\d+ ≥',c)]
        print(f'  {m.group(1):16s} conjuncts={len(conj):3d} equalities≈{eq:3d}')
