import sys, re
# For each 'theorem units_N : LHS = RHS := by' check whether LHS == RHS textually (top-level '=')
def split_top_eq(s):
    depth=0
    i=0
    while i < len(s):
        c=s[i]
        if c in '([{⟨': depth+=1
        elif c in ')]}⟩': depth-=1
        elif c=='=' and depth==0 and s[i-1] not in '<>≠:!' and (i+1>=len(s) or s[i+1] != '>'):
            return s[:i].strip(), s[i+1:].strip()
        i+=1
    return None
for path in sys.argv[1:]:
    txt=open(path,encoding='utf-8').read().splitlines()
    tot=refl=0; nonrefl=[]
    for ln,line in enumerate(txt,1):
        m=re.match(r'theorem (units_\w+|\w+) : (.*) := by\s*$', line)
        if not m or not m.group(1).startswith('units'): continue
        tot+=1
        sp=split_top_eq(m.group(2))
        if sp and sp[0]==sp[1]: refl+=1
        else: nonrefl.append((ln, line[:200]))
    print(path, 'units theorems:',tot,'syntactically X = X:',refl)
    for x in nonrefl[:8]: print('   NON-REFL', x)
