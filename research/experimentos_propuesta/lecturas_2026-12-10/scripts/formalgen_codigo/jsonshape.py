import sys, json
def shape(o, d=0, maxd=3, key=''):
    pad='  '*d
    if isinstance(o, dict):
        print(f"{pad}{key}{{dict {len(o)}}}: {list(o)[:25]}")
        if d<maxd:
            for k,v in list(o.items())[:30]:
                if isinstance(v,(dict,list)): shape(v,d+1,maxd,k+' ')
    elif isinstance(o, list):
        print(f"{pad}{key}[list {len(o)}] first={type(o[0]).__name__ if o else None}")
        if o and isinstance(o[0],(dict,list)) and d<maxd: shape(o[0],d+1,maxd,'[0] ')
for p in sys.argv[2:]:
    print('=====',p); shape(json.load(open(p)), maxd=int(sys.argv[1]))
