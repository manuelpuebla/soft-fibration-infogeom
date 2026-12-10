import sys, json
p=sys.argv[1]; d=json.load(open(p))
for path in sys.argv[2:]:
    o=d
    for k in path.split('/'):
        o = o[int(k)] if isinstance(o,list) else o[k]
    s=json.dumps(o, indent=1, ensure_ascii=False)
    print('=====',path); print(s[:6000])
