from evs import *;from pop import *;import gzip,json
N=B+'new25/';P=pd.read_pickle(B+'P.pkl')
allow=set(json.load(open(B+'mal_destroylist/allow/allowlist.json')))
strong=P[(P.s!='tweetfeed')&~P.dom.isin(allow)];ho=strong.u.map(lambda u:u.split('/')[0].split('?')[0])
listed=set(strong.dom[(strong.u==strong.dom)]);sub=strong.assign(h=ho).groupby('dom').h.nunique();drop=listed|set(sub.index[sub>=3])
d=json.load(gzip.open('/home/claude/new/backend/popular_sites.json.gz','rt'));rm=[x for x in d['domains'] if x in drop];print('no longer trusted',len(rm),rm[:60])
for k in d: d[k]=[x for x in d[k] if x not in drop]
open(N+'backend/popular_sites.json.gz','wb').write(gzip.compress(json.dumps(d,separators=(',',':')).encode(),9,mtime=0))
L=poplist(False);L={x for x in L if x.isascii() and '.' in x and ':' not in x}
def fnv(s):
    h=2166136261
    for b in s.encode(): h=((h^b)*16777619)&0xffffffff
    return h
a=np.unique(np.array([fnv(x) for x in L],np.uint32));g=np.diff(a.astype(np.int64),prepend=0)
out=bytearray()
for v in g.tolist():
    while v>127: out.append(v&127|128);v>>=7
    out.append(v)
open(N+'backend/known_sites.bin.gz','wb').write(gzip.compress(bytes(out),9,mtime=0));print('known sites',len(L),len(a),os.path.getsize(N+'backend/known_sites.bin.gz')/1e6,'MB')
