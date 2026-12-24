import sys;sys.path.insert(0,'/home/claude/d5/new25/backend');import server as s,pandas as pd,numpy as np,pickle
from malurl_trust import *
B='/home/claude/d5/'
new=(s.trusted,s.known);old=(TrustList('/tmp/pops_250.gz'),KnownSites('/home/claude/chk/backend/known_sites.bin.gz'));v24=TrustList('/home/claude/new/backend/popular_sites.json.gz')
from malurl_model import MalURLModel;m24=MalURLModel.load('/home/claude/new/backend/malurl_model.joblib')
G=pd.read_pickle(B+'G.pkl');sp=pickle.load(open(B+'sp.pkl','rb'));P=pd.read_pickle(B+'P.pkl')
def ev(n,u):
    p=s.model.booster.predict_proba(s.model.features(u))[:,0];f=lambda T:100*np.mean([x<(.05 if a in T[1] else .4) and not T[0].is_trusted(a) for a,x in zip(u,p)])
    q=m24.booster.predict_proba(m24.features(u))[:,0];o=100*np.mean([x<.4 and not v24.is_trusted(a) for a,x in zip(u,q)])
    print(f'{n:45s} n={len(u):6d}  2.4.0 {o:5.1f}  2.5.0 {f(old):5.1f}  2.5.1 {f(new):5.1f}')
g=G[G.dom.map(sp)=='test'];ev('safe links as they occur (no per-site cap)',g.sample(40000,random_state=9).u.tolist())
h=pd.read_pickle(B+'plat.pkl').index;x=G[G.u.map(lambda u:u.split('/')[0].split('?')[0]).isin(h)];x=x.groupby('dom').head(10**9);x=pd.concat([y.sample(min(len(y),400),random_state=2) for _,y in x.groupby('dom')]);ev('safe links on big platforms',x.u.tolist())
b=P[P.dom.isin(set(x.dom))&P.u.str.contains('/')&(P.u!=P.dom)];b=b.groupby('dom').head(200);ev('BAD pages on big platforms (caught)',b.u.tolist())
S,o=pickle.load(open(B+'S_test.pkl','rb'))
for k,u in S.items(): ev(k,u)
