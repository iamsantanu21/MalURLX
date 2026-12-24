import sys;sys.path.insert(0,'/home/claude/v3');sys.path.insert(0,'/home/claude/new/backend');import pandas as pd,numpy as np,pickle,joblib,os
from malurl_model import *;from malurl_trust import TrustList
B='/home/claude/d5/';CUT='2026-12-10'
def sets(split):
    P=pd.read_pickle(B+'P.pkl');G=pd.read_pickle(B+'G.pkl');sp=pickle.load(open(B+'sp.pkl','rb'));T0=pd.read_pickle('/home/claude/jr/T.pkl');kn=set(T0.dom);cx=pd.read_pickle(B+'cx.pkl');A=pd.read_pickle('/home/claude/jr/A.pkl');D0=pd.read_pickle('/home/claude/v3/ds.pkl')
    P['dfirst']=P.dom.map(P.groupby('dom').day.min());bad=set(P.dom);rk=cx.groupby('dom')['rank'].min()
    q=P[(P.dom.map(sp)==split)&~P.dom.isin(kn)&(P.dfirst<CUT)&(P.day>='2025-06-01')].sample(frac=1,random_state=5);c3=lambda d,n=4000:(lambda e:e.sample(min(n,len(e)),random_state=1).u.tolist())(d.groupby('dom').head(3))
    S={}
    if split=='test':
        n=P[P.dfirst>=CUT];nn=n[~n.dom.isin(kn)]
        S['NEW 10-23 Dec openphish']=c3(nn[nn.s=='openphish']);S['NEW 10-23 Dec tweetfeed']=c3(nn[(nn.s=='tweetfeed')&(nn.y==3)]);S['NEW 10-23 Dec malware']=c3(nn[(nn.y==2)]);S['NEW 10-23 Dec criminalip']=c3(nn[nn.s=='criminalip'])
    for s in ('openphish','jpcert','tweetfeed','destroylist'): S['unseen '+s]=c3(q[(q.s==s)&(q.y==3)])
    S['unseen malware links']=c3(q[q.y==2])
    g=G[(G.dom.map(sp)==split)].sample(frac=1,random_state=5);g['r']=g.dom.map(rk).fillna(9e9);ds=set(P.dom)
    f=g.u.str.contains(r'\.(?:zip|exe|dmg|msi|apk|tar|7z|jar|bin|pkg|deb|gz)(?:$|\?)',case=False)
    S['safe: downloads']=c3(g[f]);g=g[~f]
    S['safe: links, top-100k sites']=c3(g[g.r<=100000],8000);S['safe: links, 100k-1M sites']=c3(g[(g.r>100000)&(g.r<9e8)],8000);S['safe: links, other sites']=c3(g[g.r>9e8],8000)
    a=A[A.split==split];a=a[~a.dom.isin(ds)];S['safe: journals/universities']=c3(a.sample(frac=1,random_state=5),8000)
    c=cx[(cx.dom.map(sp)==split)&~cx.dom.isin(ds)];S['safe: home pages 100k-1M']=c[c['rank']>100000].sample(8000,random_state=1).u.tolist()
    o=D0['t' if split=='test' else 'v']['old'];return S,o
class M2:
    def __init__(s,m,b,th): s.m,s.b,s.th=m,b,th
if __name__=='__main__':
    split=sys.argv[1];S,o=sets(split);pickle.dump((S,o),open(B+f'S_{split}.pkl','wb'));print({k:len(v) for k,v in S.items()})
