import sys;sys.path.insert(0,'/home/claude/v3');import pandas as pd,numpy as np,pickle
B='/home/claude/d5/';P=pd.read_pickle(B+'P.pkl');G=pd.read_pickle(B+'G.pkl');sp=pickle.load(open(B+'sp.pkl','rb'));T0=pd.read_pickle('/home/claude/jr/T.pkl');cx=pd.read_pickle(B+'cx.pkl')
CUT='2026-12-10'
P['split']=P.dom.map(sp);P['dfirst']=P.dom.map(P.groupby('dom').day.min())
q=P[(P.split=='train')&(P.dfirst<CUT)&(P.day<CUT)].sample(frac=1,random_state=1).sort_values('day',ascending=False,kind='stable')
def cap(d,k,n=None):
    d=d.groupby('dom').head(k);return d.sample(min(n,len(d)),random_state=2) if n else d
ci=q[q.s=='criminalip'];ci=ci[~ci.u.str.contains('facebook')|(ci.u.map(hash)%6==0)]
rec=q[(q.s=='openphish')]
M=pd.concat([cap(rec[rec.day>='2026-04-01'],10),cap(rec[rec.day<'2026-04-01'],6,60000),cap(q[q.s=='phishdb'],6,25000),cap(q[(q.s=='jpcert')&(q.day>='2025-01-01')],6,55000),cap(q[(q.s=='tweetfeed')&(q.y==3)],8,60000),cap(q[(q.s=='tweetfeed')&(q.y==2)],10),cap(ci,5,18000),cap(q[q.s=='destroylist'],1,45000)])
o=T0[T0.s=='old'];ho={d for d,s in sp.items() if s!='train'}|set(P.dom[P.dfirst>=CUT])
o=pd.concat([o[o.y==0].sample(80000,random_state=1),o[o.y==1].sample(45000,random_state=1),o[o.y==2],o[o.y==3].sample(35000,random_state=1)])
badd=set(P.dom);top=set(cx.dom[cx['rank']<=10000])
c=T0[T0.s.isin(['crux','page','acad','aug'])];c=c[~c.dom.isin(badd-top)]
g=G[(G.dom.map(sp)=='train')].sample(frac=1,random_state=3);g['f']=g.u.str.contains(r'\?|\.(?:zip|exe|dmg|msi|apk|tar|pdf|7z|jar|php|bin|pkg|deb)',case=False)
g=pd.concat([g[g.f].groupby('dom').head(40),g[~g.f].groupby('dom').head(14)])
T=pd.concat([M[['u','y','s','dom']],o[['u','y','s','dom']],c[['u','y','s','dom']],g[['u','dom']].assign(y=0,s='link')])
T=T[~T.dom.isin(ho)];k=T.groupby('u').y.transform('nunique');T=T[k==1].drop_duplicates('u').sample(frac=1,random_state=1).reset_index(drop=True)
T.to_pickle(B+'T.pkl');print(T.groupby(['y','s']).size(),len(T),T.y.value_counts())
