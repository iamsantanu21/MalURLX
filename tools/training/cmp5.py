import sys;sys.path.insert(0,"/home/claude/d5/new25/backend");import malurl_trust
from evs import *;import lightgbm as lgb;sys.path.insert(0,B+'new25/backend')
from malurl_trust import KnownSites
import importlib;tl=TrustList(B+'new25/backend/popular_sites.json.gz');ks=KnownSites(B+'new25/backend/known_sites.bin.gz')
T=pd.read_pickle(B+'T3.pkl');y=T.y.values;s=T.s.values;F=np.load(B+'s4_F.npz')['F'];m3=MalURLModel.load(B+'new25/backend/malurl_model.joblib');m0=MalURLModel.load(B+'backend/malurl_model.joblib')
split=sys.argv[1];S,o=pickle.load(open(B+f'S_{split}.pkl','rb'));Q=pd.read_pickle(B+'Q.pkl');q=Q[(Q.sp==split)].sample(frac=1,random_state=1);c=lambda d,k:d.groupby('dom').head(k).u.tolist()
S={**S,'portfolios on free hosting':c(q[q.host],2),'portfolio/project sites, own domain':c(q[~q.host&~q.dom.isin(set(T.dom))],2)}
S['portfolio inner pages (made up)']=pd.read_pickle(B+f'inner_{split}.pkl').tolist()
P=pd.read_pickle(B+'P.pkl');sp=pickle.load(open(B+'sp.pkl','rb'));b=P[(P.dom.map(sp)==split)]
for k in ('github.io','vercel.app','netlify.app','pages.dev'): S['phishing on '+k]=c(b[b.dom.str.endswith('.'+k)&(b.s!='destroylist')&(b.s!='criminalip')],2)[:3000]
R={}
def sc(n,m,bo):
    R[n]={}
    for k,u in S.items():
        p=bo.predict_proba(m.features(u))[:,0];R[n][k]=round(100*np.mean([x<(.05 if a in ks else .4) and not tl.is_trusted(a) for a,x in zip(u,p)]),1)
    bo.set_params(n_jobs=1);print(n,[round(float(x),3) for x in bo.predict_proba(m.features(['iamsantanu21.github.io','iamsantanu21.github.io/projects/MalURLX','iamsantanu21.github.io/projects.html','malurlx.netlify.app']))[:,0]],flush=True)
sc('2.5.1',m0,m0.booster)
for fw in ((1,1.5) if split=='val' else (float(sys.argv[2]),)):
    f=B+f'b4_{float(fw)}.joblib'
    if not os.path.exists(f):
        w=np.ones(len(T));w[np.isin(s,['link','page','acad'])]*=1.5;w[(s=='old')&(y!=0)]=.6;w[np.isin(s,['folio','faug'])]=fw*1.5
        joblib.dump(lgb.LGBMClassifier(objective='multiclass',n_estimators=400,learning_rate=.06,num_leaves=63,colsample_bytree=.6,min_child_samples=50,random_state=42,n_jobs=2,verbosity=-1).fit(F,y,sample_weight=w),f)
    sc('2.5.2',m3,m3.booster)
d=pd.DataFrame(R);d.insert(0,'n',pd.Series({k:len(v) for k,v in S.items()}));print(d.to_string())
G=pd.read_pickle(B+'G.pkl');g=G[G.dom.map(sp)=='test'].sample(40000,random_state=9).u.tolist();S={'as they occur':g};R.clear();sc('2.5.1',m0,m0.booster);sc('2.5.2',m3,m3.booster);print(R)
p=m3.booster.predict_proba(m3.features(o.u.tolist()));a=np.where(p[:,0]>=.4,0,p[:,1:].argmax(1)+1);print('kaggle',(a==o.y.values).mean())
