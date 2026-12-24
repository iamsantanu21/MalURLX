from evs import *;import lightgbm as lgb
S,o=pickle.load(open(B+'S_val.pkl','rb'));T=pd.read_pickle(B+'T.pkl');y=T.y.values;s=T.s.values
w=np.ones(len(T));w[np.isin(s,['link','page','acad'])]*=1.5;w[(s=='old')&(y!=0)]=.6
for n in ('s1','s2'):
    m=joblib.load(B+n+'.joblib');F=np.load(B+n+'_F.npz')['F']
    b=joblib.load(B+'b_A.joblib') if n=='s1' else lgb.LGBMClassifier(objective='multiclass',n_estimators=400,learning_rate=.06,num_leaves=63,colsample_bytree=.6,min_child_samples=50,random_state=42,n_jobs=2,verbosity=-1).fit(F,y,sample_weight=w)
    if n=='s2': joblib.dump(b,B+'b_A2.joblib')
    X={k:b.predict_proba(m.features(u))[:,0] for k,u in S.items()};ref=np.r_[X['safe: links, other sites'],X['safe: journals/universities']]
    for q in (.02,.04): th=np.quantile(ref,q);print(n,q,round(th,2),{k:round(100*(X[k]<th).mean(),1) for k in S if 'unseen' in k})
