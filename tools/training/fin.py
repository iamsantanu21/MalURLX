from evs import *;from pop import *
def rnd(a,bits):
    q,e=np.frexp(a);return np.ldexp(np.round(q*2**bits)/2**bits,e).astype(np.float32)
m=joblib.load(B+'s2.joblib');m.booster=joblib.load(B+'b_A2.joblib');m.threshold=.4;m.threshold_popular=.05;m.version='2026-12-24';m.booster.set_params(n_jobs=1)
m.W=rnd(m.W,8);m.idf=rnd(m.idf,8);os.makedirs(B+'backend',exist_ok=True);p=B+'backend/malurl_model.joblib';joblib.dump(m,p,compress=('xz',6));m=MalURLModel.load(p);print('MB',os.path.getsize(p)/1e6)
old=MalURLModel.load('/home/claude/new/backend/malurl_model.joblib');pap=MalURLModel.load('/home/claude/chk/archive/paper_model/malurl_model.joblib')
S,o=pickle.load(open(B+'S_test.pkl','rb'));tl=TrustList('/home/claude/new/backend/popular_sites.json.gz');L=poplist(True);R={}
for k,u in S.items():
    t=np.array([tl.is_trusted(x) for x in u]);l=np.array([inpop(x,L) for x in u]);f=lambda M:M.booster.predict_proba(M.features(u))
    R[k]=dict(n=len(u),paper=100*(f(pap).argmax(1)!=0).mean(),v240=100*((f(old)[:,0]<.4)&~t).mean(),new=100*((f(m)[:,0]<np.where(l,.05,.4))&~t).mean())
print(pd.DataFrame(R).T.round(1).to_string())
for n,M in (('paper',pap),('v240',old),('new',m)):
    q=M.booster.predict_proba(M.features(o.u.tolist()));a=np.where(q[:,0]>=.4,0,q[:,1:].argmax(1)+1) if n!='paper' else q.argmax(1);print(n,'kaggle acc',round(100*(a==o.y.values).mean(),2),[round(100*(a[o.y==c]==c).mean(),1) for c in range(4)])
ev=[normalize_url(x) for x in pd.read_pickle('/home/claude/v3/ds.pkl')['t']['ev']];print('everyday flagged',[u for u,x in zip(ev,m.booster.predict_proba(m.features(ev))[:,0]) if x<(.05 if inpop(u,L) else .4) and not tl.is_trusted(u)])
k='safe: links, other sites';u=S[k];x=m.booster.predict_proba(m.features(u))[:,0];print([a for a,b in zip(u,x) if b<.4][:40])
