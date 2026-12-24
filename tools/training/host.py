import sys;sys.path.insert(0,'/home/claude/d5/new25/backend');import server as s,pandas as pd,numpy as np,pickle
B='/home/claude/d5/';G=pd.read_pickle(B+'G.pkl');P=pd.read_pickle(B+'P.pkl');sp=pickle.load(open(B+'sp.pkl','rb'));T=pd.read_pickle(B+'T.pkl')
H=['github.io','gitlab.io','netlify.app','vercel.app','pages.dev','workers.dev','blogspot.com','wordpress.com','readthedocs.io','herokuapp.com','web.app','firebaseapp.com','weebly.com','wixsite.com','webflow.io','onrender.com','glitch.me','r2.dev','myshopify.com','substack.com','azurewebsites.net','amazonaws.com','cloudfront.net']
pr=lambda u:s.model.booster.predict_proba(s.model.features(u))[:,0] if len(u) else np.array([])
suf=lambda d:d.map(lambda x:next((h for h in H if x.endswith('.'+h)),None))
T['h']=suf(T.dom);print(T.dropna(subset='h').groupby(['h','y']).size().unstack(fill_value=0).to_string())
g=G[G.dom.map(sp)!='train'].copy();g['h']=suf(g.dom);g=g.dropna(subset='h').groupby('dom').head(3);b=P[(P.dom.map(sp)!='train')].copy();b['h']=suf(b.dom);b=b.dropna(subset='h').groupby('dom').head(2)
g['p']=pr(g.u.tolist());b['p']=pr(b.u.tolist());R={}
for t in (.4,.3,.2,.15,.1,.05): R[f'fp{t}']=g.groupby('h').p.apply(lambda x:round(100*(x<t).mean(),1));R[f'tp{t}']=b.groupby('h').p.apply(lambda x:round(100*(x<t).mean(),1))
d=pd.DataFrame(R);d.insert(0,'nb',b.groupby('h').size());d.insert(0,'ng',g.groupby('h').size());print(d.to_string());print('all',{t:(round(100*(g.p<t).mean(),1),round(100*(b.p<t).mean(),1)) for t in (.4,.3,.2,.15,.1,.05)})
m=['iamsantanu21.github.io','iamsantanu21.github.io/projects/MalURLX','iamsantanu21.github.io/projects.html','malurlx.netlify.app'];print(list(zip(m,pr(m).round(3))))
q=g[g.h=='github.io'];print(q[q.p<.4].sort_values('p').u.head(25).tolist());q=b[b.h=='github.io'];print(q.sample(25,random_state=1)[['u','p','s']].to_string())
