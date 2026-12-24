import pandas as pd,numpy as np,random
B='/home/claude/d5/';T=pd.read_pickle(B+'T2.pkl');Q=pd.read_pickle(B+'Q.pkl');random.seed(4)
W=open('/usr/share/dict/words').read().split() if __import__('os').path.exists('/usr/share/dict/words') else None
# project names seen in real repositories: last path part of GitHub links on train rows
G=pd.read_pickle(B+'G.pkl');n=G.u[G.u.str.match(r'github\.com/[^/]+/[^/?#]+$')].str.split('/').str[2].drop_duplicates().tolist();random.shuffle(n);print('names',len(n));tr,te=n[:len(n)*4//5],n[len(n)*4//5:]
def path(names,test):
    sec=['projects','blog','about','posts','docs','portfolio','work','resume','publications','notes','tags','contact'] if not test else ['project','articles','research','teaching','gallery','experience','talks','skills','cv','education','activities','projects']
    x=random.random();s=random.choice(sec);p=random.choice(names)
    return s+'.html' if x<.25 else s if x<.35 else f'{s}/{p}' if x<.6 else p if x<.8 else f'{s}/{p}.html' if x<.88 else f'{p}/index.html' if x<.94 else 'assets/'+random.choice(['resume.pdf','cv.pdf','Resume.pdf'])
h=sorted(set(T.dom[(T.s=='folio')&T.dom.isin(Q.dom[Q.host])]));a=pd.DataFrame([(f'{d}/{path(tr,False)}',0,'faug',d) for d in h for _ in range(1)],columns=['u','y','s','dom'])
T=pd.concat([T,a]).drop_duplicates('u').sample(frac=1,random_state=1).reset_index(drop=True);T.to_pickle(B+'T3.pkl');print(len(T),len(a),a.u.sample(8,random_state=1).tolist())
for sp in ('val','test'):
    k=sorted(set(Q.dom[Q.host&(Q.sp==sp)]));pd.Series([f'{d}/{path(te,True)}' for d in k]).to_pickle(B+f'inner_{sp}.pkl')
