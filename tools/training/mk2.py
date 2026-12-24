import sys,os;os.chdir('/home/claude/v3');sys.path.insert(0,'/home/claude/v3')
exec(open('prep.py').read().split("rng=")[0])
import pickle,hashlib,json,re
B='/home/claude/d5/';P=pd.read_pickle(B+'P.pkl');sp=pickle.load(open(B+'sp.pkl','rb'));T=pd.read_pickle(B+'T.pkl');cx=pd.read_pickle(B+'cx.pkl');top=set(cx.dom[cx['rank']<=10000])
U=[(u,'pf') for v in pickle.load(open(B+'pf.pkl','rb')).values() for u in v]
for f in glob.glob(B+'pf/is-a-dev_register/domains/*.json'):
    try: j=json.load(open(f))
    except Exception: continue
    r=j.get('records') or {};c=r.get('CNAME')
    if isinstance(c,str) and re.fullmatch(r'[\w.-]+\.(github\.io|vercel\.app|netlify\.app|pages\.dev|web\.app|onrender\.com|gitlab\.io)',c) and 'vercel-dns' not in c: U.append(('http://'+c.lower(),'reg'));
    if isinstance(c,str): U.append(('http://'+os.path.basename(f)[:-5]+'.is-a.dev','reg'))
for a,b in re.findall(r'^\s*"([\w.-]+)":\s*"([^"]+)"',open(B+'pf/js-org_js.org/cnames_active.js').read(),re.M):
    if '.' in b: U.append(('http://'+b,'reg'))
Q=pd.DataFrame(U,columns=['u','s']);Q['u']=Q.u.map(normalize_url);Q=Q[Q.u.str.len().between(5,500)].drop_duplicates('u');Q['dom']=D(Q.u);bad=set(P.dom);print('dropped, site is in a phishing list',Q.dom.isin(bad-top).sum());Q=Q[~Q.dom.isin(bad-top)]
H=('.github.io','.gitlab.io','.netlify.app','.vercel.app','.pages.dev','.web.app','.onrender.com','.workers.dev','.is-a.dev','.herokuapp.com','.netlify.com','.now.sh','.firebaseapp.com')
h=lambda s:int(hashlib.md5(('x'+s).encode()).hexdigest()[:8],16)/2**32
for d in set(Q.dom):
    if d not in sp: sp[d]='test' if h(d)<.15 else 'val' if h(d)<.2 else 'train'
Q['sp']=Q.dom.map(sp);Q['host']=Q.dom.str.endswith(H);Q.to_pickle(B+'Q.pkl');pickle.dump(sp,open(B+'sp2.pkl','wb'));print(Q[Q.host].groupby('sp').dom.nunique(),Q.groupby('sp').size())
tr=Q[(Q.sp=='train')&~Q.dom.isin(top)].sample(frac=1,random_state=1);tr=pd.concat([tr[tr.host].groupby('dom').head(6),tr[~tr.host].groupby('dom').head(8)])
# a student's portfolio or practice page often ends up in these two lists, with no page address to tell why
noisy=T.s.isin(['criminalip','destroylist'])&T.u.str.fullmatch(r'[^/]+\.github\.io');print('unreliable github.io reports dropped',noisy.sum())
T=T[~noisy];T=pd.concat([T,tr.assign(y=0,s='folio')[['u','y','s','dom']]]);T=T[T.groupby('u').y.transform('nunique')==1].drop_duplicates('u').sample(frac=1,random_state=1).reset_index(drop=True)
T.to_pickle(B+'T2.pkl');print(len(T),(T.s=='folio').sum())
