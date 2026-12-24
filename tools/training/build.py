import sys,os;os.chdir('/home/claude/v3');sys.path.insert(0,'/home/claude/v3')
src=open('prep.py').read().split("rng=")[0];exec(src)
import pickle,hashlib,collections
B='/home/claude/d5/';ACUT='2026-12-10'
DF=lambda u,**k:(lambda d:d.assign(dom=D(d.u),**k))(pd.DataFrame({'u':norm(u)}))
T0=pd.read_pickle('/home/claude/jr/T.pkl');D0=pd.read_pickle('ds.pkl');A=pd.read_pickle('/home/claude/jr/A.pkl')
kn=set(T0.dom)
# ---- bad links with dates
R=[]
for f in sorted(glob.glob('data/of/*.txt'))+sorted(glob.glob(B+'ofnew/*.txt')):
    day=os.path.basename(f)[:10]
    R+=[(l.strip(),day,3,'openphish') for l in open(f,errors='ignore') if l.startswith('http')]
R+=[(l.strip(),'2026-08-01',3,'phishdb') for f in ('data/pdl_1.txt',B+'Phishing.Database/phishing-links-ACTIVE/phishing-links-ACTIVE1.txt') for l in open(f,errors='ignore') if l.startswith('http')]
import csv
for f in sorted(glob.glob(B+'phishurl-list/202[456]/*.csv')):
    for r in csv.reader(open(f,errors='ignore')):
        if len(r)>1 and r[1].startswith('http'): R.append((r[1].rstrip('*').strip(),r[0][:10].replace('/','-'),3,'jpcert'))
for f in sorted(glob.glob(B+'mal_TweetFeed/202[456]/*/*.csv')):
    for l in open(f,errors='ignore'):
        r=l.rstrip('\n').split(',')
        if len(r)<5 or r[2]!='url' or not r[3].startswith('http'): continue
        t=r[4].lower();R.append((r[3],r[0][:10],2 if 'phish' not in t and 'scam' not in t and t.strip() else 3,'tweetfeed'))
for f in sorted(glob.glob(B+'cip/**/*.csv',recursive=True)):
    d=os.path.basename(f)[:10]
    for r in csv.reader(open(f,errors='ignore')):
        if len(r)>=5 and r[1].startswith('http') and r[2] in('Critical','Dangerous'): R.append((r[1],d,3,'criminalip'))
R+=[('http://'+l.strip(),'2026-08-01',3,'destroylist') for l in open(B+'mal_destroylist/list.txt') if '.' in l]
P=pd.DataFrame(R,columns=['u','day','y','s']);P['u']=P.u.map(normalize_url);P=P[P.u.str.len().between(4,1500)&P.u.str.contains(r'\.')]
P=P.sort_values('day',kind='stable').drop_duplicates('u');P['dom']=D(P.u)
cx=pd.concat([pd.read_csv('data/crux.csv.gz'),pd.read_csv('data/crux_in.csv.gz')]);cx['u']=cx.origin.map(normalize_url);cx['dom']=D(cx.u);cx=cx.sort_values('rank').drop_duplicates('u')
top=set(cx.dom[cx['rank']<=10000])
hp=P.u.map(lambda u:u==host(u))
print('dropped: whole popular sites named in feeds',(P.dom.isin(top)&hp).sum());P=P[~(P.dom.isin(top)&hp)]
P.to_pickle(B+'P.pkl');print(P.groupby('s').agg(n=('u','size'),doms=('dom','nunique'),first=('day','min'),last=('day','max')));print(P.y.value_counts())
# ---- safe page links
bad=set(P.dom)|set(cx.dom[:0])
G=[]
for r,v in pickle.load(open(B+'ben.pkl','rb')).items():
    d=pd.DataFrame({'u':list(v)});d['u']=d.u.map(normalize_url);d['s']=r;G.append(d)
G=pd.concat(G).drop_duplicates('u');G=G[G.u.str.len().between(5,1000)&(G.u.str.contains('/'))];G['dom']=D(G.u)
n=len(G);G=G[~G.dom.isin(bad-top)];G=G[~G.u.isin(set(P.u))];print('safe page links',n,'->',len(G),'sites',G.dom.nunique())
G.to_pickle(B+'G.pkl');cx.to_pickle(B+'cx.pkl')
h=lambda s:int(hashlib.md5(s.encode()).hexdigest()[:8],16)/2**32
tst=set(D0['t']['crux'].dom if 'dom' in D0['t']['crux'] else D(D0['t']['crux'].u))|set(D(D0['t']['page'].u))|set(A.dom[A.split=='test'])
val=set(D(D0['v']['crux'].u))|set(D(D0['v']['page'].u))|set(A.dom[A.split=='val'])
sp={}
for d in set(G.dom)|set(P.dom)|set(cx.dom):
    if d in tst: sp[d]='test'
    elif d in val: sp[d]='val'
    elif d in kn: sp[d]='train'
    else: x=h(d);sp[d]='test' if x<.12 else 'val' if x<.17 else 'train'
pickle.dump(sp,open(B+'sp.pkl','wb'))
P['split']=P.dom.map(sp);G['split']=G.dom.map(sp)
first=P.groupby('dom').day.min();P['dfirst']=P.dom.map(first)
print(P.groupby(['s','split']).size().unstack());print('sites first seen on/after',ACUT,(first>=ACUT).sum());print(P[P.dfirst>=ACUT].s.value_counts());print(G.groupby('split').agg(n=('u','size'),d=('dom','nunique')))
