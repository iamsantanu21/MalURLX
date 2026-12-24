import sys;sys.path.insert(0,'/home/claude/v3');import pandas as pd,numpy as np,pickle
B='/home/claude/d5/'
def poplist(evalmode):
    P=pd.read_pickle(B+'P.pkl');cx=pd.read_pickle(B+'cx.pkl');sp=pickle.load(open(B+'sp.pkl','rb'));old=pd.read_pickle('/home/claude/work/d.pkl')
    if evalmode: P=P[(P.dom.map(sp)=='train')&(P.day<'2026-12-10')]
    suf={l.strip().lstrip('*.!') for l in open('/home/claude/v3/data/psl.dat') if l.strip() and not l.startswith('//')}
    return set(cx.dom)-set(P.dom)-suf
def inpop(u,S):
    h=u.split('/')[0].split('?')[0].split('#')[0]
    if '@' in h or ':' in h: return False
    p=h.split('.');return any('.'.join(p[i:]) in S for i in range(len(p)-1))
