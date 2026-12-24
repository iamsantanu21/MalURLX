import sys,time,ctypes;sys.path.insert(0,'/home/claude/v3');import numpy as np,pandas as pd,joblib
from multiprocessing.pool import ThreadPool
from malurl_model import *
B='/home/claude/d5/';L=ctypes.CDLL(B+'dcd.so')
T=pd.read_pickle(B+(sys.argv[1] if len(sys.argv)>1 else 'T.pkl'));out=sys.argv[2] if len(sys.argv)>2 else 's1'
t=time.time();m=MalURLModel();u=T.u.values;y=T.y.values.astype(np.int32)
import scipy.sparse as sp
H=sp.vstack([m.hasher.transform(u[i:i+50000]) for i in range(0,len(u),50000)],format='csr');H.sort_indices()
df=np.bincount(H.indices,minlength=m.n_hash);m.idf=(np.log((1+H.shape[0])/(1+df))+1).astype(np.float32);X=m._weight(H);ip=X.indptr.astype(np.int64);ix=X.indices.astype(np.int32);x=X.data.astype(np.float32)
print('matrix',X.shape,X.nnz,time.time()-t,flush=True)
p=lambda a:a.ctypes.data_as(ctypes.c_void_p)
def fit(rows,ep=25):
    w=np.zeros((m.n_hash+1,4),np.float32);rows=rows.astype(np.int32);cw=np.ones(len(rows),np.float32)
    L.fit(p(ip),p(ix),p(x),p(rows),ctypes.c_long(len(rows)),p(y),p(cw),m.n_hash,ctypes.c_float(0.25),ep,ctypes.c_ulong(88172645463325252),p(w));return w[:-1].copy(),w[-1].copy()
g=pd.factorize(T.dom)[0];kf=StratifiedGroupKFold(5,shuffle=True,random_state=42);oof=np.zeros((len(y),4),np.float32)
def job(ab):
    a,b=ab;W,c=fit(a);oof[b]=X[b]@W+c;print('fold',time.time()-t,(oof[b].argmax(1)==y[b]).mean(),flush=True)
r=np.random.RandomState(0).permutation(g.max()+1)[g]%5
F=[(np.where(r!=k)[0],np.where(r==k)[0]) for k in range(5)]
with ThreadPool(2) as pool:
    a=pool.map_async(job,F,chunksize=1);a.get()
m.W,m.b=fit(np.arange(len(y)));Lx=np.array([lexical(z) for z in u],np.float32)
np.savez(B+out+'_F.npz',F=np.hstack([Lx,oof]));joblib.dump(m,B+out+'.joblib');print('done',time.time()-t)
