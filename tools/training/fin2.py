import sys;sys.path.insert(0,'/home/claude/d5/new25/backend');import malurl_trust
from evs import *
def rnd(a,bits):
    q,e=np.frexp(a);return np.ldexp(np.round(q*2**bits)/2**bits,e).astype(np.float32)
m=joblib.load(B+'s4.joblib');m.booster=joblib.load(B+'b4_1.0.joblib');m.threshold=.4;m.threshold_popular=.05;m.version='2026-12-24b';m.booster.set_params(n_jobs=1);m.W=rnd(m.W,8);m.idf=rnd(m.idf,8)
joblib.dump(m,B+'new25/backend/malurl_model.joblib',compress=('xz',6));print(os.path.getsize(B+'new25/backend/malurl_model.joblib')/1e6,m.booster.n_jobs)
