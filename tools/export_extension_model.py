"""Convert backend/malurl_model.joblib into the files that the Chrome extension loads.
Run from the repository root: python tools/export_extension_model.py"""
import gzip, json, os, shutil, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACK, OUT = os.path.join(ROOT, 'backend'), os.path.join(ROOT, 'extension', 'model')
if len(sys.argv) > 2: BACK, OUT = sys.argv[1:3]
sys.path.insert(0, BACK)
from malurl_model import MalURLModel
from malurl_trust import KnownSites

m = MalURLModel.load(os.path.join(BACK, 'malurl_model.joblib'))
os.makedirs(OUT, exist_ok=True)


def save(name, raw):
    with open(os.path.join(OUT, name), 'wb') as f:
        f.write(gzip.compress(raw, 9, mtime=0))


def planes(a):  # low bytes, then high bytes: compresses better
    b = a.astype('<f2').view(np.uint8).reshape(-1, 2)
    return b[:, 0].tobytes() + b[:, 1].tobytes()


# Text part: IDF, then the four SVM weights of every hash bucket, as 16-bit floats
save('text.bin.gz', planes(m.idf) + planes(m.W.T.ravel()))

# Trees: flat arrays; a child >= 0 is a node, a child < 0 is leaf -(child + 1)
feat, thr, left, right, leaf, roots = [], [], [], [], [], []
dump = m.booster.booster_.dump_model()
for t in dump['tree_info']:
    def walk(n):
        if 'split_index' not in n:
            leaf.append(n['leaf_value']); return -len(leaf)
        assert n['decision_type'] == '<=' and n['missing_type'] == 'None'
        i = len(feat); feat.append(n['split_feature']); thr.append(n['threshold']); left.append(0); right.append(0)
        left[i] = walk(n['left_child']); right[i] = walk(n['right_child'])
        return i
    roots.append(walk(t['tree_structure']))
save('trees.bin.gz', b''.join([np.array(thr, '<f8').tobytes(), np.array(leaf, '<f8').tobytes(), np.array(left, '<i4').tobytes(),
     np.array(right, '<i4').tobytes(), np.array(roots, '<i4').tobytes(), np.array(feat, 'u1').tobytes()]))
json.dump({'nHash': m.n_hash, 'ngram': list(m.ngram_range), 'classes': ['SAFE', 'DEFACEMENT', 'MALWARE', 'PHISHING'], 'bias': [float(x) for x in m.b],
           'threshold': float(m.threshold), 'thresholdKnown': float(m.threshold_popular), 'version': m.version,
           'knownSites': len(KnownSites(os.path.join(BACK, 'known_sites.bin.gz')).hashes), 'nodes': len(feat), 'leaves': len(leaf), 'trees': len(roots)}, open(os.path.join(OUT, 'model.json'), 'w'))
for name in ('popular_sites.json.gz', 'known_sites.bin.gz'):
    shutil.copy(os.path.join(BACK, name), OUT)
print({f: os.path.getsize(os.path.join(OUT, f)) for f in sorted(os.listdir(OUT))})
