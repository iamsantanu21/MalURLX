import csv;csv.field_size_limit(10**9)
import os,re,sys,collections,pickle
R=re.compile(rb'https?://[^\s"\'<>\\)\]}|{`,;*]+')
bad=re.compile(r'\$|%s|%\(|localhost|127\.0|192\.168|example\.|\{|\}|\.\.\.|@@|#\{|\(|\[|\^|…|foo\.|yourdomain|your-|xxx|/\.git|\.test/|\.local')
C=collections.defaultdict(set)
for d,ds,F in os.walk('ben'):
    if '.git' in ds: ds.remove('.git')
    repo=d.split('/')[1] if '/' in d else ''
    for f in F:
        p=os.path.join(d,f)
        try:
            if os.path.islink(p) or os.path.getsize(p)>150e6 or f.lower().endswith(('.png','.jpg','.gif','.webp','.mp4','.woff2','.pdf','.gz','.zip','.jar','.svg')): continue
            b=open(p,'rb').read()
        except OSError: continue
        for x in R.findall(b):
            u=x.rstrip(b'.:*&?!').decode('ascii','ignore')
            if 12<len(u)<600 and '.' in u.split('/')[2] and not bad.search(u): C[repo].add(u)
        # news datasets keep addresses without a scheme
        if repo=='KaiDMML_FakeNewsNet' and f.endswith('.csv'):
            import csv,io
            for r in csv.DictReader(io.StringIO(b.decode('utf8','ignore'))):
                u=(r.get('news_url') or '').strip()
                if '.' in u and ' ' not in u and u.isascii(): C[repo].add(u if u.startswith('http') else 'http://'+u)
pickle.dump(dict(C),open('ben.pkl','wb'))
for k,v in sorted(C.items(),key=lambda x:-len(x[1])): print(len(v),len({u.split('/')[2] for u in v}),k)
