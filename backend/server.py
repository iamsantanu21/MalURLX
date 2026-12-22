"""MalURLX v2 API. Run: uvicorn server:app --host 0.0.0.0 --port 8010
Keep malurl_features.py, malurl_model.py and malurl_model.joblib in the same folder."""
import logging
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from malurl_features import normalize_url
from malurl_model import CLASSES, MalURLModel

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)
HERE = os.path.dirname(os.path.abspath(__file__))
model = MalURLModel.load(os.path.join(HERE, 'malurl_model.joblib'))
model.booster.set_params(n_jobs=1)

# The Chrome extension treats "SAFE" as not malicious.
LABELS = ['SAFE' if c == 'benign' else c.upper() for c in CLASSES]
TRUSTED = ('wikipedia.org', 'google.com', 'youtube.com', 'microsoft.com', 'github.com')

app = FastAPI(title='Malicious URL Detection API')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])


class Req(BaseModel):
    url: str


def is_trusted(normalized):
    """True only for the real domain or its subdomains, not 'google.com.evil.ru'."""
    host = normalized.split('/')[0].split('?')[0].split('#')[0].rpartition('@')[2].split(':')[0]
    return any(host == d or host.endswith('.' + d) for d in TRUSTED)


@app.get('/ping')
def ping():
    return {'status': 'ok'}


@app.post('/predict')
def predict(req: Req):
    try:
        norm = normalize_url(req.url)
        if is_trusted(norm):
            return {'url': req.url, 'normalized': norm, 'prediction': 'SAFE', 'whitelisted': True}
        proba = model.predict_proba([req.url])[0]
        return {'url': req.url, 'normalized': norm, 'prediction': LABELS[int(proba.argmax())],
                'probabilities': {l: float(p) for l, p in zip(LABELS, proba)}}
    except Exception:
        log.exception('prediction failed')
        return JSONResponse(status_code=500, content={'error': 'prediction failed'})
