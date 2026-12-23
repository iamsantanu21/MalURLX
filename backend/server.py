"""MalURLX v2 API. Run: uvicorn server:app --host 0.0.0.0 --port 8010
Keep the malurl_*.py files, malurl_model.joblib and popular_sites.json.gz in the same folder."""
import logging
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from malurl_features import normalize_url
from malurl_model import CLASSES, MalURLModel
from malurl_trust import TrustList

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)
HERE = os.path.dirname(os.path.abspath(__file__))
model = MalURLModel.load(os.path.join(HERE, 'malurl_model.joblib'))
model.booster.set_params(n_jobs=1)
trusted = TrustList(os.path.join(HERE, 'popular_sites.json.gz'))
SAFE_THRESHOLD = getattr(model, 'threshold', 0.5)  # chosen on validation data

# The Chrome extension treats "SAFE" as not malicious.
LABELS = ['SAFE' if c == 'benign' else c.upper() for c in CLASSES]

app = FastAPI(title='Malicious URL Detection API')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])


class Req(BaseModel):
    url: str


class BatchReq(BaseModel):
    urls: list[str] = Field(max_length=500)


def classify(proba):
    """SAFE when the safe probability reaches the threshold, else the likeliest threat."""
    if proba[0] >= SAFE_THRESHOLD:
        return LABELS[0]
    return LABELS[1 + int(proba[1:].argmax())]


@app.get('/ping')
def ping():
    return {'status': 'ok'}


@app.post('/predict')
def predict(req: Req):
    try:
        norm = normalize_url(req.url)
        if trusted.is_trusted(norm):
            return {'url': req.url, 'normalized': norm, 'prediction': 'SAFE', 'whitelisted': True}
        proba = model.predict_proba([req.url])[0]
        return {'url': req.url, 'normalized': norm, 'prediction': classify(proba),
                'probabilities': {l: float(p) for l, p in zip(LABELS, proba)}}
    except Exception:
        log.exception('prediction failed')
        return JSONResponse(status_code=500, content={'error': 'prediction failed'})


@app.post('/predict_batch')
def predict_batch(req: BatchReq):
    """Labels for many links in one request, in the same order."""
    try:
        norm = [normalize_url(u) for u in req.urls]
        labels = [LABELS[0]] * len(norm)
        check = [i for i, n in enumerate(norm) if not trusted.is_trusted(n)]
        if check:
            for i, proba in zip(check, model.predict_proba([req.urls[i] for i in check])):
                labels[i] = classify(proba)
        return {'predictions': labels}
    except Exception:
        log.exception('batch prediction failed')
        return JSONResponse(status_code=500, content={'error': 'prediction failed'})
