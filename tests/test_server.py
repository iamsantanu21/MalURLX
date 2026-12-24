import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from fastapi.testclient import TestClient  # noqa: E402

import server  # noqa: E402
from malurl_features import LEXICAL, lexical, normalize_url  # noqa: E402

client = TestClient(server.app)


def predict(url):
    r = client.post('/predict', json={'url': url})
    assert r.status_code == 200
    return r.json()


def test_ping():
    assert client.get('/ping').json() == {'status': 'ok', 'model': server.model.version}


def test_scheme_and_www_do_not_change_the_result():
    variants = ['br-icloud.com.br', 'http://br-icloud.com.br', 'https://www.br-icloud.com.br/']
    results = [predict(v) for v in variants]
    assert {r['prediction'] for r in results} == {'PHISHING'}
    assert results[0]['probabilities'] == results[1]['probabilities'] == results[2]['probabilities']


def test_probabilities_sum_to_one():
    p = predict('http://example.org/a?b=1')['probabilities']
    assert set(p) == {'SAFE', 'DEFACEMENT', 'MALWARE', 'PHISHING'}
    assert sum(p.values()) == pytest.approx(1)


def test_trusted_list_matches_real_domains_only():
    assert predict('https://www.google.com/')['whitelisted']
    assert predict('https://www.irctc.co.in/nget/train-search')['prediction'] == 'SAFE'
    assert 'whitelisted' not in predict('https://google.com.evil.ru/login')
    assert 'whitelisted' not in predict('https://google.com@evil.ru/')


def test_lexical_feature_count():
    assert len(LEXICAL) == len(lexical(normalize_url('http://a.com/x?y=1'))) == 32


def test_batch_gives_the_same_answers_as_single_requests():
    urls = ['http://br-icloud.com.br', 'https://www.google.com/', 'https://jisis.org/wp-content/uploads/2025/07/2025.I2.061.pdf', '']
    r = client.post('/predict_batch', json={'urls': urls})
    assert r.json()['predictions'] == [predict(u)['prediction'] for u in urls]
    assert client.post('/predict_batch', json={'urls': []}).json() == {'predictions': []}
    assert client.post('/predict_batch', json={'urls': ['a.com'] * 501}).status_code == 422


def test_extension_contains_the_same_model():
    """Fails when tools/export_extension_model.py was not run after a model change."""
    folder = Path(__file__).resolve().parents[1] / 'extension' / 'model'
    info = json.loads((folder / 'model.json').read_text())
    trees = server.model.booster.booster_.dump_model()['tree_info']
    assert info['threshold'] == server.SAFE_THRESHOLD
    assert info['bias'] == [float(b) for b in server.model.b]
    assert info['leaves'] == sum(t['num_leaves'] for t in trees)
    assert info['thresholdKnown'] == server.KNOWN_THRESHOLD
    for name in ('popular_sites.json.gz', 'known_sites.bin.gz'):
        assert (folder / name).read_bytes() == (Path(server.HERE) / name).read_bytes()


def test_known_sites_match_real_domains_only():
    assert 'wikipedia.org/wiki/Phishing' in server.known
    assert 'en.wikipedia.org' in server.known
    for u in ('wikipedia.org.evil.ru/x', 'wikipedia.org@evil.ru', 'vercel.app', 'github.io', ''):
        assert u not in server.known


def test_ordinary_pages_on_shared_platforms_are_safe():
    """Criminals use a few pages on these sites, but nearly all links to them are fine."""
    urls = ['https://github.com/iamsantanu21/MalURLX', 'https://github.com/iamsantanu21', 'https://github.com/login',
            'https://www.facebook.com/iiserkolkata/', 'https://www.microsoft.com/en-in/windows', 'https://bit.ly/3AbCdEf',
            'https://www.youtube.com/watch?v=dQw4w9WgXcQ', 'https://www.linkedin.com/in/someone', 'https://t.me/durov',
            'https://iamsantanu21.github.io/projects/MalURLX/', 'https://iamsantanu21.github.io/projects.html',
            'https://www.reddit.com/r/india/', 'https://www.google.com/search?q=login', 'https://medium.com/@someone/a-story-1a2b3c']
    labels = client.post('/predict_batch', json={'urls': urls}).json()['predictions']
    assert [u for u, p in zip(urls, labels) if p != 'SAFE'] == []
