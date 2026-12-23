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
    assert client.get('/ping').json() == {'status': 'ok'}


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
