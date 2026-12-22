"""Shared feature code for MalURLX. Import this in BOTH training and the server,
so that a URL is always processed in exactly the same way."""
import math
import re
from urllib.parse import urlparse

import numpy as np
import scipy.sparse as sp

_SCHEME = re.compile(r'^[a-z][a-z0-9+.\-]*://', re.I)
_IP = re.compile(r'^(?:\d{1,3}\.){3}\d{1,3}$|^0x[0-9a-f]+(?:\.0x[0-9a-f]+)*$|^\[')
_SHORT = re.compile(
    r'^(?:bit\.ly|goo\.gl|shorte\.st|go2l\.ink|x\.co|ow\.ly|t\.co|tinyurl\.com|tr\.im|is\.gd|'
    r'cli\.gs|tiny\.cc|su\.pr|snipurl\.com|short\.to|ping\.fm|post\.ly|bit\.do|lnkd\.in|db\.tt|'
    r'qr\.ae|adf\.ly|bitly\.com|cur\.lv|ity\.im|q\.gs|po\.st|bc\.vc|u\.to|j\.mp|cutt\.us|'
    r'yourls\.org|v\.gd|qr\.net|1url\.com|cutt\.ly|rb\.gy|rebrand\.ly)$')
_SUS = re.compile(r'paypal|login|signin|bank|account|update|free|lucky|service|bonus|'
                  r'ebayisapi|webscr|secure|verify|confirm|password', re.I)
_TOK = re.compile(r'[^A-Za-z0-9]+')


def normalize_url(url):
    """Remove scheme, leading 'www.' and trailing '/', and lowercase the host.
    In the dataset these depend on how each class was collected, not on whether
    the URL is malicious, so they must not be visible to the model."""
    s = re.sub(r'[^\x20-\x7E]', '', str(url)).strip()
    s = _SCHEME.sub('', s)
    cut = min([i for i in (s.find('/'), s.find('?'), s.find('#')) if i >= 0] or [len(s)])
    host, rest = s[:cut].lower(), s[cut:]
    if host.startswith('www.'):
        host = host[4:]
    return (host + rest).rstrip('/')


def _entropy(s):
    if not s:
        return 0.0
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in (s.count(ch) for ch in set(s)))


LEXICAL = ['url_length', 'host_length', 'path_length', 'query_length', 'tld_length',
           'first_dir_length', 'longest_token', 'n_tokens', 'n_digits', 'n_letters',
           'n_upper', 'digit_ratio', 'host_digits', 'host_dots', 'host_hyphens',
           'n_dots', 'n_hyphens', 'n_underscores', 'n_slashes', 'n_double_slash', 'n_at',
           'n_percent', 'n_question', 'n_equals', 'n_ampersand', 'n_semicolon',
           'is_ip', 'has_port', 'is_shortener', 'suspicious_word',
           'entropy_url', 'entropy_host']


def lexical(u):
    """32 lexical features of a NORMALIZED url."""
    cut = min([i for i in (u.find('/'), u.find('?'), u.find('#')) if i >= 0] or [len(u)])
    netloc, rest = u[:cut], u[cut:]
    path, _, query = rest.partition('?')
    host, _, port = netloc.rpartition('@')[2].partition(':')
    dirs = path.split('/')
    toks = [t for t in _TOK.split(u) if t]
    digits = sum(c.isdigit() for c in u)
    n = max(len(u), 1)
    ip = bool(_IP.match(host))
    return [len(u), len(host), len(path), len(query),
            0 if ip or '.' not in host else len(host.rsplit('.', 1)[1]),
            len(dirs[1]) if len(dirs) > 1 else 0,
            max(map(len, toks), default=0), len(toks), digits,
            sum(c.isalpha() for c in u), sum(c.isupper() for c in u), digits / n,
            sum(c.isdigit() for c in host), host.count('.'), host.count('-'),
            u.count('.'), u.count('-'), u.count('_'), u.count('/'), path.count('//'),
            u.count('@'), u.count('%'), u.count('?'), u.count('='), u.count('&'), u.count(';'),
            int(ip), int(port.isdigit()), int(bool(_SHORT.match(host))),
            int(bool(_SUS.search(u))), _entropy(u), _entropy(host)]


def build_matrix(normalized_urls, vectorizer=None):
    """Lexical features, followed by TF-IDF columns when a vectorizer is given."""
    urls = list(normalized_urls)
    L = sp.csr_matrix(np.array([lexical(u) for u in urls], dtype=np.float32))
    if vectorizer is None:
        return L
    return sp.hstack([L, vectorizer.transform(urls)], format='csr', dtype=np.float32)
