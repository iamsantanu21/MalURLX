"""Trusted-site list for MalURLX.
popular_sites.json.gz is built from the Chrome UX Report top-100k lists (world and India).
Sites whose domain appeared in a phishing feed are NOT trusted as a whole, so hosting
platforms (for example wix.com) are still checked by the model."""
import gzip
import json


def split_host(normalized):
    host = normalized.split('/')[0].split('?')[0].split('#')[0]
    has_path = len(normalized) > len(host)
    return host, has_path


class TrustList:
    def __init__(self, path):
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            d = json.load(f)
        self.domains = set(d['domains'])   # trusted with all their subdomains
        self.hosts = set(d['hosts'])       # trusted for this exact host only
        self.home = set(d['home_only'])    # trusted for the home page only

    def is_trusted(self, normalized):
        host, has_path = split_host(normalized)
        if '@' in host or ':' in host:
            return False
        if host in self.hosts or (host in self.home and not has_path):
            return True
        parts = host.split('.')
        return any('.'.join(parts[i:]) in self.domains for i in range(len(parts) - 1))
