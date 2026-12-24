"""Trusted-site list for MalURLX.
popular_sites.json.gz is built from the Chrome UX Report top-100k lists (world and India).
Sites whose domain appeared in a phishing feed are NOT trusted as a whole, so hosting
platforms (for example wix.com) are still checked by the model."""
import gzip
import json

import numpy as np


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


def fnv1a(text):
    h = 2166136261
    for b in text.encode():
        h = ((h ^ b) * 16777619) & 0xffffffff
    return h


class KnownSites:
    """About 1.3 million established sites (Chrome UX Report top 1M, world and India),
    without any site that was reported in a phishing or malware feed. They are still
    checked by the model, which must only be much more certain before it warns.
    File: sorted 32-bit FNV-1a hashes, stored as varint differences."""

    def __init__(self, path):
        with gzip.open(path, 'rb') as f:
            b = np.frombuffer(f.read(), np.uint8)
        ends = np.flatnonzero(b < 128)
        starts = np.r_[0, ends[:-1] + 1]
        shift = 7 * (np.arange(len(b)) - np.repeat(starts, ends - starts + 1))
        gaps = np.add.reduceat((b & 127).astype(np.int64) << shift, starts)
        self.hashes = np.cumsum(gaps).astype(np.uint32)

    def __contains__(self, normalized):
        host, _ = split_host(normalized)
        if '@' in host or ':' in host:
            return False
        parts = host.split('.')
        for i in range(len(parts) - 1):
            h = np.uint32(fnv1a('.'.join(parts[i:])))
            k = int(np.searchsorted(self.hashes, h))
            if k < len(self.hashes) and self.hashes[k] == h:
                return True
        return False
