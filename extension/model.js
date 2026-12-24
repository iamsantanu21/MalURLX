// =============================================================
// MalURLX model running inside the extension (no server needed).
// It is the same model as backend/malurl_model.joblib, converted by
// tools/export_extension_model.py, and must follow malurl_features.py exactly.
// =============================================================

const IP = /^(?:\d{1,3}\.){3}\d{1,3}$|^0x[0-9a-f]+(?:\.0x[0-9a-f]+)*$|^\[/;
const SHORT = new RegExp(
  "^(?:bit\\.ly|goo\\.gl|shorte\\.st|go2l\\.ink|x\\.co|ow\\.ly|t\\.co|tinyurl\\.com|tr\\.im|is\\.gd|" +
  "cli\\.gs|tiny\\.cc|su\\.pr|snipurl\\.com|short\\.to|ping\\.fm|post\\.ly|bit\\.do|lnkd\\.in|db\\.tt|" +
  "qr\\.ae|adf\\.ly|bitly\\.com|cur\\.lv|ity\\.im|q\\.gs|po\\.st|bc\\.vc|u\\.to|j\\.mp|cutt\\.us|" +
  "yourls\\.org|v\\.gd|qr\\.net|1url\\.com|cutt\\.ly|rb\\.gy|rebrand\\.ly)$");
const SUSPICIOUS = /paypal|login|signin|bank|account|update|free|lucky|service|bonus|ebayisapi|webscr|secure|verify|confirm|password/i;

const count = (s, ch) => s.split(ch).length - 1;
const matches = (s, re) => (s.match(re) || []).length;

function hostEnd(s) {
  const i = s.search(/[/?#]/);
  return i < 0 ? s.length : i;
}

export function normalizeUrl(url) {
  let s = String(url).replace(/[^\x20-\x7E]/g, "").replace(/^ +| +$/g, "");
  s = s.replace(/^[a-z][a-z0-9+.\-]*:\/\//i, "");
  const cut = hostEnd(s);
  let host = s.slice(0, cut).toLowerCase();
  if (host.startsWith("www.")) host = host.slice(4);
  return (host + s.slice(cut)).replace(/\/+$/, "");
}

function entropy(s) {
  const seen = new Map();
  for (const c of s) seen.set(c, (seen.get(c) || 0) + 1);
  let e = 0;
  for (const c of seen.values()) e -= (c / s.length) * Math.log2(c / s.length);
  return e;
}

// 32 lexical features, in the order of LEXICAL in malurl_features.py
export function lexical(u) {
  const cut = hostEnd(u);
  const netloc = u.slice(0, cut), rest = u.slice(cut);
  const q = rest.indexOf("?");
  const path = q < 0 ? rest : rest.slice(0, q), query = q < 0 ? "" : rest.slice(q + 1);
  const address = netloc.slice(netloc.lastIndexOf("@") + 1), colon = address.indexOf(":");
  const host = colon < 0 ? address : address.slice(0, colon), port = colon < 0 ? "" : address.slice(colon + 1);
  const dirs = path.split("/"), tokens = u.split(/[^A-Za-z0-9]+/).filter(Boolean);
  const digits = matches(u, /[0-9]/g), ip = IP.test(host), dot = host.lastIndexOf(".");
  return [u.length, host.length, path.length, query.length,
    ip || dot < 0 ? 0 : host.length - dot - 1,
    dirs.length > 1 ? dirs[1].length : 0,
    tokens.reduce((m, t) => Math.max(m, t.length), 0), tokens.length, digits,
    matches(u, /[A-Za-z]/g), matches(u, /[A-Z]/g), digits / Math.max(u.length, 1),
    matches(host, /[0-9]/g), count(host, "."), count(host, "-"),
    count(u, "."), count(u, "-"), count(u, "_"), count(u, "/"), count(path, "//"),
    count(u, "@"), count(u, "%"), count(u, "?"), count(u, "="), count(u, "&"), count(u, ";"),
    +ip, +/^[0-9]+$/.test(port), +SHORT.test(host), +SUSPICIOUS.test(u), entropy(u), entropy(host)];
}

// MurmurHash3 (32 bit, seed 0) of bytes[start, end), as used by scikit-learn
function murmur3(bytes, start, end) {
  let h = 0, i = start;
  for (; i + 4 <= end; i += 4) {
    let k = bytes[i] | (bytes[i + 1] << 8) | (bytes[i + 2] << 16) | (bytes[i + 3] << 24);
    k = Math.imul(k, 0xcc9e2d51); k = (k << 15) | (k >>> 17); k = Math.imul(k, 0x1b873593);
    h ^= k; h = (h << 13) | (h >>> 19); h = (Math.imul(h, 5) + 0xe6546b64) | 0;
  }
  const left = end - i;
  if (left) {
    let k = bytes[i];
    if (left > 1) k |= bytes[i + 1] << 8;
    if (left > 2) k |= bytes[i + 2] << 16;
    k = Math.imul(k, 0xcc9e2d51); k = (k << 15) | (k >>> 17); k = Math.imul(k, 0x1b873593);
    h ^= k;
  }
  h ^= end - start;
  h ^= h >>> 16; h = Math.imul(h, 0x85ebca6b); h ^= h >>> 13; h = Math.imul(h, 0xc2b2ae35); h ^= h >>> 16;
  return h | 0;
}

function fnv1a(s) {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}

export class MalURLModel {
  // read(name) returns the unpacked bytes of a file in the model folder as an ArrayBuffer
  static async load(read) {
    const text = new TextDecoder();
    const [info, words, trees, sites, known] = await Promise.all(
      ["model.json", "text.bin.gz", "trees.bin.gz", "popular_sites.json.gz", "known_sites.bin.gz"].map(read));
    const m = new MalURLModel();
    Object.assign(m, JSON.parse(text.decode(info)));

    // 16-bit floats are kept as they are and looked up in a table, to save memory
    const planes = new Uint8Array(words), n = m.nHash;
    const join = (at, size) => {
      const out = new Uint16Array(size);
      for (let i = 0; i < size; i++) out[i] = planes[at + i] | (planes[at + size + i] << 8);
      return out;
    };
    m.idf = join(0, n);
    m.weights = join(2 * n, 4 * n);
    m.half = new Float32Array(65536);
    for (let i = 0; i < 65536; i++) {
      const e = (i >> 10) & 31, f = i & 1023;
      m.half[i] = (i & 0x8000 ? -1 : 1) * (e ? 2 ** (e - 15) * (1 + f / 1024) : 2 ** -14 * (f / 1024));
    }

    let at = 0;
    const take = (Type, size) => { const a = new Type(trees, at, size); at += a.byteLength; return a; };
    m.threshold_ = take(Float64Array, m.nodes); m.leaf = take(Float64Array, m.leaves);
    m.left = take(Int32Array, m.nodes); m.right = take(Int32Array, m.nodes);
    m.roots = take(Int32Array, m.trees); m.feature = take(Uint8Array, m.nodes);

    const s = JSON.parse(text.decode(sites));
    m.domains = new Set(s.domains); m.hosts = new Set(s.hosts); m.home = new Set(s.home_only);

    // 1.3 million established sites: sorted hashes, stored as varint differences
    const packed = new Uint8Array(known), hashes = new Uint32Array(m.knownSites);
    for (let i = 0, k = 0, sum = 0; k < m.knownSites; k++) {
      let gap = 0, shift = 0, b;
      do { b = packed[i++]; gap += (b & 127) * 2 ** shift; shift += 7; } while (b > 127);
      hashes[k] = sum += gap;
    }
    m.known = hashes;
    return m;
  }

  isTrusted(normalized) {
    const host = normalized.slice(0, hostEnd(normalized));
    if (/[@:]/.test(host)) return false;
    if (this.hosts.has(host) || (this.home.has(host) && host.length === normalized.length)) return true;
    const parts = host.split(".");
    for (let i = 0; i < parts.length - 1; i++) if (this.domains.has(parts.slice(i).join("."))) return true;
    return false;
  }

  // Established sites are still checked, but the model must be much more certain
  isKnown(normalized) {
    const host = normalized.slice(0, hostEnd(normalized));
    if (/[@:]/.test(host)) return false;
    const parts = host.split(".");
    for (let i = 0; i < parts.length - 1; i++) {
      const h = fnv1a(parts.slice(i).join("."));
      let low = 0, high = this.known.length;
      while (low < high) { const mid = (low + high) >>> 1; if (this.known[mid] < h) low = mid + 1; else high = mid; }
      if (this.known[low] === h) return true;
    }
    return false;
  }

  // Scores of the four linear SVMs on character 2- to 6-gram TF-IDF
  svmScores(normalized) {
    const s = normalized.toLowerCase().replace(/ {2,}/g, " "), bytes = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) bytes[i] = s.charCodeAt(i);
    const tf = new Map();
    for (let size = this.ngram[0]; size <= Math.min(this.ngram[1], s.length); size++) {
      for (let i = 0; i + size <= s.length; i++) {
        const bucket = Math.abs(murmur3(bytes, i, i + size)) % this.nHash;
        tf.set(bucket, (tf.get(bucket) || 0) + 1);
      }
    }
    const score = [0, 0, 0, 0], n = this.nHash;
    let norm = 0;
    for (const [bucket, c] of tf) {
      const w = (Math.log(c) + 1) * this.half[this.idf[bucket]];
      norm += w * w;
      for (let k = 0; k < 4; k++) score[k] += w * this.half[this.weights[k * n + bucket]];
    }
    norm = Math.sqrt(norm) || 1;
    return score.map((v, k) => v / norm + this.bias[k]);
  }

  probabilities(normalized) {
    const x = Float32Array.from([...lexical(normalized), ...this.svmScores(normalized)]);
    const raw = [0, 0, 0, 0];
    for (let t = 0; t < this.trees; t++) {
      let node = this.roots[t];
      while (node >= 0) node = x[this.feature[node]] <= this.threshold_[node] ? this.left[node] : this.right[node];
      raw[t & 3] += this.leaf[-node - 1];
    }
    const top = Math.max(...raw), e = raw.map((v) => Math.exp(v - top)), sum = e.reduce((a, b) => a + b);
    return e.map((v) => v / sum);
  }

  // Same answer as POST /predict on the server
  predict(url) {
    const normalized = normalizeUrl(url);
    if (this.isTrusted(normalized)) return { prediction: "SAFE", whitelisted: true };
    const p = this.probabilities(normalized);
    let best = 0;
    if (p[0] < this.threshold && (p[0] < this.thresholdKnown || !this.isKnown(normalized))) best = [1, 2, 3].reduce((a, b) => (p[b] > p[a] ? b : a));
    return { prediction: this.classes[best], probabilities: Object.fromEntries(this.classes.map((c, i) => [c, p[i]])) };
  }
}
