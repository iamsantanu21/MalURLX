// =============================================================
// List of links that were reported as dangerous in the last days. It adds to the
// model: brand new threats are known here before the model learns about them.
// Two public lists are downloaded; no link of yours is ever sent.
//   OpenPhish community feed   https://github.com/openphish/public_feed
//   TweetFeed (last 7 days)    https://github.com/0xDanielLopez/TweetFeed
// =============================================================
import { normalizeUrl } from "./model.js";

const RAW = "https://raw.githubusercontent.com/";
const SOURCES = {
  openphish: RAW + "openphish/public_feed/refs/heads/main/feed.txt",
  tweetfeed: RAW + "0xDanielLopez/TweetFeed/master/week.csv"
};
const REFRESH = 6 * 3600e3;    // download again after 6 hours
const RETRY = 15 * 60e3;       // after a failed download
const KEEP = 30 * 24 * 3600e3; // forget a link 30 days after it was last reported
const LIMIT = 20000;

const hostOf = (s) => s.slice(0, (s + "/").search(/[/?#]/));

export function parseOpenPhish(text) {
  return text.split("\n").filter((l) => /^https?:/i.test(l)).map((l) => [normalizeUrl(l.trim()), "PHISHING"]);
}

export function parseTweetFeed(text) {
  return text.split("\n").map((l) => l.split(",")).filter((c) => c[2] === "url" && /^https?:/i.test(c[3]) && c.length >= 6)
    .map((c) => [normalizeUrl(c.slice(3, -2).join(",")), !c.at(-2).trim() || /phish|scam/i.test(c.at(-2)) ? "PHISHING" : "MALWARE"]);
}

let entries = null; // Map: link without https:// and www. -> [label, time last seen, source]
let checked = 0, running = null;

async function open() {
  if (entries) return;
  const { feed } = await chrome.storage.local.get("feed");
  entries ??= new Map(feed?.links || []);
  checked = Math.max(checked, feed?.checked || 0);
}

async function refresh() {
  const now = Date.now();
  let worked = 0;
  await Promise.all(Object.entries(SOURCES).map(async ([source, address]) => {
    try {
      const response = await fetch(address, { signal: AbortSignal.timeout(20000), credentials: "omit" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const found = (source === "openphish" ? parseOpenPhish : parseTweetFeed)(await response.text());
      for (const [link, label] of found) if (link.includes(".")) entries.set(link, [label, now, source]);
      worked++;
    } catch (err) {
      console.warn(`The ${source} list could not be updated:`, err.message);
    }
  }));
  const fresh = [...entries].filter(([, e]) => now - e[1] < KEEP).sort((a, b) => b[1][1] - a[1][1]).slice(0, LIMIT);
  entries = new Map(fresh);
  checked = worked ? now : now - REFRESH + RETRY;
  await chrome.storage.local.set({ feed: { checked, updated: worked ? now : undefined, links: fresh } });
}

// Starts a download when the list is old. Returns true when the list changed.
export async function updateFeed() {
  await open();
  if (Date.now() - checked < REFRESH) return false;
  running ??= refresh().finally(() => { running = null; });
  await running;
  return true;
}

// The label when this link was reported, else undefined. Volunteers sometimes report an
// ordinary link on a well-known site, so a well-known site is never marked as a whole.
// One page on it is, except when only TweetFeed reported it and the site is trusted.
export async function reported(url, model) {
  await open();
  const link = normalizeUrl(url), host = hostOf(link);
  const exact = entries.get(link), site = entries.get(host);
  if (!exact && !site) return undefined;
  const trusted = model.isTrusted(host), wellKnown = trusted || model.isKnown(host);
  if (exact && (!wellKnown || (link !== host && (!trusted || exact[2] === "openphish")))) return exact[0];
  if (site && !wellKnown) return site[0]; // the whole site was reported
}
