// =============================================================
// MalURLX background worker: checks links for the pages and the popup.
//   "device" mode: the model runs inside the extension (default, no server)
//   "server" mode: links are sent to the FastAPI server; if it does not
//                  answer in time, the model inside the extension is used
// In both modes a link that was just reported as dangerous (feed.js) is marked first.
// =============================================================
import { MalURLModel } from "./model.js";
import { reported, updateFeed } from "./feed.js";

const SERVER = "https://malurl-final.onrender.com"; // Render backend
const SERVER_TIMEOUT = 8000; // ms, a sleeping free server can need a minute
const SERVER_RETRY = 60000;  // ms to use the device model after the server fails
const CHUNK = 100;           // links per request

// ---------- model inside the extension ----------
let modelPromise = null;
function deviceModel() {
  modelPromise ??= MalURLModel.load(async (name) => {
    const { body } = await fetch(chrome.runtime.getURL("model/" + name));
    const stream = name.endsWith(".gz") ? body.pipeThrough(new DecompressionStream("gzip")) : body;
    return new Response(stream).arrayBuffer();
  }).catch((err) => { modelPromise = null; throw err; });
  return modelPromise;
}

async function checkOnDevice(urls) {
  const model = await deviceModel();
  return urls.map((url) => ({ prediction: model.predict(url).prediction, source: "device" }));
}

// ---------- server ----------
let serverDownUntil = 0;
let batchSupported = true; // servers before version 2.3 only have /predict

async function post(path, body) {
  const response = await fetch(SERVER + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(SERVER_TIMEOUT)
  });
  if (!response.ok) throw Object.assign(new Error(`HTTP ${response.status}`), { status: response.status });
  return response.json();
}

// Answers for a list of links, all in one request when the server can do that
async function askServer(urls) {
  if (batchSupported) {
    try {
      const { predictions } = await post("/predict_batch", { urls });
      if (predictions?.length !== urls.length) throw new Error("incomplete answer");
      return predictions;
    } catch (err) {
      if (err.status !== 404 && err.status !== 405) throw err;
      batchSupported = false;
    }
  }
  return inParallel(urls, 10, async (url) => (await post("/predict", { url })).prediction);
}

async function checkOnServer(urls) {
  if (Date.now() >= serverDownUntil) {
    try {
      return (await askServer(urls)).map((p) => ({ prediction: p.toUpperCase(), source: "server" }));
    } catch (err) {
      console.warn("Server did not answer, using the model in the extension:", err.message);
      serverDownUntil = Date.now() + SERVER_RETRY;
    }
  }
  return checkOnDevice(urls);
}

// ---------- helpers ----------
async function inParallel(items, workers, job) {
  const out = new Array(items.length);
  let next = 0;
  await Promise.all(Array.from({ length: Math.min(workers, items.length) }, async () => {
    while (next < items.length) { const i = next++; out[i] = await job(items[i]); }
  }));
  return out;
}

// Only public web pages are checked, not chrome:// pages or local addresses
function isCheckable(url) {
  try {
    const { protocol, hostname } = new URL(url);
    return /^https?:$/.test(protocol) && hostname !== "localhost" &&
      !/^(127|10|192\.168|169\.254|172\.(1[6-9]|2\d|3[01]))\.[\d.]+$/.test(hostname) && !/\.(local|localhost|internal)$/.test(hostname);
  } catch {
    return false;
  }
}

async function getMode() {
  return (await chrome.storage.local.get("mode")).mode === "server" ? "server" : "device";
}

// ---------- a list of links ----------
const cache = new Map(); // answers are kept, so scanning a page again is instant

async function checkLinks(urls, onDangerous = () => {}) {
  const mode = await getMode();
  updateFeed().then((changed) => { if (changed) cache.clear(); }, console.warn); // does not hold up the scan
  if (cache.size > 20000) cache.clear();
  const answer = (url, r) => ({ url, malicious: !["SAFE", "NOT CHECKED", "UNKNOWN"].includes(r.prediction), ...r });
  const results = new Map(), open = [];
  for (const url of new Set(urls)) {
    const known = cache.get(mode + " " + url);
    if (known) results.set(url, known);
    else if (!isCheckable(url)) results.set(url, answer(url, { prediction: "NOT CHECKED" }));
    else if (new URL(url).origin === SERVER) results.set(url, answer(url, { prediction: "SAFE", source: "own server" }));
    else {
      const label = await deviceModel().then((model) => reported(url, model)).catch(() => undefined);
      if (label) results.set(url, answer(url, { prediction: label, source: mode, reported: true }));
      else open.push(url);
    }
  }
  const listed = [...results.values()].filter((r) => r.reported);
  if (listed.length) onDangerous(listed);
  const chunks = [];
  for (let i = 0; i < open.length; i += CHUNK) chunks.push(open.slice(i, i + CHUNK));
  await inParallel(chunks, mode === "server" ? 3 : 1, async (chunk) => {
    let list;
    try {
      list = await (mode === "server" ? checkOnServer(chunk) : checkOnDevice(chunk));
    } catch (err) {
      console.error("Check failed:", err);
      list = chunk.map(() => ({ prediction: "UNKNOWN", error: err.message }));
    }
    const found = chunk.map((url, i) => answer(url, list[i]));
    for (const r of found) {
      results.set(r.url, r);
      if (r.source === mode) cache.set(mode + " " + r.url, r); // backup answers are not kept
    }
    const dangerous = found.filter((r) => r.malicious);
    if (dangerous.length) onDangerous(dangerous);
  });
  return [...results.values()];
}

// Have the model and the list ready before the first scan
chrome.runtime.onInstalled.addListener(() => { deviceModel(); updateFeed().catch(console.warn); });

// ---------- messages from the pages and the popup ----------
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.action !== "checkLinks") return;
  // Mark dangerous links straight away instead of waiting for the whole page
  const show = (links) => sender.tab && chrome.tabs.sendMessage(
    sender.tab.id, { action: "maliciousLinks", links }, { frameId: sender.frameId },
    () => void chrome.runtime.lastError); // the page may be closed by now
  checkLinks(message.links || [], show)
    .then((results) => sendResponse({ results }), (err) => sendResponse({ error: err.message }));
  return true; // the answer comes later
});
