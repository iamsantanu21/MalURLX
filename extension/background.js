// =============================================================
// 🧠 BACKGROUND SERVICE WORKER — connects Chrome Extension to FastAPI model
// =============================================================

const API_URL = "https://malurl-final.onrender.com/predict"; // Render backend

let lastResults = [];

// Only public web pages are checked, not chrome:// pages or local addresses
function isCheckable(url) {
  try {
    const { protocol, hostname } = new URL(url);
    return /^https?:$/.test(protocol) && hostname !== "localhost" && !hostname.startsWith("127.");
  } catch {
    return false;
  }
}

// Remember answers so that the same link is not sent again and again
const cache = new Map();
function fetchPrediction(url) {
  if (!isCheckable(url)) {
    return Promise.resolve({ url, prediction: "NOT CHECKED", malicious: false });
  }
  if (!cache.has(url)) {
    if (cache.size > 5000) cache.clear();
    const answer = requestPrediction(url);
    cache.set(url, answer);
    answer.then((r) => { if (r.error) cache.delete(url); });
  }
  return cache.get(url);
}

// Utility: POST to FastAPI
async function requestPrediction(url) {
  try {
    const response = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url })
    });

    if (!response.ok) throw new Error(`HTTP ${response.status}`);

    const data = await response.json();
    const label = (data.prediction || "").toUpperCase();

    return {
      url,
      prediction: label,
      malicious: label !== "SAFE",
      probabilities: data.probabilities || {}
    };
  } catch (err) {
    console.error("❌ API error:", err);
    return { url, prediction: "UNKNOWN", malicious: false, error: err.message };
  }
}

// =============================================================
// 🔁 Handle Messages from Popup or Content Scripts
// =============================================================
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  (async () => {
    switch (message.action) {
      case "checkUrl":
        sendResponse(await fetchPrediction(message.url));
        break;

      case "checkLinks":
        if (!message.links || !message.links.length) {
          sendResponse({ results: [] });
          return;
        }

        const results = [];
        for (const link of message.links) {
          const r = await fetchPrediction(link);
          results.push(r);
        }
        lastResults = results;
        sendResponse({ results });
        break;

      case "getLinkResults":
        sendResponse({ results: lastResults });
        break;

      case "scanCurrentPage":
        chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
          if (tabs[0]) chrome.tabs.sendMessage(tabs[0].id, { action: "rescanLinks" });
        });
        sendResponse({});
        break;

      case "toggleScanning":
        chrome.storage.local.set({ scanningEnabled: message.enabled });
        sendResponse({});
        break;

      default:
        console.warn("⚠️ Unknown action:", message);
        sendResponse({});
    }
  })();

  return true; // Keeps sendResponse async
});
