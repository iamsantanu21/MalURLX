// MalURLX page script. It does nothing until the extension icon is clicked, unless
// "Scan every page automatically" is on. It marks dangerous links and can take the
// reader to them one by one.
(() => {
  const KINDS = {
    PHISHING: { name: "Phishing", color: "#d6304a" },
    MALWARE: { name: "Malware", color: "#c96a00" },
    DEFACEMENT: { name: "Defacement", color: "#7a4cc2" },
    SAFE: { name: "Safe", color: "#1e8a5b" } // only with "Show safe links in green"
  };
  const kind = (label) => KINDS[label] || { name: "Suspicious", color: "#9a7400" };
  const marked = new Map(); // link -> its own style and title before we marked it, and what it looked like
  let places = [];          // dangerous links in page order: { a, url, prediction }
  let current = -1;

  // ---------- marks ----------
  function clearMarks() {
    for (const [a, [style, title]] of marked) {
      style === null ? a.removeAttribute("style") : a.setAttribute("style", style);
      title === null ? a.removeAttribute("title") : a.setAttribute("title", title);
    }
    marked.clear();
  }

  function markLinks(results) {
    if (results.length === 0) return;
    const labels = new Map(results.map((r) => [r.url, r.prediction]));
    const links = [...document.querySelectorAll("a")].filter((a) => labels.has(a.href));
    // Read every link before changing any, so the page is laid out only once
    for (const a of links) {
      if (marked.has(a)) continue;
      const own = getComputedStyle(a);
      marked.set(a, [a.getAttribute("style"), a.getAttribute("title"), {
        filled: own.backgroundImage !== "none" || !/^(transparent|rgba\(.*, 0\))$/.test(own.backgroundColor),
        round: own.borderRadius !== "0px"
      }]);
    }
    for (const a of links) {
      const label = labels.get(a.href), { name, color } = kind(label), { filled, round } = marked.get(a)[2];
      a.style.outline = `2px solid ${color}`; // an outline does not move the page
      a.style.outlineOffset = "2px";
      // A button keeps its own colour and shape, otherwise its text can become unreadable
      if (!round) a.style.borderRadius = "3px";
      if (!filled) a.style.backgroundColor = `${color}1f`;
      a.title = label === "SAFE" ? "MalURLX: no danger found" : `⚠️ ${name} link detected`;
    }
  }

  // ---------- scan ----------
  const isHidden = (a) => !a.isConnected || a.getClientRects().length === 0 || !a.checkVisibility({ visibilityProperty: true });
  const height = () => Math.max(document.documentElement.scrollHeight, document.body.scrollHeight, 1);
  function position(a) { // 0 is the top of the page, 1 is the bottom
    const box = a.getBoundingClientRect();
    return Math.min(1, Math.max(0, (box.top + box.height / 2 + scrollY) / height()));
  }

  async function scan() {
    const anchors = Array.from(document.querySelectorAll("a")).filter((a) => /^https?:/i.test(a.href));
    const links = [...new Set(anchors.map((a) => a.href))];
    const { showSafe } = await chrome.storage.local.get("showSafe");
    const { results = [], error } = await chrome.runtime.sendMessage({ action: "checkLinks", links });
    if (error) throw new Error(error);
    markLinks(results.filter((r) => r.malicious || (showSafe === true && r.prediction === "SAFE")));

    const dangerous = new Map(results.filter((r) => r.malicious).map((r) => [r.url, r]));
    places = anchors.filter((a) => dangerous.has(a.href))
      .map((a) => ({ a, url: a.href, prediction: dangerous.get(a.href).prediction, reported: dangerous.get(a.href).reported === true, at: isHidden(a) ? null : position(a) }))
      .sort((x, y) => (x.at ?? 2) - (y.at ?? 2)); // hidden links come last
    current = -1;
    return {
      checked: results.filter((r) => r.source).length,
      failed: results.filter((r) => r.error).length,
      sources: [...new Set(results.map((r) => r.source))].filter((s) => s === "server" || s === "device"),
      map: anchors.filter((a) => !isHidden(a)).slice(0, 3000).map((a) => Math.round(position(a) * 1000)),
      places: places.slice(0, 500).map(({ a, url, prediction, reported, at }) => ({
        url, prediction, reported, at, text: (a.innerText || a.textContent || a.getAttribute("aria-label") || "").trim().replace(/\s+/g, " ").slice(0, 120)
      }))
    };
  }

  // ---------- one by one ----------
  function goTo(index) {
    if (places.length === 0) return { index: -1 };
    current = (index + places.length) % places.length;
    const place = places[current];
    for (let d = place.a.closest("details:not([open])"); d; d = place.a.closest("details:not([open])")) d.open = true; // folded text
    const hidden = isHidden(place.a);
    if (!hidden) {
      const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
      place.a.scrollIntoView({ block: "center", inline: "nearest", behavior: calm ? "auto" : "smooth" });
      const { color } = kind(place.prediction);
      if (!calm) {
        place.a.animate(
          [{ outline: `3px solid ${color}`, outlineOffset: "16px" }, { outline: `3px solid ${color}`, outlineOffset: "2px" }],
          { duration: 450, iterations: 3, easing: "ease-out", delay: 250 });
      }
    }
    showBar(place, hidden);
    return { index: current, hidden };
  }

  let bar = null;
  function showBar(place, hidden) {
    if (!bar?.host.isConnected) {
      const host = document.createElement("malurlx-bar");
      host.style.cssText = "all:initial;position:fixed;left:0;right:0;bottom:20px;z-index:2147483647;display:flex;justify-content:center;pointer-events:none";
      const root = host.attachShadow({ mode: "closed" });
      root.innerHTML = `
        <style>
          #bar { pointer-events: auto; display: flex; align-items: center; gap: 4px; max-width: min(520px, calc(100vw - 32px));
            box-sizing: border-box; padding: 8px; border-radius: 14px; background: #1d2b3e; color: #fff;
            font: 14px/1.35 system-ui, sans-serif; box-shadow: 0 8px 28px rgb(29 43 62 / .35); }
          #kind { width: 4px; align-self: stretch; margin: 2px 6px 2px 4px; border-radius: 2px; }
          #text { min-width: 0; flex: 1; margin-right: 8px; }
          #title { font-weight: 600; }
          #host { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: #c3cddb; font-size: 13px; }
          button { all: unset; box-sizing: border-box; width: 36px; height: 36px; border-radius: 9px; display: grid; place-items: center; cursor: pointer; }
          button:hover { background: #32445c; }
          button:focus-visible { outline: 2px solid #fff; outline-offset: -2px; }
          svg { width: 18px; height: 18px; fill: none; stroke: currentColor; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
        </style>
        <div id="bar" role="region" aria-label="MalURLX dangerous links">
          <span id="kind"></span>
          <div id="text" aria-live="polite"><div id="title"></div><div id="host"></div></div>
          <button id="previous" aria-label="Previous dangerous link"><svg viewBox="0 0 24 24"><path d="M6 15l6-6 6 6"/></svg></button>
          <button id="next" aria-label="Next dangerous link"><svg viewBox="0 0 24 24"><path d="M6 9l6 6 6-6"/></svg></button>
          <button id="close" aria-label="Close"><svg viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></svg></button>
        </div>`;
      const $ = (id) => root.getElementById(id);
      $("previous").addEventListener("click", () => goTo(current - 1));
      $("next").addEventListener("click", () => goTo(current + 1));
      $("close").addEventListener("click", hideBar);
      document.documentElement.append(host);
      bar = { host, $ };
    }
    const { name, color } = kind(place.prediction);
    bar.$("kind").style.background = color;
    bar.$("title").textContent = `${place.reported ? "Reported " + name.toLowerCase() : name} link ${current + 1} of ${places.length}${hidden ? ", hidden on this page" : ""}`;
    bar.$("host").textContent = place.url;
  }
  function hideBar() { bar?.host.remove(); bar = null; }

  // ---------- messages from the popup ----------
  chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
    if (request.action === "scanPage") {
      clearMarks();
      hideBar();
      scan().then(sendResponse, (err) => sendResponse({ error: err.message }));
      return true; // the answer comes later
    }
    if (request.action === "maliciousLinks") markLinks(request.links); // found so far
    if (request.action === "clearPage") { clearMarks(); hideBar(); }
    sendResponse(request.action === "goTo" ? goTo(request.index) : {});
  });

  // ---------- optional: scan every page automatically ----------
  let timer = null, observer = null;
  const later = (ms) => {
    timer ??= setTimeout(async () => {
      timer = null;
      const here = places[current]?.a;
      try {
        await scan();
        current = places.findIndex((p) => p.a === here); // keep the reader's place
      } catch { observer?.disconnect(); }
    }, ms);
  };
  function setAuto(on) {
    observer?.disconnect();
    observer = null;
    if (!on) return;
    later(100);
    observer = new MutationObserver(() => later(1000)); // links added later
    observer.observe(document.body, { childList: true, subtree: true });
  }
  chrome.storage.local.get("autoScan", ({ autoScan }) => setAuto(autoScan === true));
  chrome.storage.onChanged.addListener((c) => { if (c.autoScan) setAuto(c.autoScan.newValue === true); });
})();
