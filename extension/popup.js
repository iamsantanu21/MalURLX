// MalURLX popup: opening it scans the links of the current page, and only that page
const $ = (id) => document.getElementById(id);
const KINDS = { PHISHING: "Phishing", MALWARE: "Malware", DEFACEMENT: "Defacement" };
let places = [], current = -1;

async function askPage(message) {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  try {
    return await chrome.tabs.sendMessage(tab.id, message, { frameId: 0 });
  } catch {
    // This tab was open before the extension was installed: add the page script now
    await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ["content.js"] });
    return chrome.tabs.sendMessage(tab.id, message, { frameId: 0 });
  }
}

function say(summary, details, state = "") {
  $("summary").textContent = summary;
  $("details").textContent = details;
  document.body.className = state;
}

function make(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text !== undefined) el.textContent = text;
  return el;
}

// ---------- the page in small ----------
function drawMap(lines) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 100 1000");
  svg.setAttribute("preserveAspectRatio", "none");
  const path = document.createElementNS(svg.namespaceURI, "path");
  path.setAttribute("vector-effect", "non-scaling-stroke");
  path.setAttribute("d", [...new Set(lines)].map((y) => `M14 ${y}H86`).join(""));
  svg.append(path);
  $("map").replaceChildren(svg, ...places.flatMap((p, i) => {
    if (p.at === null) return [];
    const spot = make("button", "spot " + (KINDS[p.prediction] ? p.prediction : "OTHER"));
    spot.style.top = `${2 + p.at * 96}%`;
    spot.tabIndex = -1;
    spot.dataset.i = i;
    spot.addEventListener("click", () => show(i));
    return spot;
  }));
}

function drawList() {
  $("links").replaceChildren(...places.map((p, i) => {
    const li = make("li"), button = make("button", "place " + (KINDS[p.prediction] ? p.prediction : "OTHER"));
    const host = new URL(p.url).hostname, line = make("span");
    line.append(make("i", "", (p.reported ? "Reported " + (KINDS[p.prediction] || "").toLowerCase() : KINDS[p.prediction]) || "Suspicious"), p.at === null ? ` hidden, ${host}` : ` ${host}`);
    button.append(make("b", "", p.text || "Link without text"), line);
    button.title = p.url;
    button.addEventListener("click", () => show(i));
    li.append(button);
    return li;
  }));
}

// ---------- one by one ----------
async function show(index) {
  const answer = await askPage({ action: "goTo", index }).catch(() => null);
  if (!answer || answer.index < 0) return;
  current = answer.index;
  document.querySelectorAll(".place").forEach((el, i) => el.setAttribute("aria-current", i === current));
  document.querySelectorAll(".spot").forEach((el) => el.classList.toggle("now", +el.dataset.i === current));
  document.querySelectorAll(".place")[current]?.scrollIntoView({ block: "nearest" });
  $("steps").classList.remove("start");
  $("next").textContent = "Next";
  $("place").textContent = `${current + 1} of ${places.length}`;
}

// ---------- scan ----------
async function scan() {
  $("scan-now").disabled = true;
  places = [];
  current = -1;
  $("steps").hidden = true;
  say("Scanning this page", "Reading the links", "message");
  const start = performance.now();
  try {
    const r = await askPage({ action: "scanPage" });
    if (r.error) throw new Error(r.error);
    places = r.places;
    const n = places.length, time = performance.now() - start;
    const where = r.sources.map((s) => (s === "server" ? "on the server" : "on this computer")).join(" and ");
    const details = `${r.checked} link${r.checked === 1 ? "" : "s"} checked ${where} in ${time < 100 ? "under 0.1" : (time / 1000).toFixed(1)} s` + (r.failed ? `. ${r.failed} could not be checked` : "");
    if (n) say(`${n} dangerous link${n === 1 ? "" : "s"}`, details);
    else if (r.checked) say("No dangerous links", details, "clear");
    else say("No links here", "This page has no web links to check.", "message");
    drawMap(r.map);
    drawList();
    $("steps").hidden = n === 0 || !$("settings").hidden;
    $("steps").classList.add("start");
    $("next").textContent = n === 1 ? "Show the link" : "Show first link";
  } catch (err) {
    console.warn(err);
    say("This page can't be scanned", "Chrome keeps extensions off its own pages and the Web Store. Open a normal web page and try again.", "message");
  }
  $("scan-now").disabled = false;
}

// ---------- settings ----------
function describeMode(mode) {
  $("mode-note").textContent = mode === "server"
    ? "Links are sent to the MalURLX server."
    : "Fast and private. Links stay with you, and it works offline.";
}

async function describeList() {
  const { feed } = await chrome.storage.local.get("feed");
  const hours = Math.round((Date.now() - feed?.updated) / 3600e3);
  $("list-note").textContent = !feed?.updated ? "The list of newly reported links has not been downloaded yet."
    : `${feed.links.length.toLocaleString("en")} newly reported links, updated ${hours < 1 ? "just now" : hours < 48 ? `${hours} h ago` : `${Math.round(hours / 24)} days ago`}.`;
}

(async () => {
  scan();
  const saved = await chrome.storage.local.get(["mode", "showSafe", "autoScan"]);
  const mode = saved.mode === "server" ? "server" : "device";
  document.querySelector(`input[value="${mode}"]`).checked = true;
  describeMode(mode);
  document.querySelectorAll('input[name="mode"]').forEach((input) =>
    input.addEventListener("change", async () => {
      describeMode(input.value);
      await chrome.storage.local.set({ mode: input.value });
      scan();
    }));
  for (const id of ["showSafe", "autoScan"]) {
    $(id).checked = saved[id] === true;
    $(id).addEventListener("change", async () => {
      await chrome.storage.local.set({ [id]: $(id).checked });
      if (id === "showSafe") scan();
    });
  }
  $("settings-button").addEventListener("click", () => {
    const open = $("settings").hidden;
    $("settings").hidden = !open;
    describeList();
    document.querySelector("main").hidden = open;
    $("steps").hidden = open || places.length === 0;
    $("settings-button").setAttribute("aria-expanded", open);
    $("settings-button").title = open ? "Back to the results" : "Settings";
    $("settings-button").ariaLabel = $("settings-button").title;
  });
  $("scan-now").addEventListener("click", scan);
  $("previous").addEventListener("click", () => show(current - 1));
  $("next").addEventListener("click", () => show(current + 1));
  $("clear").addEventListener("click", async () => {
    await askPage({ action: "clearPage" }).catch(() => {});
    window.close();
  });
})();
