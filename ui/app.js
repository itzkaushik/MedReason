/* ══════════════════════════════════════════════════════════════
   MedReason — app.js
   Handles: query submission, SSE event stream, result rendering
   ══════════════════════════════════════════════════════════════ */

"use strict";

// ── State ─────────────────────────────────────────────────────
let currentJobId   = null;
let eventSource    = null;
let startTime      = null;
let eventCount     = 0;
let selectedTier   = "complex";

// Pipeline stage → approximate progress %
const STAGE_PROGRESS = {
  "route":             8,
  "literature_search": 16,
  "generate_tests":    22,
  "draft":             34,
  "eliminate":         42,
  "tool_grounding":    50,
  "critique":          60,
  "revise":            70,
  "synthesize":        82,
  "verify":            90,
  "adversarial":       96,
  "complete":          100,
};

// ── DOM Ready ─────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  initTierButtons();
  initTextArea();
  initUploadZone();
});

// ── Tier Selector ──────────────────────────────────────────────
function initTierButtons() {
  document.querySelectorAll(".tier-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tier-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      selectedTier = btn.dataset.tier;
    });
  });
}

// ── Textarea char count ────────────────────────────────────────
function initTextArea() {
  const ta    = document.getElementById("queryInput");
  const count = document.getElementById("charCount");
  ta.addEventListener("input", () => {
    count.textContent = `${ta.value.length} characters`;
  });
}

// ── Upload Zone ────────────────────────────────────────────────
function initUploadZone() {
  const zone  = document.getElementById("uploadZone");
  const input = document.getElementById("fileInput");
  const list  = document.getElementById("uploadedFiles");

  zone.addEventListener("click", () => input.click());
  zone.addEventListener("keydown", e => { if (e.key === "Enter") input.click(); });

  zone.addEventListener("dragover", e => {
    e.preventDefault();
    zone.style.borderColor = "var(--c-teal)";
    zone.style.background  = "var(--c-teal-light)";
  });
  zone.addEventListener("dragleave", () => {
    zone.style.borderColor = "";
    zone.style.background  = "";
  });
  zone.addEventListener("drop", e => {
    e.preventDefault();
    zone.style.borderColor = "";
    zone.style.background  = "";
    handleFiles(e.dataTransfer.files, list);
  });
  input.addEventListener("change", () => handleFiles(input.files, list));
}

function handleFiles(files, listEl) {
  [...files].forEach(f => {
    const chip = document.createElement("span");
    chip.className   = "file-chip";
    chip.textContent = f.name;
    listEl.appendChild(chip);
  });
  showToast(`${files.length} file(s) noted. Place them in ./papers/ for ingestion.`);
}

// ── Main Entry: Start Research ─────────────────────────────────
async function startResearch() {
  const query = document.getElementById("queryInput").value.trim();
  if (!query) {
    showError("Please enter a research question.");
    return;
  }

  // Embed tier hint in query if not research tier (the engine auto-routes anyway)
  const problem = query;

  setUIRunning(true);
  resetResults();
  resetLog();
  startTime  = Date.now();
  eventCount = 0;

  try {
    const resp = await fetch("/solve", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ problem }),
    });

    if (!resp.ok) {
      const err = await resp.json().catch(() => ({ detail: resp.statusText }));
      throw new Error(err.detail || "Server error");
    }

    const { job_id } = await resp.json();
    currentJobId = job_id;

    updateHeaderStatus("running", "Running…");
    appendLog("info", `Job started: ${job_id}`);
    openEventStream(job_id);

  } catch (err) {
    setUIRunning(false);
    updateHeaderStatus("failed", "Failed");
    showError(`Could not start job: ${err.message}`);
  }
}

// ── SSE Stream ─────────────────────────────────────────────────
function openEventStream(jobId) {
  if (eventSource) eventSource.close();

  eventSource = new EventSource(`/stream/${jobId}`);

  // Generic named events
  ["stage", "warning", "safety_reroute", "info", "done"].forEach(evType => {
    eventSource.addEventListener(evType, e => {
      const data = JSON.parse(e.data);
      handleEvent(evType, data, jobId);
    });
  });

  // Fallback for 'message' events
  eventSource.onmessage = e => {
    try {
      const data = JSON.parse(e.data);
      handleEvent(data.type || "info", data, jobId);
    } catch (_) {}
  };

  eventSource.onerror = () => {
    // Connection closed server-side (normal after done) or network error
    if (eventSource.readyState === EventSource.CLOSED) return;
    appendLog("error", "Stream connection lost — polling for result…");
    eventSource.close();
    pollForResult(jobId);
  };
}

function handleEvent(evType, data, jobId) {
  eventCount++;
  document.getElementById("eventCount").textContent = `${eventCount} events`;

  const msg = data.message || "";
  appendLog(evType, msg);

  // Update progress bar
  const stageKey = extractStageKey(msg);
  if (stageKey && STAGE_PROGRESS[stageKey] !== undefined) {
    setProgress(STAGE_PROGRESS[stageKey], formatStageLabel(stageKey));
  }

  if (evType === "done") {
    eventSource.close();
    setProgress(100, "Complete");
    finishJob(jobId);
  }
}

function extractStageKey(msg) {
  // Try to match "→ route", "→ draft", etc. from stage messages
  const m = msg.match(/→\s*(\w+)/);
  if (m) return m[1].toLowerCase();
  // Also match "Searching literature", "Generating drafts", etc.
  if (msg.toLowerCase().includes("literature"))    return "literature_search";
  if (msg.toLowerCase().includes("draft"))         return "draft";
  if (msg.toLowerCase().includes("critique"))      return "critique";
  if (msg.toLowerCase().includes("synthesiz"))     return "synthesize";
  if (msg.toLowerCase().includes("verif"))         return "verify";
  if (msg.toLowerCase().includes("adversarial"))   return "adversarial";
  if (msg.toLowerCase().includes("routing"))       return "route";
  if (msg.toLowerCase().includes("tool"))          return "tool_grounding";
  return null;
}

function formatStageLabel(key) {
  return {
    route:             "Routing",
    literature_search: "Literature Search",
    generate_tests:    "Generating Tests",
    draft:             "Drafting",
    eliminate:         "Eliminating",
    tool_grounding:    "Tool Grounding",
    critique:          "Critique",
    revise:            "Revising",
    synthesize:        "Synthesizing",
    verify:            "Verifying",
    adversarial:       "Adversarial Review",
    complete:          "Complete",
  }[key] || key;
}

// ── Poll fallback ──────────────────────────────────────────────
async function pollForResult(jobId) {
  for (let i = 0; i < 120; i++) {
    await sleep(2000);
    try {
      const resp = await fetch(`/jobs/${jobId}`);
      const data = await resp.json();
      if (data.status === "complete") {
        appendLog("done", "Research complete (polled).");
        setProgress(100, "Complete");
        await finishJob(jobId);
        return;
      }
      if (data.status === "failed") {
        showError(`Job failed: ${data.error}`);
        setUIRunning(false);
        updateHeaderStatus("failed", "Failed");
        return;
      }
    } catch (_) {}
  }
  showError("Timed out waiting for result.");
  setUIRunning(false);
}

// ── Fetch & Render Final Result ────────────────────────────────
async function finishJob(jobId) {
  setUIRunning(false);
  updateHeaderStatus("complete", "Complete");

  try {
    const resp = await fetch(`/jobs/${jobId}`);
    const data = await resp.json();

    if (data.status !== "complete") {
      showError(`Job status: ${data.status} — ${data.error || ""}`);
      updateHeaderStatus("failed", "Failed");
      return;
    }

    const elapsed = ((Date.now() - startTime) / 1000).toFixed(1);
    renderResult(data.answer, jobId, elapsed, data);

    // Load graph DOT
    loadGraph(jobId);

  } catch (err) {
    showError(`Failed to load result: ${err.message}`);
  }
}

function renderResult(answer, jobId, elapsed, jobData) {
  document.getElementById("resultsEmpty").style.display  = "none";
  document.getElementById("resultBody").hidden           = false;
  document.getElementById("resultMeta").hidden           = false;
  document.getElementById("resultControls").hidden       = false;
  document.getElementById("graphSection").hidden         = false;

  // Meta chips
  document.getElementById("metaJob").textContent       = `Job: ${jobId}`;
  document.getElementById("metaTime").textContent      = `${elapsed}s`;
  document.getElementById("metaComplexity").textContent = jobData.complexity || "—";

  // Render markdown-like content
  document.getElementById("resultBody").innerHTML = simpleMarkdown(answer || "No answer returned.");

  // Scroll to results
  document.getElementById("resultBody").scrollTop = 0;
}

async function loadGraph(jobId) {
  try {
    const resp = await fetch(`/graph/${jobId}/dot`);
    if (!resp.ok) return;
    const data = await resp.json();
    if (data.dot) {
      document.getElementById("graphDot").textContent = data.dot;
    }
  } catch (_) {}
}

function toggleGraph() {
  const container = document.getElementById("graphContainer");
  const btn       = document.getElementById("graphToggleBtn");
  if (container.hidden) {
    container.hidden  = false;
    btn.textContent   = "Hide";
  } else {
    container.hidden  = true;
    btn.textContent   = "Show";
  }
}

// ── Log Helpers ────────────────────────────────────────────────
function appendLog(type, message) {
  const window_ = document.getElementById("logWindow");
  const empty   = document.getElementById("logEmpty");
  if (empty) empty.style.display = "none";

  const entry = document.createElement("div");
  entry.className = `log-entry ${type}`;

  const now    = new Date();
  const timeStr = `${String(now.getHours()).padStart(2,"0")}:${String(now.getMinutes()).padStart(2,"0")}:${String(now.getSeconds()).padStart(2,"0")}`;

  entry.innerHTML = `
    <span class="log-time">${timeStr}</span>
    <span class="log-msg">${escapeHtml(message)}</span>
  `;
  window_.appendChild(entry);
  window_.scrollTop = window_.scrollHeight;
}

function clearLog() {
  const win = document.getElementById("logWindow");
  win.innerHTML = `
    <div class="log-empty" id="logEmpty">
      <div class="log-empty-icon">⚕</div>
      <p>Activity will appear here once a research job starts.</p>
    </div>`;
  document.getElementById("eventCount").textContent = "0 events";
  eventCount = 0;
}

function resetLog() {
  clearLog();
  document.getElementById("progressTrack").hidden = false;
  setProgress(0, "Starting…");
}

// ── Progress ───────────────────────────────────────────────────
function setProgress(pct, label) {
  document.getElementById("progressFill").style.width  = `${pct}%`;
  document.getElementById("progressLabel").textContent = label;
}

// ── Results Reset ──────────────────────────────────────────────
function resetResults() {
  document.getElementById("resultsEmpty").style.display  = "flex";
  document.getElementById("resultBody").hidden           = true;
  document.getElementById("resultMeta").hidden           = true;
  document.getElementById("resultControls").hidden       = true;
  document.getElementById("graphSection").hidden         = true;
  document.getElementById("errorBanner").hidden          = true;
}

function showError(msg) {
  const banner = document.getElementById("errorBanner");
  document.getElementById("errorMessage").textContent = msg;
  banner.hidden = false;
}

// ── Header Status ──────────────────────────────────────────────
function updateHeaderStatus(state, label) {
  const dot   = document.querySelector(".status-dot");
  const lbl   = document.querySelector(".status-label");
  dot.className   = `status-dot ${state}`;
  lbl.textContent = label;
}

// ── UI Lock ────────────────────────────────────────────────────
function setUIRunning(running) {
  const btn     = document.getElementById("runBtn");
  const spinner = document.getElementById("runSpinner");
  const icon    = btn.querySelector(".run-icon");

  btn.disabled          = running;
  spinner.hidden        = !running;
  icon.style.display    = running ? "none" : "";
  btn.querySelector(".run-label").textContent = running ? "Running…" : "Run Research";
}

// ── Copy / Download ────────────────────────────────────────────
function copyResult() {
  const body = document.getElementById("resultBody");
  navigator.clipboard.writeText(body.innerText)
    .then(() => showToast("Copied to clipboard"))
    .catch(() => showToast("Copy failed — try manually"));
}

function downloadResult() {
  const body = document.getElementById("resultBody");
  const blob = new Blob([body.innerText], { type: "text/markdown" });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement("a");
  a.href     = url;
  a.download = `medreason-${currentJobId || "result"}.md`;
  a.click();
  URL.revokeObjectURL(url);
}

// ── Simple Markdown → HTML ─────────────────────────────────────
function simpleMarkdown(text) {
  return text
    // Code blocks
    .replace(/```(\w+)?\n?([\s\S]*?)```/g, (_, lang, code) =>
      `<pre><code>${escapeHtml(code.trim())}</code></pre>`)
    // Inline code
    .replace(/`([^`]+)`/g, (_, c) => `<code>${escapeHtml(c)}</code>`)
    // Bold
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    // Italic
    .replace(/\*([^*]+)\*/g, "<em>$1</em>")
    // H1
    .replace(/^# (.+)$/gm, "<h1>$1</h1>")
    // H2
    .replace(/^## (.+)$/gm, "<h2>$1</h2>")
    // H3
    .replace(/^### (.+)$/gm, "<h3>$1</h3>")
    // Blockquote
    .replace(/^> (.+)$/gm, "<blockquote>$1</blockquote>")
    // Unordered list items
    .replace(/^[\-\*] (.+)$/gm, "<li>$1</li>")
    // Ordered list items
    .replace(/^\d+\. (.+)$/gm, "<li>$1</li>")
    // Wrap consecutive <li> in <ul>
    .replace(/(<li>.*<\/li>\n?)+/g, m => `<ul>${m}</ul>`)
    // Horizontal rule
    .replace(/^---$/gm, "<hr />")
    // Paragraphs (blank line separated)
    .split(/\n{2,}/)
    .map(block => {
      if (/^<(h[1-6]|ul|ol|pre|blockquote|hr)/.test(block.trim())) return block;
      return `<p>${block.replace(/\n/g, " ").trim()}</p>`;
    })
    .join("\n");
}

// ── Utilities ─────────────────────────────────────────────────
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

function showToast(msg) {
  const t = document.createElement("div");
  t.textContent = msg;
  Object.assign(t.style, {
    position:     "fixed",
    bottom:       "24px",
    left:         "50%",
    transform:    "translateX(-50%)",
    background:   "var(--c-teal)",
    color:        "white",
    padding:      "10px 20px",
    borderRadius: "6px",
    fontSize:     "13px",
    fontFamily:   "var(--font-body)",
    fontWeight:   "500",
    zIndex:       "9999",
    boxShadow:    "0 4px 16px rgba(0,0,0,.2)",
    animation:    "fadeInUp .2s ease",
  });
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 3000);
}
