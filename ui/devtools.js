/* ══════════════════════════════════════════════════════════════
   MedReason — dev.js
   Developer Tools Panel: Phase 7 stage testing & graph inspection
   All functions are prefixed dev* to avoid collision with app.js
   ══════════════════════════════════════════════════════════════ */

"use strict";

// ── Panel visibility ───────────────────────────────────────────
let _devOpen          = false;
let _devMetricsTimer  = null;
const _DEV_POLL_MS    = 4000;   // auto-refresh graph metrics every 4 s

function toggleDevTools() {
  _devOpen = !_devOpen;
  const panel   = document.getElementById("devtoolsPanel");
  const chevron = document.getElementById("devtoolsChevron");
  const bar     = document.getElementById("devtoolsBar");

  panel.hidden    = !_devOpen;
  chevron.textContent = _devOpen ? "▲" : "▼";
  bar.classList.toggle("devtools-bar-open", _devOpen);

  if (_devOpen) {
    devRefreshMetrics();
    _devMetricsTimer = setInterval(devRefreshMetrics, _DEV_POLL_MS);
    panel.scrollIntoView({ behavior: "smooth", block: "start" });
  } else {
    clearInterval(_devMetricsTimer);
    _devMetricsTimer = null;
  }
}

// ── Dev log ────────────────────────────────────────────────────
function devLog(type, msg) {
  const log = document.getElementById("devLog");
  const empty = log.querySelector(".dev-log-empty");
  if (empty) empty.remove();

  const row  = document.createElement("div");
  row.className = `dev-log-entry dev-log-${type}`;

  const ts = new Date().toLocaleTimeString("en-GB", { hour12: false });
  row.innerHTML = `<span class="dev-log-ts">${ts}</span> ${devEscHtml(msg)}`;
  log.appendChild(row);
  log.scrollTop = log.scrollHeight;
}

// ── Generic fetch helper ────────────────────────────────────────
async function devFetch(path, opts = {}) {
  try {
    const res  = await fetch(path, opts);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || res.statusText);
    return data;
  } catch (err) {
    devLog("error", `${path}: ${err.message}`);
    throw err;
  }
}

// ── Disable / re-enable a button during async call ─────────────
function devWithLoading(btn, fn) {
  return async () => {
    btn.disabled = true;
    const origText = btn.innerHTML;
    btn.innerHTML = `<span class="dev-spinner"></span> Running…`;
    try {
      await fn();
    } finally {
      btn.disabled  = false;
      btn.innerHTML = origText;
    }
  };
}

// ══════════════════════════════════════════════════════════════
// PIPELINE CONTROLS
// ══════════════════════════════════════════════════════════════

async function devRunPipeline() {
  const query = document.getElementById("devQuery").value.trim();
  if (!query) { devLog("warn", "Please enter a query."); return; }

  devLog("info", `▶ run_pipeline: "${query.slice(0, 60)}…"`);

  try {
    const data = await devFetch("/dev/run_pipeline", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ query }),
    });
    devLog("done", `Pipeline complete. Preview: "${(data.answer_preview || "").slice(0, 120)}"`);
    devLog("info", `Graph: ${data.summary.graph_nodes} nodes, ${data.summary.graph_edges} edges`);
    devRefreshMetrics();
  } catch (_) {}
}

async function devGenerateHypotheses() {
  const query = document.getElementById("devQuery").value.trim();
  if (!query) { devLog("warn", "Please enter a query."); return; }

  devLog("info", `[P7-A] generate_hypotheses: "${query.slice(0, 60)}…"`);

  try {
    const data = await devFetch("/dev/generate_hypotheses", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ query }),
    });

    const list = document.getElementById("devHypothesisList");
    const box  = document.getElementById("devHypothesisOutput");

    list.innerHTML = "";
    (data.paths || []).forEach(p => {
      const item = document.createElement("div");
      item.className = "dev-path-item";
      item.innerHTML = `
        <span class="dev-path-id">${devEscHtml(p.id)}</span>
        <span class="dev-path-text">${devEscHtml(p.text)}</span>
      `;
      list.appendChild(item);
    });
    box.hidden = false;

    devLog("done", `Generated ${data.paths.length} hypothesis paths`);
    devRefreshMetrics();
  } catch (_) {}
}

async function devEvidenceGathering() {
  devLog("info", "[P7-B] evidence_gathering…");

  try {
    const data = await devFetch("/dev/evidence_gathering", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body:   "{}",
    });
    devLog("done", `Evidence gathered. Graph: ${data.graph_nodes} nodes, ${data.graph_edges} edges`);
    devRefreshMetrics();
  } catch (_) {}
}

async function devHypothesisScoring() {
  devLog("info", "[P7-C] hypothesis_scoring…");

  try {
    const data = await devFetch("/dev/hypothesis_scoring", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body:   "{}",
    });

    const list = document.getElementById("devScoringList");
    const box  = document.getElementById("devScoringOutput");

    list.innerHTML = "";

    const all = [
      ...(data.active_paths  || []).map(p => ({ ...p, pruned: false })),
      ...(data.pruned_paths  || []).map(p => ({ ...p, pruned: true  })),
    ].sort((a, b) => b.score - a.score);

    all.forEach(p => {
      const item = document.createElement("div");
      item.className = `dev-path-item ${p.pruned ? "dev-path-pruned" : "dev-path-active"}`;
      item.innerHTML = `
        <span class="dev-path-id">${devEscHtml(p.id)}</span>
        <span class="dev-path-score">${(p.score || 0).toFixed(3)}</span>
        <span class="dev-path-status">${p.pruned ? "pruned" : "active"}</span>
        <span class="dev-path-text">${devEscHtml(p.text)}</span>
      `;
      list.appendChild(item);
    });
    box.hidden = false;

    devLog("done",
      `Beam cut: ${(data.active_paths || []).length} active, ` +
      `${(data.pruned_paths || []).length} pruned`);
  } catch (_) {}
}

// ══════════════════════════════════════════════════════════════
// GRAPH TOOLS
// ══════════════════════════════════════════════════════════════

async function devAddSignal() {
  const claim      = document.getElementById("devClaim").value.trim();
  const study_type = document.getElementById("devStudyType").value;
  const citation   = document.getElementById("devCitation").value.trim();

  if (!claim) { devLog("warn", "Enter a claim before injecting."); return; }

  devLog("info", `⊕ add_signal [${study_type}]: "${claim.slice(0, 60)}…"`);

  try {
    const data = await devFetch("/dev/add_signal", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ claim, study_type, citation }),
    });

    document.getElementById("devSignalJson").textContent =
      JSON.stringify({
        id:             data.node_id,
        status:         data.node_status,
        evidence_weight: data.evidence_weight,
        study_types:    data.study_types,
        citations:      data.citations,
        is_canonical:   data.is_canonical,
        total_nodes:    data.total_graph_nodes,
      }, null, 2);
    document.getElementById("devSignalOutput").hidden = false;

    devLog("done",
      `Node ${data.node_id} | status=${data.node_status} | ` +
      `weight=${(data.evidence_weight || 0).toFixed(2)} | ` +
      `total=${data.total_graph_nodes} nodes`);

    devRefreshMetrics();
  } catch (_) {}
}

async function devLoadGraphviz() {
  devLog("info", "◈ Loading Graphviz DOT…");

  try {
    const data = await devFetch("/dev/graphviz");
    const pre  = document.getElementById("devDotText");
    const box  = document.getElementById("devDotOutput");

    pre.textContent = data.dot || "(empty)";
    box.hidden = false;

    devLog("done", `DOT loaded (${(data.dot || "").length} chars)`);
  } catch (_) {}
}

// ══════════════════════════════════════════════════════════════
// GRAPH METRICS
// ══════════════════════════════════════════════════════════════

async function devRefreshMetrics() {
  try {
    const data = await devFetch("/dev/graph_stats");

    const set = (id, val) => {
      const el = document.getElementById(id);
      if (el) el.textContent = val ?? "–";
    };

    set("dmTotal",      data.nodes     ?? 0);
    set("dmEdges",      data.edges     ?? 0);
    set("dmCanonical",  data.canonical ?? 0);
    set("dmVerified",   data.verified  ?? 0);
    set("dmCandidate",  data.candidate ?? 0);
    set("dmContested",  data.contested ?? 0);
    set("dmSuperseded", data.superseded ?? 0);
    set("dmHypothesis", data.hypothesis ?? 0);

    const age = document.getElementById("devMetricAge");
    if (age) {
      const ts = new Date().toLocaleTimeString("en-GB", { hour12: false });
      age.textContent = `Updated ${ts}`;
    }

    // Pulse the indicator briefly
    const pulse = document.getElementById("devMetricPulse");
    if (pulse) {
      pulse.classList.add("dev-pulse-active");
      setTimeout(() => pulse.classList.remove("dev-pulse-active"), 600);
    }
  } catch (_) {
    // silently skip metric refresh failures — endpoint may not yet be active
  }
}

// ── Utility ────────────────────────────────────────────────────
function devEscHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ── Update STAGE_PROGRESS in app.js-land with Phase 7 stages ──
// app.js defines STAGE_PROGRESS at module scope; we extend it here
// after both scripts have loaded.
document.addEventListener("DOMContentLoaded", () => {
  if (typeof STAGE_PROGRESS !== "undefined") {
    STAGE_PROGRESS["generate_hypotheses"] = 20;
    STAGE_PROGRESS["evidence_gathering"]  = 45;
    STAGE_PROGRESS["hypothesis_scoring"]  = 65;
  }
});
