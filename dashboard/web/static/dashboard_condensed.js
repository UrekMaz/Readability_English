/* ============================================================
   NCERT Readability Dashboard — Condensed frontend logic
   ============================================================ */

const DIM_IDS = Object.keys(window.DIMENSIONS || {});
const $ = (sel) => document.querySelector(sel);

/* Maps feature heading (from RADAR_FEATURES) → condensed dimension ID.
   "Coherence" is gone — simp_ttr now carries heading "Lexical". */
const HEADING_TO_DIM = {
  "Surface":    "D1",
  "Morphology": "D2",
  "Lexical":    "D3",
  "Syntactic":  "D4",
  "Cohesion":   "D7",
};

const UI_CONFIG             = window.UI_CONFIG || {};
const SHOW_WHAT_CHANGED     = UI_CONFIG.show_what_changed !== false;

/* ── Feature filter constants (derived from server-injected RADAR_FEATURES) ── */
// All feature codes from server data
const ALL_FEATURE_CODES = new Set((window.RADAR_FEATURES || []).map(f => f.code));

// Grade-based default feature sets (server-injected).
// Returns a Set of feature codes for the given grade, falling back to all.
function _gradeDefaultSet(grade) {
  const codes = (window.GRADE_DEFAULT_FEATURES || {})[parseInt(grade, 10)];
  return codes ? new Set(codes) : new Set(ALL_FEATURE_CODES);
}

const state = {
  text: "",
  targetGrade: 5,
  predictedGrade: null,
  perFeatureCurated: {},
  perFeatureNcertBand: {},
  prevPerFeatureCurated: null,
  showNcertBand: true,
  showPrevious: true,
  activeDim: "plain",
  cachedDimHtml: {},
  inFlight: {},
  activeFeatures: _gradeDefaultSet(5), // defaults for initial grade 5
  // Session diff tracking
  originalText: null,     // text from the very first analysis this session
  viewingOriginal: false, // true when the user is previewing the original
};


/* ══════════════════════════════════════════════════════
   LOADING STATE
   ══════════════════════════════════════════════════════ */
const _progress = document.getElementById("ncert-progress");
const _fill     = document.getElementById("ncert-progress-fill");
const _overlay  = document.getElementById("loading-overlay");
const _loadSub  = document.getElementById("loading-sub");

const _loadingHints = [
  "Running NLP pipeline",
  "Parsing sentence structure",
  "Scoring vocabulary",
  "Measuring coherence",
  "Computing readability",
  "Applying NCERT bands",
];
let _hintTimer = null;

function showLoading() {
  // Progress bar: shoot to 20% immediately, drift to 85% over ~20s
  if (_progress) _progress.hidden = false;
  if (_fill) {
    _fill.classList.remove("is-waiting");
    _fill.style.transition = "none";
    _fill.style.width = "0%";
    _fill.offsetWidth;                             // force reflow
    _fill.style.transition = "width 1.2s ease";
    _fill.style.width = "22%";
    setTimeout(() => {
      if (_fill) {
        _fill.style.transition = "width 18s cubic-bezier(0.1, 0.5, 0.3, 1)";
        _fill.style.width = "85%";
        setTimeout(() => _fill?.classList.add("is-waiting"), 1300);
      }
    }, 300);
  }

  // Overlay with rotating hint text
  if (_overlay) _overlay.hidden = false;
  let hi = 0;
  _hintTimer = setInterval(() => {
    if (_loadSub) _loadSub.textContent = _loadingHints[hi % _loadingHints.length];
    hi++;
  }, 1800);
}

function hideLoading() {
  clearInterval(_hintTimer);
  // Complete the bar then fade out
  if (_fill) {
    _fill.classList.remove("is-waiting");
    _fill.style.transition = "width 0.2s ease";
    _fill.style.width = "100%";
  }
  setTimeout(() => {
    if (_progress) _progress.hidden = true;
    if (_fill) { _fill.style.transition = "none"; _fill.style.width = "0%"; }
  }, 350);
  if (_overlay) _overlay.hidden = true;
}

/* ══════════════════════════════════════════════════════
   THEME
   ══════════════════════════════════════════════════════ */
const _THEME_KEY = "ncert-dash-theme";

function applyTheme(mode) {
  document.body.classList.toggle("dark-mode",  mode === "dark");
  document.body.classList.toggle("light-mode", mode !== "dark");
  const btn = $("#theme-toggle");
  if (btn) btn.textContent = mode === "dark" ? "☀ Light" : "🌙 Dark";
  try { localStorage.setItem(_THEME_KEY, mode); } catch (_) {}
  renderRadar();
}

function initTheme() {
  let saved = "light";
  try { saved = localStorage.getItem(_THEME_KEY) || "light"; } catch (_) {}
  applyTheme(saved);
}

$("#theme-toggle")?.addEventListener("click", () => {
  applyTheme(document.body.classList.contains("dark-mode") ? "light" : "dark");
});

initTheme();


/* ══════════════════════════════════════════════════════
   HELP PANEL
   ══════════════════════════════════════════════════════ */
$("#help-toggle")?.addEventListener("click", () => {
  const panel = $("#help-panel");
  if (panel) panel.hidden = !panel.hidden;
});
$("#help-close")?.addEventListener("click", () => {
  const panel = $("#help-panel");
  if (panel) panel.hidden = true;
});


/* ══════════════════════════════════════════════════════
   WORD COUNT
   ══════════════════════════════════════════════════════ */
function updateWordCount() {
  const text = ($("#given-text")?.value || "").trim();
  const wc = text ? text.split(/\s+/).length : 0;
  const el = $("#word-count");
  if (el) el.textContent = wc === 1 ? "1 word" : `${wc} words`;
}

$("#given-text")?.addEventListener("input", () => {
  updateWordCount();
  updateDiffButtons();
  // Live-refresh the diff panel if it is already open
  const panel = $("#diff-panel");
  if (panel && !panel.hidden) renderDiff();
});

updateWordCount();


/* ══════════════════════════════════════════════════════
   DIM-TAB TOOLTIPS
   ══════════════════════════════════════════════════════ */
const DIM_TOOLTIPS = window.DIM_TOOLTIPS || {};
document.querySelectorAll(".dim-tab[data-dim]").forEach(tab => {
  const dim = tab.dataset.dim;
  if (dim && DIM_TOOLTIPS[dim]) tab.title = DIM_TOOLTIPS[dim];
});


/* ══════════════════════════════════════════════════════
   CLICK-TO-LOCATE in editor
   Clicking an annotated word/sentence highlights it in the textarea.
   ══════════════════════════════════════════════════════ */
window.highlightInTextarea = function(searchText) {
  if (!searchText) return;
  const ta = document.getElementById("given-text");
  if (!ta) return;
  const content = ta.value;
  const idx = content.indexOf(searchText);
  if (idx < 0) return;
  ta.focus({ preventScroll: true });
  ta.setSelectionRange(idx, idx + searchText.length);
  const fraction = idx / Math.max(1, content.length);
  ta.scrollTop = fraction * ta.scrollHeight;
};

document.getElementById("detail-body-curated")?.addEventListener("click", (e) => {
  const el = e.target.closest("[data-hlt-text]");
  if (el && window.highlightInTextarea) {
    window.highlightInTextarea(el.dataset.hltText);
  }
}, true);


/* ══════════════════════════════════════════════════════
   RUN ANALYSIS
   ══════════════════════════════════════════════════════ */
async function runAnalysis() {
  const ta = $("#given-text");
  const text = (ta?.value || "").trim();
  const targetGrade = parseInt($("#target-grade").value, 10);
  if (!text) { alert("Please paste or type your story first."); return; }

  // If user was previewing original, restore current before analysing
  if (state.viewingOriginal) exitOriginalPreview();

  // Store original text on the very first analysis
  if (state.originalText === null) {
    state.originalText = text;
  }

  state.text = text;
  state.targetGrade = targetGrade;
  state.cachedDimHtml = {};
  state.inFlight = {};

  const btn = $("#analyze-btn");
  btn.disabled = true;
  btn.innerHTML = '<span class="spinner"></span>Analysing…';
  showLoading();

  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, target_grade: targetGrade }),
    });
    if (!res.ok) {
      const errData = await res.json().catch(() => ({}));
      throw new Error("API error: " + res.status + (errData.error ? " — " + errData.error : ""));
    }
    const data = await res.json();

    // Capture previous state for delta displays
    if (state.perFeatureCurated && Object.keys(state.perFeatureCurated).length) {
      state.prevPerFeatureCurated = state.perFeatureCurated;
    }

    state.predictedGrade    = data.predicted_grade;
    state.perFeatureCurated = data.per_feature_curated || {};
    state.perFeatureNcertBand = data.per_feature_ncert_band || {};

    renderPredictedCard();
    renderWhatChanged();
    renderTopIssues();
    renderRadar();

    // Enable expand button now that we have radar data
    const eb = document.getElementById("radar-expand-btn");
    if (eb) { eb.disabled = false; eb.title = "Open in full view"; eb.style.opacity = ""; }

    const metaEl = $("#text-meta");
    if (metaEl) metaEl.textContent =
      `${data.word_count} words · Target Grade ${state.targetGrade}`;

    // Update diff button states after successful analysis
    updateDiffButtons();

    await renderActive({ force: true });

    // Notify other components (e.g. story reader bar) that analysis completed
    document.dispatchEvent(new CustomEvent("analysis-complete", {
      detail: { wordCount: data.word_count, targetGrade: targetGrade }
    }));
  } catch (e) {
    console.error(e);
    alert("Analysis failed: " + e.message);
  } finally {
    hideLoading();
    btn.disabled = false;
    btn.textContent = "Analyse";
  }
}


/* ══════════════════════════════════════════════════════
   PREDICTED GRADE CARD
   ══════════════════════════════════════════════════════ */
function renderPredictedCard() {
  const circle = $("#predicted-circle");
  const headline = $("#predicted-headline");
  const subEl = $("#predicted-sub");

  circle.textContent = state.predictedGrade ?? "—";
  const diff = state.predictedGrade - state.targetGrade;
  let hl;
  if (diff === 0)     hl = `Grade ${state.predictedGrade} — on target ✓`;
  else if (diff > 0)  hl = `Grade ${state.predictedGrade} — above target (too complex)`;
  else                hl = `Grade ${state.predictedGrade} — below target (too simple)`;
  headline.textContent = hl;

  subEl.innerHTML =
    `Target: <span id="predicted-target">Grade ${state.targetGrade}</span>`;

  document.querySelectorAll(".grade-strip span").forEach(s => {
    s.classList.remove("is-predicted", "is-target");
    const g = parseInt(s.dataset.g, 10);
    if (g === state.targetGrade)    s.classList.add("is-target");
    if (g === state.predictedGrade) s.classList.add("is-predicted");
  });

  circle.style.borderColor = circle.style.color =
    diff === 0 ? "var(--ok)" : diff > 0 ? "var(--over)" : "var(--under)";
}


/* ══════════════════════════════════════════════════════
   WHAT CHANGED SUMMARY
   ══════════════════════════════════════════════════════ */
function renderWhatChanged() {
  const el = $("#what-changed");
  if (!el || !SHOW_WHAT_CHANGED) return;
  if (!state.prevPerFeatureCurated || !Object.keys(state.prevPerFeatureCurated).length) {
    el.classList.remove("visible"); return;
  }
  const changes = [];
  for (const code of state.activeFeatures) {
    const cur  = state.perFeatureCurated[code];
    const prev = state.prevPerFeatureCurated[code];
    if (!cur || !prev) continue;
    const curG = cur.grade_continuous, prevG = prev.grade_continuous;
    if (curG == null || prevG == null) continue;
    const delta = curG - prevG;
    if (Math.abs(delta) < 0.3) continue;
    const band = state.perFeatureNcertBand?.[code];
    const nowInBand = band ? (curG >= band.lo && curG <= band.hi) : false;
    const label = cur.label || code;
    const sign  = delta > 0 ? "▲" : "▼";
    const good  = (delta < 0 && curG > state.targetGrade) ||
                  (delta > 0 && curG < state.targetGrade) || nowInBand;
    const col   = good ? "var(--ok)" : "var(--over)";
    changes.push(`<span style="color:${col}">${sign} ${label}</span> ${prevG.toFixed(1)}→${curG.toFixed(1)}`);
  }
  if (!changes.length) {
    el.innerHTML = '<span style="color:var(--muted)">No significant change from previous analysis.</span>';
  } else {
    el.innerHTML = "<b>What changed:</b> " + changes.join(" · ");
  }
  el.classList.add("visible");
}


/* ══════════════════════════════════════════════════════
   TOP ISSUES — out-of-NCERT-band features with dim nav
   ══════════════════════════════════════════════════════ */
function renderTopIssues() {
  const card = document.getElementById("top-issues-card");
  const body = document.getElementById("top-issues-body");
  if (!card || !body) return;

  const codes = Object.keys(state.perFeatureCurated);
  if (!codes.length) { card.style.display = "none"; return; }

  // Collect features that are outside the NCERT band for the target grade,
  // but only those in the currently active feature set.
  const issues = [];
  for (const code of codes) {
    if (!state.activeFeatures.has(code)) continue;
    const feat = state.perFeatureCurated[code];
    const band = state.perFeatureNcertBand?.[code];
    const gradeVal = feat?.grade_continuous;
    if (!band || gradeVal == null) continue;

    const tooHigh = gradeVal > band.hi;
    const tooLow  = gradeVal < band.lo;
    if (!tooHigh && !tooLow) continue;

    // How far outside the band (grade-equivalent units)
    const delta  = tooHigh ? gradeVal - band.hi : band.lo - gradeVal;
    const dimId  = HEADING_TO_DIM[feat.heading] || null;
    const dimSpec = dimId ? (window.DIMENSIONS?.[dimId] || null) : null;
    const dimLabel = dimSpec?.label || feat.heading || "";

    issues.push({ code, label: feat.label || code,
                  gradeVal, band, tooHigh, delta, dimId, dimLabel });
  }

  // Sort by severity — most out-of-band first
  issues.sort((a, b) => b.delta - a.delta);

  card.style.display = "";

  if (!issues.length) {
    body.innerHTML =
      `<div style="padding:10px 4px; font-size:12px; color:var(--ok);">` +
      `✓ All active features are within the NCERT band for Grade ${state.targetGrade}.` +
      `</div>`;
    return;
  }

  const rows = issues.map(issue => {
    const dir      = issue.tooHigh ? "over" : "under";
    const arrow    = issue.tooHigh ? "▲" : "▼";
    const badgeTxt = issue.tooHigh ? "Too complex" : "Too simple";
    const bandStr  = `${issue.band.lo.toFixed(1)}–${issue.band.hi.toFixed(1)}`;
    const deltaStr = (issue.tooHigh ? "+" : "−") + issue.delta.toFixed(1);
    const fixBtn   = issue.dimId
      ? `<button class="issue-dim-link" data-dim="${escapeHtml(issue.dimId)}"
                 title="Open ${escapeHtml(issue.dimLabel)} annotated view">
           → ${escapeHtml(issue.dimLabel)}
         </button>`
      : "";
    return `
      <div class="issue-row">
        <span class="issue-badge ${dir}">${arrow} ${badgeTxt}</span>
        <div class="issue-text">
          <b>${escapeHtml(issue.label)}</b>
          <span style="color:var(--muted); font-size:11px;">
            &nbsp;GE&nbsp;${issue.gradeVal.toFixed(1)}
            &nbsp;(band&nbsp;${bandStr},&nbsp;<span style="color:var(--${dir});">${deltaStr}</span>)
          </span>
          &nbsp;${fixBtn}
        </div>
      </div>`;
  }).join("");

  body.innerHTML = rows;

  // Wire fix buttons → switch dim-tab and load annotated view
  body.querySelectorAll(".issue-dim-link[data-dim]").forEach(btn => {
    btn.addEventListener("click", () => {
      const dimId = btn.dataset.dim;
      setActiveDim(dimId);
      renderActive();
      // Scroll annotated-view panel into view if it's offscreen (mobile / narrow)
      document.getElementById("col-detail")?.scrollIntoView({
        behavior: "smooth", block: "nearest",
      });
    });
  });
}


/* ══════════════════════════════════════════════════════
   PLOTLY RADAR
   ══════════════════════════════════════════════════════ */
function renderRadar() {
  if (typeof Plotly === "undefined") return;
  const built = buildRadarTraces();
  if (!built) {
    const ph = window.RADAR_FEATURE_LABELS || Array.from({length: 11}, () => " ");
    Plotly.newPlot("radar-plot", [{
      type: "scatterpolar", mode: "lines",
      r: ph.map(() => null), theta: ph,
      hoverinfo: "skip", showlegend: false,
      line: { color: "rgba(0,0,0,0)" },
    }], _radarLayout(320), { displayModeBar: false, responsive: true });
    return;
  }
  Plotly.newPlot("radar-plot", built.traces, _radarLayout(320), { displayModeBar: false, responsive: true });
  // If modal is open, refresh it too
  const modal = document.getElementById("radar-modal");
  if (modal && !modal.hidden) renderModalRadar();
}

function _radarLayout(height = 320) {
  const dark = document.body.classList.contains("dark-mode");
  const grid = dark ? "#2a2f3a" : "#dde3ed";
  const tick = dark ? "#9aa1ad" : "#718096";
  const axis = dark ? "#e4e6eb" : "#1a1f2e";
  return {
    polar: {
      bgcolor: "rgba(0,0,0,0)",
      radialaxis: {
        range: [1.5, 8.5], tickvals: [2, 3, 4, 5, 6, 7, 8],
        gridcolor: grid, linecolor: grid,
        tickfont: { color: tick, size: 9 },
      },
      angularaxis: {
        gridcolor: grid, linecolor: grid,
        tickfont: { color: axis, size: 10 },
      },
    },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor:  "rgba(0,0,0,0)",
    margin: { l: 80, r: 80, t: 20, b: 20 },
    showlegend: false,
    height,
  };
}

function _modalRadarLayout() {
  const dark = document.body.classList.contains("dark-mode");
  const grid = dark ? "#2a2f3a" : "#dde3ed";
  const tick = dark ? "#9aa1ad" : "#718096";
  const axis = dark ? "#e4e6eb" : "#1a1f2e";
  return {
    polar: {
      bgcolor: "rgba(0,0,0,0)",
      radialaxis: {
        range: [1.5, 8.5], tickvals: [2, 3, 4, 5, 6, 7, 8],
        gridcolor: grid, linecolor: grid,
        tickfont: { color: tick, size: 12 },
      },
      angularaxis: {
        gridcolor: grid, linecolor: grid,
        tickfont: { color: axis, size: 13 },
        ticklen: 12,
      },
    },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor:  "rgba(0,0,0,0)",
    margin: { l: 130, r: 130, t: 50, b: 50 },
    autosize: true,
    showlegend: false,
  };
}

function buildRadarTraces() {
  const allCodes = Object.keys(state.perFeatureCurated);
  if (!allCodes.length) return null;
  // Filter to only active features, maintaining original order
  const codes = allCodes.filter(c => state.activeFeatures.has(c));
  if (!codes.length) return null;
  const labels = codes.map(c => state.perFeatureCurated[c].label || c);
  const theta  = [...labels, labels[0]];
  const gradeOf = e => e == null ? null : e.grade_continuous ?? null;
  const r_cur  = [...codes, codes[0]].map(c => gradeOf(state.perFeatureCurated[c]));
  const r_bLo  = [...codes, codes[0]].map(c => state.perFeatureNcertBand[c]?.lo  ?? null);
  const r_bHi  = [...codes, codes[0]].map(c => state.perFeatureNcertBand[c]?.hi  ?? null);
  const hasBand = r_bLo.every(v => v != null);

  const dark = document.body.classList.contains("dark-mode");
  // Band colours need to be bright enough to read on both dark and light bg
  const bandLine = dark ? "rgba(180,180,180,0.70)" : "rgba(100,100,100,0.55)";
  const bandFill = dark ? "rgba(160,160,160,0.22)" : "rgba(100,100,100,0.18)";

  const traces = [];

  // 1. NCERT band (shaded region) — drawn first so everything sits on top
  if (hasBand && state.showNcertBand) {
    traces.push({ type: "scatterpolar", mode: "lines", r: r_bHi, theta,
      line: { color: bandLine, width: 1.5 },
      hoverinfo: "skip", showlegend: false });
    traces.push({ type: "scatterpolar", mode: "lines", r: r_bLo, theta,
      fill: "tonext", fillcolor: bandFill,
      line: { color: bandLine, width: 1.5 },
      hoverinfo: "skip", showlegend: false });
  }

  // 2. Current run — filled polygon in blue
  traces.push({ type: "scatterpolar", mode: "lines+markers", r: r_cur, theta,
    line: { color: "rgba(37,99,235,1)", width: 2.5 },
    marker: { color: "rgba(37,99,235,1)", size: 7 },
    fill: "toself", fillcolor: "rgba(37,99,235,0.12)" });

  // 3. Previous run — drawn ON TOP of current so it's always visible.
  //    Uses amber/orange (distinct from blue) with a dashed outline and no
  //    fill so the current polygon shows through clearly.
  if (state.showPrevious && state.prevPerFeatureCurated) {
    const prevR = [...codes, codes[0]].map(c => gradeOf(state.prevPerFeatureCurated[c]));
    if (prevR.some(v => v != null)) {
      traces.push({ type: "scatterpolar", mode: "lines+markers", r: prevR, theta,
        line: { color: "rgba(217,119,6,0.9)", width: 2, dash: "dash" },
        marker: { color: "rgba(217,119,6,0.9)", size: 5, symbol: "circle-open" },
        fill: "none",
        hoverinfo: "skip",
        name: "Previous run" });
    }
  }

  return { traces, theta };
}

function bindRadarToggles() {
  const wire = (id, key, def, onChange) => {
    const el = document.getElementById(id);
    if (!el) return;
    el.checked = def !== undefined ? def : state[key];
    state[key] = el.checked;
    el.addEventListener("change", () => {
      state[key] = el.checked;
      if (onChange) onChange();
      else renderRadar();
    });
  };
  wire("radar-toggle-ncert", "showNcertBand", true);
  wire("radar-toggle-prev",  "showPrevious",  true);
  // Modal toggles mirror the same state keys and refresh both plots
  wire("modal-toggle-ncert", "showNcertBand", true, () => { renderRadar(); renderModalRadar(); });
  wire("modal-toggle-prev",  "showPrevious",  true, () => { renderRadar(); renderModalRadar(); });
}

/* ── Radar modal ── */
function renderModalRadar() {
  if (typeof Plotly === "undefined") return;
  const plotEl = document.getElementById("radar-modal-plot");
  if (!plotEl) return;

  const built = buildRadarTraces();
  if (!built) {
    plotEl.innerHTML =
      '<div style="display:flex;align-items:center;justify-content:center;height:100%;color:var(--muted);font-size:14px;">'
      + 'Paste your story and click <b style="margin:0 5px;">Analyse</b> to see the radar.'
      + '</div>';
    return;
  }
  plotEl.innerHTML = "";   // clear any placeholder

  const layout = _modalRadarLayout();
  Plotly.newPlot(plotEl, built.traces, layout,
    { displayModeBar: false, responsive: true });
}

function openRadarModal() {
  const modal = document.getElementById("radar-modal");
  if (!modal) return;
  const mn = document.getElementById("modal-toggle-ncert");
  const mp = document.getElementById("modal-toggle-prev");
  if (mn) mn.checked = state.showNcertBand;
  if (mp) mp.checked = state.showPrevious;
  modal.removeAttribute("hidden");
  modal.style.display = "flex";
  document.body.style.overflow = "hidden";
  // Double rAF ensures the element has painted and has measurable dimensions
  // before Plotly reads them for sizing.
  requestAnimationFrame(() => requestAnimationFrame(renderModalRadar));
}

function closeRadarModal() {
  const modal = document.getElementById("radar-modal");
  if (!modal) return;
  modal.style.display = "none";
  modal.setAttribute("hidden", "");
  document.body.style.overflow = "";
}

// Expand button starts disabled; enabled after first successful analysis.
const _expandBtn = document.getElementById("radar-expand-btn");
if (_expandBtn) {
  _expandBtn.disabled = true;
  _expandBtn.title = "Run analysis first";
  _expandBtn.style.opacity = "0.45";
  _expandBtn.addEventListener("click", openRadarModal);
}

/* ── Feature filter dropdown ── */
(function initFeatureFilter() {
  const btn   = document.getElementById("feature-filter-btn");
  const panel = document.getElementById("feature-filter-panel");
  if (!btn || !panel) return;

  // Update the button label to show active/total count
  function updateBtnLabel() {
    const total  = ALL_FEATURE_CODES.size;
    const active = state.activeFeatures.size;
    btn.textContent = active === total ? "⊞ Features" : `⊞ ${active}/${total} features`;
    btn.classList.toggle("is-active", active < total);
  }

  // Sync checkbox states to match state.activeFeatures
  function syncCheckboxes() {
    panel.querySelectorAll(".feature-checkbox").forEach(cb => {
      cb.checked = state.activeFeatures.has(cb.dataset.code);
    });
    updateBtnLabel();
  }
  // Expose for grade-change handler
  window._syncFeatureCheckboxes = syncCheckboxes;

  // Initialise checkboxes to reflect grade-5 defaults (template renders all checked)
  syncCheckboxes();

  // Toggle panel visibility
  btn.addEventListener("click", (e) => {
    e.stopPropagation();
    panel.hidden = !panel.hidden;
  });

  // Close on outside click
  document.addEventListener("click", (e) => {
    if (!panel.hidden && !panel.contains(e.target) && e.target !== btn)
      panel.hidden = true;
  });

  // Feature checkbox changes
  panel.addEventListener("change", (e) => {
    if (!e.target.matches(".feature-checkbox")) return;
    const code = e.target.dataset.code;
    if (e.target.checked) state.activeFeatures.add(code);
    else                   state.activeFeatures.delete(code);
    updateBtnLabel();
    renderRadar();
  });

  // Select all / clear all
  document.getElementById("feature-filter-select-all")?.addEventListener("click", () => {
    panel.querySelectorAll(".feature-checkbox").forEach(cb => { cb.checked = true; });
    state.activeFeatures = new Set(ALL_FEATURE_CODES);
    updateBtnLabel();
    renderRadar();
  });
  document.getElementById("feature-filter-clear-all")?.addEventListener("click", () => {
    panel.querySelectorAll(".feature-checkbox").forEach(cb => { cb.checked = false; });
    state.activeFeatures = new Set();
    updateBtnLabel();
    renderRadar();
  });
})();

// When the grade selector changes, reset active features to that grade's defaults.
// The user can still add/remove via the Features panel afterwards.
function _applyGradeDefaults(grade) {
  state.activeFeatures = _gradeDefaultSet(grade);
  if (window._syncFeatureCheckboxes) window._syncFeatureCheckboxes();
  renderRadar();
}
document.getElementById("target-grade")?.addEventListener("change", (e) => {
  _applyGradeDefaults(e.target.value);
});
document.getElementById("top-target-grade")?.addEventListener("change", (e) => {
  // Keep the editor-column selector in sync
  const main = document.getElementById("target-grade");
  if (main) main.value = e.target.value;
  _applyGradeDefaults(e.target.value);
});
document.getElementById("radar-modal-close")?.addEventListener("click", closeRadarModal);
document.getElementById("radar-modal")?.addEventListener("click", (e) => {
  if (e.target === e.currentTarget) closeRadarModal();
});
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeRadarModal();
});


/* ══════════════════════════════════════════════════════
   ANNOTATED VIEW
   ══════════════════════════════════════════════════════ */
function setActiveDim(dim) {
  state.activeDim = dim;
  document.querySelectorAll(".dim-tab").forEach(t =>
    t.classList.toggle("is-active", t.dataset.dim === dim));
  const spec = window.DIMENSIONS[dim];
  $("#detail-title").textContent = spec
    ? `${spec.label.toUpperCase()} — ANNOTATED VIEW`
    : "ANNOTATED VIEW";
}

function renderActive(opts = {}) {
  if (state.activeDim === "plain") { renderPlainText(); return Promise.resolve(); }
  return renderDimension(state.activeDim, opts);
}

async function renderDimension(dim, { force = false, view = null } = {}) {
  if (!state.text) {
    $("#detail-body-curated").innerHTML =
      '<p class="muted" style="padding:14px;">Paste your story and click <b>Analyse</b> first.</p>';
    return;
  }
  const cacheKey = view ? `${dim}::${view}` : dim;
  if (!force && state.cachedDimHtml[cacheKey]) {
    setHTMLWithScripts($("#detail-body-curated"), state.cachedDimHtml[cacheKey]);
    return;
  }
  if (state.inFlight[dim]) {
    try { state.inFlight[dim].abort(); } catch (_) {}
  }
  const controller = new AbortController();
  state.inFlight[dim] = controller;
  $("#detail-body-curated").innerHTML =
    '<p style="padding:14px;"><span class="spinner"></span>Analysing this dimension…</p>';
  try {
    const params = new URLSearchParams({ condensed: "1" });
    if (view) params.set("view", view);
    const body = { text: state.text, target_grade: state.targetGrade };
    const res = await fetch(`/api/dimension/${dim}?${params}`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body), signal: controller.signal,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(`${dim}: ${res.status} ${data.error || ""}`);
    state.cachedDimHtml[cacheKey] = data.html;
    setHTMLWithScripts($("#detail-body-curated"), data.html);
  } catch (e) {
    if (e.name === "AbortError") return;
    $("#detail-body-curated").innerHTML =
      `<pre style="color:var(--over);white-space:pre-wrap;font-size:12px;padding:14px;">${escapeHtml(e.message)}</pre>`;
  } finally {
    if (state.inFlight[dim] === controller) delete state.inFlight[dim];
  }
}

window.openDimensionWithView = (dim, view) => {
  setActiveDim(dim); return renderDimension(dim, { view, force: true });
};

function renderPlainText() {
  const esc = s => s.replace(/&/g,"&amp;").replace(/</g,"&lt;");
  const t = state.text || $("#given-text").value;
  if (!t) {
    $("#detail-body-curated").innerHTML =
      '<p class="muted" style="padding:18px;">Paste your story and click <b>Analyse</b> to see it here.</p>';
    return;
  }
  $("#detail-body-curated").innerHTML =
    `<div class="story-formatted">${esc(formatStoryText(t))}</div>`;
}


/* ══════════════════════════════════════════════════════
   SESSION DIFF — track & show changes from original
   ══════════════════════════════════════════════════════ */

/* Split text into sentences on .  !  ? followed by space or end-of-string.
   Keeps the terminating punctuation attached to its sentence. */
function splitSentences(text) {
  // Split on sentence-ending punctuation; keep the delimiter with the sentence.
  const parts = text.split(/(?<=[.!?])\s+/);
  return parts.map(s => s.trim()).filter(s => s.length > 0);
}

/* LCS on two arrays; returns [m+1][n+1] table. */
function lcsTable(a, b) {
  const m = a.length, n = b.length;
  const dp = Array.from({ length: m + 1 }, () => new Int32Array(n + 1));
  for (let i = m - 1; i >= 0; i--)
    for (let j = n - 1; j >= 0; j--)
      dp[i][j] = a[i] === b[j]
        ? dp[i+1][j+1] + 1
        : Math.max(dp[i+1][j], dp[i][j+1]);
  return dp;
}

/* Sentence-level diff.  Returns array of {type:'same'|'del'|'add', text}.
   Always emits del before add (prefer advancing i over j when tied). */
function sentenceDiff(origText, curText) {
  const a = splitSentences(origText);
  const b = splitSentences(curText);
  if (a.length === 0) return b.map(t => ({ type: "add", text: t }));
  if (b.length === 0) return a.map(t => ({ type: "del", text: t }));

  const dp = lcsTable(a, b);
  const result = [];
  let i = 0, j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) {
      result.push({ type: "same", text: a[i] }); i++; j++;
    } else if (i < a.length && (j >= b.length || dp[i+1][j] >= dp[i][j+1])) {
      result.push({ type: "del", text: a[i] }); i++;
    } else {
      result.push({ type: "add", text: b[j] }); j++;
    }
  }
  return result;
}

/* Split sentence into words for inline diff. */
function tokeniseWords(text) {
  return text.trim().split(/\s+/).filter(w => w.length > 0);
}

/* Word-level diff on two sentence strings.
   Returns tokens: {type:'same'|'del'|'add', text}. */
function wordDiffSents(origSent, newSent) {
  const a = tokeniseWords(origSent);
  const b = tokeniseWords(newSent);
  const dp = lcsTable(a, b);
  const result = [];
  let i = 0, j = 0;
  while (i < a.length || j < b.length) {
    if (i < a.length && j < b.length && a[i] === b[j]) {
      result.push({ type: "same", text: a[i] }); i++; j++;
    } else if (j < b.length && (i >= a.length || dp[i][j+1] >= dp[i+1][j])) {
      result.push({ type: "add",  text: b[j] }); j++;
    } else {
      result.push({ type: "del",  text: a[i] }); i++;
    }
  }
  return result;
}

function renderDiff() {
  const orig = state.originalText;
  const cur  = ($("#given-text")?.value || "").trim();
  if (!orig || !cur) return;

  const hunks = sentenceDiff(orig, cur);
  const esc   = t => t.replace(/&/g,"&amp;").replace(/</g,"&lt;");

  let html = "";
  let k = 0;
  while (k < hunks.length) {
    const h = hunks[k];

    if (h.type === "same") {
      html += `<span class="diff-same">${esc(h.text)} </span>`;
      k++;

    } else {
      // Collect a run of consecutive dels then adds
      const dels = [], adds = [];
      while (k < hunks.length && hunks[k].type === "del") { dels.push(hunks[k].text); k++; }
      while (k < hunks.length && hunks[k].type === "add") { adds.push(hunks[k].text); k++; }

      // Pair dels[i] with adds[i] in order; leftovers become lone blocks
      const pairs = Math.min(dels.length, adds.length);
      for (let p = 0; p < pairs; p++) {
        const oldSent = dels[p], newSent = adds[p];
        const wtoks   = wordDiffSents(oldSent, newSent);
        const nChanged = wtoks.filter(t => t.type !== "same").length;

        if (nChanged > 3) {
          html += `<div class="diff-hunk">`
                + `<div class="diff-del-block">${esc(oldSent)}</div>`
                + `<div class="diff-add-block">${esc(newSent)}</div>`
                + `</div>`;
        } else {
          let sentHtml = "";
          for (const tok of wtoks) {
            const e = esc(tok.text);
            if      (tok.type === "same") sentHtml += e + " ";
            else if (tok.type === "del")  sentHtml += `<span class="diff-del-inline">${e}</span> `;
            else                          sentHtml += `<span class="diff-add-inline">${e}</span> `;
          }
          html += `<span class="diff-inline-sent">${sentHtml.trimEnd()}</span> `;
        }
      }
      for (let p = pairs; p < dels.length; p++)
        html += `<div class="diff-del-block diff-del-only">${esc(dels[p])}</div>`;
      for (let p = pairs; p < adds.length; p++)
        html += `<div class="diff-add-block diff-add-only">${esc(adds[p])}</div>`;
    }
  }

  const content = document.getElementById("diff-content");
  if (content) content.innerHTML = html || '<span class="muted">No changes detected.</span>';
}

function updateDiffButtons() {
  const viewOrigBtn = $("#btn-view-original");
  const showDiffBtn = $("#btn-show-diff");
  if (!viewOrigBtn || !showDiffBtn) return;

  const hasOrig = state.originalText !== null;
  const curText = ($("#given-text")?.value || "").trim();
  const hasChange = hasOrig && curText !== state.originalText;

  viewOrigBtn.disabled = !hasOrig;
  showDiffBtn.disabled = !hasChange;

  if (!hasChange) {
    viewOrigBtn.title = hasOrig ? "No changes made yet" : "Analyse your story first";
    showDiffBtn.title = hasOrig ? "No changes made yet" : "Analyse your story first";
  } else {
    viewOrigBtn.title = "View the story as it was when first analysed";
    showDiffBtn.title = "Show what you added and removed";
  }
}

/* View original: temporarily replace textarea content */
function enterOriginalPreview() {
  if (!state.originalText) return;
  const ta = $("#given-text");
  if (!ta) return;
  ta._savedCurrent = ta.value;
  ta.value = state.originalText;
  ta.style.background = "rgba(220,38,38,0.04)";
  ta.style.borderLeft  = "3px solid var(--over)";
  ta.readOnly = true;
  const btn = $("#btn-view-original");
  if (btn) { btn.textContent = "Back to current"; btn.classList.add("is-active"); }
  state.viewingOriginal = true;
}

function exitOriginalPreview() {
  const ta = $("#given-text");
  if (!ta) return;
  if (ta._savedCurrent !== undefined) ta.value = ta._savedCurrent;
  ta.style.background = "";
  ta.style.borderLeft  = "";
  ta.readOnly = false;
  const btn = $("#btn-view-original");
  if (btn) { btn.textContent = "View original"; btn.classList.remove("is-active"); }
  state.viewingOriginal = false;
  updateWordCount();
}

$("#btn-view-original")?.addEventListener("click", () => {
  if (state.viewingOriginal) exitOriginalPreview();
  else enterOriginalPreview();
});

$("#btn-show-diff")?.addEventListener("click", () => {
  const panel = $("#diff-panel");
  if (!panel) return;
  if (panel.hidden) {
    renderDiff();
    panel.hidden = false;
    $("#btn-show-diff").textContent  = "Hide changes";
    $("#btn-show-diff").classList.add("is-active");
  } else {
    panel.hidden = true;
    $("#btn-show-diff").textContent = "Show changes";
    $("#btn-show-diff").classList.remove("is-active");
  }
});

$("#btn-close-diff")?.addEventListener("click", () => {
  const panel = $("#diff-panel");
  if (panel) panel.hidden = true;
  const btn = $("#btn-show-diff");
  if (btn) { btn.textContent = "Show changes"; btn.classList.remove("is-active"); }
});


/* ══════════════════════════════════════════════════════
   TEXT FORMATTING
   ══════════════════════════════════════════════════════ */

/**
 * Format raw story text for clean reading:
 *   • each sentence on its own line
 *   • blank line between paragraphs
 *
 * Input text may have paragraph breaks (2+ newlines), single newlines
 * used as soft wraps, or be one continuous blob.
 */
function formatStoryText(raw) {
  if (!raw) return '';

  // Split on explicit paragraph breaks (2+ newlines)
  const paras = raw.split(/\n{2,}/);

  return paras.map(para => {
    // Collapse internal single newlines → space (soft-wrap artefacts)
    para = para.replace(/\n/g, ' ').replace(/  +/g, ' ').trim();
    if (!para) return null;

    // Break at sentence boundaries:
    // after  . ! ?  (optionally followed by closing quotes / brackets)
    // when the next char is a space + uppercase letter, opening quote, or EOL
    return para.replace(
      /([.!?]['")’”‘“]*)\s+(?=[A-Z“"'‘])/g,
      '$1\n'
    );
  })
  .filter(Boolean)
  .join('\n\n');
}

/* ══════════════════════════════════════════════════════
   UTILITIES
   ══════════════════════════════════════════════════════ */
function setHTMLWithScripts(el, html) {
  el.innerHTML = html;
  el.querySelectorAll("script").forEach(old => {
    const fresh = document.createElement("script");
    if (old.src) fresh.src = old.src;
    else         fresh.textContent = old.textContent;
    old.parentNode.replaceChild(fresh, old);
  });
}

function escapeHtml(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}


/* ══════════════════════════════════════════════════════
   STORY TOP BAR — input → reader transition
   ══════════════════════════════════════════════════════ */
(function () {
  const inputZone   = document.getElementById("story-input-zone");
  const readerBar   = document.getElementById("story-reader-bar");
  const readerPanel = document.getElementById("story-reader-panel");
  const readerText  = document.getElementById("story-reader-text");
  const readerMeta  = document.getElementById("story-reader-meta");
  const readerToggle= document.getElementById("story-reader-toggle");
  const topTA       = document.getElementById("story-top-textarea");
  const topGrade    = document.getElementById("top-target-grade");
  const topBtn      = document.getElementById("top-analyze-btn");

  if (!topBtn) return;

  const esc = s => s.replace(/&/g,"&amp;").replace(/</g,"&lt;");

  // Collapse input zone → show compact reader bar after analysis
  function switchToReaderMode(text, grade) {
    inputZone.hidden  = true;
    readerBar.hidden  = false;
    const wc = text.trim().split(/\s+/).filter(Boolean).length;
    readerMeta.textContent = `${wc} word${wc !== 1 ? "s" : ""} · Target Grade ${grade}`;
    readerText.innerHTML = `<div class="story-formatted">${esc(formatStoryText(text))}</div>`;
  }

  // Toggle the expanded story reader
  readerToggle?.addEventListener("click", () => {
    const open = !readerPanel.hidden;
    readerPanel.hidden = open;
    readerToggle.textContent = open ? "▼ Read story" : "▲ Hide story";
    readerToggle.classList.toggle("is-open", !open);
  });

  // Top-bar Analyse button — copy text+grade to editor column, then analyse
  topBtn.addEventListener("click", async () => {
    const text  = (topTA?.value || "").trim();
    const grade = topGrade?.value || "5";
    if (!text) { topTA?.focus(); return; }

    // Populate the editor column textarea + grade selector.
    // Pre-format with sentence-per-line so editing view is clean too.
    const editorTA    = document.getElementById("given-text");
    const gradeSelect = document.getElementById("target-grade");
    if (editorTA)    { editorTA.value = formatStoryText(text); updateWordCount(); }
    if (gradeSelect) gradeSelect.value = grade;

    switchToReaderMode(text, grade);
    await runAnalysis();
  });

  // Ctrl/Cmd+Enter in top textarea
  topTA?.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") topBtn.click();
  });

  // When user re-analyses from the editor column, keep reader meta in sync
  const _origRunAnalysis = window._runAnalysisHook;
  document.addEventListener("analysis-complete", (e) => {
    if (readerBar.hidden) return; // still in input mode, nothing to update
    const wc  = (e.detail?.wordCount) || 0;
    const g   = (e.detail?.targetGrade) || document.getElementById("target-grade")?.value || "5";
    if (wc) readerMeta.textContent = `${wc} word${wc !== 1 ? "s" : ""} · Target Grade ${g}`;
    // Refresh story text in case user edited in the editor column
    const cur = (document.getElementById("given-text")?.value || "").trim();
    if (cur) {
      readerText.innerHTML = `<div class="story-formatted">${esc(formatStoryText(cur))}</div>`;
    }
  });
})();

/* ══════════════════════════════════════════════════════
   EDITOR PANEL — show / hide
   ══════════════════════════════════════════════════════ */
(function () {
  const editor   = document.getElementById("col-editor");
  const divider  = document.getElementById("divider-2");
  const closeBtn = document.getElementById("editor-close-btn");
  const openBtn  = document.getElementById("editor-open-btn");
  if (!editor || !closeBtn || !openBtn) return;

  function setEditorVisible(visible) {
    editor.classList.toggle("is-hidden",  !visible);
    if (divider) divider.classList.toggle("is-hidden", !visible);
    openBtn.hidden = visible;
    try { localStorage.setItem("editor-visible", visible ? "1" : "0"); } catch {}
  }

  // Always start hidden on every page load
  setEditorVisible(false);

  // Auto-open once after the first successful analysis
  document.addEventListener("analysis-complete", () => setEditorVisible(true), { once: true });

  closeBtn.addEventListener("click", () => setEditorVisible(false));
  openBtn.addEventListener("click",  () => setEditorVisible(true));
})();

/* ══════════════════════════════════════════════════════
   EVENT WIRING
   ══════════════════════════════════════════════════════ */
$("#analyze-btn").addEventListener("click", runAnalysis);

document.querySelectorAll(".dim-tab").forEach(tab => {
  tab.addEventListener("click", () => { setActiveDim(tab.dataset.dim); renderActive(); });
});

$("#given-text")?.addEventListener("keydown", e => {
  if ((e.metaKey || e.ctrlKey) && e.key === "Enter") runAnalysis();
});

bindRadarToggles();
renderRadar();
updateDiffButtons();
