/**
 * llm_suggest.js — Sentence-level LLM suggestion panel.
 *
 * A "✨ Suggest" pill is injected into the dim-tabs bar whenever a dimension
 * with LLM prompts (D1–D7) is active.  Clicking it opens a <dialog> (non-modal)
 * positioned at the bottom-right of the screen.
 *
 * Workflow:
 *   1. Teacher switches to a dimension tab → pill appears.
 *   2. Clicks "✨ Suggest" → dialog opens, prompt dropdown pre-filled for that dim.
 *   3. Clicks "Generate" → NLP flagger picks sentences, LLM returns alternatives.
 *   4. "Original" div in each card → highlights that sentence in the editor.
 *   5. Teacher selects an alternative (radio) and clicks "✓ Accept" → replaces text.
 *   6. Teacher clicks Analyse when ready (no auto-analyse on accept).
 */
(function () {
  'use strict';

  if (!window.UI_CONFIG || !window.UI_CONFIG.enable_llm_suggestions) return;

  // ── Prompt types per dimension ─────────────────────────────────────────────

  const DIM_PROMPTS = {
    D1: [
      { id: 'd1_simplify',   label: 'Simplify — fewer syllables / shorter words' },
      { id: 'd1_complexify', label: 'Complexify — more syllables / longer words' },
    ],
    D2: [
      { id: 'd2_simplify',   label: 'Simplify — reduce affix complexity' },
      { id: 'd2_complexify', label: 'Complexify — richer morphology' },
    ],
    D3: [
      { id: 'd3_simplify',   label: 'Simplify — replace hard words (AoA)' },
      { id: 'd3_complexify', label: 'Complexify — enrich vocabulary' },
    ],
    D4: [
      { id: 'd4_length_simplify',   label: 'Shorten — split long sentences' },
      { id: 'd4_length_complexify', label: 'Lengthen — merge / extend sentences' },
      { id: 'd4_depth_simplify',    label: 'Simplify — reduce clause depth' },
      { id: 'd4_depth_complexify',  label: 'Complexify — add subordinate clauses' },
    ],
    D7: [
      { id: 'd7_improve_flow', label: 'Improve flow — add connectives' },
      { id: 'd7_add_variety',  label: 'Add variety — upgrade simple connectives' },
    ],
  };

  // ── DOM refs ───────────────────────────────────────────────────────────────

  const dlg      = document.getElementById('sdlg');
  const closeBtn = document.getElementById('sdlg-close');
  const titleEl  = document.getElementById('sdlg-title');
  const promptSel = document.getElementById('sdlg-sel');
  const freeWrap  = document.getElementById('sdlg-free');
  const freeInput = document.getElementById('sdlg-free-ta');
  const genBtn    = document.getElementById('sdlg-gen');
  const statusEl  = document.getElementById('sdlg-status');
  const cardsEl   = document.getElementById('sdlg-cards');

  if (!dlg || !promptSel || !genBtn || !cardsEl) return;

  let currentDim = null;
  let busy = false;   // one /api/suggest request in flight at a time

  // ── Inject trigger pill into dim-tabs ─────────────────────────────────────

  const dimTabsEl = document.getElementById('dim-tabs');
  let triggerBtn  = null;
  if (dimTabsEl) {
    triggerBtn = document.createElement('button');
    triggerBtn.className   = 'suggest-trigger-btn';
    triggerBtn.textContent = '✨ Suggest';
    // Always rendered, so the panel is discoverable without first guessing
    // which tabs support it.  Disabled until a dimension with prompts is
    // active (see updateForDim).
    triggerBtn.hidden      = false;
    triggerBtn.disabled    = true;
    triggerBtn.title       = 'Pick a dimension tab (Surface, Morphology, '
                           + 'Lexical, Syntactic or Coherence) to get edit '
                           + 'suggestions';
    triggerBtn.addEventListener('click', () => {
      dlg.open ? closeDlg() : openDlg();
    });
    dimTabsEl.appendChild(triggerBtn);
  }

  // ── Open / close ───────────────────────────────────────────────────────────

  function openDlg() {
    dlg.show();   // non-modal — teacher can still interact with the editor
    if (triggerBtn) triggerBtn.classList.add('is-open');
  }

  function closeDlg() {
    dlg.close();
    if (triggerBtn) triggerBtn.classList.remove('is-open');
    clearAnnotatedMarks();
  }

  closeBtn.addEventListener('click', closeDlg);

  // ── Free-prompt visibility ────────────────────────────────────────────────

  promptSel.addEventListener('change', () => {
    if (freeWrap) freeWrap.hidden = (promptSel.value !== 'free');
  });

  // ── Update for the active dimension ───────────────────────────────────────

  function updateForDim(dim) {
    const prompts = DIM_PROMPTS[dim];

    if (!prompts) {
      // Dimension has no LLM prompts — keep the pill visible but inert, so the
      // feature stays discoverable instead of vanishing.
      if (triggerBtn) {
        triggerBtn.disabled = true;
        triggerBtn.title    = 'No edit suggestions for this tab — pick '
                            + 'Surface, Morphology, Lexical, Syntactic or '
                            + 'Coherence';
      }
      closeDlg();
      currentDim = null;
      return;
    }

    if (triggerBtn) {
      triggerBtn.disabled = false;
      triggerBtn.title    = 'Open / close suggestion panel';
    }

    if (dim !== currentDim) {
      currentDim = dim;

      // Rebuild dropdown
      promptSel.innerHTML = '';
      prompts.forEach(p => {
        const o = document.createElement('option');
        o.value = p.id;
        o.textContent = p.label;
        promptSel.appendChild(o);
      });
      const freeOpt = document.createElement('option');
      freeOpt.value       = 'free';
      freeOpt.textContent = '✏️  Free prompt…';
      promptSel.appendChild(freeOpt);

      if (freeWrap) freeWrap.hidden = true;
      cardsEl.innerHTML = '';
      setStatus('');
      if (titleEl) titleEl.textContent = `✨  ${dim} — Suggest Edits`;
    }

    // Auto-open when switching to a supported dimension
    openDlg();
  }

  // ── Listen to dim-tab clicks ───────────────────────────────────────────────

  if (dimTabsEl) {
    dimTabsEl.addEventListener('click', (e) => {
      const tab = e.target.closest('.dim-tab');
      if (!tab) return;
      updateForDim(tab.dataset.dim);
    }, true);   // capture phase
  }

  // ── Helpers ────────────────────────────────────────────────────────────────

  function setStatus(msg, isErr) {
    if (!statusEl) return;
    statusEl.textContent = msg;
    statusEl.className = 'sdlg-status' + (isErr ? ' is-err' : '');
  }

  function setLoading(on) {
    genBtn.disabled  = on;
    genBtn.innerHTML = on
      ? '<span class="suggest-spinner"></span>Generating…'
      : 'Generate';
  }

  function highlightInEditor(text) {
    if (text && typeof window.highlightInTextarea === 'function')
      window.highlightInTextarea(text);
  }

  // ── Word-level diff ────────────────────────────────────────────────────────

  function buildDiffHtml(origText, altText) {
    const esc = s => s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');

    function markWords(raw, wordSet, cls) {
      return esc(raw).replace(/\b([A-Za-zÀ-ÿ'-]+)\b/g, (m) =>
        (wordSet.has(m.toLowerCase()) ? `<mark class="${cls}">${m}</mark>` : m));
    }

    const origSet = new Set((origText.match(/\b[A-Za-z'-]+\b/g) || []).map(w => w.toLowerCase()));
    const altSet  = new Set((altText.match(/\b[A-Za-z'-]+\b/g) || []).map(w => w.toLowerCase()));
    const removed = new Set([...origSet].filter(w => !altSet.has(w)  && w.length > 2));
    const added   = new Set([...altSet].filter(w =>  !origSet.has(w) && w.length > 2));

    return {
      origHtml: markWords(origText, removed, 'diff-del'),
      altHtml:  markWords(altText,  added,   'diff-add'),
    };
  }

  // ── Annotated-view flagging ────────────────────────────────────────────────

  function markAnnotatedSentences(originals) {
    clearAnnotatedMarks();
    const body = document.getElementById('detail-body-curated');
    if (!body || !originals || originals.length === 0) return;

    const normed = originals.map(s => s.trim().toLowerCase());

    // Content-word spans carry data-context = containing sentence text
    body.querySelectorAll('[data-context]').forEach(span => {
      const ctx = (span.dataset.context || '').toLowerCase();
      if (normed.some(orig => ctx.includes(orig.slice(0, 80)) || orig.includes(ctx.slice(0, 80)))) {
        span.classList.add('suggest-flagged');
      }
    });

    // Function-word spans have only data-hlt-text — match significant words
    const flaggedWords = new Set(normed.flatMap(s => (s.match(/\b[a-z]{4,}\b/g) || [])));
    body.querySelectorAll('[data-hlt-text]:not([data-context])').forEach(span => {
      const w = (span.dataset.hltText || '').toLowerCase().replace(/[^a-z]/g, '');
      if (w.length >= 4 && flaggedWords.has(w)) span.classList.add('suggest-flagged');
    });
  }

  function clearAnnotatedMarks() {
    document.getElementById('detail-body-curated')
      ?.querySelectorAll('.suggest-flagged')
      .forEach(el => el.classList.remove('suggest-flagged'));
  }

  function applyReplacement(original, replacement) {
    const ta = document.getElementById('given-text');
    if (!ta) return false;
    const val = ta.value;
    let idx = val.indexOf(original);
    if (idx === -1) idx = val.indexOf(original.trim());
    if (idx === -1) return false;
    const len = (val.indexOf(original) !== -1) ? original.length : original.trim().length;
    ta.value = val.slice(0, idx) + replacement + val.slice(idx + len);
    ta.dispatchEvent(new Event('input', { bubbles: true }));
    ta.focus({ preventScroll: false });
    ta.setSelectionRange(idx, idx + replacement.length);
    ta.scrollTop = (idx / Math.max(1, ta.value.length)) * ta.scrollHeight;
    return true;
  }

  // ── Build one suggestion card ──────────────────────────────────────────────

  function buildCard(s, cardIdx) {
    const { sentence_index, original, alternatives, rationale } = s;

    if (!original || !Array.isArray(alternatives) || alternatives.length === 0) return null;

    const rName = `sr-${cardIdx}`;

    const card = document.createElement('div');
    card.className = 'scard';

    // ── Header ──
    const hd = document.createElement('div');
    hd.className   = 'scard-hd';
    hd.textContent = `Sentence ${sentence_index + 1}`;
    card.appendChild(hd);

    // ── Original (click → highlight, diff marks for changed words) ──
    const { origHtml: origDiffHtml } = buildDiffHtml(original, alternatives[0]);

    const origWrap = document.createElement('div');
    origWrap.className = 'scard-orig';
    origWrap.title     = 'Click to locate in story editor';

    const origLbl = document.createElement('div');
    origLbl.className   = 'scard-orig-lbl';
    origLbl.textContent = 'Original  ↗  (click to locate)';
    origWrap.appendChild(origLbl);

    const origTxt = document.createElement('div');
    origTxt.className = 'scard-orig-txt';
    origTxt.innerHTML = origDiffHtml;   // safe: escaped by buildDiffHtml
    origWrap.appendChild(origTxt);

    origWrap.addEventListener('click', () => highlightInEditor(original));
    card.appendChild(origWrap);

    // ── Alternatives (radio labels — display:block, diff marks for new words) ──
    const altsWrap = document.createElement('div');
    altsWrap.className = 'scard-alts';

    alternatives.forEach((alt, i) => {
      const { altHtml } = buildDiffHtml(original, alt);

      const lbl = document.createElement('label');
      lbl.className = 'scard-alt';

      const radio = document.createElement('input');
      radio.type    = 'radio';
      radio.name    = rName;
      radio.value   = alt;
      radio.checked = (i === 0);

      const textSpan = document.createElement('span');
      textSpan.innerHTML = altHtml;   // safe: escaped by buildDiffHtml

      lbl.appendChild(radio);
      lbl.appendChild(textSpan);
      altsWrap.appendChild(lbl);
    });
    card.appendChild(altsWrap);

    // ── Rationale ──
    if (rationale) {
      const note = document.createElement('div');
      note.className   = 'scard-note';
      note.textContent = rationale;
      card.appendChild(note);
    }

    // ── Action buttons ──
    const actions = document.createElement('div');
    actions.className = 'scard-actions';

    const acceptBtn = document.createElement('button');
    acceptBtn.className   = 'btn-primary scard-accept';
    acceptBtn.type        = 'button';
    acceptBtn.textContent = '✓ Accept';
    acceptBtn.addEventListener('click', () => {
      const checked = altsWrap.querySelector(`input[name="${rName}"]:checked`);
      const replacement = ((checked ? checked.value : alternatives[0]) || '').trim();
      if (applyReplacement(original, replacement)) {
        card.classList.add('is-done');
        // Re-run the same request against the edited story, so the remaining
        // suggestions are computed from the text as it now stands rather than
        // from the stale draft this batch was generated against.
        setStatus(`Sentence ${sentence_index + 1} accepted — re-checking the updated story…`);
        generate();
      } else {
        setStatus('Could not locate the original — it may have already been edited.', true);
      }
    });

    const skipBtn = document.createElement('button');
    skipBtn.className   = 'scard-skip';
    skipBtn.type        = 'button';
    skipBtn.textContent = 'Skip →';
    skipBtn.addEventListener('click', () => {
      card.classList.add('is-skipped');
      const remaining = cardsEl.querySelectorAll('.scard:not(.is-done):not(.is-skipped)').length;
      if (remaining === 0) setStatus('All suggestions reviewed.');
    });

    actions.appendChild(acceptBtn);
    actions.appendChild(skipBtn);
    card.appendChild(actions);

    // Auto-highlight sentence when card first appears
    setTimeout(() => highlightInEditor(original), 80 + cardIdx * 60);

    return card;
  }

  // ── Render all cards ───────────────────────────────────────────────────────

  function renderCards(suggestions, provider, model) {
    cardsEl.innerHTML = '';

    if (provider || model) {
      const badge = document.createElement('div');
      badge.className   = 'sdlg-badge';
      badge.textContent = [provider, model].filter(Boolean).join(' · ');
      cardsEl.appendChild(badge);
    }

    if (!suggestions || suggestions.length === 0) {
      const empty = document.createElement('div');
      empty.className   = 'sdlg-empty';
      empty.textContent = 'No sentences were flagged for this criterion at the selected grade.';
      cardsEl.appendChild(empty);
      return;
    }

    suggestions.forEach((s, i) => {
      const card = buildCard(s, i);
      if (card) cardsEl.appendChild(card);
    });

    // Highlight flagged sentences in annotated view
    markAnnotatedSentences(suggestions.map(s => s.original));

    const n = suggestions.length;
    setStatus(`${n} sentence${n !== 1 ? 's' : ''} flagged — click "Original" to locate, then Accept.`);
  }

  // ── Generate ───────────────────────────────────────────────────────────────

  async function generate() {
    // Accepting a suggestion re-enters this function; one request at a time.
    if (busy) return;

    const taEl = document.getElementById('given-text');
    const text = taEl ? taEl.value.trim() : '';
    if (!text) { setStatus('Paste and analyse a story first.', true); return; }

    const promptType = promptSel.value;
    const freePrompt = freeInput ? freeInput.value.trim() : '';
    if (promptType === 'free' && !freePrompt) {
      setStatus('Enter an instruction in the free-prompt field.', true);
      return;
    }

    const gradeEl = document.getElementById('target-grade');
    const targetGrade = gradeEl ? parseInt(gradeEl.value, 10) : 5;
    const featureScores = (window.state && window.state.perFeatureCurated) || null;

    busy = true;
    setLoading(true);
    setStatus('Calling LLM…');
    cardsEl.innerHTML = '';
    clearAnnotatedMarks();

    try {
      const resp = await fetch('/api/suggest', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, prompt_type: promptType, target_grade: targetGrade,
                               free_prompt: freePrompt, feature_scores: featureScores }),
      });
      const data = await resp.json();

      if (!resp.ok || data.error) {
        setStatus(data.error || `Server error (${resp.status})`, true);
        return;
      }
      if (data.message) {
        const empty = document.createElement('div');
        empty.className   = 'sdlg-empty';
        empty.textContent = data.message;
        cardsEl.appendChild(empty);
        setStatus('');
        return;
      }
      renderCards(data.suggestions || [], data.provider_used, data.model_used);
    } catch (err) {
      setStatus(`Network error: ${err.message}`, true);
    } finally {
      setLoading(false);
      busy = false;
    }
  }

  genBtn.addEventListener('click', generate);

  // ── Initial state ──────────────────────────────────────────────────────────
  // dialog starts closed (no `open` attribute in HTML)

})();
