/* ============================================================
   Cross-dim synonym popup (Datamuse-backed).

   Loaded once globally on the condensed page.  Uses document-level
   click delegation so it works on freshly-mounted dim HTML without
   needing each dim's render() to attach its own listener.

   Triggered by any element carrying `data-syn-lookup="1"`.  Required
   data attrs: `data-word`.  Optional: `data-lemma`, `data-pos`,
   `data-dm-pos` (Datamuse POS filter: n / v / adj / adv),
   `data-zipf`.

   Co-exists with D3's inline popup (d3_lexical._SYN_POPUP_JS) — that
   one calls `e.stopPropagation()`, so D3 clicks never bubble up to
   this document-level handler.
   ============================================================ */
(function () {
  if (window.__synPopupBound) return;          // idempotent
  window.__synPopupBound = true;

  const POPUP_CSS =
    "position:absolute; z-index:9999; background:#fff;" +
    " border:1px solid #999; border-radius:8px; padding:8px 10px;" +
    " box-shadow:0 4px 12px rgba(0,0,0,0.12); font-size:12px;" +
    " color:#222; max-width:280px; line-height:1.45;";

  let popup = null;
  function ensurePopup() {
    if (popup) return popup;
    popup = document.createElement("div");
    popup.className = "syn-popup-global";
    popup.style.cssText = POPUP_CSS;
    popup.style.display = "none";
    document.body.appendChild(popup);
    return popup;
  }

  // Inject spinner keyframes once (mirrors d3_lexical inline JS).
  if (!document.getElementById("syn-spin-keyframes")) {
    const s = document.createElement("style");
    s.id = "syn-spin-keyframes";
    s.textContent = "@keyframes synspin { to { transform: rotate(360deg); } }";
    document.head.appendChild(s);
  }

  // Client-side cache keyed (word + dm_pos).
  const cache = (window.__synCache = window.__synCache || {});

  function zipfHue(z) {
    if (z >= 5) return "#2c9e63";
    if (z >= 4) return "#7c9c2c";
    if (z >= 3) return "#d9a514";
    return "#c45c14";
  }

  // Server-side WordNet lookup; the endpoint returns synonyms ranked by
  // wordfreq Zipf with an Indic-context familiarity boost.  Datamuse
  // (the old client-side fetch) is replaced because it returned
  // association-graph results that often weren't true synonyms.
  function fetchSyns(word, dmPos) {
    const key = (word + "|" + dmPos).toLowerCase();
    if (cache[key]) return Promise.resolve(cache[key]);
    return fetch("/api/synonyms", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ word: word, dm_pos: dmPos, max: 10 }),
    })
      .then(r => r.ok ? r.json() : { synonyms: [] })
      .then(j => {
        const arr = (j && j.synonyms) || [];
        cache[key] = arr;
        return arr;
      })
      .catch(() => { cache[key] = []; return []; });
  }

  function header(word, lemma, pos, zipf) {
    return '<div style="display:flex; justify-content:space-between;'
      + ' align-items:center; margin-bottom:6px; border-bottom:1px solid #eee;'
      + ' padding-bottom:4px;">'
      + '<b>' + word + '</b>'
      + '<span style="color:#888; font-size:11px;">'
      + (lemma && lemma !== word ? lemma + ' · ' : '')
      + (pos ? pos + ' · ' : '')
      + (zipf ? 'Zipf ' + zipf : '')
      + '</span></div>';
  }
  function rowsHtml(syns) {
    if (!syns.length) {
      return '<div style="color:#888; font-style:italic;">'
        + 'no synonyms found in WordNet</div>';
    }
    return syns.map(s => {
      const z = (typeof s.zipf === "number") ? s.zipf : 0;
      const band = s.in_oxford_3000
        ? '<span style="background:#d6f5d6; padding:0 4px; border-radius:3px;'
          + ' font-size:10px; margin-right:4px;">3K</span>'
        : (s.in_oxford_5000
            ? '<span style="background:#fff5cc; padding:0 4px; border-radius:3px;'
              + ' font-size:10px; margin-right:4px;">5K</span>'
            : '');
      const indic = s.is_indic
        ? '<span style="background:#ece1ff; padding:0 4px; border-radius:3px;'
          + ' font-size:10px; margin-right:4px;" title="Indian-context (Bhasha-Wiki-Indic)">IN</span>'
        : '';
      return '<div style="display:flex; justify-content:space-between; gap:10px;'
        + ' padding:1px 0;"><span>' + band + indic + s.word + '</span>'
        + '<span style="color:' + zipfHue(z)
        + '; font-variant-numeric:tabular-nums;">'
        + (z > 0 ? ('Zipf ' + z.toFixed(2))
                 : '<span style="color:#aaa;">—</span>')
        + '</span></div>';
    }).join('');
  }
  function position(target) {
    ensurePopup();
    const rect = target.getBoundingClientRect();
    popup.style.display = "block";
    popup.style.left = (window.scrollX + rect.left) + "px";
    popup.style.top  = (window.scrollY + rect.bottom + 4) + "px";
  }
  function close() { if (popup) popup.style.display = "none"; }

  function open(target) {
    ensurePopup();
    const word  = target.dataset.word  || target.textContent.trim();
    const lemma = target.dataset.lemma || "";
    const pos   = target.dataset.pos   || "";
    const dmPos = target.dataset.dmPos || "";
    const zipf  = target.dataset.zipf  || "";
    const lookupWord = (lemma || word).toLowerCase();
    popup.innerHTML = header(word, lemma, pos, zipf)
      + '<div style="color:#888; font-size:11px; padding:4px 0;">'
      + '<span style="display:inline-block; width:10px; height:10px;'
      + ' border:2px solid #ccc; border-top-color:#3b5998; border-radius:50%;'
      + ' animation:synspin .8s linear infinite; margin-right:6px;'
      + ' vertical-align:-1px;"></span>'
      + 'fetching from WordNet…</div>'
      + '<div style="font-size:10px; color:#888; margin-top:4px;">'
      + 'Higher Zipf = more common (easier).</div>';
    position(target);
    fetchSyns(lookupWord, dmPos).then(syns => {
      popup.innerHTML = header(word, lemma, pos, zipf)
        + rowsHtml(syns)
        + '<div style="font-size:10px; color:#888; margin-top:4px;">'
        + 'Source: WordNet · ranking: Zipf + Indic boost.</div>';
    });
  }

  // Visual affordance on all data-syn-lookup elements (idempotent —
  // the cursor / underline only get set once).
  function decorate(root) {
    root.querySelectorAll("[data-syn-lookup]").forEach(el => {
      if (el.dataset.synDecorated === "1") return;
      el.style.cursor = "pointer";
      // Don't overwrite an existing border-bottom (e.g. inline overlay
      // marks); only add the dotted underline if none is set.
      if (!el.style.borderBottom) {
        el.style.borderBottom = "1px dotted rgba(0,0,0,0.25)";
      }
      el.dataset.synDecorated = "1";
    });
  }
  // Auto-decorate when nodes are inserted (covers dim-tab switches).
  const mo = new MutationObserver(muts => {
    for (const m of muts) {
      m.addedNodes.forEach(n => {
        if (n.nodeType === 1) decorate(n);
      });
    }
  });
  mo.observe(document.body, { childList: true, subtree: true });
  decorate(document.body);

  // Single delegated click handler — fires when the click target (or
  // any ancestor up to document) carries [data-syn-lookup].  Stopped
  // events from D3's own popup handler won't reach us, so the two
  // popups don't conflict.
  document.addEventListener("click", (e) => {
    const el = e.target.closest && e.target.closest("[data-syn-lookup]");
    if (el) {
      e.stopPropagation();
      open(el);
    } else {
      close();
    }
  });
})();
