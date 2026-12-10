// web/js/libraries.js — Phase 3 split of web/index.html (old lines 11775-12217).
// Classic script, defer, load order = file order (see web/index.html).
"use strict";
// Libraries mode (2026-12-08): live Shamela / Turath search
// UI. The scope/mode state lives next to the source selector
// state (above); everything below is the bar, the provider
// indicators, the send path and the message rendering.
// Libraries is a sixth mode now, not a routing override —
// routeText diverts on currentMode === "libraries", and the
// bar is that mode's composer control, visible only there.
function libBookId() {
  const el = $("lib-book-id");
  const v = el ? el.value.trim() : "";
  return v || null;
}
function libSetScope(v) {
  if (!LIB_SCOPES.includes(v)) return;
  libScope = v;
  try { localStorage.setItem("documind-lib-scope", libScope); } catch (e) {}
  refreshLibrariesBar();
}
function libSetMode(v) {
  if (!LIB_MODES.includes(v)) return;
  libMode = v;
  try { localStorage.setItem("documind-lib-mode", libMode); } catch (e) {}
  refreshLibrariesBar();
}
function libSetDetailsOpen(open) {
  libDetailsOpen = !!open;
  try { localStorage.setItem("documind-lib-details", libDetailsOpen ? "open" : "closed"); } catch (e) {}
  refreshLibrariesBar();
}
function refreshLibrariesBar() {
  // Libraries mode (2026-12-08): the bar is this mode's
  // composer control — visible ONLY while the current mode is
  // "libraries", hidden in every other mode. There is no
  // toggle pill anymore; the mode slider is the only entry.
  const bar = $("libraries-bar");
  if (bar) bar.hidden = currentMode !== "libraries";
  // §107: header toggle + one-line summary of the current
  // picks, composed from the existing scope/mode label keys
  // (so it follows the UI language via applyLang ->
  // applyModeUI -> here). Ellipsis truncation is CSS.
  const toggle = $("lib-details-toggle");
  if (toggle) toggle.setAttribute("aria-expanded", libDetailsOpen ? "true" : "false");
  const det = $("lib-details");
  if (det) det.hidden = !libDetailsOpen;
  const sum = $("lib-details-summary");
  if (sum) sum.textContent = t("lib_scope_" + libScope) + " · " + t("lib_mode_" + libMode);
  document.querySelectorAll("#lib-scope-selector [data-lib-scope]").forEach((b) => {
    b.setAttribute("aria-checked", b.dataset.libScope === libScope ? "true" : "false");
  });
  document.querySelectorAll("#lib-mode-selector [data-lib-mode]").forEach((b) => {
    b.setAttribute("aria-checked", b.dataset.libMode === libMode ? "true" : "false");
  });
  if (currentMode === "libraries" && !libProvidersLoaded) refreshLibraryProviders();
  else renderLibraryProviders();
}
function libLibraryName(name) {
  if (name === "shamela") return t("lib_library_shamela");
  if (name === "turath") return t("lib_library_turath");
  return name || "";
}
function renderLibraryProviders() {
  const slot = $("lib-provider-status");
  if (!slot) return;
  if (!libProviderStatus) { slot.textContent = ""; return; }
  slot.innerHTML = "";
  ["shamela", "turath"].forEach((name) => {
    const st = libProviderStatus[name] || "unknown";
    const span = document.createElement("span");
    span.className = "lib-provider";
    const dot = document.createElement("span");
    dot.className = "lib-dot " + st;
    span.appendChild(dot);
    const label = document.createElement("span");
    label.textContent = libLibraryName(name) + " · " + t(
      st === "ok" ? "lib_provider_ok"
      : st === "error" ? "lib_provider_error"
      : st === "disabled" ? "lib_provider_disabled" : "lib_provider_unknown");
    span.appendChild(label);
    slot.appendChild(span);
  });
}
async function refreshLibraryProviders() {
  // One attempt per open: a failed check shows the honest
  // error text, it does not silently retry or fake a status.
  libProvidersLoaded = true;
  let prov = null, health = null;
  try { prov = await api("/libraries/providers"); } catch (e) { prov = null; }
  try { health = await api("/libraries/health"); } catch (e) { health = null; }
  if (!prov && !health) {
    const slot = $("lib-provider-status");
    if (slot) slot.textContent = t("lib_providers_error");
    return;
  }
  const status = {};
  const enabled = {};
  if (prov && Array.isArray(prov.providers)) prov.providers.forEach((p) => { if (p && p.name) enabled[p.name] = !!p.enabled; });
  if (health && health.providers) Object.keys(health.providers).forEach((name) => {
    const s = health.providers[name] && health.providers[name].status;
    status[name] = s === "ok" ? "ok" : s === "disabled" ? "disabled" : s === "error" ? "error" : "unknown";
  });
  ["shamela", "turath"].forEach((name) => {
    if (!status[name]) status[name] = enabled[name] === false ? "disabled" : "unknown";
  });
  libProviderStatus = status;
  renderLibraryProviders();
}
function updateLibProvidersFromResponse(providers) {
  // An answer's providers map refreshes the bar's dots
  // without another round trip: "success" -> ok, any other
  // reported status -> error. Unknown names are never added.
  if (!providers || typeof providers !== "object") return;
  const status = Object.assign({}, libProviderStatus || {});
  Object.keys(providers).forEach((name) => {
    const s = providers[name] && providers[name].status;
    if (s === "success") status[name] = "ok";
    else if (typeof s === "string" && s) status[name] = "error";
  });
  libProviderStatus = status;
  renderLibraryProviders();
}
// A source link is rendered ONLY when the server returned a
// well-formed http(s) URL for that exact result — never
// constructed from a book id, page or title (spec §6, §12).
function libSafeUrl(u) {
  if (typeof u !== "string") return null;
  const s = u.trim();
  if (!/^https?:\/\/\S+$/i.test(s)) return null;
  try {
    const p = new URL(s);
    return (p.protocol === "http:" || p.protocol === "https:") ? s : null;
  } catch (e) { return null; }
}
function libStatusText(st) {
  return st === "verified" ? t("lib_cite_verified")
    : st === "unavailable" ? t("lib_cite_unavailable") : t("lib_cite_partial");
}
function libStatusOf(c) {
  return c && c.citation_status === "verified" ? "verified"
    : c && c.citation_status === "unavailable" ? "unavailable" : "partial";
}
// The backend assigns evidence IDs positionally — L<n> is the
// n-th evidence item (citations.py evidence_id: index 0 ->
// "L1"), and /qa/ask + /libraries/compare + /libraries/research
// all return the same evidence order in `retrieved`. The
// excerpt is the provider's verbatim passage, truncated for
// display only (never presented as the full page).
function libExcerptFor(lib, evidenceId) {
  const m = /^L(\d+)$/.exec(evidenceId || "");
  if (!m || !Array.isArray(lib.retrieved)) return "";
  const item = lib.retrieved[parseInt(m[1], 10) - 1];
  const text = item && typeof item.text === "string" ? item.text.trim() : "";
  if (!text) return "";
  return text.length > 600 ? text.slice(0, 600).replace(/\s+$/, "") + " …" : text;
}
function libCitationHtml(c, i, excerpt) {
  c = c || {};
  const st = libStatusOf(c);
  const evId = c.evidence_id || ("L" + (i + 1));
  const parts = [];
  if ((c.author || "").trim()) parts.push(esc(c.author));
  const vol = c.volume_label || (c.volume != null ? t("lib_volume", { v: c.volume }) : "");
  if (vol) parts.push(esc(vol));
  const pg = c.printed_page != null ? c.printed_page : c.page;
  if (pg != null) parts.push(esc(t("lib_page", { p: pg })));
  parts.push(esc(c.edition ? c.edition : t("lib_edition_missing")));
  if ((c.publisher || "").trim()) parts.push(esc(c.publisher));
  if (c.source_library) parts.push(esc(libLibraryName(c.source_library)));
  const url = libSafeUrl(c.source_url);
  let html = '<div class="lib-cite lib-cite-' + st + '"><div class="lib-cite-head"><span class="lib-cite-id">' + esc(evId) + '</span>';
  if ((c.book_title || "").trim()) html += '<span class="lib-cite-title">' + esc(c.book_title) + '</span>';
  html += '<span class="lib-cite-status">' + esc(libStatusText(st)) + '</span></div>';
  if (parts.length) html += '<div class="lib-cite-meta">' + parts.join(" · ") + '</div>';
  if (excerpt) html += '<div class="lib-cite-text">' + esc(excerpt) + '</div>';
  if (url) html += '<div><a href="' + esc(url) + '" target="_blank" rel="noopener">' + esc(t("lib_open_source")) + '</a></div>';
  return html + '</div>';
}
// Stage F11: citation cards as pill-panel items, with the
// passage excerpt — the shape the general branch already
// builds inline. Shared by the compare fallback (no groups)
// and the research uncovered-bibliography items.
function libCitationItemsHtml(lib, citations) {
  let items = "";
  (Array.isArray(citations) ? citations : []).forEach((c, i) => {
    items += libCitationHtml(c, i, libExcerptFor(lib, c.evidence_id));
  });
  return items;
}
function libPartialHtml(lib) {
  if (!lib.partial_failure) return "";
  const down = [];
  const providers = lib.providers || {};
  Object.keys(providers).forEach((name) => {
    const s = providers[name] && providers[name].status;
    if (s && s !== "success") down.push(libLibraryName(name));
  });
  // No names -> no warning: a provider is never named down
  // without the response actually saying so.
  if (!down.length) return "";
  if (down.length >= 2) return '<div class="lib-warning">' + esc(t("lib_partial_all")) + '</div>';
  return '<div class="lib-warning">' + esc(t("lib_partial", { name: down.join("، ") })) + '</div>';
}
// Stage F11 (sources-only-in-pill): a sources-list heading
// never renders as a section — the pill carries the sources.
// The matcher is the client twin of citations.py
// is_sources_heading: bare headings («المصادر الأصلية»,
// «المصادر», «قائمة المصادر», «Sources») with markdown /
// numbering / bold / trailing-colon decoration tolerated.
const LIB_SOURCES_HEADINGS = ["المصادر الأصلية", "المصادر", "قائمة المصادر", "Sources"];
function libIsSourcesHeading(h) {
  const s = String(h == null ? "" : h).trim();
  if (!s) return false;
  const bare = s.replace(/^\s*#{1,3}\s*/, "").replace(/^\s*\d+[.\-\)]\s*/, "")
    .replace(/^\*\*/, "").replace(/\*\*\s*$/, "").replace(/\s*[:：]\s*$/, "").trim();
  if (!bare) return false;
  if (bare.toLowerCase() === "sources") return true;
  return LIB_SOURCES_HEADINGS.indexOf(bare) !== -1;
}
// Comparison sections render in the spec §8 canonical order;
// a heading the server sent that is not in the list still
// renders (never dropped silently), after the known ones.
// Stage F11: a sources-list heading never renders at all —
// neither from the known list (it is no longer in it) nor
// as an unknown heading from a stale payload.
const LIB_COMPARE_HEADINGS = ["موضوع المسألة", "القول الأول ومصدره", "القول الثاني ومصدره", "القول الثالث ومصدره", "القول الرابع ومصدره", "القول الخامس ومصدره", "أوجه الاتفاق", "أوجه الاختلاف", "ملاحظات على اختلاف الطبعات أو النقل", "خلاصة مقارنة"];
function libSectionsHtml(sections) {
  if (!sections || typeof sections !== "object") return "";
  let html = "";
  const render = (h) => {
    if (libIsSourcesHeading(h)) return;
    const text = sections[h];
    if (typeof text !== "string" || !text.trim()) return;
    html += '<div class="lib-section"><h4>' + esc(h) + '</h4><div>' + md(text) + '</div></div>';
  };
  LIB_COMPARE_HEADINGS.forEach(render);
  Object.keys(sections).forEach((h) => { if (LIB_COMPARE_HEADINGS.indexOf(h) === -1) render(h); });
  return html;
}
// One card per scholar (group): the group's book / author /
// edition, then each passage with its own [L<n>], volume,
// page and verified link. Editions are never merged — the
// grouping key already carries the edition (phase 6).
function libGroupsHtml(groups) {
  if (!Array.isArray(groups) || !groups.length) return "";
  let html = "";
  groups.forEach((g) => {
    const passages = Array.isArray(g.passages) ? g.passages : [];
    const statuses = passages.map((p) => p.citation_status);
    const st = statuses.length && statuses.every((s) => s === "verified") ? "verified"
      : statuses.length && statuses.every((s) => s === "unavailable") ? "unavailable" : "partial";
    const meta = [];
    if ((g.author || "").trim()) meta.push(esc(g.author));
    meta.push(esc(g.edition ? g.edition : (g.edition_note || t("lib_edition_missing"))));
    if ((g.publisher || "").trim()) meta.push(esc(g.publisher));
    if ((g.editor || "").trim()) meta.push(esc(g.editor));
    if (g.source_library) meta.push(esc(libLibraryName(g.source_library)));
    let card = '<div class="lib-cite lib-cite-' + st + '"><div class="lib-cite-head">';
    if ((g.book_title || "").trim()) card += '<span class="lib-cite-title">' + esc(g.book_title) + '</span>';
    card += '<span class="lib-cite-status">' + esc(libStatusText(st)) + '</span></div>';
    if (meta.length) card += '<div class="lib-cite-meta">' + meta.join(" · ") + '</div>';
    passages.forEach((p) => {
      const text = (p.text || "").trim();
      if (text) card += '<div class="lib-cite-text">' + esc(text.length > 600 ? text.slice(0, 600).replace(/\s+$/, "") + " …" : text) + '</div>';
      const bits = [];
      if (p.evidence_id) bits.push(esc(p.evidence_id));
      const vol = p.volume_label || (p.volume != null ? t("lib_volume", { v: p.volume }) : "");
      if (vol) bits.push(esc(vol));
      const pg = p.printed_page != null ? p.printed_page : p.page;
      if (pg != null) bits.push(esc(t("lib_page", { p: pg })));
      const url = libSafeUrl(p.source_url);
      if (bits.length || url) card += '<div class="lib-cite-meta">' + bits.join(" · ") + (url ? (bits.length ? " · " : "") + '<a href="' + esc(url) + '" target="_blank" rel="noopener">' + esc(t("lib_open_source")) + '</a>' : "") + '</div>';
    });
    html += card + '</div>';
  });
  return html;
}
// Stage C (item 3): strip structured bodies out of the flat
// answer text. The server returns BOTH the full text
// (comparison / summary) AND the parsed sections/themes —
// every section body is a substring of the flat text, so
// rendering both shows the whole answer twice. The flat
// text keeps only the lead prose (and the trailing notes,
// which live in no section); the sections/themes render
// below it from libMessageHtml. With the Stage A payload
// the research summary is already lead-only, so this is a
// no-op there — it is the guard for a stale / duplicative
// payload, and the real fix for Compare, whose comparison
// text still carries every section body.
function libStripStructured(text, parts) {
  parts = (parts || []).filter((p) => p && typeof p.body === "string" && p.body.trim());
  if (!parts.length) return text || "";
  const normHeading = (s) => String(s || "").trim()
    .replace(/^\s*#{1,3}\s*/, "").replace(/^\s*\d+[.\-\)]\s*/, "")
    .replace(/^\*\*/, "").replace(/\*\*\s*$/, "").replace(/\s*[:：]\s*$/, "").trim();
  const lines = String(text || "").split("\n");
  const nonEmpty = lines.map((t, i) => ({ i, t: (t || "").trim() })).filter((o) => o.t);
  const dropIdx = new Set();
  parts.forEach((p) => {
    // Heading line (compare: the section title; research:
    // "الموضوع: <title>").
    if (p.heading) {
      const want = normHeading(p.heading);
      lines.forEach((line, i) => { if (normHeading(line) === want) dropIdx.add(i); });
    }
    // Body: a run of non-empty lines, verbatim (blank lines
    // inside the body are skipped on both sides).
    const bodyLines = p.body.split("\n").map((s) => (s || "").trim()).filter(Boolean);
    if (!bodyLines.length) return;
    for (let s = 0; s + bodyLines.length <= nonEmpty.length; s++) {
      let ok = true;
      for (let j = 0; j < bodyLines.length; j++) if (nonEmpty[s + j].t !== bodyLines[j]) { ok = false; break; }
      if (ok) { for (let j = 0; j < bodyLines.length; j++) dropIdx.add(nonEmpty[s + j].i); break; }
    }
  });
  // The disagreement marker line ("الخلاف الحقيقي: نعم/لا")
  // is metadata, not section content — the badge below
  // carries it; an orphaned marker line in the lead would
  // read as a verdict with no context.
  lines.forEach((line, i) => { if (/^\s*الخلاف الحقيقي\s*[:：]\s*(نعم|لا)\s*$/.test(line || "")) dropIdx.add(i); });
  const kept = lines.filter((_, i) => !dropIdx.has(i));
  return kept.join("\n").replace(/\n{3,}/g, "\n\n").trim();
}
function libMessageHtml(lib, answerText) {
  lib = lib || {};
  let html = "";
  html += libPartialHtml(lib);
  if (lib.kind === "compare") {
    html += libSectionsHtml(lib.sections);
    // Stage F11 (sources-only-in-pill): the group cards move
    // INTO the pill's panel — relocated, not deleted — and
    // the branch builds no other sources rendering. The
    // count is the number of groups; with no groups the
    // citations pill (same as the general branch) is the
    // fallback, so the sources are never lost.
    const cmpGroups = Array.isArray(lib.groups) ? lib.groups : [];
    if (cmpGroups.length) {
      html += sourcesPillHtml(libGroupsHtml(cmpGroups), cmpGroups.length);
    } else {
      const cmpCites = Array.isArray(lib.citations) ? lib.citations : [];
      if (cmpCites.length) html += sourcesPillHtml(libCitationItemsHtml(lib, cmpCites), cmpCites.length);
    }
    // The disagreement badge only renders when the compare
    // actually produced sections or groups — never on an
    // error / empty reply.
    const hasCompare = (lib.sections && Object.keys(lib.sections).length) || (lib.groups && lib.groups.length);
    if (hasCompare) {
      // Stage C (item 2): the badge follows the ANSWER's
      // language, not the UI default — an Arabic answer with
      // the default English UI used to wear the English
      // "Whether the scholars disagree..." line. And when the
      // evidence holds a single source there is no verdict
      // to badge at all — the single-source admission
      // replaces the badge, never an "unknown" line.
      const ansLang = isArabicText(answerText) ? "ar" : "en";
      if (lib.single_source) {
        html += '<div class="lib-note">' + esc(tLang("lib_single_source", ansLang)) + '</div>';
      } else {
        html += '<div class="lib-note">' + esc(lib.disagreement_found === true ? tLang("lib_disagreement_yes", ansLang)
          : lib.disagreement_found === false ? tLang("lib_disagreement_no", ansLang) : tLang("lib_disagreement_unknown", ansLang)) + '</div>';
      }
    }
  } else if (lib.kind === "research") {
    const themes = Array.isArray(lib.themes) ? lib.themes : [];
    themes.forEach((th) => {
      html += '<div class="lib-section">';
      if (th.title) html += '<h4>' + esc(th.title) + '</h4>';
      if ((th.text || "").trim()) html += '<div>' + md(th.text) + '</div>';
      if (Array.isArray(th.evidence_ids) && th.evidence_ids.length) html += '<div class="lib-cite-meta">' + th.evidence_ids.map(esc).join(", ") + '</div>';
      html += '</div>';
    });
    // Stage F11 (sources-only-in-pill): the group cards and
    // the bibliography share ONE pill — never both inline and
    // in the pill. The panel holds the groups plus any
    // bibliography item no group covers (deduped by
    // evidence_id); groups are built from the same evidence
    // as the bibliography, so the uncovered set is normally
    // empty — it is the guard, not the common path. The pill
    // holds EVERYTHING the two old renderings showed; the
    // count is the number of items in the panel.
    const resGroups = Array.isArray(lib.groups) ? lib.groups : [];
    const resCovered = {};
    resGroups.forEach((g) => { (Array.isArray(g.evidence_ids) ? g.evidence_ids : []).forEach((id) => { resCovered[id] = true; }); });
    const resBib = Array.isArray(lib.bibliography) ? lib.bibliography : [];
    let resItems = libGroupsHtml(resGroups);
    let resCount = resGroups.length;
    resBib.forEach((c, i) => {
      const evId = c.evidence_id || ("L" + (i + 1));
      if (!resCovered[evId]) {
        resItems += libCitationHtml(c, i, libExcerptFor(lib, evId));
        resCount++;
      }
    });
    if (resCount) {
      html += sourcesPillHtml(resItems, resCount);
    } else if (!lib.error) {
      html += '<div class="lib-note">' + esc(t("lib_empty")) + '</div>';
    }
    if ((lib.coverage_note || "").trim()) html += '<div class="lib-note">' + esc(lib.coverage_note) + '</div>';
  } else {
    const citations = Array.isArray(lib.citations) ? lib.citations : [];
    if (citations.length) {
      // Stage F10 (sources pill): see the research branch.
      let items = "";
      citations.forEach((c, i) => { items += libCitationHtml(c, i, libExcerptFor(lib, c.evidence_id)); });
      html += sourcesPillHtml(items, citations.length);
    } else if (!lib.error) {
      html += '<div class="lib-note">' + esc(t("lib_empty")) + '</div>';
    }
  }
  return html;
}
async function sendLibraries(text, opts) {
  opts = opts || {};
  const tid = opts.threadId || null;
  const threadMode = (typeof opts.mode === "string" && opts.mode.trim()) ? opts.mode.trim() : currentMode;
  // Stage F9: a resumed send carries the sub-mode / scope /
  // book it was sent with (from the pending record); a fresh
  // send or a manual retry uses the bar as it stands now.
  const lm = (typeof opts.libMode === "string" && opts.libMode.trim()) ? opts.libMode.trim() : libMode;
  const scope = (typeof opts.libScope === "string" && opts.libScope.trim()) ? opts.libScope.trim() : libScope;
  const bookId = (opts.libBookId !== undefined) ? opts.libBookId : libBookId();
  // DeepThink in libraries mode (2026-12-08): the flag rides
  // on libraries turns too, like /agent/chat turns — the
  // resumed-send mode (threadMode) gates it, not the mode
  // the user happens to be looking at now.
  const deepthinkSent = pillDeepthink && pillEnabled(threadMode, "deepthink");
  const typing = addChatTyping(tid);
  // Stage F10 (streaming everywhere): try the stream first —
  // token deltas paint the bubble word by word; ANY failure
  // falls back to the plain POST and stamps streamFallback
  // so the reply carries an honest note. DeepThink answers
  // ride in `done` (no tokens), so the bubble stays up
  // silently until then — the typing indicator was already
  // removed by the first token or by the fallback.
  async function streamOrFetch(path, body, fallbackPath) {
    const acc = { text: "", threadId: tid, mode: threadMode };
    try {
      const d = await streamJsonEvents(path, body, (type, data) => { if (type === "progress") sseChatProgress(acc, tid, type, data); else sseChatToken(acc, tid, type, data); });
      hideStreamBubble();
      return { d, streamFailed: false };
    } catch (e) {
      noteStreamFailure(path, e);
      try {
        const d = await api(fallbackPath, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
        return { d, streamFailed: true };
      } finally {
        hideStreamBubble();
      }
    }
  }
  // Stage F12 (split chain): a 504 / timeout from either
  // step is a timeout, never a raw "Request failed: 504" —
  // the caller renders lib_timeout + the F9 retry button.
  // The signal is the status in the error text: api()
  // throws t("api_error", {status}) ("فشل الطلب: 504")
  // and the stream path throws "stream failed (504)".
  function libIsTimeoutError(e) {
    const m = String((e && e.message) || e || "");
    return /(^|\D)504(\D|$)/.test(m) || /timed? ?out/i.test(m);
  }
  // Stage F12 (split chain): prepare -> generate for one
  // compare/research turn. The prepare POST runs the
  // retrieval step (own 45 s deadline); the generate
  // stream/POST runs generation ONLY (own 45 s deadline) —
  // no single invocation needs more than 60 s, so the
  // Vercel Hobby cap cannot 504 the turn. The bubble shows
  // the search stage, then the generate stage. An empty
  // prepare (no evidence) returns {empty, note} instead of
  // generating from nothing; a 504/timeout throws and the
  // caller renders the timeout message + retry. The last
  // stage is recorded on window.__libLastSplit (the F10
  // __lastStreamFailure pattern) so a check can see which
  // stage the turn reached.
  async function libSplitFetch(kind, preparePath, prepareBody, generateStreamPath, generatePlainPath, generateBody) {
    window.__libLastSplit = { kind, stage: "search", at: Date.now() };
    showStreamBubble(tid, t("stream_stage_lib_search"));
    let prep;
    try {
      prep = await api(preparePath, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(prepareBody) });
    } catch (e) {
      hideStreamBubble();
      throw e;
    }
    const retrieval = prep && prep.retrieval;
    const evidence = retrieval && Array.isArray(retrieval.evidence) ? retrieval.evidence : [];
    if (!evidence.length) {
      hideStreamBubble();
      return { empty: true, timedOut: !!(retrieval && retrieval.timed_out), note: (retrieval && retrieval.note) || t("lib_empty"), providers: (retrieval && retrieval.providers) || {} };
    }
    window.__libLastSplit = { kind, stage: "generate", at: Date.now() };
    updateStreamBubbleText(t("stream_stage_lib_generate"));
    const genBody = Object.assign({}, generateBody, { retrieval });
    const out = await streamOrFetch(generateStreamPath, genBody, generatePlainPath);
    window.__libLastSplit = { kind, stage: "done", at: Date.now() };
    return out;
  }
  try {
    if (lm === "compare") {
      // Stage C (item 1): no client-side limit — the server
      // (Stage A) forces the Compare pool to 20; the old
      // `limit: 10` pinned here silently defeated it.
      // Stage F12 (split chain): prepare runs retrieval,
      // generate runs generation — the old whole-chain
      // streamOrFetch (which re-ran the chain on fallback
      // and could 504 twice) is gone for compare/research.
      // A timeout from either step renders lib_timeout +
      // the F9 retry button, and the retry re-runs from
      // prepare (resendPrevUser re-sends the question
      // through this same split flow).
      const body = { question: text, source_scope: scope };
      if (bookId) body.book_id = bookId;
      const genBody = { question: text, source_scope: scope };
      if (bookId) genBody.book_id = bookId;
      if (deepthinkSent) { genBody.deepthink = true; genBody.deepthink_effort = pillEffort; }
      // Stage F10 (session context): the thread's recent
      // user messages ride along so the answer follows the
      // session's language (F9's language.py), never the
      // question's script alone.
      genBody.session_messages = sessionUserMessages();
      let res;
      try {
        res = await libSplitFetch("compare", "/libraries/compare/prepare", body, "/libraries/compare/generate/stream", "/libraries/compare/generate", genBody);
      } catch (e) {
        typing.remove();
        if (libIsTimeoutError(e)) {
          addChatMsg("bot", t("lib_timeout"), { source: "libraries", mode: threadMode, threadId: tid, interrupted: true,
            lib: { kind: "compare", error: true, citations: [], retrieved: [], providers: {}, partial_failure: false } });
          maybeExtractMemories(text);
          return;
        }
        throw e;
      }
      if (res.empty) {
        typing.remove();
        updateLibProvidersFromResponse(res.providers);
        addChatMsg("bot", res.note, { source: "libraries", mode: threadMode, threadId: tid, interrupted: res.timedOut,
          lib: { kind: "compare", sections: {}, groups: [], citations: [], retrieved: [], providers: res.providers, partial_failure: false, insufficient_evidence: true, disagreement_found: null, single_source: false, empty: true } });
        maybeExtractMemories(text);
        return;
      }
      const { d, streamFailed } = res;
      typing.remove();
      updateLibProvidersFromResponse(d.providers);
      // Stage C (item 3): the flat comparison text carries
      // every section body — render only its lead prose
      // here; the sections render below from lib.sections.
      // An empty lead with sections present renders no
      // flat text at all (never the misleading "no passages"
      // note — the sections ARE the answer).
      const cmpSections = d.sections || {};
      const cmpFlat = libStripStructured(d.comparison || "", Object.keys(cmpSections).map((h) => ({ heading: h, body: cmpSections[h] })));
      addChatMsg("bot", (cmpFlat.trim()) || (Object.keys(cmpSections).length ? "" : t("lib_empty")), { source: "libraries", mode: threadMode, threadId: tid,
        thinking: d.thinking || null,
        deepthinkEffort: d.deepthink_effort || (deepthinkSent ? pillEffort : null),
        // Stage C (item 4): the server never sends
        // deepthink_note — the honest note is already in the
        // reply text — and any truthy deepthink_status means
        // the server handled it (ok / failed-with-note /
        // not_attempted). The generic note is only a backstop
        // for a server that reports no status at all.
        deepthinkNote: (!d.thinking && deepthinkSent && !d.insufficient_evidence && !d.single_source && !d.deepthink_status)
          ? t("deepthink_no_thinking") : null,
        streamFallback: streamFailed,
        lib: { kind: "compare", sections: cmpSections, groups: d.groups || [], citations: d.citations || [], retrieved: d.retrieved || [], providers: d.providers || {}, partial_failure: !!d.partial_failure, insufficient_evidence: !!d.insufficient_evidence, disagreement_found: (d.disagreement_found === undefined ? null : d.disagreement_found), single_source: !!d.single_source, empty: !(d.comparison && d.comparison.trim()) } });
      maybeExtractMemories(text);
      return;
    }
    if (lm === "research") {
      // Stage F12 (split chain): see the compare branch —
      // prepare (retrieval, incl. the bounded expansion) then
      // generate (synthesis only); a timeout from either
      // step renders lib_timeout + the F9 retry button, and
      // the retry re-runs from prepare.
      const body = { topic: text, source_scope: scope, max_searches: 5, max_candidates: 20 };
      if (bookId) body.book_id = bookId;
      const genBody = { topic: text, source_scope: scope };
      if (bookId) genBody.book_id = bookId;
      if (deepthinkSent) { genBody.deepthink = true; genBody.deepthink_effort = pillEffort; }
      genBody.session_messages = sessionUserMessages();
      let res;
      try {
        res = await libSplitFetch("research", "/libraries/research/prepare", body, "/libraries/research/generate/stream", "/libraries/research/generate", genBody);
      } catch (e) {
        typing.remove();
        if (libIsTimeoutError(e)) {
          addChatMsg("bot", t("lib_timeout"), { source: "libraries", mode: threadMode, threadId: tid, interrupted: true,
            lib: { kind: "research", error: true, citations: [], retrieved: [], providers: {}, partial_failure: false } });
          maybeExtractMemories(text);
          return;
        }
        throw e;
      }
      if (res.empty) {
        typing.remove();
        updateLibProvidersFromResponse(res.providers);
        addChatMsg("bot", res.note, { source: "libraries", mode: threadMode, threadId: tid, interrupted: res.timedOut,
          lib: { kind: "research", themes: [], groups: [], bibliography: [], citations: [], retrieved: [], providers: res.providers, partial_failure: false, insufficient_evidence: true, coverage_note: "", empty: true } });
        maybeExtractMemories(text);
        return;
      }
      const { d, streamFailed } = res;
      typing.remove();
      updateLibProvidersFromResponse(d.providers);
      // Stage C (item 3): render the summary as lead prose
      // only — strip any theme body a stale payload still
      // carries in it, so a theme is never shown twice. With
      // the Stage A payload this is a no-op (the summary is
      // already lead + notes). An empty lead with themes
      // present renders no flat text (never lib_empty).
      const resThemes = d.themes || [];
      const resFlat = libStripStructured(d.summary || "", resThemes.map((th) => ({ heading: (th.title || "").trim() ? "الموضوع: " + (th.title || "").trim() : "", body: th.text || "" })));
      addChatMsg("bot", (resFlat.trim()) || (resThemes.length ? "" : t("lib_empty")), { source: "libraries", mode: threadMode, threadId: tid,
        thinking: d.thinking || null,
        deepthinkEffort: d.deepthink_effort || (deepthinkSent ? pillEffort : null),
        // Stage C (item 4): see the compare branch — no
        // deepthink_note read; generic note only when the
        // server reports no status at all.
        deepthinkNote: (!d.thinking && deepthinkSent && !d.insufficient_evidence && !d.deepthink_status)
          ? t("deepthink_no_thinking") : null,
        streamFallback: streamFailed,
        lib: { kind: "research", themes: resThemes, groups: d.groups || [], bibliography: d.bibliography || [], citations: d.citations || [], retrieved: d.retrieved || [], providers: d.providers || {}, partial_failure: !!d.partial_failure, insufficient_evidence: !!d.insufficient_evidence, coverage_note: d.coverage_note || "", empty: !(d.summary && d.summary.trim()) } });
      maybeExtractMemories(text);
      return;
    }
    const body = { question: text, scope: { type: "libraries", source_scope: scope, book_id: bookId } };
    if (deepthinkSent) { body.deepthink = true; body.deepthink_effort = pillEffort; }
    body.session_messages = sessionUserMessages();
    const { d, streamFailed } = await streamOrFetch("/qa/ask/stream", body, "/qa/ask");
    typing.remove();
    const libProviders = (d.libraries && d.libraries.providers) || {};
    updateLibProvidersFromResponse(libProviders);
    addChatMsg("bot", (d.answer && d.answer.trim()) || t("lib_empty"), { source: "libraries", mode: threadMode, threadId: tid,
      thinking: d.thinking || null,
      deepthinkEffort: d.deepthink_effort || (deepthinkSent ? pillEffort : null),
      // Abstention is not a DeepThink failure — no note when
      // the answer abstained or the evidence was insufficient.
      // Stage C (item 4): see the compare branch — no
      // deepthink_note read; generic note only when the
      // server reports no status at all.
      deepthinkNote: (!d.thinking && deepthinkSent && !d.abstained && !d.insufficient_evidence && !d.deepthink_status)
        ? t("deepthink_no_thinking") : null,
      streamFallback: streamFailed,
      lib: { kind: "question", citations: d.citations || [], retrieved: d.retrieved || [], providers: libProviders, partial_failure: !!(d.libraries && d.libraries.partial_failure), insufficient_evidence: !!d.insufficient_evidence, abstained: !!d.abstained, empty: !(d.citations && d.citations.length) } });
    maybeExtractMemories(text);
  } catch (e) {
    typing.remove();
    addChatMsg("bot", t("lib_error", { err: (e && e.message) || String(e) }), { source: "libraries", mode: threadMode, threadId: tid,
      lib: { kind: libMode, error: true, citations: [], retrieved: [], providers: {}, partial_failure: false } });
  }
}
