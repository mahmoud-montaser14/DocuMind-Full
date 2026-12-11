// web/js/studio.js — Phase 3 split of web/index.html (old lines 7799-8785).
// Classic script, defer, load order = file order (see web/index.html).
"use strict";
async function runNotebookAction(kind) {
  if (nbBusy || !currentNotebook || notebookDocs.length === 0) return;
  nbBusy = true;
  setNotebookActionsEnabled();
  const btn = $("nb-" + kind + "-btn");
  const label = btn.querySelector(".nb-studio-label") || btn;
  label.textContent = t("nb_generating");
  const typing = addNotebookTyping();
  try {
    const d = await api("/notebooks/" + encodeURIComponent(currentNotebook) + "/" + kind, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ lang: uiLang }) });
    typing.remove();
    addNotebookMsg("bot", d.text || t("tut_no_reply"), { kind: d.kind || kind });
  } catch (e) {
    typing.remove();
    addNotebookMsg("bot", (e && e.signedOut) ? t("auth_need_sign_in") : t("tut_error") + (e.message || String(e)));
  } finally {
    nbBusy = false;
    label.textContent = t("nb_" + kind);
    setNotebookActionsEnabled();
    refreshStudioOutputs();
    // §98 (F-13): the generation saved a document server-side
    // — refresh the sidebar counts, or every save leaves the
    // sidebar one behind.
    await loadNotebooks();
  }
}
// Shared Studio generators: the notebook Studio cards and the
// unified modes (deep_research / flashcards / audio_overview
// with a notebook scope) call the same endpoints and render
// through the same unified message pipeline.
function renderResearchText(d) {
  const r = d.report || {};
  let text = (r.title ? "# " + r.title + "\n\n" : "");
  (r.sections || []).forEach((s) => { text += "## " + s.title + "\n" + s.text + "\n\n"; });
  // Stage F10: the sources list is NOT appended to the
  // answer text any more — the structured sources ride on
  // the message (m.sources) and render as the "المصادر (N)"
  // pill (titled links, no raw URLs). Appending them here
  // as "title — raw URL" lines was the live complaint:
  // a percent-encoded URL wrapping over many lines.
  // The endpoint still returns `sources` at the TOP level
  // ({"report", "sources", "doc_id"}) — the callers read
  // them into m.sources.
  return text.trim() || t("tut_no_reply");
}
async function postNotebookResearch(topic, notebookId) {
  const body = { topic, session_messages: sessionUserMessages() };
  if (notebookId) body.notebook_id = notebookId;
  return api("/notebooks/research", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}
// Stage F10 (streaming everywhere): the streaming twin of
// postNotebookResearch — the synthesis tokens paint the
// bubble as they arrive (progress events name the phase:
// plan / search / explain); the `done` payload is the FULL
// /research response, exactly as the plain call returns it.
// The caller renders the report from `done`, never from the
// token stream (the raw synthesis deltas are progressive
// display only).
async function postNotebookResearchStream(topic, notebookId, onEvent) {
  const body = { topic, session_messages: sessionUserMessages() };
  if (notebookId) body.notebook_id = notebookId;
  return streamJsonEvents("/notebooks/research/stream", body, onEvent);
}
async function postNotebookFlashcards(topic, notebookId) {
  const body = { count: 10, session_messages: sessionUserMessages() };
  if (topic) body.topic = topic;
  if (notebookId) body.notebook_id = notebookId;
  return api("/notebooks/flashcards", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}
// Stage F10 (streaming everywhere): the streaming twin of
// postNotebookFlashcards — a `progress` event names the
// stage ("quiz") while the deck generates, and `done`
// carries the FULL payload exactly as the plain call
// returns it. The client renders the deck from `done`,
// never from tokens (a deck is JSON, not prose).
async function postNotebookFlashcardsStream(topic, notebookId, onEvent) {
  const body = { count: 10, session_messages: sessionUserMessages() };
  if (topic) body.topic = topic;
  if (notebookId) body.notebook_id = notebookId;
  return streamJsonEvents("/notebooks/flashcards/stream", body, onEvent);
}
// Stage F10: the notebook-bound flashcards endpoints —
// the Studio button generates from the WHOLE notebook, so
// it uses the notebook-bound endpoint (no title-as-topic
// workaround) and its stream twin, not the topic endpoint.
async function postNotebookBoundFlashcards(notebookId) {
  const body = { count: 10, session_messages: sessionUserMessages() };
  return api("/notebooks/" + encodeURIComponent(notebookId) + "/flashcards", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}
async function postNotebookBoundFlashcardsStream(notebookId, onEvent) {
  const body = { count: 10, session_messages: sessionUserMessages() };
  return streamJsonEvents("/notebooks/" + encodeURIComponent(notebookId) + "/flashcards/stream", body, onEvent);
}
// Stage F10: one flashcards run, streamed with a visible
// fallback — ANY stream failure falls back to the plain
// POST and stamps streamFallback so the reply carries an
// honest note. `threadId` is the log the progress bubble
// paints in (null = the open logs); `accThreadId` is the
// thread the streamed partial persists into — the notebook
// path passes its notebook id so no partial leaks into the
// chat thread (see researchWithStream).
async function flashcardsWithStream(topic, nbId, threadId, accThreadId) {
  const acc = { text: "", threadId: accThreadId, mode: "flashcards" };
  try {
    const d = await postNotebookFlashcardsStream(topic, nbId, (type, data) => { if (type === "progress") sseChatProgress(acc, threadId, type, data); else sseChatToken(acc, threadId, type, data); });
    hideStreamBubble();
    return { d, streamFailed: false };
  } catch (e) {
    noteStreamFailure("/notebooks/flashcards/stream", e);
    try {
      const d = await postNotebookFlashcards(topic, nbId);
      return { d, streamFailed: true };
    } finally {
      hideStreamBubble();
    }
  }
}
// Stage F10: the notebook-bound twin of flashcardsWithStream
// — the Studio button's whole-notebook deck, streamed the
// same way (progress, then done; fallback on any failure).
async function flashcardsBoundWithStream(nbId, accThreadId) {
  const acc = { text: "", threadId: accThreadId, mode: "flashcards" };
  try {
    const d = await postNotebookBoundFlashcardsStream(nbId, (type, data) => { if (type === "progress") sseChatProgress(acc, null, type, data); else sseChatToken(acc, null, type, data); });
    hideStreamBubble();
    return { d, streamFailed: false };
  } catch (e) {
    noteStreamFailure("/notebooks/" + nbId + "/flashcards/stream", e);
    try {
      const d = await postNotebookBoundFlashcards(nbId);
      return { d, streamFailed: true };
    } finally {
      hideStreamBubble();
    }
  }
}
function flashcardsText(d) {
  const cards = (d.cards || []);
  return cards.length
    ? cards.map((c, i) => (i + 1) + ". " + c.question + "\n" + c.answer).join("\n\n")
    : t("tut_no_reply");
}
// §88: chat-generated flashcards arrive as PLAIN TEXT, not
// structured cards. The /agent/chat flashcards prompt asks the
// model for a numbered list, one card per two lines ('Front:'
// / 'Back:'), and a free-chat flashcard ask returns the same
// shape — so the reply rendered as numbered text with no deck
// and no Listen button (only the structured
// /notebooks/flashcards endpoint carries d.cards). Parse that
// strict card shape back into structured cards at render time,
// so every path gets the deck + the §86 Listen button
// (Orpheus via speakReply, browser voice on failure). The
// shape is strict on purpose: >= 2 items, each a non-empty
// question (a "?" or a Front:/Question:/Q: marker) with a
// non-empty answer (Back:/Answer:/A: marker or the lines
// after the question), no a)/b) option lines (a quiz is not
// a deck), and the list must be most of the message (a short
// intro at most) — a numbered how-to or a quiz stays text.
function parseFlashcardsText(text) {
  if (!text || typeof text !== "string") return null;
  const stripQ = (s) => s.replace(/^(front|question|q)\s*:\s*/i, "").trim();
  const stripA = (s) => s.replace(/^(back|answer|a)\s*:\s*/i, "").trim();
  const isOptionLine = (s) => /^[a-f][.)]\s+\S/i.test(s);
  const parseItem = (raw) => {
    const lines = raw.split("\n").map((l) => l.trim()).filter(Boolean);
    if (lines.length < 2) return null;
    if (lines.some(isOptionLine)) return null;
    const first = lines[0];
    const qMarked = /^(front|question|q)\s*:/i.test(first);
    const aMarked = lines.slice(1).some((l) => /^(back|answer|a)\s*:/i.test(l));
    const question = stripQ(first);
    const answer = stripA(lines.slice(1).join(" ").trim());
    if (!question || !answer) return null;
    if (question.length > 400 || answer.length > 800) return null;
    if (!qMarked && !aMarked && !/\?\s*$/.test(question)) return null;
    return { question, answer };
  };
  // Numbered shape: "1. Front: ...\nBack: ...\n\n2. ...".
  const marker = /^\s*\d+[.)]\s+/gm;
  const starts = [];
  let mm;
  while ((mm = marker.exec(text)) !== null) starts.push({ index: mm.index, len: mm[0].length });
  if (starts.length >= 2) {
    const intro = text.slice(0, starts[0].index).trim();
    if (intro.length <= 200) {
      const cards = [];
      for (let i = 0; i < starts.length; i++) {
        const from = starts[i].index + starts[i].len;
        const to = i + 1 < starts.length ? starts[i + 1].index : text.length;
        const card = parseItem(text.slice(from, to));
        if (!card) return null;
        cards.push(card);
      }
      if (cards.length >= 2) return cards;
    }
    return null;
  }
  // Unnumbered shape: "Front: ...\nBack: ..." blocks.
  const blocks = text.split(/\n\s*\n/).map((b) => b.trim()).filter(Boolean);
  if (blocks.length >= 2 && blocks.every((b) => /^front\s*:/i.test(b))) {
    const intro = text.slice(0, text.search(/^front\s*:/im)).trim();
    if (intro.length > 200) return null;
    const cards = [];
    for (const b of blocks) {
      const card = parseItem(b);
      if (!card) return null;
      cards.push(card);
    }
    if (cards.length >= 2) return cards;
  }
  return null;
}
// Live fix (0f85ac9 verification): generated cards rendered as
// STATIC TEXT — clicking one did nothing. A message carrying
// structured `cards` now renders an interactive flip/review
// deck instead (the numbered text stays in m.text as the
// fallback for older threads and the server sync). Review
// progress (current card, known/learning counts, flipped side)
// lives in a WeakMap keyed by the message object, so a log
// re-render keeps the place; reopening the chat restarts the
// deck at card 1.
const fcState = new WeakMap();
function fcStateOf(m) {
  let st = fcState.get(m);
  if (!st) { st = { i: 0, known: 0, unknown: 0, flipped: false }; fcState.set(m, st); }
  return st;
}
// §97 (item 11): Studio renderers — mind-map tree, slide
// viewer, data tables + SVG bar charts. All are built from
// the structured data on the message (m.tree / m.slides /
// m.tables / m.charts), so they re-render from history
// exactly like the flashcard deck. No numbers or nodes are
// ever invented: an empty array renders nothing (the caller
// shows the honest state instead).
function buildMindmapTree(tree) {
  const ul = document.createElement("ul");
  ul.className = "nb-mm";
  const addNode = (node, parentUl, depth) => {
    const li = document.createElement("li");
    const kids = Array.isArray(node.children) ? node.children.filter((c) => c && c.label) : [];
    if (kids.length) {
      const open = depth === 0;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "nb-mm-toggle";
      btn.setAttribute("aria-expanded", String(open));
      const chev = document.createElement("span");
      chev.className = "nb-chev-flip";
      chev.textContent = open ? "▾" : "▸";
      btn.appendChild(chev);
      const lab = document.createElement("span");
      lab.className = "nb-mm-label";
      lab.textContent = node.label;
      btn.appendChild(lab);
      const sub = document.createElement("ul");
      sub.hidden = !open;
      kids.forEach((c) => addNode(c, sub, depth + 1));
      btn.addEventListener("click", () => {
        const willOpen = sub.hidden;
        sub.hidden = !willOpen;
        btn.setAttribute("aria-expanded", String(willOpen));
        chev.textContent = willOpen ? "▾" : "▸";
      });
      li.appendChild(btn);
      li.appendChild(sub);
    } else {
      const dot = document.createElement("span");
      dot.className = "nb-mm-leaf";
      dot.textContent = "•";
      const lab = document.createElement("span");
      lab.textContent = node.label;
      li.appendChild(dot);
      li.appendChild(lab);
    }
    parentUl.appendChild(li);
  };
  addNode(tree, ul, 0);
  return ul;
}
// Studio round: the print deck for the PDF export — one
// section per slide, in deck order, each on its own printed
// page (see the @media print rules in css/app.css). Built
// from the slide DATA, not from the viewer DOM, so every
// slide prints even though the viewer only ever renders one
// at a time. display:none on screen; removed after printing.
function buildPrintDeck(slides) {
  const deck = document.createElement("div");
  deck.className = "nb-print-deck";
  deck.setAttribute("aria-hidden", "true");
  (slides || []).forEach((s) => {
    const sec = document.createElement("section");
    sec.className = "nb-print-slide";
    sec.dir = isArabicText(((s.title || "") + " " + (s.bullets || []).join(" "))) ? "rtl" : "ltr";
    const title = document.createElement("h2");
    title.className = "nb-print-slide-title";
    title.textContent = s.title || "";
    sec.appendChild(title);
    const ul = document.createElement("ul");
    (s.bullets || []).forEach((b) => { const li = document.createElement("li"); li.textContent = b; ul.appendChild(li); });
    sec.appendChild(ul);
    deck.appendChild(sec);
  });
  return deck;
}
function buildSlideViewer(m) {
  const slides = m.slides || [];
  const wrap = document.createElement("div");
  wrap.className = "nb-slides";
  const body = document.createElement("div");
  body.className = "nb-slides-body";
  const controls = document.createElement("div");
  controls.className = "nb-slides-controls";
  const prev = document.createElement("button");
  prev.type = "button";
  prev.className = "secondary";
  prev.innerHTML = '<span class="nb-chev-flip">‹</span>';
  prev.setAttribute("aria-label", "Previous slide");
  const counter = document.createElement("span");
  counter.className = "nb-slides-counter";
  const next = document.createElement("button");
  next.type = "button";
  next.className = "secondary";
  next.innerHTML = '<span class="nb-chev-flip">›</span>';
  next.setAttribute("aria-label", "Next slide");
  const fs = document.createElement("button");
  fs.type = "button";
  fs.className = "secondary";
  fs.textContent = "⛶";
  fs.setAttribute("aria-label", "Fullscreen");
  const printBtn = document.createElement("button");
  printBtn.type = "button";
  printBtn.className = "secondary";
  printBtn.textContent = "PDF";
  printBtn.setAttribute("aria-label", "Export as PDF");
  let idx = 0;
  const render = () => {
    const s = slides[idx] || {};
    body.innerHTML = "";
    body.dir = isArabicText(((s.title || "") + " " + (s.bullets || []).join(" "))) ? "rtl" : "ltr";
    const title = document.createElement("p");
    title.className = "nb-slides-title";
    title.textContent = s.title || "";
    body.appendChild(title);
    const ul = document.createElement("ul");
    (s.bullets || []).forEach((b) => { const li = document.createElement("li"); li.textContent = b; ul.appendChild(li); });
    body.appendChild(ul);
    counter.textContent = (idx + 1) + " / " + slides.length;
    prev.disabled = idx === 0;
    next.disabled = idx === slides.length - 1;
  };
  prev.addEventListener("click", () => { if (idx > 0) { idx--; render(); } });
  next.addEventListener("click", () => { if (idx < slides.length - 1) { idx++; render(); } });
  fs.addEventListener("click", () => { try { if (wrap.requestFullscreen) wrap.requestFullscreen(); } catch (e) {} });
  printBtn.addEventListener("click", () => {
    // Studio round: the viewer renders ONE slide at a time, so
    // printing the viewer could only ever print that slide —
    // and the old print CSS hid the rest with visibility:hidden,
    // which keeps layout space, so the PDF was slide 1 + blank
    // pages. Instead, build a print-only deck with EVERY slide
    // (one section per slide, page break between them) and print
    // that; the deck is display:none on screen and removed
    // after printing.
    const deck = buildPrintDeck(slides);
    document.body.appendChild(deck);
    const done = () => { deck.remove(); window.removeEventListener("afterprint", done); };
    window.addEventListener("afterprint", done);
    try { window.print(); } catch (e) { done(); }
  });
  controls.appendChild(prev);
  controls.appendChild(counter);
  controls.appendChild(next);
  controls.appendChild(fs);
  controls.appendChild(printBtn);
  wrap.appendChild(body);
  wrap.appendChild(controls);
  render();
  return wrap;
}
function buildDatatableView(m) {
  const wrap = document.createElement("div");
  (m.tables || []).forEach((tb) => {
    const title = document.createElement("p");
    title.className = "nb-dt-title";
    title.textContent = tb.title || "";
    wrap.appendChild(title);
    const holder = document.createElement("div");
    holder.className = "md-table-wrap";
    const table = document.createElement("table");
    const thead = document.createElement("thead");
    const hr = document.createElement("tr");
    (tb.headers || []).forEach((h) => { const th = document.createElement("th"); th.textContent = String(h == null ? "" : h); hr.appendChild(th); });
    thead.appendChild(hr);
    table.appendChild(thead);
    const tbody = document.createElement("tbody");
    (tb.rows || []).forEach((row, ri) => {
      const tr = document.createElement("tr");
      const marks = (tb.cell_sourced && tb.cell_sourced[ri]) || [];
      (row || []).forEach((cell, ci) => {
        const td = document.createElement("td");
        td.textContent = String(cell == null ? "" : cell);
        // §98 (F-07, coordinator): a numeric cell the notebook
        // context never states carries the "unsourced" mark —
        // same mark the saved .txt uses.
        if (marks[ci] === false) {
          td.classList.add("nb-unsourced");
          const mark = document.createElement("span");
          mark.className = "nb-unsourced-mark";
          mark.textContent = t("nb_unsourced");
          td.appendChild(mark);
          td.title = t("nb_unsourced");
        }
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    holder.appendChild(table);
    wrap.appendChild(holder);
  });
  (m.charts || []).forEach((ch) => {
    const title = document.createElement("p");
    title.className = "nb-dt-title";
    title.textContent = ch.title || "";
    wrap.appendChild(title);
    wrap.appendChild(buildSvgBarChart(ch));
  });
  return wrap;
}
function buildSvgBarChart(ch) {
  const labels = (ch.labels || []).map(String);
  const values = (ch.values || []).map((v) => Number(v) || 0);
  const n = Math.max(labels.length, values.length);
  const W = 320, H = 180, padB = 28, padT = 22, padX = 8;
  const max = Math.max.apply(null, values.concat([0]));
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 " + W + " " + H);
  svg.setAttribute("class", "nb-chart");
  svg.setAttribute("role", "img");
  const rtl = (document.documentElement.dir || "") === "rtl";
  const slot = (W - padX * 2) / Math.max(n, 1);
  const barW = Math.max(8, Math.min(48, slot * 0.6));
  for (let i = 0; i < n; i++) {
    const v = values[i] || 0;
    const h = max > 0 ? ((H - padT - padB) * v) / max : 0;
    const xCenter = rtl ? (W - padX - slot * i - slot / 2) : (padX + slot * i + slot / 2);
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("x", String(xCenter - barW / 2));
    rect.setAttribute("y", String(H - padB - h));
    rect.setAttribute("width", String(barW));
    rect.setAttribute("height", String(Math.max(h, 0)));
    rect.setAttribute("class", "nb-chart-bar");
    svg.appendChild(rect);
    const val = document.createElementNS("http://www.w3.org/2000/svg", "text");
    val.setAttribute("x", String(xCenter));
    val.setAttribute("y", String(Math.max(H - padB - h - 4, 12)));
    val.setAttribute("class", "nb-chart-val" + ((ch.value_sourced && ch.value_sourced[i] === false) ? " nb-chart-val-unsourced" : ""));
    val.textContent = String(v);
    // §98 (F-07, coordinator): an unsourced chart value gets
    // the same mark as an unsourced table cell.
    if (ch.value_sourced && ch.value_sourced[i] === false) {
      const tip = document.createElementNS("http://www.w3.org/2000/svg", "title");
      tip.textContent = t("nb_unsourced");
      val.appendChild(tip);
    }
    svg.appendChild(val);
    const lab = document.createElementNS("http://www.w3.org/2000/svg", "text");
    lab.setAttribute("x", String(xCenter));
    lab.setAttribute("y", String(H - 8));
    lab.setAttribute("class", "nb-chart-lab");
    const full = labels[i] || "";
    lab.textContent = full.length > 10 ? full.slice(0, 9) + "…" : full;
    const tip = document.createElementNS("http://www.w3.org/2000/svg", "title");
    tip.textContent = full;
    lab.appendChild(tip);
    svg.appendChild(lab);
  }
  return svg;
}
function buildFlashcardDeck(m) {
  const cards = m.cards || [];
  const st = fcStateOf(m);
  const wrap = document.createElement("div");
  wrap.className = "fc-deck";
  const render = () => {
    wrap.innerHTML = "";
    if (st.i >= cards.length) {
      const done = document.createElement("div");
      done.className = "fc-done";
      done.innerHTML = '<div class="fc-done-title">' + esc(t("fc_done")) + '</div>' +
        '<div class="fc-done-sub">' + esc(t("fc_done_sub", { known: st.known, unknown: st.unknown })) + '</div>';
      const again = document.createElement("button");
      again.type = "button";
      again.className = "secondary";
      again.textContent = t("fc_again");
      again.addEventListener("click", () => { st.i = 0; st.known = 0; st.unknown = 0; st.flipped = false; render(); });
      done.appendChild(again);
      wrap.appendChild(done);
      return;
    }
    const card = cards[st.i] || {};
    const prog = document.createElement("div");
    prog.className = "fc-progress";
    prog.textContent = t("fc_card_of", { i: st.i + 1, n: cards.length }) + "  ·  ✓ " + st.known + "  ·  ✗ " + st.unknown;
    wrap.appendChild(prog);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "fc-card";
    btn.innerHTML = '<div class="fc-side-label">' + esc(st.flipped ? t("fc_answer") : t("fc_question")) + '</div>' +
      '<div class="fc-body">' + esc(st.flipped ? (card.answer || "") : (card.question || "")) + '</div>' +
      '<div class="fc-hint">' + esc(st.flipped ? t("fc_tap_question") : t("fc_tap_flip")) + '</div>';
    btn.addEventListener("click", () => { st.flipped = !st.flipped; render(); });
    wrap.appendChild(btn);
    const actions = document.createElement("div");
    actions.className = "fc-actions";
    const know = document.createElement("button");
    know.type = "button";
    know.className = "fc-know";
    know.textContent = t("fc_know");
    know.addEventListener("click", () => { st.known += 1; st.i += 1; st.flipped = false; render(); });
    const dont = document.createElement("button");
    dont.type = "button";
    dont.className = "fc-dont";
    dont.textContent = t("fc_dont");
    dont.addEventListener("click", () => { st.unknown += 1; st.i += 1; st.flipped = false; render(); });
    // §86 Orpheus maximum use: read the shown side aloud —
    // the question, or the answer once flipped. Card texts
    // are short (one sentence or a phrase), so they normally
    // ride the server Orpheus voice via speakReply(); a long
    // card side, or any server failure, falls back to the
    // browser voice, exactly like voice-mode replies.
    const listen = document.createElement("button");
    listen.type = "button";
    listen.className = "secondary fc-listen-btn";
    listen.textContent = t("fc_listen");
    listen.addEventListener("click", () => {
      speakReply(st.flipped ? (card.answer || "") : (card.question || ""), null);
    });
    actions.appendChild(know);
    actions.appendChild(dont);
    actions.appendChild(listen);
    wrap.appendChild(actions);
    // Anki export for THIS deck: the cards belong to a
    // notebook (m.notebookId) — the Studio button alone is not
    // reachable from the main chat, and it silently did nothing
    // there. Library-scope cards carry no notebook id, so no
    // export is offered for them.
    if (m.notebookId) {
      const expRow = document.createElement("div");
      expRow.className = "fc-export-row";
      const exp = document.createElement("button");
      exp.type = "button";
      exp.className = "secondary fc-export-btn";
      exp.textContent = t("nb_export_anki");
      exp.addEventListener("click", () => downloadFlashcardsApkg(m.notebookId));
      expRow.appendChild(exp);
      wrap.appendChild(expRow);
    }
  };
  render();
  return wrap;
}
async function postNotebookAudio(notebookId, topic, opts) {
  const body = {};
  if (topic) body.topic = topic;
  if (notebookId) body.notebook_id = notebookId;
  if (opts) {
    if (opts.lang) body.lang = opts.lang;
    if (opts.length) body.length = opts.length;
    if (opts.session_text) body.session_text = opts.session_text;
    if (opts.topic_source) body.topic_source = opts.topic_source;
    if (opts.ui_lang) body.ui_lang = opts.ui_lang;
  }
  return api("/notebooks/audio-overview", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}
// Perf §3.6a: streamed audio overview. Contract (audio
// worker): POST /notebooks/audio-overview/stream, SSE events
// `chunk` {index, audio_b64, mime}, `done` {chunks, cached}
// (+ script/language/voice when the server sends them),
// `error` {message}. The FIRST chunk plays immediately — one
// Audio element, sequential chaining via onended, the rest
// queued — so time-to-first-audio is one chunk, not the whole
// overview. Any failure BEFORE the first chunk plays falls
// back to the non-stream postNotebookAudio; a failure AFTER
// playback started keeps the chunks that played and reports
// the cutoff honestly instead of re-running the whole
// generation.
let _streamAudioEl = null; // the single chained player
let _streamAudioQueue = []; // pending {audio_b64, mime} in order
let _streamAudioPlaying = false;
function stopStreamAudio() {
  _streamAudioQueue = [];
  _streamAudioPlaying = false;
  if (_streamAudioEl) { try { _streamAudioEl.pause(); } catch (e) {} }
  _streamAudioEl = null;
}
function playNextStreamAudioChunk() {
  if (_streamAudioPlaying) return;
  const next = _streamAudioQueue.shift();
  if (!next) { _streamAudioEl = null; return; }
  _streamAudioPlaying = true;
  const a = new Audio("data:" + (next.mime || "audio/mpeg") + ";base64," + (next.audio_b64 || ""));
  _streamAudioEl = a;
  a.onended = () => { _streamAudioPlaying = false; _streamAudioEl = null; playNextStreamAudioChunk(); };
  const p = a.play();
  if (p && typeof p.catch === "function") p.catch(() => { _streamAudioPlaying = false; _streamAudioEl = null; playNextStreamAudioChunk(); });
}
function queueStreamAudioChunk(chunk) {
  const first = !_streamAudioPlaying && !_streamAudioQueue.length && !_streamAudioEl;
  _streamAudioQueue.push({ audio_b64: chunk.audio_b64 || "", mime: chunk.mime || "audio/mpeg" });
  if (first) {
    try { window.__streamAudioFirstAt = Date.now(); } catch (e) {}
    playNextStreamAudioChunk();
  }
}
// Byte-concatenate base64 payloads into one base64 string.
// Valid for frame-based audio (MP3) — NOT for WAV, whose
// chunks each carry a header (those stay as audioChunks).
function combineBase64Chunks(chunks) {
  const bytes = [];
  for (const c of chunks) {
    const b64 = c.audio_b64 || "";
    if (!b64) continue;
    const bin = atob(b64);
    for (let i = 0; i < bin.length; i++) bytes.push(bin.charCodeAt(i));
  }
  let out = "";
  const CH = 8192;
  for (let i = 0; i < bytes.length; i += CH) {
    out += String.fromCharCode.apply(null, bytes.slice(i, i + CH));
  }
  return btoa(out);
}
async function streamAudioOverview(nbId, topic, opts) {
  stopStreamAudio();
  const body = {};
  if (topic) body.topic = topic;
  if (nbId) body.notebook_id = nbId;
  if (opts) {
    if (opts.lang) body.lang = opts.lang;
    if (opts.length) body.length = opts.length;
    if (opts.session_text) body.session_text = opts.session_text;
    if (opts.topic_source) body.topic_source = opts.topic_source;
    if (opts.ui_lang) body.ui_lang = opts.ui_lang;
  }
  const chunks = [];
  let doneInfo = null;
  let streamError = null;
  let donePayload = null;
  const onEvent = (type, data) => {
    if (type === "chunk" && data && typeof data === "object") {
      const chunk = { index: (typeof data.index === "number") ? data.index : chunks.length, audio_b64: data.audio_b64 || "", mime: data.mime || "audio/mpeg" };
      chunks.push(chunk);
      queueStreamAudioChunk(chunk);
    } else if ((type === "script" || type === "meta") && data && typeof data === "object") {
      // Tolerated: the server may send the script ahead of the
      // audio (it is generated first). Kept for the message.
      doneInfo = Object.assign(doneInfo || {}, data);
    }
  };
  try {
    donePayload = await streamJsonEvents("/notebooks/audio-overview/stream", body, onEvent);
  } catch (e) {
    streamError = e;
  }
  return { chunks, done: Object.assign({}, doneInfo || {}, donePayload || {}), error: streamError };
}
// Perf §3.6a: the audio-overview fetch both runners share —
// stream first (first audio in ~one chunk), non-stream fallback
// when the stream fails before anything played. Returns the
// postNotebookAudio shape, plus `streamed` and either a
// combined audio blob (one MP3) or `audioChunks` (WAV).
function audioOverviewFromChunks(chunks, done, cutoff, nbId, topic) {
  const script = (done && typeof done.script === "string" && done.script.trim()) ? done.script : null;
  const language = (done && typeof done.language === "string" && done.language.trim()) ? done.language : null;
  const out = {
    script: script || t("audio_stream_ready"),
    language: language || (script && isArabicText(script) ? "ar" : "en"),
    topic: (done && done.topic) || topic || null,
    notebook_id: (done && done.notebook_id) || nbId || null,
    audio_available: true,
    voice_path: (done && (done.voice_path || done.engine)) || null,
    voice_note: (done && done.voice_note) || null,
    streamed: true,
  };
  if (done) {
    if (done.voice_engine) out.voice_engine = done.voice_engine;
    if (done.voice_name) out.voice_name = done.voice_name;
    if (done.engine) out.engine = done.engine;
    if (done.voice) out.voice = done.voice;
  }
  if (cutoff) out.streamCutoff = true;
  // MP3 chunks concatenate into one valid MP3 — the message
  // then renders the normal server player (replayable, synced,
  // tiny-voca option intact). WAV chunks each carry a header,
  // so they cannot be concatenated: they ride as audioChunks
  // and replay through the chained player instead.
  const mimes = new Set(chunks.map((c) => c.mime || "audio/mpeg"));
  const singleMime = mimes.size === 1 ? (chunks[0].mime || "audio/mpeg") : null;
  if (singleMime && !/wav/i.test(singleMime)) {
    out.audio_base64 = combineBase64Chunks(chunks);
    out.audio_mime = singleMime;
  } else {
    out.audioChunks = chunks;
    out.audio_mime = singleMime || "audio/mpeg";
  }
  return out;
}
async function getAudioOverview(nbId, topic, opts) {
  // §107: the session context rides on every overview
  // request — the thread's recent user messages (the language
  // follows the whole session, not the auto-filled title) and
  // the interface language. An explicit opts.lang/length
  // (a follow-up constraint) wins over the context.
  const ctx = overviewRequestContext(opts && opts.topic_source);
  const merged = Object.assign({}, ctx, opts || {});
  const s = await streamAudioOverview(nbId, topic, merged);
  if (!s.chunks.length) return postNotebookAudio(nbId, topic, merged); // empty stream, or failed before any audio — clean fallback
  if (s.error) return audioOverviewFromChunks(s.chunks, s.done, true, nbId, topic); // partial: keep what played, note the cutoff
  return audioOverviewFromChunks(s.chunks, s.done, false, nbId, topic);
}
// §107: the session context for an audio-overview request.
// session_text is the thread's recent user messages (capped);
// topic_source says whether the topic is the user's own
// words ("user") or an auto-filled title ("title") — a title
// is content, not a language instruction. ui_lang comes from
// the document element (the i18n module keeps it in sync).
function overviewRequestContext(topicSource) {
  let session = "";
  try {
    session = (Array.isArray(chatMsgs) ? chatMsgs : [])
      .filter((m) => m && m.who === "user" && typeof m.text === "string" && m.text.trim())
      .slice(-5).map((m) => m.text.trim()).join("\n");
  } catch (e) { session = ""; }
  let ui = null;
  try { ui = (document && document.documentElement && document.documentElement.lang) || null; } catch (e) { ui = null; }
  return {
    session_text: session ? session.slice(0, 1000) : null,
    topic_source: topicSource || "user",
    ui_lang: ui || null,
  };
}
// §88 item 5: the audio overview is document-grounded — ask
// the server whether any document covers the topic BEFORE
// generating. Returns true/false, or null when the check
// itself fails (fail-open: the generation endpoint still
// 400s honestly for uncovered topics).
async function checkAudioCoverage(topic, notebookId) {
  const q = "/notebooks/audio-overview/coverage?topic=" + encodeURIComponent(topic || "");
  const url = notebookId ? q + "&notebook_id=" + encodeURIComponent(notebookId) : q;
  try {
    const d = await api(url);
    return d && typeof d.covered === "boolean" ? d.covered : null;
  } catch (e) {
    return null;
  }
}
// §91 (voice): server audio, shape-tolerant. The current
// server returns FLAT fields (audio_base64 / audio_mime /
// audio_available / voice_path "orpheus"|"gtts"|"client");
// the server worker's new contract nests them under
// `audio` with engine/voice labels (audio.engine /
// audio.voice). Both shapes are accepted, and the engine /
// voice ride on the message so the player can be LABELLED
// with the voice that actually spoke. Returns null when
// there is no usable server audio at all.
function extractServerAudio(d) {
  if (!d || typeof d !== "object") return null;
  const nested = (d.audio && typeof d.audio === "object") ? d.audio : null;
  const bytes = (nested && (nested.base64 || nested.data)) || d.audio_base64 || null;
  const url = (nested && (nested.url || nested.src)) || d.audio_url || null;
  const available = nested ? (nested.available !== false && !!(bytes || url))
    : !!(d.audio_available && bytes);
  if (!available || !(bytes || url)) return null;
  return {
    mime: (nested && nested.mime) || d.audio_mime || "audio/mpeg",
    base64: bytes || undefined,
    url: url || undefined,
    // Label: the new engine/voice fields win — the server's
    // real names are voice_engine / voice_name (flat) or
    // audio.voice_engine / audio.voice_name (nested); the
    // existing voice_path ("orpheus"/"gtts") is the fallback;
    // with neither, the player shows the generic server label.
    engine: (nested && (nested.engine || nested.voice_engine || nested.voice_path)) || d.engine || d.voice_engine || d.voice_path || null,
    voice: (nested && (nested.voice || nested.voice_name)) || d.voice || d.voice_name || null,
    // §97 (item 3e, reconciliation): the server now reports
    // WHY gTTS spoke instead of Orpheus (voice_note, null
    // when Orpheus spoke or no server audio). It rides on
    // the audio object so the renderer can show it under
    // the player; the label itself stays the actual engine.
    voiceNote: (nested && nested.voice_note) || d.voice_note || null,
  };
}
function audioVoiceLabel(a) {
  if (!a) return t("audio_server_voice");
  const eng = (a.engine || "").trim();
  const v = (a.voice || "").trim();
  if (eng || v) return [eng, v].filter(Boolean).join(" · ");
  return t("audio_server_voice");
}
function audioMsgOpts(d) {
  // Change 5: the playback language comes from the SERVER
  // (d.language — the language the script was written in).
  // Only when the server says nothing do we fall back to
  // detecting it from the script text — never a hardcoded
  // "en", or an Arabic overview would play in an English voice.
  const opts = { kind: "audio", lang: d.language || (isArabicText(d.script) ? "ar" : "en"), mode: "audio_overview", chat_mode: "audio_overview", topic: d.topic || null, notebookId: d.notebook_id || null };
  const audio = extractServerAudio(d);
  if (audio) {
    opts.audio = audio;
  } else if (Array.isArray(d.audioChunks) && d.audioChunks.length) {
    // Perf §3.6a: a streamed overview whose chunks could not
    // be combined into one blob (WAV) — the renderer replays
    // them through the chained player. The chunks themselves
    // are NOT synced to the server (they are not in the sync
    // allow-list); the script text still syncs.
    opts.audioChunks = d.audioChunks;
    const v = { engine: d.voice_engine || d.engine || d.voice_path || null, voice: d.voice_name || d.voice || null };
    if (v.engine || v.voice) opts.audioVoice = v;
  } else {
    // §91 (voice): no server audio is an HONEST failure, not
    // a silent swap — the message carries the flag, and the
    // renderer shows the failure note next to the labelled
    // browser-voice button.
    opts.speak = true;
    opts.audio_failed = true;
  }
  // Perf §3.6a: the stream cut off after some chunks played —
  // the message says so honestly.
  if (d.streamCutoff) opts.streamCutoff = true;
  return opts;
}
// Unified-mode runners (notebook scope): the mode's message IS
// the topic — no dialog, unlike the Studio buttons.
// Stage F10: stream the research (synthesis tokens paint
// the bubble; progress names the phase); ANY stream failure
// falls back to the plain POST and stamps streamFallback.
// `threadId` is the log the bubble paints in (null = the
// open logs); `accThreadId` is the thread the streamed
// partial persists into — the notebook path passes its
// notebook id so no partial leaks into the chat thread.
async function researchWithStream(topic, nbId, threadId, accThreadId) {
  const acc = { text: "", threadId: accThreadId, mode: "deep_research" };
  try {
    const d = await postNotebookResearchStream(topic, nbId, (type, data) => { if (type === "progress") sseChatProgress(acc, threadId, type, data); else sseChatToken(acc, threadId, type, data); });
    hideStreamBubble();
    return { d, streamFailed: false };
  } catch (e) {
    noteStreamFailure("/notebooks/research/stream", e);
    try {
      const d = await postNotebookResearch(topic, nbId);
      return { d, streamFailed: true };
    } finally {
      hideStreamBubble();
    }
  }
}
async function runUnifiedResearch(topic, threadId, notebookId) {
  const nbId = notebookId === undefined ? currentScope.notebookId : notebookId;
  const { d, streamFailed } = await researchWithStream(topic, nbId, threadId, threadId);
  // §91 (problem 4): stamp the mode on the message — these
  // runners used to leave it off, so the thread's badge and
  // filter fell back to whatever mode happened to be current.
  // §96 (P1-3): both research paths stamp identically, and
  // the sources ride structured (library|web) on the message.
  const srcs = normalizeResearchSources(d.sources);
  addChatMsg("bot", renderResearchText(d), { kind: "research", source: researchSourceOf(srcs), sources: srcs, mode: "deep_research", chat_mode: "deep_research", threadId, streamFallback: streamFailed });
  await loadDocs();
  await renderNotebookDocs();
  await loadNotebooks(); // §98 (F-13): the report saved a document — refresh sidebar counts
}
async function runUnifiedFlashcards(topic, threadId, notebookId) {
  const nbId = notebookId === undefined ? currentScope.notebookId : notebookId;
  const { d, streamFailed } = await flashcardsWithStream(topic, nbId, threadId, threadId);
  // §90: a library deck the library does not cover is
  // generated from general knowledge (grounded: false) —
  // mark it honestly with the "Free chat" source and the
  // ungrounded badge, never a RAG badge for cards that did
  // not come from the documents. A notebook deck is always
  // grounded (the endpoint never falls back there).
  const general = d.grounded === false;
  addChatMsg("bot", flashcardsText(d), { kind: "flashcards",
    source: general ? "free" : "rag",
    grounding: general ? { grounded: false, source: "" }
                       : { grounded: true, source: "" },
    cards: d.cards || [], notebookId: nbId || null, mode: "flashcards", chat_mode: "flashcards", threadId, streamFallback: streamFailed });
  // Anki export needs a notebook (unstored library cards carry
  // no id); only offer it for a notebook scope.
  const exp = $("nb-flashcards-export-btn");
  if (exp) exp.hidden = !(currentScope.type === "notebook" && d.cards && d.cards.length);
}
async function runUnifiedAudio(topic, threadId, notebookId, opts) {
  const nbId = notebookId === undefined ? currentScope.notebookId : notebookId;
  opts = opts || {};
  // §100 (live fix, same class as the Studio audio card): the
  // topic may be empty — a fresh chat has no title yet — and
  // the server 400s "topic must not be empty". Fall back to
  // the notebook title when one is scoped, else to the
  // whole-library meta question, which the server grounds in
  // the library (the coverage pre-check mirrors this exactly).
  // §107: a title fallback is NOT the user's words, so it
  // rides as topic_source "title" — the title is content,
  // never a language instruction.
  if (!topic || !String(topic).trim()) {
    const nb = nbId ? notebooks.find((n) => n.id === nbId) : null;
    topic = (nb && nb.title) || t("audio_whole_library_topic");
    if (!opts.topic_source) opts.topic_source = "title";
  }
  // §88 item 5: an uncovered topic is told up front — no
  // generation starts, so the user never waits minutes for a
  // rejection. A failed check fails open (generation runs).
  const covered = await checkAudioCoverage(topic, nbId);
  if (covered === false) {
    addChatMsg("bot", t("audio_no_cover"), { threadId });
    return;
  }
  const d = await getAudioOverview(nbId, topic, opts);
  addChatMsg("bot", d.script || t("tut_no_reply"), Object.assign(audioMsgOpts(d), { threadId }));
}
// Decision 78: Flashcards — one LLM call generates the deck,
// rendered as a kind-labelled message; the Anki export button
// appears once cards exist.
async function runNotebookFlashcards() {
  if (nbBusy || !currentNotebook || notebookDocs.length === 0) return;
  nbBusy = true;
  setNotebookActionsEnabled();
  const btn = $("nb-flashcards-btn");
  const label = btn.querySelector(".nb-studio-label") || btn;
  label.textContent = t("nb_generating");
  const typing = addNotebookTyping();
  try {
    // Stage F10: the Studio button generates from the whole
    // notebook — the notebook-bound endpoint (and its stream
    // twin), not the topic endpoint with the title as a
    // topic. The old call passed the title only because the
    // topic endpoint used to 400 without one.
    const { d, streamFailed } = await flashcardsBoundWithStream(currentNotebook, currentNotebook);
    typing.remove();
    addNotebookMsg("bot", flashcardsText(d), { kind: "flashcards", cards: d.cards || [], notebookId: currentNotebook, mode: "flashcards", chat_mode: "flashcards", streamFallback: streamFailed });
    const exp = $("nb-flashcards-export-btn");
    if (exp) exp.hidden = !(d.cards && d.cards.length);
  } catch (e) {
    typing.remove();
    addNotebookMsg("bot", (e && e.signedOut) ? t("auth_need_sign_in") : t("tut_error") + (e.message || String(e)));
  } finally {
    nbBusy = false;
    label.textContent = t("nb_studio_flashcards");
    setNotebookActionsEnabled();
    refreshStudioOutputs();
    await loadNotebooks(); // §98 (F-13)
  }
}
// Decision 77: Deep research — the topic comes from the same
// in-page dialog as a notebook name; the report renders as a
// kind-labelled message and is saved as a document in the
// notebook, so the Sources list refreshes.
async function runNotebookResearch() {
  if (nbBusy || !currentNotebook || notebookDocs.length === 0) return;
  const topic = await askNotebookName(t("nb_research_topic_prompt"), "");
  if (topic === null) return;
  const clean = (topic || "").trim();
  if (!clean) return;
  nbBusy = true;
  setNotebookActionsEnabled();
  const btn = $("nb-research-btn");
  const label = btn.querySelector(".nb-studio-label") || btn;
  label.textContent = t("nb_generating");
  const typing = addNotebookTyping();
  try {
    const { d, streamFailed } = await researchWithStream(clean, currentNotebook, null, currentNotebook);
    typing.remove();
    // §96 (P1-3): stamped identically to runUnifiedResearch.
    const srcs = normalizeResearchSources(d.sources);
    addNotebookMsg("bot", renderResearchText(d), { kind: "research", source: researchSourceOf(srcs), sources: srcs, mode: "deep_research", chat_mode: "deep_research", streamFallback: streamFailed });
    // The report is a new library document: refresh the
    // library snapshot first (75-add-fix pattern), or the
    // picker would not list it.
    await loadDocs();
    await renderNotebookDocs();
  } catch (e) {
    typing.remove();
    addNotebookMsg("bot", (e && e.signedOut) ? t("auth_need_sign_in") : t("tut_error") + (e.message || String(e)));
  } finally {
    nbBusy = false;
    label.textContent = t("nb_studio_research");
    setNotebookActionsEnabled();
    refreshStudioOutputs();
    await loadNotebooks(); // §98 (F-13)
  }
}
// §97 (item 11): the three new Studio cards. Each follows
// the flashcards/research pattern: guard on nbBusy + empty
// notebook, POST its studio endpoint with {lang: uiLang},
// render the result as a kind-labelled chat message, refresh
// the saved-outputs list (the server saves the generation
// the same way it saves a research report). Empty notebook
// → the card is disabled (setNotebookActionsEnabled); a
// generation that returns no content → an honest message,
// never invented content.
async function runNotebookMindmap() {
  if (nbBusy || !currentNotebook || notebookDocs.length === 0) return;
  nbBusy = true;
  setNotebookActionsEnabled();
  const btn = $("nb-mindmap-btn");
  const label = btn.querySelector(".nb-studio-label") || btn;
  label.textContent = t("nb_generating");
  const typing = addNotebookTyping();
  try {
    const d = await api("/notebooks/" + encodeURIComponent(currentNotebook) + "/studio/mindmap", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ lang: uiLang }) });
    typing.remove();
    if (d && d.tree && d.tree.label) addNotebookMsg("bot", t("nb_mindmap_ready", { topic: d.tree.label }), { kind: "mindmap", tree: d.tree, mode: "mindmap", chat_mode: "mindmap" });
    else addNotebookMsg("bot", t("tut_error") + ((d && d.error) ? " " + d.error : ""));
  } catch (e) {
    typing.remove();
    addNotebookMsg("bot", (e && e.signedOut) ? t("auth_need_sign_in") : t("tut_error") + (e.message || String(e)));
  } finally {
    nbBusy = false;
    label.textContent = t("nb_studio_mindmap");
    setNotebookActionsEnabled();
    refreshStudioOutputs();
    await loadNotebooks(); // §98 (F-13)
  }
}
async function runNotebookSlides() {
  if (nbBusy || !currentNotebook || notebookDocs.length === 0) return;
  nbBusy = true;
  setNotebookActionsEnabled();
  const btn = $("nb-slides-btn");
  const label = btn.querySelector(".nb-studio-label") || btn;
  label.textContent = t("nb_generating");
  const typing = addNotebookTyping();
  try {
    const d = await api("/notebooks/" + encodeURIComponent(currentNotebook) + "/studio/slides", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ lang: uiLang }) });
    typing.remove();
    if (d && Array.isArray(d.slides) && d.slides.length) addNotebookMsg("bot", t("nb_slides_ready", { title: d.title || "" }), { kind: "slides", slidesTitle: d.title || "", slides: d.slides, mode: "slides", chat_mode: "slides" });
    else addNotebookMsg("bot", (d && d.error) ? t("tut_error") + " " + d.error : t("nb_slides_none"));
  } catch (e) {
    typing.remove();
    addNotebookMsg("bot", (e && e.signedOut) ? t("auth_need_sign_in") : t("tut_error") + (e.message || String(e)));
  } finally {
    nbBusy = false;
    label.textContent = t("nb_studio_slides");
    setNotebookActionsEnabled();
    refreshStudioOutputs();
    await loadNotebooks(); // §98 (F-13)
  }
}
async function runNotebookDatatable() {
  if (nbBusy || !currentNotebook || notebookDocs.length === 0) return;
  nbBusy = true;
  setNotebookActionsEnabled();
  const btn = $("nb-data-table-btn");
  const label = btn.querySelector(".nb-studio-label") || btn;
  label.textContent = t("nb_generating");
  const typing = addNotebookTyping();
  try {
    const d = await api("/notebooks/" + encodeURIComponent(currentNotebook) + "/studio/data-table", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ lang: uiLang }) });
    typing.remove();
    const tables = (d && Array.isArray(d.tables)) ? d.tables : [];
    const charts = (d && Array.isArray(d.charts)) ? d.charts : [];
    if (tables.length || charts.length) addNotebookMsg("bot", t("nb_datatable_ready"), { kind: "datatable", tables, charts, mode: "datatable", chat_mode: "datatable" });
    else addNotebookMsg("bot", (d && d.error) ? t("tut_error") + " " + d.error : t("nb_datatable_none"));
  } catch (e) {
    typing.remove();
    addNotebookMsg("bot", (e && e.signedOut) ? t("auth_need_sign_in") : t("tut_error") + (e.message || String(e)));
  } finally {
    nbBusy = false;
    label.textContent = t("nb_studio_datatable");
    setNotebookActionsEnabled();
    refreshStudioOutputs();
    await loadNotebooks(); // §98 (F-13)
  }
}
// §97 (item 11): the saved Studio outputs list — GET
// /notebooks/{id}/studio/outputs → {outputs: [{id, kind,
// title, created_at}]}. Open fetches the single output from
// the same resource (GET .../outputs/{id}) and re-renders it
// as a chat message by kind; Delete removes it (DELETE
// .../outputs/{id}). Both fail honestly until the server
// lands the resource — the list itself fails soft (empty
// note) so an unbuilt endpoint does not error the Studio tab.
async function refreshStudioOutputs() {
  const list = $("nb-studio-outputs-list");
  const empty = $("nb-studio-outputs-empty");
  if (!list || !empty) return;
  if (!currentNotebook) { list.innerHTML = ""; empty.hidden = false; return; }
  let d = null;
  try { d = await api("/notebooks/" + encodeURIComponent(currentNotebook) + "/studio/outputs"); } catch (e) { d = null; }
  if (!d || !Array.isArray(d.outputs)) { list.innerHTML = ""; empty.hidden = false; return; }
  list.innerHTML = "";
  empty.hidden = d.outputs.length > 0;
  d.outputs.forEach((o) => {
    const row = document.createElement("div");
    row.className = "nb-output-row";
    const kind = document.createElement("span");
    kind.className = "nb-output-kind";
    const kindKey = "nb_kind_" + (o.kind || "");
    const kindLabel = t(kindKey);
    kind.textContent = (kindLabel === kindKey) ? (o.kind || "") : kindLabel;
    const title = document.createElement("span");
    title.className = "title";
    title.textContent = o.title || "";
    title.title = o.title || "";
    const date = document.createElement("span");
    date.className = "date";
    try { date.textContent = o.created_at ? new Date(o.created_at).toLocaleDateString(uiLang === "ar" ? "ar-EG" : "en", { day: "numeric", month: "short" }) : ""; } catch (e) { date.textContent = ""; }
    const open = document.createElement("button");
    open.type = "button";
    open.className = "secondary";
    open.textContent = t("nb_outputs_open");
    open.addEventListener("click", async () => { await openStudioOutput(o); });
    const del = document.createElement("button");
    del.type = "button";
    del.className = "secondary";
    del.textContent = t("nb_outputs_delete");
    del.addEventListener("click", async () => {
      // §99 (F-19): two-click confirm, the library-delete
      // pattern (F-35) — deleting a Studio output now deletes
      // EVERYWHERE, including its library document. The first
      // click arms this button with the warning; the second
      // click deletes. Arming another row's button disarms
      // this one, and a list refresh rebuilds the rows
      // unarmed.
      if (del.dataset.armed !== "1") {
        list.querySelectorAll("[data-armed='1']").forEach((b) => {
          b.dataset.armed = "";
          b.textContent = t("nb_outputs_delete");
          b.classList.remove("armed");
        });
        del.dataset.armed = "1";
        del.textContent = t("nb_outputs_delete_confirm");
        del.classList.add("armed");
        return;
      }
      del.disabled = true;
      try {
        await api("/notebooks/" + encodeURIComponent(currentNotebook) + "/studio/outputs/" + encodeURIComponent(o.id), { method: "DELETE" });
        addNotebookMsg("bot", t("nb_outputs_deleted"));
        await refreshStudioOutputs();
      } catch (e) {
        del.disabled = false;
        del.dataset.armed = "";
        del.textContent = t("nb_outputs_delete");
        del.classList.remove("armed");
        addNotebookMsg("bot", t("nb_outputs_delete_failed", { err: (e && e.message) || "" }));
      }
    });
    row.appendChild(kind);
    row.appendChild(title);
    row.appendChild(date);
    row.appendChild(open);
    row.appendChild(del);
    list.appendChild(row);
  });
}
async function openStudioOutput(o) {
  if (!currentNotebook || !o || !o.id) return;
  try {
    const d = await api("/notebooks/" + encodeURIComponent(currentNotebook) + "/studio/outputs/" + encodeURIComponent(o.id));
    const kind = (d && d.kind) || o.kind;
    if (kind === "mindmap" && d.tree && d.tree.label) addNotebookMsg("bot", t("nb_mindmap_ready", { topic: d.tree.label }), { kind: "mindmap", tree: d.tree, mode: "mindmap", chat_mode: "mindmap" });
    else if (kind === "slides" && Array.isArray(d.slides) && d.slides.length) addNotebookMsg("bot", t("nb_slides_ready", { title: d.title || "" }), { kind: "slides", slidesTitle: d.title || "", slides: d.slides, mode: "slides", chat_mode: "slides" });
    else if (kind === "datatable" && ((Array.isArray(d.tables) && d.tables.length) || (Array.isArray(d.charts) && d.charts.length))) addNotebookMsg("bot", t("nb_datatable_ready"), { kind: "datatable", tables: d.tables || [], charts: d.charts || [], mode: "datatable", chat_mode: "datatable" });
    else if (d && typeof d.text === "string" && d.text) addNotebookMsg("bot", d.text, { kind: kind || null });
    else addNotebookMsg("bot", t("nb_outputs_open_failed", { err: "" }));
    showNotebookTab("chat");
  } catch (e) {
    addNotebookMsg("bot", t("nb_outputs_open_failed", { err: (e && e.message) || "" }));
  }
}
