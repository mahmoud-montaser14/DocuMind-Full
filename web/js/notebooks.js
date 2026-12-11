// web/js/notebooks.js — Phase 3 split of web/index.html (old lines 6684-7798).
// Classic script, defer, load order = file order (see web/index.html).
"use strict";

let notebooks = [];
let currentNotebook = null;
let notebookDocs = [];
let nbBusy = false;
let _nbDeleteArmed = null;
let _nbLoadError = false;
// §96 (P2-8/P2-9): notebook failures surface in the sidebar
// error slot instead of being swallowed — the row stays, and
// a failed load offers a retry.
function showNotebookError(msg, retry) {
  const slot = $("notebook-error");
  if (!slot) return;
  slot.innerHTML = "";
  const span = document.createElement("span");
  span.textContent = msg;
  slot.appendChild(span);
  if (retry) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "secondary";
    btn.textContent = t("nb_retry");
    btn.addEventListener("click", () => { slot.hidden = true; loadNotebooks(); });
    slot.appendChild(btn);
  }
  slot.hidden = false;
}

async function loadNotebooks() {
  const box = $("notebooks");
  if (!isSignedIn()) { notebooks = []; box.hidden = true; renderNotebooks(); return; }
  try {
    const d = await api("/notebooks");
    notebooks = Array.isArray(d.notebooks) ? d.notebooks : [];
    _nbLoadError = false;
  } catch (e) {
    // Keep the last good list — a failed fetch must not blank
    // the sidebar — and show the error + retry instead.
    _nbLoadError = true;
    showNotebookError(t("nb_load_error"), true);
  }
  box.hidden = false;
  renderNotebooks();
  renderDocScopeOptions();
}
function renderNotebooks() {
  const box = $("notebooks"), list = $("notebook-list");
  if (!isSignedIn()) { box.hidden = true; return; }
  box.hidden = false;
  _nbDeleteArmed = null;
  if (!_nbLoadError) { const slot = $("notebook-error"); if (slot) slot.hidden = true; }
  list.innerHTML = "";
  notebooks.forEach((n) => {
    const row = document.createElement("div");
    row.className = "notebook-row" + (n.id === currentNotebook ? " active" : "");
    // §96 (P0-2): keyboard-operable — the row contains nested
    // rename/delete buttons, so it stays a div with a button
    // role instead of becoming a <button> wrapper.
    row.tabIndex = 0;
    row.setAttribute("role", "button");
    row.setAttribute("aria-label", n.title);
    row.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); openNotebook(n.id); }
    });
    const title = document.createElement("span");
    title.className = "title";
    title.textContent = n.title;
    title.title = n.title;
    const count = document.createElement("span");
    count.className = "count";
    count.textContent = t("nb_docs_count", { n: n.doc_count || 0 });
    const ren = document.createElement("button");
    ren.type = "button";
    ren.className = "mini-btn";
    ren.textContent = "✎";
    ren.title = t("nb_rename_prompt");
    ren.setAttribute("aria-label", t("nb_rename_prompt"));
    ren.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      const name = await askNotebookName(t("nb_rename_prompt"), n.title);
      if (name === null) return;
      const title2 = (name || "").trim();
      if (!title2 || title2 === n.title) return;
      try {
        await api("/notebooks/" + encodeURIComponent(n.id), { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title: title2 }) });
        await loadNotebooks();
        if (currentNotebook === n.id) { $("nb-view-title").textContent = title2; renderRecentChats(); }
      } catch (e) { showNotebookError(t("tut_error") + (e.message || String(e))); }
    });
    const del = document.createElement("button");
    del.type = "button";
    del.className = "mini-btn";
    del.textContent = "×";
    del.title = t("nb_delete_q", { title: n.title });
    del.setAttribute("aria-label", t("nb_delete_q", { title: n.title }));
    del.addEventListener("click", async (ev) => {
      ev.stopPropagation();
      if (del.dataset.armed !== "1") {
        if (_nbDeleteArmed) { _nbDeleteArmed.dataset.armed = ""; _nbDeleteArmed.textContent = "×"; _nbDeleteArmed.classList.remove("armed"); }
        del.dataset.armed = "1";
        del.textContent = t("nb_delete_confirm");
        del.classList.add("armed");
        _nbDeleteArmed = del;
        return;
      }
      _nbDeleteArmed = null;
      await deleteNotebook(n.id);
    });
    row.appendChild(title);
    row.appendChild(count);
    row.appendChild(ren);
    row.appendChild(del);
    row.addEventListener("click", () => openNotebook(n.id));
    list.appendChild(row);
  });
}
async function deleteNotebook(id) {
  try { await api("/notebooks/" + encodeURIComponent(id), { method: "DELETE" }); }
  catch (e) { showNotebookError(t("tut_error") + (e.message || String(e))); return; }
  const threadId = "nb:" + id;
  const data = loadStoredChats();
  data.chats = data.chats.filter((c) => c.id !== threadId);
  if (data.activeId === threadId) data.activeId = null;
  storeChats(data);
  if (isSignedIn()) api("/chat/sessions/" + encodeURIComponent(threadId), { method: "DELETE" }).catch(() => {});
  if (currentNotebook === id) { currentNotebook = null; chatId = null; chatMsgs = []; currentMode = "free"; currentScope = { type: "library", notebookId: null }; startNewChat(); }
  await loadNotebooks();
  renderRecentChats();
}

let _confirmResolve = null;
// §96 (P1-12): ONE shared dialog treatment for all overlays
// (confirm, notebook name, auth, restore, account sheet,
// voice view): a stack tracks what is open, Escape closes
// the topmost, Tab stays inside it, and focus returns to
// the element that opened it on close. The per-dialog Escape
// handlers are gone — one handler, one rule.
let _dialogStack = [];
function _dialogOpened(id, closeFn) {
  _dialogStack.push({ id, close: closeFn, returnFocus: document.activeElement });
}
function _dialogClosed(id) {
  const i = _dialogStack.findIndex((d) => d.id === id);
  if (i < 0) return;
  const d = _dialogStack.splice(i, 1)[0];
  if (d.returnFocus && typeof d.returnFocus.focus === "function") {
    try { d.returnFocus.focus(); } catch (e) {}
  }
}
function _dialogFocusables(id) {
  const el = document.getElementById(id);
  if (!el) return [];
  return [...el.querySelectorAll("button, input, select, textarea, a[href], [tabindex]")]
    .filter((n) => !n.disabled && n.tabIndex >= 0 && !n.closest("[hidden]"));
}
document.addEventListener("keydown", (e) => {
  if (!_dialogStack.length) return;
  const top = _dialogStack[_dialogStack.length - 1];
  if (e.key === "Escape") {
    e.preventDefault();
    top.close();
    return;
  }
  if (e.key === "Tab") {
    const focusables = _dialogFocusables(top.id);
    if (!focusables.length) return;
    const first = focusables[0], last = focusables[focusables.length - 1];
    if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
    else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
  }
});
function askConfirm(title, opts) {
  return new Promise((resolve) => {
    if (_confirmResolve) { const prev = _confirmResolve; _confirmResolve = null; prev(false); }
    _confirmResolve = resolve;
    $("confirm-dialog-title").textContent = title;
    // §91 (1c): the same dialog also reports an aborted
    // delete (mismatched list) — the caller passes an OK-only
    // label for that informational use; the Delete label is
    // restored on close.
    const ok = $("confirm-dialog-ok");
    if (ok) ok.textContent = (opts && opts.okLabel) || t("confirm_delete");
    $("confirm-dialog").hidden = false;
    _dialogOpened("confirm-dialog", () => closeConfirm(false));
    // §96 (P1-13): a destructive confirm focuses Cancel by
    // default — Enter must never delete by accident.
    const cancel = $("confirm-dialog-cancel");
    if (cancel) cancel.focus();
    else if (ok) ok.focus();
  });
}
function closeConfirm(value) {
  $("confirm-dialog").hidden = true;
  _dialogClosed("confirm-dialog");
  const ok = $("confirm-dialog-ok");
  if (ok) ok.textContent = t("confirm_delete");
  const resolve = _confirmResolve;
  _confirmResolve = null;
  if (resolve) resolve(!!value);
}
// §91 (1c): re-validate a captured delete snapshot against
// the CURRENT stored list (id + title). Any mismatch — an id
// gone, a title changed, a count that no longer matches —
// aborts the delete instead of deleting a shifted set. The
// caller shows the returned detail in the dialog.
function validateDeleteSnapshot(snapshot) {
  const data = loadStoredChats();
  const byId = new Map((data.chats || []).map((c) => [c.id, c]));
  const mismatches = [];
  for (const s of snapshot) {
    const cur = byId.get(s.id);
    if (!cur) mismatches.push("“" + s.title + "” " + "(" + s.id + ") " + t("recent_delete_mismatch_gone"));
    else if ((cur.title || "") !== (s.title || "")) mismatches.push("“" + s.title + "” " + t("recent_delete_mismatch_title"));
  }
  if (snapshot.length !== new Set(snapshot.map((s) => s.id)).size) mismatches.push(t("recent_delete_mismatch_dup"));
  return { ok: mismatches.length === 0, mismatches, current: data };
}
$("confirm-dialog-ok").addEventListener("click", () => closeConfirm(true));
$("confirm-dialog-cancel").addEventListener("click", () => closeConfirm(false));
$("confirm-dialog").addEventListener("click", (e) => { if (e.target === $("confirm-dialog")) closeConfirm(false); });
let _nbDialogResolve = null;
function askNotebookName(title, initial) {
  return new Promise((resolve) => {
    _nbDialogResolve = resolve;
    $("nb-dialog-title").textContent = title;
    const input = $("nb-dialog-input");
    input.value = initial || "";
    input.setAttribute("aria-label", title);
    $("nb-dialog").hidden = false;
    _dialogOpened("nb-dialog", () => closeNbDialog(null));
    input.focus();
    input.select();
  });
}
function closeNbDialog(value) {
  $("nb-dialog").hidden = true;
  _dialogClosed("nb-dialog");
  const resolve = _nbDialogResolve;
  _nbDialogResolve = null;
  if (resolve) resolve(value === undefined ? null : value);
}
$("nb-dialog-save").addEventListener("click", () => closeNbDialog($("nb-dialog-input").value));
$("nb-dialog-cancel").addEventListener("click", () => closeNbDialog(null));
$("nb-dialog").addEventListener("click", (e) => { if (e.target === $("nb-dialog")) closeNbDialog(null); });
$("nb-dialog-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter") { e.preventDefault(); closeNbDialog($("nb-dialog-input").value); }
});
$("notebook-new-btn").addEventListener("click", async () => {
  const name = await askNotebookName(t("nb_name_prompt"), "");
  if (name === null) return;
  const title = (name || "").trim();
  if (!title) return;
  try {
    const row = await api("/notebooks", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title }) });
    await loadNotebooks();
    if (row && row.id) openNotebook(row.id);
  } catch (e) { showNotebookError(t("tut_error") + (e.message || String(e))); }
});

function showNotebookView() {
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.remove("active"));
  document.querySelectorAll("section.tool").forEach((s) => s.classList.toggle("active", s.id === "tool-notebook"));
  if (currentNotebook) {
    const nb = notebooks.find((n) => n.id === currentNotebook);
    $("topbar-title").textContent = (nb && nb.title) || "";
  }
  document.body.classList.remove("nav-open");
}
function closeNotebookView() {
  // §97 (item 12): leaving the notebook also closes the
  // add-source sheet and the recorder.
  closeAddSourceSheet();
  closeRecorder();
  currentNotebook = null;
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tool === "chat"));
  document.querySelectorAll("section.tool").forEach((s) => s.classList.toggle("active", s.id === "tool-chat"));
  syncTopbar();
  applyModeUI();
  refreshTutorActions();
}
async function openNotebook(id) {
  chatEpoch++;
  saveCurrentChat();
  const nb = notebooks.find((n) => n.id === id);
  currentNotebook = id;
  chatId = "nb:" + id;
  // The notebook chat IS the unified chat in Documents mode,
  // scoped to this notebook — same thread record, same message
  // pipeline as the main chat (no standalone implementation).
  currentMode = "documents";
  currentScope = { type: "notebook", notebookId: id };
  chatTutorSession = newSessionId();
  const data = loadStoredChats();
  const rec = data.chats.find((c) => c.id === chatId);
  // Perf §3.1c: a metadata-only thread loads its bodies lazily;
  // the notebook log renders from whatever is held now and
  // re-renders when they land.
  if (rec && rec.metaOnly) ensureThreadMsgs(chatId);
  chatMsgs = (rec && rec.msgs ? rec.msgs : []).map((m) => Object.assign({ who: "bot", text: "", source: null, grounding: null, citations: null, sources: null, meta: null, greeting: false, kind: null }, m));
  data.activeId = chatId;
  storeChats(data);
  notebookDocs = [];
  $("nb-view-title").textContent = (nb && nb.title) || (rec && rec.title) || "";
  renderNotebookLog();
  await renderNotebookDocs();
  showNotebookTab(notebookDocs.length === 0 ? "sources" : "chat");
  setNotebookActionsEnabled();
  showNotebookView();
  renderNotebooks();
  renderRecentChats();
  document.body.classList.remove("nav-open");
  syncTopbar();
  applyModeUI();
  refreshTutorActions();
}

let nbTab = "chat";
function showNotebookTab(tab) {
  nbTab = tab;
  for (const t of ["sources", "chat", "studio"]) {
    $("nb-tab-" + t).classList.toggle("active", t === tab);
    $("nb-panel-" + t).hidden = t !== tab;
  }
  // The tab switch itself never re-asserts the mode: opening
  // the notebook already set Documents mode + scope (in
  // openNotebook, synchronously), and the thread's mode is
  // authoritative after that — re-asserting here ran after a
  // later mode switch (openNotebook's async tail) and clobbered
  // it back to Documents.
  if (tab === "chat") { $("notebook-input").focus(); showNotebookOverview(); }
  // Decision 78: the Anki export button must stay available
  // for cards generated earlier — check the server when the
  // Studio tab opens (a reload starts with it hidden).
  if (tab === "studio" && currentNotebook) {
    api("/notebooks/" + encodeURIComponent(currentNotebook) + "/flashcards")
      .then((d) => { const exp = $("nb-flashcards-export-btn"); if (exp) exp.hidden = !(d.cards && d.cards.length); })
      .catch(() => {});
    // §97 (item 11): refresh the saved-outputs list too.
    refreshStudioOutputs();
  }
  // §97 (item 6): switching panels changes which log the
  // button belongs to — re-evaluate its visibility (the page
  // may have scrolled while another panel was open).
  refreshScrollBottomBtns();
}
["sources", "chat", "studio"].forEach((t) => {
  $("nb-tab-" + t).addEventListener("click", () => showNotebookTab(t));
});
$("nb-back-btn").addEventListener("click", () => closeNotebookView());
// §98 (F-17): DECISION — suggestion chips SEND immediately in BOTH chats. The main chat already sent on click; the notebook chips only filled the input, which users read as broken. One behaviour everywhere: fill + send.
document.querySelectorAll("#nb-panel-chat .nb-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    if (chip.disabled) return;
    $("notebook-input").value = chip.textContent.trim();
    sendNotebookMessage();
  });
});
document.querySelectorAll(".nb-studio-card[data-action]").forEach((card) => {
  card.addEventListener("click", async () => {
    await runNotebookAction(card.dataset.action);
    showNotebookTab("chat");
  });
});
$("nb-flashcards-btn").addEventListener("click", async () => {
  await runNotebookFlashcards();
  showNotebookTab("chat");
});
$("nb-audio-btn").addEventListener("click", async () => {
  await runNotebookAudio();
  showNotebookTab("chat");
});
$("nb-research-btn").addEventListener("click", async () => {
  await runNotebookResearch();
  showNotebookTab("chat");
});
// §97 (item 11): the three new Studio cards — each renders
// its result as a chat message and switches to the Chat tab,
// like the other Studio cards.
$("nb-mindmap-btn").addEventListener("click", async () => {
  await runNotebookMindmap();
  showNotebookTab("chat");
});
$("nb-slides-btn").addEventListener("click", async () => {
  await runNotebookSlides();
  showNotebookTab("chat");
});
$("nb-data-table-btn").addEventListener("click", async () => {
  await runNotebookDatatable();
  showNotebookTab("chat");
});
$("nb-export-pdf-btn").addEventListener("click", () => downloadNotebookExport("pdf"));
$("nb-export-docx-btn").addEventListener("click", () => downloadNotebookExport("docx"));
$("nb-flashcards-export-btn").addEventListener("click", () => downloadFlashcardsApkg());
$("nb-share-btn").addEventListener("click", async () => {
  if (!currentNotebook) return;
  const status = $("nb-share-status");
  try {
    const d = await api("/notebooks/" + encodeURIComponent(currentNotebook) + "/share", { method: "POST" });
    const url = location.origin + (d.share_url || ("/share/" + d.token));
    if (status) status.textContent = url;
    try { await navigator.clipboard.writeText(url); if (status) status.textContent = url + " — " + t("nb_share_copied"); } catch (e) {}
    const revoke = $("nb-share-revoke-btn");
    if (revoke) revoke.hidden = false;
  } catch (e) {
    if (status) status.textContent = t("tut_error") + (e.message || String(e));
  }
});
$("nb-share-revoke-btn").addEventListener("click", async () => {
  if (!currentNotebook) return;
  const status = $("nb-share-status");
  try {
    await api("/notebooks/" + encodeURIComponent(currentNotebook) + "/share", { method: "DELETE" });
    if (status) status.textContent = t("nb_share_revoked");
    const revoke = $("nb-share-revoke-btn");
    if (revoke) revoke.hidden = true;
  } catch (e) {
    if (status) status.textContent = t("tut_error") + (e.message || String(e));
  }
});
function renderNotebookWelcome() {
  $("nb-welcome").hidden = chatMsgs.length > 0;
}
// §97 (item 10): the notebook overview card — GET
// /notebooks/{id}/overview?language={uiLang} → {notebook_id,
// source_count, doc_ids, summary, error}. The card is a DOM
// node above the log, never a chat message (never via
// addChatMsg, never in chatMsgs, no mode badge). Fetch on
// entering the Chat tab; skip when the card for this notebook
// id + doc-id set is already shown (in-memory cache — the
// server caches the same way). Loading shows a shimmer;
// failure shows an honest "ask about your sources" hint;
// an empty notebook shows "no documents yet" + the
// add-source action. Summary text is rendered as-is, never
// invented.
let _nbOverviewPendingKey = null;
let _nbOverviewCache = {}; // §98 (F-16): key (nbId + "|" + uiLang + "|" + sorted doc ids) -> rendered card; the language is part of the key, so an ar<->en switch never returns the stale-language summary.
// The cached render (title is read live — a rename must not
// leave a stale title on a cache hit).
function renderOverviewCard(c) {
  const nb = notebooks.find((n) => n.id === currentNotebook);
  $("nb-overview-title").textContent = (nb && nb.title) || c.title || "";
  $("nb-overview-count").textContent = t("nb_docs_count", { n: c.count });
  if (c.state === "loaded") {
    $("nb-overview-summary").innerHTML = "";
    const p = document.createElement("p");
    p.textContent = c.summary;
    $("nb-overview-summary").appendChild(p);
    $("nb-overview-add-btn").hidden = true;
    $("nb-overview-audio-btn").hidden = false;
  } else if (c.state === "empty") {
    $("nb-overview-summary").innerHTML = '<p class="muted">' + esc(t("nb_overview_no_docs")) + '</p>';
    $("nb-overview-add-btn").hidden = false;
    $("nb-overview-audio-btn").hidden = true;
  } else {
    $("nb-overview-summary").innerHTML = '<p class="muted">' + esc(t("nb_overview_ask_hint")) + '</p>';
    $("nb-overview-add-btn").hidden = true;
    $("nb-overview-audio-btn").hidden = false;
  }
  $("nb-welcome").hidden = false;
}
async function showNotebookOverview() {
  const card = $("nb-welcome");
  if (!currentNotebook || chatMsgs.length > 0) return;
  const nbId = currentNotebook;
  const key = nbId + "|" + (uiLang || "ar") + "|" + [...notebookDocs].sort().join(",");
  // Cache hit: re-apply the rendered state for THIS notebook
  // + doc set (unhiding alone would show the previous
  // notebook's card after an A→B→A switch).
  if (_nbOverviewCache[key]) { renderOverviewCard(_nbOverviewCache[key]); return; }
  if (key === _nbOverviewPendingKey) { card.hidden = false; return; }
  _nbOverviewPendingKey = key;
  const nb = notebooks.find((n) => n.id === nbId);
  $("nb-overview-title").textContent = (nb && nb.title) || "";
  $("nb-overview-count").textContent = t("nb_docs_count", { n: notebookDocs.length });
  $("nb-overview-summary").innerHTML = '<div class="nb-overview-shimmer" style="width:92%"></div><div class="nb-overview-shimmer" style="width:78%"></div><div class="nb-overview-shimmer" style="width:55%"></div><p class="muted">' + esc(t("nb_overview_loading")) + '</p>';
  $("nb-overview-add-btn").hidden = true;
  $("nb-overview-audio-btn").hidden = true;
  card.hidden = false;
  let d = null;
  try { d = await api("/notebooks/" + encodeURIComponent(nbId) + "/overview?language=" + encodeURIComponent(uiLang || "ar")); } catch (e) { d = null; }
  _nbOverviewPendingKey = null;
  // Stale: the user switched notebooks or sent a message
  // while the fetch was in flight — the card no longer
  // applies, so render nothing.
  if (currentNotebook !== nbId || chatMsgs.length > 0) return;
  const count = (d && typeof d.source_count === "number") ? d.source_count : notebookDocs.length;
  const state = (d && d.summary) ? "loaded" : (count === 0 ? "empty" : "failed");
  _nbOverviewCache[key] = { title: (nb && nb.title) || "", count, state, summary: (d && d.summary) || "" };
  renderOverviewCard(_nbOverviewCache[key]);
}
$("nb-overview-audio-btn").addEventListener("click", () => { runNotebookAudio(); });
$("nb-overview-add-btn").addEventListener("click", () => { showNotebookTab("sources"); openAddSourceSheet(); });
let _nbLogRendered = -1;
function renderNotebookLog() {
  const log = $("notebook-log");
  if (!log) return;
  const wasNear = logNearBottom(log);
  log.querySelectorAll(".typing").forEach((n) => n.remove());
  // §89 defect 1: same as renderChatLog — pause a playing
  // overview before wiping the log, or the detached player
  // can keep sounding under the next audio.
  pauseLogAudio();
  log.innerHTML = "";
  chatMsgs.forEach((m) => { log.appendChild(buildMessageNode(m, { text: m.text || "" })); });
  _nbLogRendered = chatMsgs.length;
  if (wasNear) scrollLogToBottom(log);
  renderNotebookWelcome();
  refreshScrollBottomBtns();
}
// §96 (P1-5/P2-13): the notebook log appends through the same
// shared renderer as the main log — one footer (badge +
// grounding + citations + kind + audio), one order.
function appendNotebookMsgNode(msg) {
  const log = $("notebook-log");
  if (!log) return;
  if (_nbLogRendered !== chatMsgs.length - 1) { renderNotebookLog(); return; }
  const wasNear = logNearBottom(log);
  log.querySelectorAll(".typing").forEach((n) => n.remove());
  pauseLogAudio();
  log.appendChild(buildMessageNode(msg, { text: msg.text || "" }));
  _nbLogRendered = chatMsgs.length;
  if (wasNear) scrollLogToBottom(log);
  refreshScrollBottomBtns();
}
// Studio actions and the notebook chat render through the same
// unified message pipeline as the main chat (one thread, one
// log-renderer pair) — this is an alias, not a second pipeline.
function addNotebookMsg(who, text, opts) {
  addChatMsg(who, text, opts);
}
function addNotebookTyping() {
  const log = $("notebook-log");
  const div = document.createElement("div");
  div.className = "msg bot typing";
  div.innerHTML = '<span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="typing-label">' + esc(t("tut_typing")) + '</span>';
  const wasNear = logNearBottom(log);
  log.appendChild(div);
  if (wasNear) scrollLogToBottom(log);
  return div;
}
function setNotebookActionsEnabled() {
  const empty = notebookDocs.length === 0;
  ["nb-summary-btn", "nb-plan-btn", "nb-quiz-btn", "nb-flashcards-btn", "nb-research-btn", "nb-audio-btn", "nb-mindmap-btn", "nb-slides-btn", "nb-data-table-btn"].forEach((id) => { const el = $(id); if (el) el.disabled = empty || nbBusy; });
  ["nb-export-pdf-btn", "nb-export-docx-btn", "nb-flashcards-export-btn", "nb-share-btn"].forEach((id) => { const el = $(id); if (el) el.disabled = empty || nbBusy; });
  document.querySelectorAll("#nb-panel-chat .nb-chip").forEach((c) => { c.disabled = empty; });
  $("nb-chips-hint").hidden = !empty;
  $("notebook-input").disabled = empty;
  $("notebook-send-btn").disabled = empty;
  renderNotebookWelcome();
}
async function renderNotebookDocs() {
  const box = $("nb-docs");
  if (!currentNotebook) { box.innerHTML = ""; return; }
  let docs = null;
  try { docs = await api("/notebooks/" + encodeURIComponent(currentNotebook) + "/documents"); } catch (e) { docs = null; }
  notebookDocs = (docs && Array.isArray(docs.documents)) ? docs.documents : [];
  const lib = (_lastDocs && Array.isArray(_lastDocs.documents)) ? _lastDocs.documents : [];
  $("nb-view-count").textContent = t("nb_docs_count", { n: notebookDocs.length });
  $("nb-sources-empty").hidden = notebookDocs.length > 0;
  // §96 (P1-8): the empty state gates on THIS notebook's
  // documents, not the whole-library snapshot — a failed or
  // slow library fetch used to make a populated notebook look
  // empty. A failed notebook fetch is a distinct error state.
  if (docs === null) {
    box.innerHTML = '<p class="error">' + esc(t("nb_docs_error")) + '</p>';
    setNotebookActionsEnabled();
    return;
  }
  // §96 (P1-8, Group F/E): the picker lists the library even
  // when this notebook is empty — an empty notebook is not an
  // empty library. The "no documents" state only shows when
  // BOTH are empty. Rows keep library order (the picker's
  // stable order); docs that are in the notebook but not in
  // the library snapshot are appended at the end (Remove).
  const inNbSet = new Set(notebookDocs);
  const rows = [];
  lib.forEach((d) => rows.push({ doc_id: d.doc_id, name: d.name || d.doc_id, inNb: inNbSet.has(d.doc_id) }));
  notebookDocs.forEach((docId) => {
    if (!lib.some((x) => x.doc_id === docId)) rows.push({ doc_id: docId, name: docId, inNb: true });
  });
  if (!rows.length) {
    box.innerHTML = '<p class="muted">' + esc(t("nb_no_docs")) + '</p>';
    setNotebookActionsEnabled();
    return;
  }
  box.innerHTML = "";
  const head = document.createElement("p");
  head.className = "muted";
  head.textContent = t("nb_docs");
  box.appendChild(head);
  rows.forEach((d) => {
    const row = document.createElement("div");
    row.className = "nb-doc-row";
    const title = document.createElement("span");
    title.className = "title";
    // §96 (P2-16): display name, like the Library view.
    title.textContent = d.name || d.doc_id;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "secondary";
    const inNb = notebookDocs.indexOf(d.doc_id) >= 0;
    btn.textContent = t(inNb ? "nb_remove" : "nb_add");
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      try {
        if (inNb) await api("/notebooks/" + encodeURIComponent(currentNotebook) + "/documents/" + encodeURIComponent(d.doc_id), { method: "DELETE" });
        else await api("/notebooks/" + encodeURIComponent(currentNotebook) + "/documents", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ doc_id: d.doc_id }) });
        await renderNotebookDocs();
        await loadNotebooks();
      } catch (e) {
        btn.disabled = false;
        const err = document.createElement("p");
        err.className = "error";
        err.textContent = (e && e.message) || t("api_error", { status: "" });
        $("nb-docs").prepend(err);
      }
    });
    row.appendChild(title);
    row.appendChild(btn);
    box.appendChild(row);
  });
  setNotebookActionsEnabled();
}
// Fix round 4 (live, 2026-12-06): the upload was triggered
// by a button that .click()s the hidden file input — the old
// <label for> never opened the picker in a real browser,
// because a label for a display:none input does nothing
// (two live rounds). Same pattern as the chat attach button.
// §97 (item 12): the top "+ إضافة مصدر" button is removed —
// the floating bar is the single entry point, and the sheet's
// Files row .click()s the input now (see openAddSourceSheet).
$("nb-quick-files").addEventListener("change", async () => {
  const files = [...$("nb-quick-files").files];
  $("nb-quick-files").value = "";
  if (!files.length || !currentNotebook) return;
  const box = $("nb-quick-status");
  const docs = [], audios = [];
  for (const f of files) ([".wav", ".mp3"].includes(ragAudioExt(f.name)) ? audios : docs).push(f);
  const fd = new FormData();
  for (const f of docs) fd.append("files", f);
  const skipped = [];
  for (let i = 0; i < audios.length; i++) {
    const f = audios[i];
    if (f.size > CHAT_MAX_UPLOAD_BYTES) { skipped.push(t("rag_audio_too_big", { name: f.name })); continue; }
    box.innerHTML = '<p class="muted">' + esc(t("nb_quick_transcribing", { name: f.name, i: i + 1, n: audios.length })) + '</p>';
    let text = "";
    try { text = ragSegmentText(await transcribeAudioFile(f)); }
    catch (e) { skipped.push(t("rag_audio_failed", { name: f.name })); continue; }
    if (!text) { skipped.push(t("rag_audio_empty", { name: f.name })); continue; }
    fd.append("files", new File([text], f.name + ".txt", { type: "text/plain" }));
  }
  if (![...fd.keys()].length) {
    box.innerHTML = skipped.map((s) => '<div class="error">' + esc(s) + '</div>').join("");
    return;
  }
  box.innerHTML = '<p class="muted">' + esc(t("nb_quick_uploading")) + '</p>';
  let uploaded;
  try {
    uploaded = await api("/qa/upload", { method: "POST", body: fd });
  } catch (e) {
    if (e && e.signedOut) { box.innerHTML = '<p class="muted">' + esc(t("auth_need_sign_in")) + '</p>'; return; }
    showError(box, e);
    return;
  }
  let added = 0;
  const failed = [];
  for (const f of uploaded.documents || []) {
    try {
      await api("/notebooks/" + encodeURIComponent(currentNotebook) + "/documents", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ doc_id: f.filename }) });
      added++;
    } catch (e) { failed.push(t("nb_quick_add_failed", { name: f.filename, err: (e && e.message) || "" })); }
  }
  const lines = [];
  if (added) lines.push('<p class="muted">' + esc(t("nb_quick_added", { n: added })) + '</p>');
  lines.push(...failed.map((s) => '<div class="error">' + esc(s) + '</div>'));
  lines.push(...skipped.map((s) => '<div class="error">' + esc(s) + '</div>'));
  box.innerHTML = lines.join("");
  await loadDocs();
  await renderNotebookDocs();
  await loadNotebooks();
});
// §97 (item 12): the link-add flow, shared by the inline
// Sources link row and the add-source sheet's Website panel
// (both POST /notebooks/{id}/links, incl. Supadata YouTube
// transcripts). Returns the status html to show; the caller
// writes it into its own status box.
async function addNotebookLink(url) {
  if (!currentNotebook) return { ok: false, html: "" };
  if (!/^https?:\/\//i.test(url || "")) return { ok: false, html: '<div class="error">' + esc(t("nb_link_invalid")) + '</div>' };
  try {
    const d = await api("/notebooks/" + encodeURIComponent(currentNotebook) + "/links", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url }) });
    await loadDocs();
    await renderNotebookDocs();
    await loadNotebooks();
    return { ok: true, html: '<p class="muted">' + esc(linkStatusMessage(d, url)) + '</p>' };
  } catch (e) {
    if (e && e.signedOut) return { ok: false, html: '<p class="muted">' + esc(t("auth_need_sign_in")) + '</p>' };
    return { ok: false, html: '<div class="error">' + esc(t("nb_link_failed", { err: (e && e.message) || "" })) + '</div>' };
  }
}
$("nb-quick-link-btn").addEventListener("click", async () => {
  const box = $("nb-quick-status");
  const input = $("nb-quick-link");
  const url = input.value.trim();
  if (!currentNotebook) return;
  if (!/^https?:\/\//i.test(url)) { box.innerHTML = '<div class="error">' + esc(t("nb_link_invalid")) + '</div>'; return; }
  box.innerHTML = '<p class="muted">' + esc(t("nb_quick_uploading")) + '</p>';
  const r = await addNotebookLink(url);
  if (r.ok) input.value = "";
  box.innerHTML = r.html;
});
// §97 (item 12): the NotebookLM-style add-source experience.
// The floating bar is the single entry point (the old top
// button is removed); its pill opens the sheet, the mic
// opens the recorder, the camera opens photo capture (OCR).
// Sheet rows: Files (existing upload via the
// visually-hidden #nb-quick-files), Photos (image upload →
// OCR), Website (existing link flow), Copied text (NEW →
// POST /notebooks/{id}/sources/text), Voice recording
// (the recorder). Drive / Play Books rows are NOT built
// (Drive deferred; textbooks not feasible).
let _nbOcrAvailable = null;
let _nbOcrReason = null;
function openAddSourceSheet() {
  if (!currentNotebook) return;
  $("nb-add-sheet").hidden = false;
  $("nb-add-sheet-backdrop").hidden = false;
  $("nb-sheet-link-panel").hidden = true;
  $("nb-sheet-text-panel").hidden = true;
  $("nb-add-sheet-results").innerHTML = "";
  $("nb-sheet-status").innerHTML = "";
  // OCR availability gates the Photos row and the camera
  // button (GET /notebooks/{id}/sources/capabilities).
  // A failed capabilities call leaves the rows enabled:
  // the OCR POST itself fails honestly if OCR is absent.
  api("/notebooks/" + encodeURIComponent(currentNotebook) + "/sources/capabilities")
    .then((d) => {
      _nbOcrAvailable = !!(d && d.ocr_available);
      _nbOcrReason = (d && d.ocr_reason) || null;
      applyOcrAvailability();
    })
    .catch(() => {});
  applyOcrAvailability();
  const close = $("nb-add-sheet-close");
  if (close) close.focus();
}
function applyOcrAvailability() {
  const row = $("nb-sheet-images-row");
  const reason = $("nb-sheet-images-reason");
  const cam = $("nb-add-bar-cam-btn");
  const unavailable = _nbOcrAvailable === false;
  if (row) row.disabled = unavailable;
  if (reason) {
    reason.hidden = !unavailable;
    reason.textContent = unavailable ? t("nb_ocr_unavailable", { reason: _nbOcrReason || "" }) : "";
  }
  if (cam) {
    cam.disabled = unavailable;
    if (unavailable && _nbOcrReason) cam.title = _nbOcrReason;
  }
}
function closeAddSourceSheet(focusBack) {
  const sheet = $("nb-add-sheet");
  const wasOpen = !!sheet && !sheet.hidden;
  if (sheet) sheet.hidden = true;
  const bd = $("nb-add-sheet-backdrop");
  if (bd) bd.hidden = true;
  if (focusBack && wasOpen) { const pill = $("nb-add-bar-btn"); if (pill) pill.focus(); }
}
$("nb-add-bar-btn").addEventListener("click", () => openAddSourceSheet());
$("nb-add-bar-mic-btn").addEventListener("click", () => openRecorder());
$("nb-add-bar-cam-btn").addEventListener("click", () => { if ($("nb-add-bar-cam-btn").disabled) return; $("nb-camera-input").click(); });
$("nb-add-sheet-close").addEventListener("click", () => closeAddSourceSheet(true));
$("nb-add-sheet-backdrop").addEventListener("click", () => closeAddSourceSheet(true));
$("nb-sheet-files-row").addEventListener("click", () => $("nb-quick-files").click());
$("nb-sheet-images-row").addEventListener("click", () => { if ($("nb-sheet-images-row").disabled) return; $("nb-image-input").click(); });
$("nb-sheet-link-row").addEventListener("click", () => {
  const p = $("nb-sheet-link-panel");
  p.hidden = !p.hidden;
  $("nb-sheet-text-panel").hidden = true;
  if (!p.hidden) $("nb-sheet-link-input").focus();
});
$("nb-sheet-text-row").addEventListener("click", () => {
  const p = $("nb-sheet-text-panel");
  p.hidden = !p.hidden;
  $("nb-sheet-link-panel").hidden = true;
  if (!p.hidden) $("nb-sheet-text-body").focus();
});
$("nb-sheet-record-row").addEventListener("click", () => { closeAddSourceSheet(); openRecorder(); });
$("nb-sheet-link-add").addEventListener("click", async () => {
  const input = $("nb-sheet-link-input");
  const url = input.value.trim();
  const status = $("nb-sheet-status");
  status.innerHTML = '<p class="muted">' + esc(t("nb_quick_uploading")) + '</p>';
  const r = await addNotebookLink(url);
  if (r.ok) input.value = "";
  status.innerHTML = r.html;
});
$("nb-sheet-text-save").addEventListener("click", async () => { await saveNotebookTextSource(); });
async function saveNotebookTextSource() {
  const title = $("nb-sheet-text-title").value.trim();
  const text = $("nb-sheet-text-body").value.trim();
  const status = $("nb-sheet-status");
  if (!currentNotebook) return;
  if (!text) { status.innerHTML = '<div class="error">' + esc(t("nb_text_empty")) + '</div>'; return; }
  status.innerHTML = '<p class="muted">' + esc(t("nb_rec_saving")) + '</p>';
  try {
    const body = { text };
    if (title) body.title = title;
    await api("/notebooks/" + encodeURIComponent(currentNotebook) + "/sources/text", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    $("nb-sheet-text-title").value = "";
    $("nb-sheet-text-body").value = "";
    status.innerHTML = '<p class="muted">' + esc(t("nb_text_saved")) + '</p>';
    await loadDocs();
    await renderNotebookDocs();
    await loadNotebooks();
  } catch (e) {
    status.innerHTML = '<div class="error">' + esc(t("tut_error") + (e.message || String(e))) + '</div>';
  }
}
async function runSheetSearch() {
  const input = $("nb-add-sheet-search");
  const q = input.value.trim();
  const box = $("nb-add-sheet-results");
  if (!currentNotebook || !q) return;
  box.innerHTML = '<p class="muted">' + esc(t("nb_sheet_searching")) + '</p>';
  let d = null;
  try {
    // Reuse the existing search chain (the same POST
    // /agent/chat + force_search the search source selector
    // uses) with a throwaway session id, so the search never
    // touches the notebook thread's tutor state and never
    // lands in the chat log — only the returned web sources
    // are harvested, each addable via the link flow. The
    // answer text is discarded.
    d = await api("/agent/chat", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: "search:" + currentNotebook, message: q, mode: "free", chat_mode: "free", force_search: true }) });
  } catch (e) {
    box.innerHTML = '<div class="error">' + esc(t("tut_error") + (e.message || String(e))) + '</div>';
    return;
  }
  const srcs = (d && d.data && d.data.free_chat && d.data.free_chat.search && Array.isArray(d.data.free_chat.search.sources)) ? d.data.free_chat.search.sources : [];
  if (!srcs.length) { box.innerHTML = '<p class="muted">' + esc(t("nb_sheet_no_results")) + '</p>'; return; }
  box.innerHTML = "";
  srcs.forEach((s) => {
    const url = s.url || s.link || "";
    if (!url) return;
    const row = document.createElement("div");
    row.className = "nb-sheet-result";
    const title = document.createElement("span");
    title.className = "title";
    title.textContent = (s.title || "") || url;
    title.title = url;
    const add = document.createElement("button");
    add.type = "button";
    add.className = "secondary";
    add.textContent = t("nb_sheet_add");
    add.addEventListener("click", async () => {
      add.disabled = true;
      const status = $("nb-sheet-status");
      status.innerHTML = '<p class="muted">' + esc(t("nb_quick_uploading")) + '</p>';
      const r = await addNotebookLink(url);
      status.innerHTML = r.html;
      if (r.ok) row.remove();
      else add.disabled = false;
    });
    row.appendChild(title);
    row.appendChild(add);
    box.appendChild(row);
  });
}
$("nb-add-sheet-search-btn").addEventListener("click", () => runSheetSearch());
$("nb-add-sheet-search").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); runSheetSearch(); } });
// §97 (item 12D): photo / image → OCR. POST
// /notebooks/{id}/sources/ocr (multipart image) → {doc_id,
// title, chars}. No text found → an honest message, never
// an empty document. Status goes to the Sources status box
// (the sheet closes on pick, so it is visible).
async function processImageFile(file) {
  const box = $("nb-quick-status");
  if (!currentNotebook || !file) return;
  box.innerHTML = '<p class="muted">' + esc(t("nb_quick_uploading")) + '</p>';
  try {
    const fd = new FormData();
    fd.append("image", file);
    const d = await api("/notebooks/" + encodeURIComponent(currentNotebook) + "/sources/ocr", { method: "POST", body: fd });
    const chars = (d && typeof d.chars === "number") ? d.chars : null;
    if (chars === 0) { box.innerHTML = '<p class="muted">' + esc(t("nb_ocr_no_text")) + '</p>'; return; }
    box.innerHTML = '<p class="muted">' + esc(chars === null ? t("nb_sheet_added") : t("nb_ocr_added", { n: chars })) + '</p>';
    await loadDocs();
    await renderNotebookDocs();
    await loadNotebooks();
  } catch (e) {
    box.innerHTML = '<div class="error">' + esc(t("tut_error") + (e.message || String(e))) + '</div>';
  }
}
$("nb-image-input").addEventListener("change", async () => {
  const files = [...$("nb-image-input").files];
  $("nb-image-input").value = "";
  closeAddSourceSheet();
  if (files.length) await processImageFile(files[0]);
});
$("nb-camera-input").addEventListener("change", async () => {
  const files = [...$("nb-camera-input").files];
  $("nb-camera-input").value = "";
  if (files.length) await processImageFile(files[0]);
});
// The Files row's pick also closes the sheet, so the
// existing upload status (written to #nb-quick-status by
// the change handler) is visible.
$("nb-quick-files").addEventListener("change", () => closeAddSourceSheet());
// §97 (item 12C): the voice recorder. MediaRecorder +
// the existing /audio/jobs machinery (transcribeAudioFile,
// with the item-2 language hint); the transcript is saved
// via POST /notebooks/{id}/sources/text with a
// date/time-based title. The recorded blob stays in memory
// after a transcription failure so Retry can re-attempt.
let _rec = null;
function fmtRecTime(totalSeconds) {
  const h = Math.floor(totalSeconds / 3600);
  const m = Math.floor((totalSeconds % 3600) / 60);
  const s = totalSeconds % 60;
  const mm = String(m).padStart(2, "0"), ss = String(s).padStart(2, "0");
  return h ? h + ":" + mm + ":" + ss : mm + ":" + ss;
}
function recElapsed() {
  if (!_rec) return 0;
  const base = _rec.paused ? _rec.pauseStart : Date.now();
  return Math.max(0, Math.floor((base - _rec.started - _rec.pausedMs) / 1000));
}
function recStopTracks() {
  if (!_rec) return;
  if (_rec.raf) cancelAnimationFrame(_rec.raf);
  if (_rec.timer) clearInterval(_rec.timer);
  if (_rec.audioCtx) { try { _rec.audioCtx.close(); } catch (e) {} }
  if (_rec.stream) { try { _rec.stream.getTracks().forEach((tr) => tr.stop()); } catch (e) {} }
}
function closeRecorder() {
  // Explicit close discards the current recording (the
  // keep-for-retry rule covers transcription failure, not
  // a user closing the recorder).
  if (_rec && _rec.rec && _rec.rec.state !== "inactive") { try { _rec.rec.stop(); } catch (e) {} }
  recStopTracks();
  _rec = null;
  $("nb-recorder").hidden = true;
}
function recorderTitle() {
  const now = new Date();
  const loc = uiLang === "ar" ? "ar-EG" : "en";
  const date = now.toLocaleDateString(loc, { day: "numeric", month: "long" });
  const time = now.toLocaleTimeString(loc, { hour: "numeric", minute: "2-digit" });
  return t("nb_rec_title", { date, time });
}
async function openRecorder() {
  if (!currentNotebook) return;
  closeAddSourceSheet();
  $("nb-recorder-date").textContent = new Date().toLocaleDateString(uiLang === "ar" ? "ar-EG" : "en", { weekday: "short", day: "numeric", month: "long", year: "numeric" });
  $("nb-recorder-timer").textContent = "00:00";
  $("nb-recorder-status").textContent = t("nb_rec_recording");
  $("nb-recorder-retry").hidden = true;
  const pauseBtn = $("nb-recorder-pause");
  pauseBtn.textContent = "⏸";
  pauseBtn.setAttribute("aria-label", t("nb_rec_pause"));
  $("nb-recorder").hidden = false;
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === "undefined") {
    $("nb-recorder-status").textContent = t("nb_rec_no_mic");
    return;
  }
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
  catch (e) { $("nb-recorder-status").textContent = t("nb_rec_no_mic"); return; }
  const mimeType = pickMimeType();
  const rec = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
  const st = { stream, rec, chunks: [], mimeType: mimeType || "", started: Date.now(), pausedMs: 0, pauseStart: 0, paused: false, blob: null, text: null, finishing: false, raf: 0, timer: 0, audioCtx: null, analyser: null };
  _rec = st;
  rec.ondataavailable = (ev) => { if (ev.data && ev.data.size) st.chunks.push(ev.data); };
  try {
    const AC = window.AudioContext || window.webkitAudioContext;
    if (AC) {
      st.audioCtx = new AC();
      const src = st.audioCtx.createMediaStreamSource(stream);
      st.analyser = st.audioCtx.createAnalyser();
      st.analyser.fftSize = 256;
      src.connect(st.analyser);
    }
  } catch (e) { st.analyser = null; }
  const canvas = $("nb-recorder-wave");
  const col = ((window.getComputedStyle ? getComputedStyle(document.documentElement).getPropertyValue("--muted") : "") || "").trim() || "#888";
  const draw = () => {
    if (!_rec || _rec !== st) return;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      const W = canvas.width, H = canvas.height;
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = col;
      if (st.analyser) {
        const data = new Uint8Array(st.analyser.frequencyBinCount);
        st.analyser.getByteFrequencyData(data);
        const bars = 48, bw = W / bars;
        for (let i = 0; i < bars; i++) {
          const v = data[Math.floor(i * data.length / bars)] / 255;
          const h = Math.max(2, v * H);
          ctx.fillRect(i * bw + 1, (H - h) / 2, bw - 2, h);
        }
      } else {
        ctx.fillRect(0, H / 2 - 1, W, 2);
      }
    }
    st.raf = requestAnimationFrame(draw);
  };
  draw();
  st.timer = setInterval(() => {
    if (!_rec || _rec !== st) { clearInterval(st.timer); return; }
    if (recElapsed() >= 3600) { finishRecorder(); return; }
    $("nb-recorder-timer").textContent = fmtRecTime(recElapsed());
  }, 1000);
  try { rec.start(); } catch (e) {}
}
function toggleRecorderPause() {
  if (!_rec || !_rec.rec || _rec.finishing) return;
  const btn = $("nb-recorder-pause");
  if (_rec.rec.state === "recording") {
    try { _rec.rec.pause(); } catch (e) {}
    _rec.paused = true;
    _rec.pauseStart = Date.now();
    btn.textContent = "▶";
    btn.setAttribute("aria-label", t("nb_rec_resume"));
    $("nb-recorder-status").textContent = t("nb_rec_paused");
  } else if (_rec.rec.state === "paused") {
    try { _rec.rec.resume(); } catch (e) {}
    _rec.paused = false;
    _rec.pausedMs += Date.now() - _rec.pauseStart;
    btn.textContent = "⏸";
    btn.setAttribute("aria-label", t("nb_rec_pause"));
    $("nb-recorder-status").textContent = t("nb_rec_recording");
  }
}
async function finishRecorder() {
  if (!_rec || !_rec.rec || _rec.finishing) return;
  const st = _rec;
  st.finishing = true;
  if (st.rec.state !== "inactive") {
    await new Promise((resolve) => {
      st.rec.onstop = resolve;
      try { st.rec.stop(); } catch (e) { resolve(); }
    });
  }
  recStopTracks();
  st.blob = new Blob(st.chunks, { type: st.mimeType || "audio/webm" });
  $("nb-recorder-status").textContent = t("nb_rec_transcribing");
  $("nb-recorder-retry").hidden = true;
  await saveRecorderBlob();
}
async function saveRecorderBlob() {
  const st = _rec;
  if (!st || !st.blob || !currentNotebook) return;
  const status = $("nb-recorder-status");
  try {
    if (!st.text) {
      const ext = (st.mimeType && st.mimeType.indexOf("mp4") !== -1) ? ".mp4" : ".webm";
      const file = new File([st.blob], "recording" + ext, { type: st.blob.type });
      const job = await transcribeAudioFile(file);
      st.text = ragSegmentText(job);
    }
    if (!st.text) throw new Error(t("nb_rec_failed"));
    status.textContent = t("nb_rec_saving");
    await api("/notebooks/" + encodeURIComponent(currentNotebook) + "/sources/text", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ title: recorderTitle(), text: st.text }) });
    status.textContent = t("nb_rec_saved");
    await loadDocs();
    await renderNotebookDocs();
    await loadNotebooks();
    _rec = null;
    setTimeout(() => { $("nb-recorder").hidden = true; }, 1200);
  } catch (e) {
    status.textContent = t("nb_rec_failed");
    $("nb-recorder-retry").hidden = false;
  }
}
$("nb-recorder-close").addEventListener("click", () => closeRecorder());
$("nb-recorder-pause").addEventListener("click", () => toggleRecorderPause());
$("nb-recorder-done").addEventListener("click", () => finishRecorder());
$("nb-recorder-retry").addEventListener("click", () => saveRecorderBlob());
async function sendNotebookMessage() {
  if (nbBusy || !currentNotebook) return;
  const input = $("notebook-input");
  const text = input.value.trim();
  if (!text) return;
  // §88 (item 3): this checked nbBusy but never SET it, so a
  // double-click / Enter+click added the user message twice.
  // The flag is set before the bubble renders and cleared in
  // the finally, mirroring sendChat.
  nbBusy = true;
  setNotebookActionsEnabled();
  input.value = "";
  // The notebook Chat tab is the unified chat in Documents mode
  // scoped to this notebook: same thread, same pipeline as the
  // main chat. Scoped RAG never falls back to free chat on an
  // abstention (check 28b) — the honest "not in the sources"
  // answer stands.
  currentMode = "documents";
  currentScope = { type: "notebook", notebookId: currentNotebook };
  addChatMsg("user", text, { mode: "documents" });
  const typing = addNotebookTyping();
  try {
    await routeDocuments(text, { mode: "documents", notebookId: currentNotebook, noFallback: true, threadId: chatId });
  } catch (e) {
    addChatMsg("bot", (e && e.signedOut) ? t("auth_need_sign_in") : t("tut_error") + (e.message || String(e)));
  } finally {
    typing.remove();
    nbBusy = false;
    setNotebookActionsEnabled();
  }
}
$("notebook-send-btn").addEventListener("click", () => { sendNotebookMessage(); });
$("notebook-input").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); if (!nbBusy) $("notebook-send-btn").click(); } });
