// web/js/chats.js — Phase 3 split of web/index.html (old lines 4289-5546).
// Classic script, defer, load order = file order (see web/index.html).
"use strict";
// --- Tutor, merged into the unified chat ------------------------
// The separate #tool-tutor screen is retired: the tutor is now a
// MODE of the main composer (mode "tutor"), strict as before —
// no memories, no free-chat fallback (Search IS allowed, §100
// Items 4/5, and DeepThink IS allowed, §101 item 2).
// removed (§100 Item 3, user request 2026-12-07): the row below
// only ever shows a previously uploaded doc (fetched per thread
// by refreshTutorDoc) with its remove button — the hidden file
// input and the upload-chunk flow stay in place but are
// unreachable from the UI. Tutor messages render through the
// unified chat log.
let sessionId = newSessionId();
$("tutor-session").textContent = sessionId;
function syncTutorSession() {
  sessionId = chatTutorSession;
  const el = $("tutor-session");
  if (el) el.textContent = sessionId;
  if (currentMode === "tutor") refreshTutorDoc();
}

let tutorDoc = null;
function renderTutorDoc() {
  const line = $("tutor-doc");
  const rm = $("tutor-doc-remove");
  if (tutorDoc) {
    line.textContent = t("tut_doc_loaded", { name: tutorDoc.title, pages: tutorDoc.pages });
    rm.hidden = false;
  } else {
    line.textContent = "";
    rm.hidden = true;
  }
  // §100 (Item 3): the upload button is gone — the row only
  // exists to show a previously uploaded doc (and remove it),
  // so it shows only when one is loaded.
  const row = $("tutor-upload-row");
  if (row) row.hidden = !(currentMode === "tutor" && tutorDoc);
}
async function refreshTutorDoc() {
  try {
    const d = await api("/agent/doc?session_id=" + encodeURIComponent(sessionId));
    tutorDoc = d.doc || null;
  } catch (e) { tutorDoc = null; }
  renderTutorDoc();
}
$("tutor-file").addEventListener("change", async () => {
  const f = $("tutor-file").files[0];
  if (!f) return;
  const MAX_SINGLE_PDF_BYTES = 4.5 * 1024 * 1024;
  const MAX_TUTOR_PDF_BYTES = 50 * 1024 * 1024;
  const TUTOR_CHUNK_BYTES = 4 * 1024 * 1024;
  if (f.size > MAX_TUTOR_PDF_BYTES) {
    addChatMsg("bot", t("tut_doc_too_big", { size: (f.size / 1024 / 1024).toFixed(1) }));
    $("tutor-file").value = "";
    return;
  }
  const post = (path, body, ms) => {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), ms);
    return api(path, { method: "POST", body, signal: ctrl.signal })
      .finally(() => clearTimeout(timer));
  };
  try {
    let d;
    if (f.size <= MAX_SINGLE_PDF_BYTES) {
      $("tutor-doc").textContent = t("tut_doc_uploading");
      const fd = new FormData();
      fd.append("session_id", sessionId);
      fd.append("file", f);
      d = await post("/agent/upload", fd, 50000);
    } else {
      const total = Math.ceil(f.size / TUTOR_CHUNK_BYTES);
      for (let i = 0; i < total; i++) {
        $("tutor-doc").textContent = t("tut_doc_uploading_part", { done: i + 1, total });
        const fd = new FormData();
        fd.append("session_id", sessionId);
        fd.append("filename", f.name);
        fd.append("chunk_index", String(i));
        fd.append("total_chunks", String(total));
        fd.append("file", f.slice(i * TUTOR_CHUNK_BYTES, (i + 1) * TUTOR_CHUNK_BYTES), f.name);
        d = await post("/agent/upload_chunk", fd, 50000);
      }
    }
    tutorDoc = { title: d.title, pages: d.pages, doc_id: d.doc_id };
    renderTutorDoc();
  } catch (e) {
    renderTutorDoc();
    addChatMsg("bot", e.name === "AbortError" ? t("tut_doc_timeout") : t("tut_doc_err") + (e.message || String(e)));
  } finally {
    $("tutor-file").value = "";
  }
});
$("tutor-doc-remove").addEventListener("click", async () => {
  try { await api("/agent/doc?session_id=" + encodeURIComponent(sessionId), { method: "DELETE" }); } catch (e) {}
  tutorDoc = null;
  renderTutorDoc();
  addChatMsg("bot", t("tut_doc_removed"));
});
refreshTutorDoc();
function badgeText(kind, source) {
  if (kind === "grounded") return t("tut_badge_grounded") + (source ? " · " + source : "");
  return t("tut_badge_ungrounded");
}

let chatMsgs = [];
let chatFile = null;
let chatTutorSession = newSessionId();
let chatBusy = false; // mirror: busy state of the CURRENT thread only (see busyThreads)
let chatId = null;
// §88 (item 5): generation is tracked PER THREAD, not with one
// global flag. The old global chatBusy disabled the send button
// in EVERY chat while any reply generated, and an in-flight
// reply landed in whatever thread was open when it finished
// (a New Chat mid-generation received the old thread's answer,
// and the old thread lost it). busyThreads holds the ids with
// a send in flight; refreshSendButton disables the send button
// only while the OPEN thread is busy.
const busyThreads = new Set();
let chatEpoch = 0; // thread switches; stale async work (pullChatsFromServer) must not switch threads after one
function threadBusy(id) { return busyThreads.has(id); }
function refreshSendButton() {
  chatBusy = busyThreads.has(chatId);
  const btn = $("chat-send-btn");
  if (btn) btn.disabled = chatBusy;
}
// §88 (item 5): the in-flight send, persisted so a reload can
// recover it (resumePendingSend). One record per user; it is
// written when a text send starts and cleared when that send
// completes. File sends are not persisted — the file cannot be
// re-sent after a reload.
// §89 (defect 2): PENDING_RESUME_MODES lives here, next to the other
// pending helpers — it used to sit just above resumePendingSend,
// which runs from restoreChats() at script bottom, so on a real
// reload it was still in its temporal dead zone and the resume
// threw ReferenceError before doing anything.
// Stage C (item 5a): coding + writing resume like free —
// both are stateless single askAgentChat calls (routeText's
// generic prompt-mode branch), the same shape as free, so a
// mid-stream reload re-runs the generation instead of
// showing the "interrupted by a reload" notice.
// Stage F9: libraries resumes too — a libraries turn is
// stateless on the server (one grounded call per send), and
// the pending record now carries the libraries sub-mode /
// scope / book (see sendLibraries), so the resumed turn
// re-runs with exactly the scope the user sent. tutor stays
// excluded (stateful: tutor learn-path state).
const PENDING_RESUME_MODES = ["free", "documents", "simplify", "voice", "deep_research", "flashcards", "audio_overview", "coding", "writing", "libraries"];
// Stage F9: a pending record only auto-resumes while it is
// fresh — a record older than this (the tab was closed hours
// ago, or a resume already failed once) shows the
// interrupted notice with its retry button instead of
// silently re-running an expensive turn. This is the loop
// bound: a resume can only ever fire once per fresh record,
// because the record is cleared when the resumed generation
// settles (see resumePendingSend) and a stale record never
// resumes.
const _PENDING_RESUME_MAX_AGE_MS = 10 * 60 * 1000;
function isPendingSendFresh(p) {
  if (!p || typeof p.startedAt !== "number") return false;
  return (Date.now() - p.startedAt) <= _PENDING_RESUME_MAX_AGE_MS;
}
const PENDING_KEY_BASE = "documind-pending";
function pendingKey() { return PENDING_KEY_BASE + ":" + chatUserId(); }
function savePendingSend(p) { try { localStorage.setItem(pendingKey(), JSON.stringify(p)); } catch (e) {} }
function loadPendingSend() { try { const raw = localStorage.getItem(pendingKey()); return raw ? JSON.parse(raw) : null; } catch (e) { return null; } }
function clearPendingSend(threadId) {
  const p = loadPendingSend();
  if (p && (!threadId || p.threadId === threadId)) { try { localStorage.removeItem(pendingKey()); } catch (e) {} }
}

const CHATS_KEY_BASE = "documind-chats";
function chatUserId() {
  const s = authSession();
  if (!s || !s.access_token) return "anon";
  const payload = jwtPayload(s.access_token);
  return (payload && payload.sub) || (s.user && s.user.id) || "anon";
}
function chatsKey() { return CHATS_KEY_BASE + ":" + chatUserId(); }
// Perf §3.9c: per-thread store — one key per thread + a small
// index. chatsKey() above is the legacy single-key store,
// read-only from here on.
function chatIndexKey() { return CHATS_KEY_BASE + "-index:" + chatUserId(); }
function chatThreadKey(id) { return CHATS_KEY_BASE + "-thread:" + chatUserId() + ":" + id; }
function migrateLegacyChats() {
  try {
    const legacy = localStorage.getItem(CHATS_KEY_BASE);
    if (legacy == null) return;
    const anonKey = CHATS_KEY_BASE + ":anon";
    if (localStorage.getItem(anonKey) == null) {
      localStorage.setItem(anonKey, legacy);
    }
    localStorage.removeItem(CHATS_KEY_BASE);
  } catch (e) {}
}
// §89 defect 3: dedupe backstop. Live, one thread showed
// twice in the history list and its first bubble twice on
// open. A record can only be created once per id —
// saveCurrentChat updates in place and the server upserts on
// (user_id, session_id) — so a doubled row / doubled bubble
// means the STORED data itself doubled: a re-send after a
// reload (the in-memory §88 backstop does not survive one)
// or a stale local copy merged back in. Collapse on READ, so
// every consumer (history list, open, sync) sees one record
// and one bubble per message, and on SAVE, so the cleaned
// form is what persists. Two different threads that merely
// share a first message stay two threads (check 196) — only
// the SAME id, and only CONSECUTIVE identical messages,
// collapse.
function dedupeChatMsgs(msgs) {
  if (!Array.isArray(msgs)) return [];
  const out = [];
  for (const m of msgs) {
    if (!m || typeof m !== "object") continue;
    const prev = out[out.length - 1];
    if (prev && prev.who === m.who && (prev.text || "") === (m.text || "") && (prev.kind || null) === (m.kind || null)) continue;
    out.push(m);
  }
  return out;
}
// §91 (merge/collapse): which of two copies of the SAME
// thread wins. "Has an answer" beats "empty" ALWAYS —
// regardless of timestamp: a stale PUT that landed late
// must never wipe a received answer, and an empty newer
// §98 (F-31): aligned with the server's newer-wins rule —
// answered > NEWER > longer. (Was answered > longer > newer:
// a stale PUT with more messages could beat a newer answered
// copy.) An answered copy must never be replaced by an
// unanswered one (live: an answered RAG chat vanished after
// two empty Search attempts). Distinct threads
// (different ids) are NEVER compared — two threads that
// share a first message and a mode stay two threads at
// every layer (save, pull merge, restore, render).
function copyHasAnswer(c) {
  return Array.isArray(c && c.msgs) && c.msgs.some((m) => m && m.who === "bot" && (m.text || "").trim());
}
function copyUpdated(c) { return (c && (c.updated || c.updated_at)) || 0; }
function betterCopy(a, b) {
  const aAns = copyHasAnswer(a), bAns = copyHasAnswer(b);
  if (aAns !== bAns) return aAns;
  // §98 (F-31): newer beats longer — same rule as the server.
  if (copyUpdated(a) !== copyUpdated(b)) return copyUpdated(a) > copyUpdated(b);
  const aLen = Array.isArray(a && a.msgs) ? a.msgs.length : 0;
  const bLen = Array.isArray(b && b.msgs) ? b.msgs.length : 0;
  return aLen > bLen;
}
function normalizeStoredChats(data) {
  if (!data || !Array.isArray(data.chats)) return { activeId: (data && data.activeId) || null, chats: [] };
  const byId = new Map();
  for (const c of data.chats) {
    if (!c || typeof c.id !== "string" || !c.id) continue;
    const clean = Object.assign({}, c, { msgs: dedupeChatMsgs(c.msgs) });
    const prev = byId.get(c.id);
    if (!prev) { byId.set(c.id, clean); continue; }
    // Same id twice: the better copy wins (answered >
    // newer > longer) — never the merely longer one.
    if (betterCopy(clean, prev)) byId.set(c.id, clean);
  }
  return { activeId: data.activeId || null, chats: [...byId.values()] };
}
// §91 (1b): the cap was 20 — every new test chat silently
// pushed an older real chat out of the local view (the exact
// "6 real chats missing" appearance: they stayed on the
// server but were invisible locally).
// §98 (F-27/F-30): CHATS_MAX is now ONLY the server page size
// (limit=100 per GET /chat/sessions call). It is NEVER a
// truncation cap on the local list again: local copies are
// kept whole, the sidebar shows "Showing X of Y chats" with
// a Load more control, and paging fetches the next server
// page (limit/offset). Silent truncation is what produced
// the 6-missing-chats appearance — it must not recur at 100.
const CHATS_MAX = 100, CHAT_MSGS_MAX = 200;
let _chatsTotal = null; // server total from the paginated GET (null = unknown yet)
let _chatsServerLoaded = 0; // server sessions pulled so far (page count)
let _recentVisible = 100; // rows shown in the sidebar; Load more raises it
// §91 (1d): local tombstones. Every successful local delete
// (single + bulk) records {id: deletedAt} here, and the pull
// merge must NEVER re-add a tombstoned id — a chat the user
// deleted must not come back because a stale server snapshot
// still lists it. Entries older than 90 days are pruned.
const DELETED_KEY_BASE = "documind-deleted-chats";
const DELETED_TTL_MS = 90 * 24 * 60 * 60 * 1000;
function deletedChatsKey() { return DELETED_KEY_BASE + ":" + chatUserId(); }
function loadDeletedChats() {
  try {
    const raw = localStorage.getItem(deletedChatsKey());
    if (!raw) return {};
    const data = JSON.parse(raw);
    if (!data || typeof data !== "object") return {};
    const now = Date.now();
    let pruned = false;
    for (const id of Object.keys(data)) {
      if (typeof data[id] !== "number" || now - data[id] > DELETED_TTL_MS) { delete data[id]; pruned = true; }
    }
    if (pruned) { try { localStorage.setItem(deletedChatsKey(), JSON.stringify(data)); } catch (e) {} }
    return data;
  } catch (e) { return {}; }
}
function markChatsDeleted(ids) {
  if (!ids || !ids.length) return;
  const data = loadDeletedChats();
  const now = Date.now();
  for (const id of ids) { if (id) data[id] = now; }
  try { localStorage.setItem(deletedChatsKey(), JSON.stringify(data)); } catch (e) {}
}
function isChatDeleted(id) {
  if (!id) return false;
  return Object.prototype.hasOwnProperty.call(loadDeletedChats(), id);
}
function loadStoredChats() {
  // Perf §3.9c: the store is one key per thread + a small
  // index {activeId, ids} — a save rewrites ONLY the changed
  // thread (+ the index when the id set changes), not the
  // whole store. The legacy single-key store is still READ
  // (old installs, and the harness seeds it): whenever it is
  // present it wins — the page never writes it, so its
  // presence means something else (a seed, an old tab) wrote
  // it last. Any page write moves the data to per-thread keys
  // and deletes the legacy key.
  try {
    const legacy = localStorage.getItem(chatsKey());
    if (legacy) {
      const data = JSON.parse(legacy);
      if (data && Array.isArray(data.chats)) return normalizeStoredChats(data);
    }
  } catch (e) {}
  try {
    const rawIdx = localStorage.getItem(chatIndexKey());
    if (!rawIdx) return { activeId: null, chats: [] };
    const idx = JSON.parse(rawIdx);
    if (!idx || !Array.isArray(idx.ids)) return { activeId: null, chats: [] };
    const chats = [];
    for (const id of idx.ids) {
      try {
        const raw = localStorage.getItem(chatThreadKey(id));
        if (!raw) continue;
        const c = JSON.parse(raw);
        if (c && typeof c.id === "string" && c.id) chats.push(c);
      } catch (e) {}
    }
    return normalizeStoredChats({ activeId: idx.activeId || null, chats });
  } catch (e) { return { activeId: null, chats: [] }; }
}
function storeChats(data) {
  const chats = (data && Array.isArray(data.chats)) ? data.chats : [];
  try {
    for (const c of chats) { if (c && c.id) localStorage.setItem(chatThreadKey(c.id), JSON.stringify(c)); }
    localStorage.setItem(chatIndexKey(), JSON.stringify({ activeId: (data && data.activeId) || null, ids: chats.map((c) => c.id).filter(Boolean) }));
    try { localStorage.removeItem(chatsKey()); } catch (e) {}
  } catch (e) {
    // §106 (worker E): a quota error used to drop every local
    // thread but the newest 20 from the index — including
    // UNSYNCED threads, whose only copy is local — while the
    // message claimed it even when nothing was deleted. New
    // order: (1) trim message bodies only, keep every id;
    // (2) only if that still fails, evict the OLDEST SYNCED
    // threads one at a time until the write succeeds — a
    // synced thread is recoverable from the server on the
    // next pull, an unsynced one is not, so unsynced threads
    // are NEVER evicted; (3) report the exact number evicted.
    // Evicted threads' per-thread keys are left in place
    // (orphaned but recoverable), as before.
    try {
      const trimmed = chats.map((c) => Object.assign({}, c, { msgs: (c.msgs || []).slice(-50) }));
      for (const c of trimmed) { if (c && c.id) localStorage.setItem(chatThreadKey(c.id), JSON.stringify(c)); }
      localStorage.setItem(chatIndexKey(), JSON.stringify({ activeId: (data && data.activeId) || null, ids: trimmed.map((c) => c.id).filter(Boolean) }));
      try { localStorage.removeItem(chatsKey()); } catch (e2) {}
      showQuotaWarningOnce(0);
    } catch (e2) {
      try {
        const sorted = [...chats].sort((a, b) => (a.updated || 0) - (b.updated || 0));
        let kept = [...chats];
        let evicted = 0;
        for (const victim of sorted) {
          if (kept.length === 0) break;
          if (!victim.synced) continue;
          kept = kept.filter((c) => c.id !== victim.id);
          evicted++;
          try {
            for (const c of kept) { if (c && c.id) localStorage.setItem(chatThreadKey(c.id), JSON.stringify(c)); }
            localStorage.setItem(chatIndexKey(), JSON.stringify({ activeId: (data && data.activeId) || null, ids: kept.map((c) => c.id).filter(Boolean) }));
            try { localStorage.removeItem(chatsKey()); } catch (e3) {}
            break;
          } catch (e3) { /* still over quota: evict the next oldest synced thread */ }
        }
        showQuotaWarningOnce(evicted);
      } catch (e3) { showQuotaWarningOnce(0); }
    }
  }
}
// Perf §3.9c: write ONE thread from `data` (+ the index, built
// from data.chats exactly as storeChats builds it) — the
// per-turn save path (saveCurrentChat, appendStoredMsg, the
// sync-marked flag) uses this, never the whole-store writer.
// When the legacy single-key store is still present, the
// write goes through storeChats instead: that migrates ALL
// threads to per-thread keys at once, so no thread is ever
// lost between the legacy read and the per-thread write.
function storeChatThread(data, id) {
  try { if (localStorage.getItem(chatsKey())) { storeChats(data); return; } } catch (e) {}
  const chats = (data && Array.isArray(data.chats)) ? data.chats : [];
  const rec = chats.find((c) => c && c.id === id);
  if (!rec) return;
  try { localStorage.setItem(chatThreadKey(id), JSON.stringify(rec)); } catch (e) { showQuotaSaveFailedOnce(); return; }
  try {
    localStorage.setItem(chatIndexKey(), JSON.stringify({ activeId: (data && data.activeId) || null, ids: chats.map((c) => c.id).filter(Boolean) }));
    try { localStorage.removeItem(chatsKey()); } catch (e) {}
  } catch (e) {}
}
let _quotaWarned = false;
function showQuotaWarningOnce(evicted) {
  if (_quotaWarned) return;
  _quotaWarned = true;
  try { showRecentError(evicted > 0 ? t("storage_quota", { n: evicted }) : t("storage_quota_none")); } catch (e) {}
}
let _quotaSaveFailedWarned = false;
function showQuotaSaveFailedOnce() {
  if (_quotaSaveFailedWarned) return;
  _quotaSaveFailedWarned = true;
  try { showRecentError(t("storage_save_failed")); } catch (e) {}
}
function showRecentError(msg) {
  const box = $("recent-chats");
  if (!box) return;
  let err = null;
  for (const child of box.children) { if (child.classList && child.classList.contains("error")) { err = child; break; } }
  if (!err) {
    err = document.createElement("p");
    err.className = "error";
    box.insertBefore(err, box.firstChild);
  }
  err.textContent = msg;
}
function chatTitle(msgs) {
  const first = msgs.find((m) => m.who === "user" && (m.text || "").trim());
  if (!first) return "";
  const one = first.text.replace(/\s+/g, " ").trim();
  return one.length > 36 ? one.slice(0, 36) + "…" : one;
}
function saveCurrentChat() {
  const nbId = chatId && chatId.indexOf("nb:") === 0 ? chatId.slice(3) : null;
  if (!nbId && !chatMsgs.some((m) => m.who === "user")) return;
  const data = loadStoredChats();
  const now = Date.now();
  // §89 defect 3: store the deduped messages — a re-send
  // after a reload otherwise persists its doubled bubble.
  const msgs = dedupeChatMsgs(chatMsgs.slice(-CHAT_MSGS_MAX));
  const nbTitle = nbId ? (notebooks.find((n) => n.id === nbId) || {}).title || null : null;
  // §96 (Group E item 1): ONE chat = ONE history entry, and
  // its `mode` is the THREAD'S mode — the mode of its first
  // message (the mode the chat was created/sent in). It is
  // NEVER the latest message's mode: a web-grounded reply in
  // a Documents thread, or a RAG reply in a Tutor thread,
  // must not re-badge it. It is also never the mode that
  // merely happens to be selected when the thread is saved:
  // switching modes, opening a notebook, or starting a new
  // chat saves the previous thread too, and must not re-badge
  // it. A thread with no tagged message yet keeps its
  // existing badge (a new one falls back to the current mode).
  const rec = data.chats.find((c) => c.id === chatId);
  // §88: the stored mode comes from the same derivation the
  // history badge uses (threadModeFromMsgs above, chat_mode
  // first, then mode) — saveCurrentChat used to read only
  // m.mode, so a thread whose messages carry only chat_mode
  // was stored under the wrong mode and re-badged after a
  // sync/reload.
  const latestMode = threadModeFromMsgs(msgs, rec ? rec.mode : currentMode, !!(nbId || (rec && rec.notebook_id)));
  if (rec) {
    rec.msgs = msgs; rec.title = nbTitle || rec.title || chatTitle(msgs); rec.session = chatTutorSession; rec.updated = now; rec.notebook_id = nbId || null; rec.mode = latestMode; rec.scope = currentScope;
    // Perf §3.1c: do NOT clear metaOnly here. A save runs when
    // leaving a thread (openChat) as well as after a send, and
    // the saved bodies may be the STALE local copy of a thread
    // whose server copy is newer — clearing the flag would
    // make ensureThreadMsgs() skip the lazy load and the newer
    // server messages would never arrive (check 214b). Only
    // the lazy loader clears it, after loading/merging.
  } else {
    data.chats.unshift({ id: chatId, title: nbTitle || chatTitle(msgs), session: chatTutorSession, updated: now, msgs, synced: false, notebook_id: nbId || null, mode: latestMode, scope: currentScope });
  }
  data.chats.sort((a, b) => b.updated - a.updated);
  // §98 (F-30): no slice here — local copies older than the
  // loaded window are never deleted. (storeChats still evicts
  // oldest-first ONLY on a real localStorage quota error, and
  // says so via showQuotaWarningOnce.)
  data.activeId = chatId;
  storeChatThread(data, chatId);
  updateRecentRow();
  syncChatToServer();
}
let recentMenuAt = 0;
let recentLongPressSuppressClick = false; // the release click after a long-press must not toggle/open — consumed by the next click; cleared by the next pointerdown (a new press means the old release click will never come)
async function askDeleteChat(c) {
  const now = Date.now();
  if (now - recentMenuAt < 1500) return;
  recentMenuAt = now;
  // §96 (Group E item 3): the id + title are re-read from
  // storage at dialog time, never trusted from the row's
  // render-time snapshot — a pull or re-render may have
  // shifted the list between render and press, and the dialog
  // must name the chat that will actually be deleted. A
  // missing id means the chat is already gone: abort with an
  // honest error instead of deleting by a stale reference.
  // The post-confirm re-validation below still guards the
  // window between the dialog opening and the user confirming.
  const current = (loadStoredChats().chats || []).find((x) => x.id === c.id);
  if (!current) { showRecentError(t("recent_delete_failed")); return; }
  const snapshot = [{ id: c.id, title: current.title || c.title || t("nav_new_chat") }];
  if (!await askConfirm(t("recent_delete_q", { title: snapshot[0].title }))) return;
  const v = validateDeleteSnapshot(snapshot);
  if (!v.ok) {
    await askConfirm(t("recent_delete_mismatch", { detail: v.mismatches.join("؛ ") }), { okLabel: t("confirm_ok") });
    return;
  }
  deleteChat(c.id);
}
let _recentFilterWired = false;
let _recentFilterModesKey = null;
function renderRecentFilter() {
  const sel = $("recent-mode-filter");
  if (!sel) return;
  // §96 (P1-6): the mode list is the only thing that changes
  // the filter's options — rebuilding it on every message was
  // pure churn. Rebuild only when the mode list changes.
  const modesKey = allModes().map((m) => m.id).join(",");
  if (modesKey === _recentFilterModesKey && sel.options.length) {
    if (sel.value !== recentModeFilter) sel.value = recentModeFilter;
    return;
  }
  _recentFilterModesKey = modesKey;
  const prev = sel.value || recentModeFilter;
  sel.innerHTML = "";
  const all = document.createElement("option");
  all.value = "all";
  all.textContent = t("mode_filter_all");
  sel.appendChild(all);
  allModes().forEach((m) => {
    const o = document.createElement("option");
    o.value = m.id;
    o.textContent = modeLabel(m.id);
    sel.appendChild(o);
  });
  sel.value = [...sel.options].some((o) => o.value === prev) ? prev : "all";
  recentModeFilter = sel.value;
  if (!_recentFilterWired) {
    _recentFilterWired = true;
    sel.addEventListener("change", () => { recentModeFilter = sel.value; renderRecentChats(); });
  }
}
// §96 (P1-6): update only the affected history row after a
// save — title/badge/active + move-to-top (the saved thread
// is the newest). A new thread, or a filter change, still
// rebuilds the whole list.
function updateRecentRow() {
  const data = loadStoredChats();
  const box = $("recent-chats"), list = $("recent-list");
  if (!box || !list) return;
  box.hidden = data.chats.length === 0;
  const rec = data.chats.find((c) => c.id === chatId);
  if (!rec) { renderRecentChats(); return; }
  const row = list.querySelector('[data-chat-id="' + rec.id + '"]');
  if (recentModeFilter !== "all" && chatModeOf(rec) !== recentModeFilter) {
    if (row) row.remove();
    updateRecentSelectBar();
    return;
  }
  if (!row) { renderRecentChats(); return; }
  const title = row.querySelector(".title");
  if (title) { title.textContent = (rec.notebook_id ? "▤ " : "") + (rec.title || t("nav_new_chat")); title.title = rec.title || t("nav_new_chat"); }
  const badge = row.querySelector(".mode-badge");
  if (badge) badge.textContent = modeLabel(chatModeOf(rec));
  row.classList.toggle("active", rec.id === chatId);
  if (list.firstChild !== row) list.prepend(row);
  updateRecentSelectBar();
}
function renderRecentChats() {
  const data = loadStoredChats();
  const box = $("recent-chats"), list = $("recent-list");
  box.hidden = data.chats.length === 0;
  // A shown error (delete failure / quota warning) is cleared
  // by the next full rebuild — updateRecentRow leaves it up.
  for (let i = box.children.length - 1; i >= 0; i--) {
    if (box.children[i].classList && box.children[i].classList.contains("error")) box.children[i].remove();
  }
  renderRecentFilter();
  list.innerHTML = "";
  // §98 (F-27/F-30): the sidebar shows the first _recentVisible
  // filtered chats and says how many exist in total — older
  // chats are paged in with Load more, never silently dropped.
  const _visibleChats = data.chats.filter((c) => recentModeFilter === "all" || chatModeOf(c) === recentModeFilter);
  _visibleChats.slice(0, _recentVisible).forEach((c) => {
    // §96 (P0-2): a real <button> — keyboard-operable
    // (Enter/Space fire click natively) and announced as a
    // button. The long-press/context-menu delete affordance
    // stays on the button.
    const item = document.createElement("button");
    item.type = "button";
    item.dataset.chatId = c.id;
    item.className = "recent-item" + (c.id === chatId ? " active" : "") + (c.notebook_id ? " notebook-chat" : "") + (recentSelecting ? " selecting" : "");
    if (recentSelecting) {
      const check = document.createElement("input");
      check.type = "checkbox";
      check.className = "recent-check";
      check.checked = recentSelected.has(c.id);
      check.setAttribute("aria-label", t("recent_select"));
      check.addEventListener("click", (ev) => {
        ev.stopPropagation();
        if (check.checked) recentSelected.add(c.id); else recentSelected.delete(c.id);
        updateRecentSelectBar();
      });
      item.appendChild(check);
    }
    const title = document.createElement("span");
    title.className = "title";
    title.textContent = (c.notebook_id ? "▤ " : "") + (c.title || t("nav_new_chat"));
    title.title = c.title || t("nav_new_chat");
    item.appendChild(title);
    const badge = document.createElement("span");
    badge.className = "mode-badge";
    badge.textContent = modeLabel(chatModeOf(c));
    item.appendChild(badge);
    // §96 (Group E item 3): the row's handlers capture the
    // chat id + title as primitives at bind time — never a
    // live reference into a list that a re-render can shift.
    const rowChatId = c.id;
    const rowChatTitle = c.title || t("nav_new_chat");
    let pressTimer = null;
    let pressX = 0, pressY = 0;
    item.addEventListener("contextmenu", (ev) => { if (recentSelecting || recentLongPressSuppressClick) return; ev.preventDefault(); askDeleteChat({ id: rowChatId, title: rowChatTitle }); });
    // Drawer round: a long-press (~500ms, touch or mouse)
    // is the ONLY way into selection mode — it selects this
    // chat and shows the selection bar. A long-press whose
    // row was re-rendered away mid-press is stale — the
    // timer still fires on the detached element, so check
    // containment first. The entry re-renders the list
    // (replacing the row under the finger), so the release
    // click that follows lands on the NEW row: it must not
    // toggle the just-selected chat off (or open it), so the
    // timer sets recentLongPressSuppressClick and the click
    // handler below consumes it. A timestamp guard would be
    // wrong here — a hold longer than the window would let
    // the release click through. Touch long-press no longer
    // opens the delete dialog — delete is via selection (or
    // right-click). A scroll gesture cancels the timer
    // (pointermove > 10px / pointercancel).
    item.addEventListener("pointerdown", (ev) => {
      // A new press means any unconsumed release click from
      // a previous long-press will never come — clear it so
      // the next tap is never swallowed by a stale flag.
      recentLongPressSuppressClick = false;
      if (recentSelecting) return;
      if (ev.pointerType === "mouse" && ev.button !== 0) return;
      pressX = ev.clientX || 0; pressY = ev.clientY || 0;
      pressTimer = setTimeout(() => {
        if (!document.contains(item)) return;
        recentLongPressSuppressClick = true;
        recentSelected.add(rowChatId);
        setRecentSelecting(true);
      }, 500);
    });
    const clearPress = () => { if (pressTimer) { clearTimeout(pressTimer); pressTimer = null; } };
    item.addEventListener("pointerup", clearPress);
    item.addEventListener("pointercancel", clearPress);
    item.addEventListener("pointerleave", clearPress);
    item.addEventListener("pointermove", (ev) => {
      if (!pressTimer) return;
      const dx = (ev.clientX || 0) - pressX, dy = (ev.clientY || 0) - pressY;
      if (dx * dx + dy * dy > 100) clearPress();
    });
    item.addEventListener("click", () => {
      if (recentLongPressSuppressClick) { recentLongPressSuppressClick = false; return; }
      if (recentSelecting) {
        if (recentSelected.has(rowChatId)) recentSelected.delete(rowChatId); else recentSelected.add(rowChatId);
        renderRecentChats();
        updateRecentSelectBar();
        return;
      }
      if (Date.now() - recentMenuAt < 1000) return;
      openChat(rowChatId);
    });
    list.appendChild(item);
  });
  const _totalChats = Math.max(_visibleChats.length, (recentModeFilter === "all" && _chatsTotal) || 0);
  const _shownChats = Math.min(_visibleChats.length, _recentVisible);
  const _cnt = $("recent-count");
  if (_cnt) _cnt.textContent = data.chats.length ? t("recent_showing", { shown: _shownChats, total: _totalChats }) : "";
  const _lm = $("recent-load-more");
  if (_lm) _lm.hidden = !(_visibleChats.length > _recentVisible || (recentModeFilter === "all" && _chatsTotal !== null && _chatsServerLoaded < _chatsTotal));
  updateRecentSelectBar();
}
function openChat(id) {
  chatEpoch++;
  saveCurrentChat();
  if (recentSelecting) setRecentSelecting(false);
  const data = loadStoredChats();
  const rec = data.chats.find((c) => c.id === id);
  if (!rec) return;
  // Perf §3.1c: a metadata-only thread loads its bodies lazily;
  // the log renders from whatever is held now and re-renders
  // when they land (ensureThreadMsgs re-renders if still open).
  if (rec.metaOnly) ensureThreadMsgs(id);
  if (rec.notebook_id) { openNotebook(rec.notebook_id); return; }
  chatId = rec.id;
  chatTutorSession = rec.session || newSessionId();
  // §96 (Group E item 1): the composer resumes the mode the
  // user was LAST using in this thread (latest message), while
  // the thread badge stays the thread's creation mode
  // (chatModeOf) — the two are deliberately different now.
  currentMode = latestMsgMode(rec.msgs || [], chatModeOf(rec), !!rec.notebook_id);
  currentScope = rec.scope && rec.scope.type ? rec.scope : (rec.notebook_id ? { type: "notebook", notebookId: rec.notebook_id } : { type: "library", notebookId: null });
  chatMsgs = (rec.msgs || []).map((m) => Object.assign({ who: "bot", text: "", source: null, grounding: null, citations: null, meta: null, greeting: false }, m));
  data.activeId = chatId;
  storeChats(data);
  renderChatLog();
  renderRecentChats();
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tool === "chat"));
  document.querySelectorAll("section.tool").forEach((s) => s.classList.toggle("active", s.id === "tool-chat"));
  document.body.classList.remove("nav-open");
  syncTopbar();
  syncTutorSession();
  applyModeUI();
  refreshTutorActions();
  $("chat-input").focus();
}
function unmarkChatsDeleted(ids) {
  if (!ids || !ids.length) return;
  const data = loadDeletedChats();
  let changed = false;
  for (const id of ids) {
    if (id && Object.prototype.hasOwnProperty.call(data, id)) { delete data[id]; changed = true; }
  }
  if (changed) { try { localStorage.setItem(deletedChatsKey(), JSON.stringify(data)); } catch (e) {} }
}
async function deleteChat(id) {
  const data = loadStoredChats();
  const rec = data.chats.find((c) => c.id === id) || null;
  const wasActive = data.activeId === id;
  const prevActiveId = data.activeId;
  data.chats = data.chats.filter((c) => c.id !== id);
  if (data.activeId === id) data.activeId = null;
  storeChats(data);
  // §91 (1d): tombstone first, so a pull that is already in
  // flight can never resurrect this id locally.
  markChatsDeleted([id]);
  if (isSignedIn()) {
    try {
      await api("/chat/sessions/" + encodeURIComponent(id), { method: "DELETE" });
    } catch (e) {
      // §96 (P1-9): the server delete failed — roll the local
      // delete + tombstone back and say so, instead of hiding
      // a server copy the Restore UI could then never offer
      // back (tombstoned ids are excluded from Restore).
      const d2 = loadStoredChats();
      if (rec && !d2.chats.some((c) => c.id === id)) d2.chats.unshift(rec);
      d2.activeId = prevActiveId;
      storeChats(d2);
      unmarkChatsDeleted([id]);
      if (wasActive && rec) {
        chatId = id;
        chatMsgs = (rec.msgs || []).map((m) => Object.assign({ who: "bot", text: "", source: null, grounding: null, citations: null, meta: null, greeting: false }, m));
        renderChatLog();
      }
      renderRecentChats();
      showRecentError(t("recent_delete_failed"));
      return;
    }
  }
  if (id === chatId) { chatId = null; chatMsgs = []; startNewChat(); }
  else renderRecentChats();
}
$("recent-select-cancel").addEventListener("click", () => setRecentSelecting(false));
$("recent-select-all").addEventListener("click", () => toggleSelectAll());
$("recent-select-delete").addEventListener("click", () => deleteSelectedChats());
// §91 (1b): SAFE RESTORE. A chat that exists only in this
// device's localStorage (synced once, then deleted from the
// server — e.g. by a bulk delete on another device) is
// offered back for an explicit, per-chat re-upload. The
// candidates are local chats with synced=true that the
// server no longer lists and that are NOT tombstoned (a chat
// the user intentionally deleted on this device must never
// come back); unsynced chats are NOT offered — they upload
// via the normal pull path instead. Nothing is checked by
// default: the user must pick each chat, and only the picked
// ones are PUT back.
function listRestorableChats(serverIds) {
  const tomb = loadDeletedChats();
  const local = loadStoredChats();
  return (local.chats || []).filter((c) => c.synced && !serverIds.has(c.id) && !Object.prototype.hasOwnProperty.call(tomb, c.id));
}
async function openRestoreDialog() {
  const dlg = $("restore-dialog"), list = $("restore-dialog-list"), ok = $("restore-dialog-ok");
  $("restore-dialog-title").textContent = t("restore_title");
  list.innerHTML = "";
  ok.disabled = true;
  dlg.hidden = false;
  _dialogOpened("restore-dialog", closeRestoreDialog);
  // §96 (P3-6): signed out, the dialog offers a way in —
  // restoring needs a signed-in session.
  $("restore-dialog-signin").hidden = isSignedIn();
  if (!isSignedIn()) {
    list.innerHTML = '<p class="muted">' + esc(t("restore_signin")) + "</p>";
    return;
  }
  list.innerHTML = '<p class="muted">' + esc(t("restore_loading")) + "</p>";
  let server;
  // §98 (F-26/F-30): the server list is paged (limit 200 = the
  // server max) — the restore candidates need the full list.
  try { server = await api("/chat/sessions?limit=200"); }
  catch (e) {
    list.innerHTML = '<p class="error">' + esc(t("restore_error")) + "</p>";
    return;
  }
  const serverIds = new Set(((server && Array.isArray(server.sessions)) ? server.sessions : []).map((s) => s.session_id));
  const cands = listRestorableChats(serverIds);
  list.innerHTML = "";
  if (!cands.length) {
    list.innerHTML = '<p class="muted">' + esc(t("restore_empty")) + "</p>";
  } else {
    for (const c of cands) {
      const label = document.createElement("label");
      const check = document.createElement("input");
      check.type = "checkbox";
      check.value = c.id;
      check.addEventListener("change", () => { ok.disabled = !list.querySelector("input[type=checkbox]:checked"); });
      const title = document.createElement("span");
      title.className = "restore-title";
      title.textContent = c.title || t("nav_new_chat");
      const date = document.createElement("span");
      date.className = "restore-date";
      try { date.textContent = new Date(c.updated || 0).toLocaleDateString(); } catch (e) { date.textContent = ""; }
      label.appendChild(check);
      label.appendChild(title);
      label.appendChild(date);
      list.appendChild(label);
    }
  }
  // §98 (F-26): server-side soft-deleted sessions (last 30
  // days) — GET /chat/sessions/deleted returns
  // {"sessions":[{"id","title","deleted_at"}]}. The endpoint is
  // new: a 404 or any failure falls back gracefully to the
  // local-only list above — the dialog never crashes and never
  // claims the server is empty when it could not ask it.
  // Each server-deleted row restores via the server restore
  // endpoint (POST /chat/sessions/{id}/restore); the local
  // candidates above still use the existing PUT re-upload flow.
  let deleted = null;
  try { deleted = await api("/chat/sessions/deleted"); } catch (e) { deleted = null; }
  const delSessions = (deleted && Array.isArray(deleted.sessions)) ? deleted.sessions : [];
  if (delSessions.length) {
    const head = document.createElement("p");
    head.className = "restore-server-title";
    head.textContent = t("restore_server_title");
    list.appendChild(head);
    for (const sd of delSessions) {
      const row = document.createElement("div");
      row.className = "restore-server-row";
      const title = document.createElement("span");
      title.className = "restore-title";
      title.textContent = sd.title || t("nav_new_chat");
      try { title.title = sd.deleted_at ? new Date(sd.deleted_at).toLocaleDateString() : ""; } catch (e) {}
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "secondary";
      btn.textContent = t("restore_server_restore");
      btn.addEventListener("click", async () => {
        btn.disabled = true;
        try {
          await api("/chat/sessions/" + encodeURIComponent(sd.id) + "/restore", { method: "POST" });
          btn.textContent = t("restore_server_restored");
          row.classList.add("restored");
        } catch (e) {
          btn.disabled = false;
          btn.textContent = t("restore_server_failed");
        }
      });
      row.appendChild(title);
      row.appendChild(btn);
      list.appendChild(row);
    }
  }
}
async function restoreSelectedChats() {
  const list = $("restore-dialog-list");
  const ids = [...list.querySelectorAll("input[type=checkbox]:checked")].map((el) => el.value);
  if (!ids.length) return;
  const data = loadStoredChats();
  for (const id of ids) {
    const rec = (data.chats || []).find((c) => c.id === id);
    if (!rec) continue;
    try {
      const res = await api("/chat/sessions/" + encodeURIComponent(id), {
        method: "PUT", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: rec.title || "", messages: rec.msgs || [], notebook_id: rec.notebook_id || null, mode: rec.mode || "free", scope: rec.scope || null, version: nextChatVersion(id) })
      });
      if (res && typeof res.version === "number") noteChatVersion(id, res.version);
      rec.synced = true;
    } catch (e) { /* a failed PUT leaves the chat local-only; it stays offered next time */ }
  }
  storeChats(data);
  closeRestoreDialog();
  renderRecentChats();
}
function closeRestoreDialog() { $("restore-dialog").hidden = true; _dialogClosed("restore-dialog"); }
$("restore-dialog-signin").addEventListener("click", () => { closeRestoreDialog(); openAuthModal("signin"); });
// §98 (F-27/F-30): Load more — first reveals more already-loaded
// local rows; only when those run out does it fetch the next
// server page (limit/offset). The fetched page merges with
// betterCopy and never resurrects a tombstoned id.
async function loadMoreChats() {
  const data = loadStoredChats();
  const visible = data.chats.filter((c) => recentModeFilter === "all" || chatModeOf(c) === recentModeFilter);
  if (visible.length > _recentVisible) { _recentVisible += CHATS_MAX; renderRecentChats(); return; }
  await fetchNextChatPage();
}
// §104: fetch exactly one next server page (limit/offset) and
// merge it into the local store. Returns true when a page was
// fetched — or nothing was left to fetch — and false when the
// fetch failed; the caller decides what a failure means.
// Shared by Load more and by select-all, so the two can never
// drift apart.
async function fetchNextChatPage() {
  if (!isSignedIn() || _chatsTotal === null || _chatsServerLoaded >= _chatsTotal) return true;
  let server;
  // Perf §3.1c: further pages are metadata-only too — the
  // sidebar and select-all need ids/titles, not bodies.
  try { server = await api("/chat/sessions/meta?limit=" + CHATS_MAX + "&offset=" + _chatsServerLoaded); }
  catch (e) { return false; }
  const sessions = (server && Array.isArray(server.sessions)) ? server.sessions : [];
  _chatsServerLoaded += sessions.length;
  if (server && typeof server.total === "number") _chatsTotal = server.total;
  const d2 = loadStoredChats();
  for (const s of sessions) {
    const m = {
      id: s.session_id, title: s.title || "", session: null,
      updated: typeof s.updated_at === "number" ? s.updated_at : (Date.parse(s.updated_at) || 0),
      // Meta rows carry no messages; a local copy's messages
      // survive the merge through betterCopy below (an
      // answered local copy beats this meta-only one).
      msgs: [],
      metaOnly: true,
      notebook_id: s.notebook_id || null,
      mode: s.mode || (s.notebook_id ? "documents" : "free"),
      scope: s.scope || (s.notebook_id ? { type: "notebook", notebookId: s.notebook_id } : { type: "library", notebookId: null }),
      synced: true
    };
    if (isChatDeleted(m.id)) continue;
    const i = d2.chats.findIndex((c) => c.id === m.id);
    if (i < 0) d2.chats.push(m);
    else if (betterCopy(m, d2.chats[i])) d2.chats[i] = m;
  }
  d2.chats.sort((a, b) => (b.updated || 0) - (a.updated || 0));
  storeChats(d2);
  _recentVisible += CHATS_MAX;
  renderRecentChats();
  return true;
}
// Perf §3.1c/§3.9a: lazy message bodies for a metadata-only
// thread. The server has no single-session GET, so the full
// list is paged until the id is found (a few GETs, once per
// thread — afterwards the bodies live in the local store).
// Returns true when the bodies landed. When the thread is
// still open, its log re-renders from the fetched messages.
async function ensureThreadMsgs(threadId) {
  if (!threadId) return false;
  const data = loadStoredChats();
  const rec = data.chats.find((c) => c.id === threadId);
  if (!rec || !rec.metaOnly) return !!rec;
  let offset = 0;
  while (true) {
    let page;
    try { page = await api("/chat/sessions?limit=" + CHATS_MAX + "&offset=" + offset); }
    catch (e) { return false; }
    const sessions = (page && Array.isArray(page.sessions)) ? page.sessions : [];
    const hit = sessions.find((s) => s.session_id === threadId);
    if (hit) {
      const incoming = dedupeChatMsgs(Array.isArray(hit.messages) ? hit.messages : []);
      const fresh = loadStoredChats();
      const r2 = fresh.chats.find((c) => c.id === threadId);
      if (!r2) return false;
      const serverUpdated = typeof hit.updated_at === "number" ? hit.updated_at : (Date.parse(hit.updated_at) || 0);
      const cand = { id: threadId, title: hit.title || r2.title || "", msgs: incoming, updated: serverUpdated || r2.updated || 0, notebook_id: (hit.notebook_id !== undefined && hit.notebook_id !== null) ? hit.notebook_id : r2.notebook_id, mode: hit.mode || r2.mode, synced: true };
      // The local copy may be newer (a message sent while the
      // pull was in flight) — betterCopy decides, never the
      // merely longer or newer-looking one alone. A local copy
      // with no messages at all never clears metaOnly: it is
      // not a complete copy, and the next open retries.
      if (betterCopy(cand, r2)) Object.assign(r2, cand, { metaOnly: false, scope: r2.scope || null });
      else if ((r2.msgs || []).length) r2.metaOnly = false;
      storeChatThread(fresh, threadId);
      if (threadId === chatId) {
        chatMsgs = (r2.msgs || []).map((m) => Object.assign({ who: "bot", text: "", source: null, grounding: null, citations: null, sources: null, meta: null, greeting: false }, m));
        renderChatLog();
        if (currentNotebook) renderNotebookLog();
      }
      return true;
    }
    if (!sessions.length) return false;
    offset += sessions.length;
    if (page && typeof page.total === "number" && offset >= page.total) return false;
    if (offset > 10000) return false; // never spin forever
  }
}
// §104: load every remaining server page, so "select all" can
// honestly mean ALL chats — not just the page already pulled.
// Returns false when the full list could not be loaded (the
// first pull failed, a page fetch failed, or the server stopped
// advancing); the caller must then NOT select a partial set.
async function loadAllServerChats() {
  if (!isSignedIn()) return true; // signed out: the local store is the whole universe
  if (_chatsTotal === null) {
    await pullChatsFromServer();
    if (_chatsTotal === null) return false;
  }
  while (_chatsServerLoaded < _chatsTotal) {
    const before = _chatsServerLoaded;
    if (!await fetchNextChatPage()) return false;
    if (_chatsServerLoaded <= before) return false; // server gave nothing new — do not spin
  }
  return true;
}
$("recent-load-more").addEventListener("click", () => loadMoreChats());
$("restore-dialog-ok").addEventListener("click", () => restoreSelectedChats());
$("restore-dialog-cancel").addEventListener("click", () => closeRestoreDialog());
$("restore-dialog").addEventListener("click", (e) => { if (e.target === $("restore-dialog")) closeRestoreDialog(); });
// §96 (P1-6): the server PUT is debounced (~1 s, trailing)
// and skipped when the payload is unchanged — every message
// used to upload the whole thread immediately. One timer per
// thread: a save in thread B must not cancel thread A's
// pending PUT, and the thread id is captured at schedule
// time — a PUT that fires after a thread switch used to read
// the CURRENT chatId and upload the old thread's payload to
// the new thread's URL, re-badging it with the old thread's
// title (check 300b caught it live in the harness).
let _syncTimers = new Map(), _lastSyncPayloadById = new Map();
// §98 (F-31, coordinator): monotonic per-session version counter
// for the server CAS guard. Bumped per PUT, starting at 1. The
// server echoes the accepted version; a kept_server response
// carries the server version — adopt it and let the next pull
// replace the stale local copy, never re-upload over it.
// Stage C (item 5c): the counter used to live ONLY in memory,
// so the first PUT after any reload restarted at 1 and was
// spuriously rejected by the version guard (kept_server). It
// is persisted alongside the threads (one small key per user)
// and restored at boot, so a reload resumes the count.
let _chatVersions = new Map();
function chatVersionsKey() { return "documind-chat-versions:" + chatUserId(); }
function saveChatVersions() {
  try {
    const obj = {};
    let n = 0;
    for (const [id, v] of _chatVersions) { if (n >= 200) break; obj[id] = v; n++; }
    localStorage.setItem(chatVersionsKey(), JSON.stringify(obj));
  } catch (e) {}
}
try {
  const _rawVersions = localStorage.getItem(chatVersionsKey());
  if (_rawVersions) {
    const _obj = JSON.parse(_rawVersions);
    if (_obj && typeof _obj === "object") for (const k in _obj) if (typeof _obj[k] === "number" && _obj[k] >= 1) _chatVersions.set(k, _obj[k]);
  }
} catch (e) {}
function nextChatVersion(id) { const v = (_chatVersions.get(id) || 0) + 1; _chatVersions.set(id, v); saveChatVersions(); return v; }
function noteChatVersion(id, v) { if (typeof v === "number" && v >= 1) { _chatVersions.set(id, v); saveChatVersions(); } }
function syncChatToServer() {
  if (!isSignedIn() || !chatId) return;
  const data = loadStoredChats();
  const rec = data.chats.find((c) => c.id === chatId);
  if (!rec) return;
  const fields = { title: rec.title || "", messages: rec.msgs || [], notebook_id: rec.notebook_id || null, mode: rec.mode || "free", scope: rec.scope || null };
  const payload = JSON.stringify(fields);
  if (payload === _lastSyncPayloadById.get(chatId)) return;
  // Fix round (edit-resend): the server's newer-wins guard
  // (§96 _is_stale_upsert) treats a strictly shorter array
  // with NO timestamp as stale and keeps its copy — an edit
  // that deletes a reply then PUTs [edited question] was
  // ALWAYS rejected, so the delete never reached the server
  // and a later pull/reopen resurrected the old reply under
  // the new answer. Send this save's timestamp with the PUT:
  // a shorter array WITH a newer timestamp is a legitimate
  // trim and is accepted. The stamp rides in the fired body
  // only, never in the dedup payload (it changes on every
  // save and would defeat the skip-when-unchanged check).
  const updatedAt = new Date(rec.updated || Date.now()).toISOString();
  const syncId = chatId;
  const prev = _syncTimers.get(syncId);
  if (prev) clearTimeout(prev);
  _syncTimers.set(syncId, setTimeout(() => {
    _syncTimers.delete(syncId);
    _lastSyncPayloadById.set(syncId, payload);
    api("/chat/sessions/" + encodeURIComponent(syncId), {
      method: "PUT", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(Object.assign({}, fields, { updated_at: updatedAt, version: nextChatVersion(syncId) }))
    }).then((res) => {
      if (res && typeof res.version === "number") noteChatVersion(syncId, res.version);
      // §98 (F-31): kept_server means the server kept its newer
      // copy — adopt its version and re-pull instead of marking
      // the stale local copy synced.
      if (res && res.kept_server) { pullChatsFromServer(); return; }
      const d2 = loadStoredChats();
      const r2 = d2.chats.find((c) => c.id === syncId);
      if (r2) { r2.synced = true; storeChatThread(d2, syncId); }
    }).catch(() => {});
  }, 1000));
}
async function pullChatsFromServer() {
  if (!isSignedIn()) return;
  // §88 (item 4): the thread the user is on may change while
  // this awaits the server — only reopen a thread when the
  // epoch is unchanged, or a late pull would yank the user
  // back into the thread they just left via New Chat.
  const epoch = chatEpoch;
  let server;
  // §98 (F-30): pass limit/offset explicitly — the server
  // paginates (limit 100, max 200) and returns `total` when
  // limit is passed, so the sidebar can offer Load more.
  // Perf §3.1c/§3.9a: the startup list is metadata-only
  // (id/title/updated_at/mode) — full message bodies are
  // fetched lazily when a thread opens (ensureThreadMsgs).
  // The merge below keeps a local copy's messages when they
  // are at least as new as the server row; otherwise the
  // record is metaOnly (msgs: []) until opened.
  try { server = await api("/chat/sessions/meta?limit=" + CHATS_MAX + "&offset=0"); }
  catch (e) { return; }
  const serverSessions = (server && Array.isArray(server.sessions)) ? server.sessions : [];
  if (server && typeof server.total === "number") _chatsTotal = server.total;
  _chatsServerLoaded = serverSessions.length;
  const local = loadStoredChats();
  const byId = new Map(serverSessions.map((s) => [s.session_id, s]));
  const failedUploads = [];
  // §96 (P2-17): the unsynced uploads run in parallel — the
  // sequential loop was one round-trip per chat. Each task
  // still re-checks (deleted? still there? fresh copy?) right
  // before ITS OWN put, and results are applied in local
  // order afterwards, so the merge is byte-identical to the
  // sequential version.
  const uploadTasks = local.chats
    .filter((c) => !byId.has(c.id) && !c.synced)
    .map(async (c) => {
      if (isChatDeleted(c.id)) return null;
      const stillThere = (loadStoredChats().chats || []).find((x) => x.id === c.id);
      if (!stillThere) return null;
      const freshUp = stillThere;
      try {
        const res = await api("/chat/sessions/" + encodeURIComponent(c.id), {
          method: "PUT", headers: { "Content-Type": "application/json" },
          // Fix round (edit-resend): carry this copy's
          // timestamp, so a legitimate trim (a deleted reply)
          // is not rejected by the server's shorter-array
          // guard (§96 _is_stale_upsert).
          body: JSON.stringify({ title: freshUp.title || "", messages: freshUp.msgs || [], notebook_id: freshUp.notebook_id || null, mode: freshUp.mode || "free", scope: freshUp.scope || null, updated_at: new Date(freshUp.updated || Date.now()).toISOString(), version: nextChatVersion(c.id) })
        });
        if (res && typeof res.version === "number") noteChatVersion(c.id, res.version);
        return { ok: true, c, freshUp };
      } catch (e) { return { ok: false, c, freshUp }; }
    });
  for (const r of await Promise.all(uploadTasks)) {
    if (!r) continue;
    if (r.ok) byId.set(r.c.id, { session_id: r.c.id, title: r.freshUp.title || "", messages: r.freshUp.msgs || [], updated_at: r.freshUp.updated || 0, notebook_id: r.freshUp.notebook_id || null });
    else failedUploads.push(r.freshUp);
  }
  const merged = [...byId.values()].map((s) => {
    const serverUpdated = typeof s.updated_at === "number" ? s.updated_at : (Date.parse(s.updated_at) || 0);
    // The meta row carries no messages: keep the local copy's
    // when it is at least as new as the server row (it is the
    // only copy of those messages this device has); otherwise
    // the record is metaOnly and its bodies load on open. The
    // fresh-local merge below still applies betterCopy, so an
    // answered local copy always beats a meta-only row.
    const localCopy = local.chats.find((c) => c.id === s.session_id);
    const localUpdated = localCopy ? (localCopy.updated || 0) : 0;
    const keepLocal = !!localCopy && Array.isArray(localCopy.msgs) && localCopy.msgs.length > 0 && localUpdated >= serverUpdated;
    return {
      id: s.session_id, title: s.title || "", session: null,
      updated: serverUpdated,
      msgs: keepLocal ? dedupeChatMsgs(localCopy.msgs) : [],
      metaOnly: !keepLocal,
      notebook_id: s.notebook_id || null,
      mode: s.mode || (s.notebook_id ? "documents" : "free"),
      scope: s.scope || (s.notebook_id ? { type: "notebook", notebookId: s.notebook_id } : { type: "library", notebookId: null }),
      synced: true
    };
  });
  merged.push(...failedUploads);
  // §89 defect 2: the pull's snapshot predates anything saved
  // while it was in flight — a resumed reply that landed
  // after the GET (or during the upload loop) was wiped by
  // the wholesale storeChats below, and reopening the thread
  // then showed only the user's message. Re-read local
  // storage fresh and let the NEWER copy win per thread
  // (last-writer-wins): a fresh local thread missing from
  // the merge is kept, and one newer than the server copy
  // replaces it. A newer server copy still wins.
  const freshLocal = loadStoredChats();
  for (const c of (freshLocal.chats || [])) {
    const freshUpdated = c.updated || c.updated_at || 0;
    const mi = merged.findIndex((m) => m.id === c.id);
    if (mi < 0) { merged.push(Object.assign({}, c, { updated: freshUpdated })); continue; }
    // §91 (problem 4 + merge/collapse): a server copy can
    // carry a NEWER timestamp with FEWER messages — a stale
    // PUT that landed after the reply's PUT (live: the listed
    // audio-overview chat showed a DIFFERENT, older script
    // than the one received; live again: an answered RAG chat
    // vanished after two empty Search attempts). The better
    // copy wins (answered > newer > longer, §98 F-31) — an
    // empty newer local copy never wipes an answered server
    // one, and a longer-but-older copy never beats a newer
    // answered one.
    if (betterCopy(c, merged[mi])) {
      // Perf §3.1c: the merged record may be a meta-only row
      // whose server copy is NEWER than this local copy — the
      // meta row carries no bodies, so betterCopy cannot see
      // the server's messages and the older local copy must
      // not clear metaOnly, or the server's newer messages
      // would never load (ensureThreadMsgs only runs for
      // metaOnly records). Keep the local messages as the
      // offline fallback and the server timestamp, and let
      // the open-time load re-apply betterCopy with the full
      // copies. A local copy NEWER than the server row still
      // replaces it outright (the mid-pull reply case).
      const srvNewerMeta = merged[mi].metaOnly && (merged[mi].updated || 0) > freshUpdated;
      merged[mi] = Object.assign({}, c, { updated: freshUpdated });
      // Keep the LOCAL (older) timestamp here, not the server's:
      // ensureThreadMsgs re-applies betterCopy on open, and an
      // equal timestamp would tie-break on length and let the
      // older local copy win over the server's newer messages.
      if (srvNewerMeta) merged[mi].metaOnly = true;
    }
  }
  // §91 (1a/1d): a chat deleted while this pull was in flight
  // is absent from freshLocal but still present in the GET
  // snapshot (byId) — drop every tombstoned id from the
  // merge, or the delete is silently undone locally. The
  // tombstones are re-read here (not at pull start), so a
  // delete that happened mid-pull is honoured.
  const tombNow = loadDeletedChats();
  for (let i = merged.length - 1; i >= 0; i--) {
    if (merged[i] && Object.prototype.hasOwnProperty.call(tombNow, merged[i].id)) merged.splice(i, 1);
  }
  // §89 defect 3: the merge mixes server rows, failed
  // uploads and fresh local copies — one record per id,
  // whatever the inputs carried (a local copy of an id twice,
  // or a failed upload of an id the server already holds,
  // must never render as two history rows).
  const mergedById = new Map();
  for (const m of merged) {
    if (!m || !m.id) continue;
    const prev = mergedById.get(m.id);
    // §91 (merge/collapse): same id twice in the merge — the
    // better copy wins (answered > newer > longer, §98 F-31).
    if (!prev || betterCopy(m, prev)) mergedById.set(m.id, m);
  }
  merged.length = 0;
  merged.push(...mergedById.values());
  merged.sort((a, b) => b.updated - a.updated);
  const activeId = merged.some((c) => c.id === chatId) ? chatId : (merged[0] ? merged[0].id : null);
  // §98 (F-30): no slice — the merged list is stored whole.
  // Older local copies are never dropped to fit a page; the
  // sidebar pages the VIEW, not the store.
  storeChats({ activeId, chats: merged });
  renderRecentChats();
  if (epoch !== chatEpoch) return;
  // §91 (problem 4): the pull used to auto-open the newest
  // server chat whenever the open thread was not in the
  // merge — including the FRESH thread restoreChats() had
  // just created (greeting only, never stored). The user
  // typed their first message into what looked like a new
  // chat, and it landed in the old thread instead — no new
  // history entry ever appeared (live: the first free chat
  // after a page load never listed). A fresh, unstored,
  // greeting-only thread is kept as-is; only a stored thread
  // (or an empty one with nothing to lose) is switched.
  const openRec = loadStoredChats().chats.find((c) => c.id === chatId);
  const freshThread = !openRec && !chatMsgs.some((m) => m.who === "user");
  if (activeId !== chatId && !freshThread) {
    chatId = null; chatMsgs = [];
    if (activeId) openChat(activeId);
    else startNewChat();
  }
}
