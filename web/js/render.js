// web/js/render.js — Phase 3 split of web/index.html (old lines 9501-10426).
// Classic script, defer, load order = file order (see web/index.html).
"use strict";
// Decision 80: export + share. Downloads use the raw response
// (api() parses JSON); the filename comes from
// Content-Disposition when the server sends one.
async function downloadBlob(res, fallbackName) {
  if (!res.ok) throw new Error("Export failed (" + res.status + ")");
  const blob = await res.blob();
  const disp = res.headers.get("Content-Disposition") || "";
  const m = disp.match(/filename="([^"]+)"/) || disp.match(/filename=([^;]+)/);
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = (m && m[1]) ? m[1] : fallbackName;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}
async function downloadNotebookExport(format) {
  if (!currentNotebook || notebookDocs.length === 0) return;
  try {
    const res = await fetchWithAuth("/notebooks/" + encodeURIComponent(currentNotebook) + "/export?format=" + format);
    await downloadBlob(res, "notebook." + format);
  } catch (e) {
    addNotebookMsg("bot", t("tut_error") + (e.message || String(e)));
  }
}
async function downloadFlashcardsApkg(notebookId) {
  // Live fix (0f85ac9 verification): the Anki button
  // downloaded nothing and said nothing. The notebook is
  // resolved from the deck that was clicked, else the open
  // notebook, else the scoped notebook of the unified chat —
  // and every outcome is REPORTED as a chat message: a
  // download, a clear error, or "nothing to export". Never a
  // silent return. (The export endpoint itself is the backend
  // worker's; this side only wires to it and reports.)
  const nbId = notebookId || currentNotebook || (currentScope && currentScope.notebookId) || null;
  if (!nbId) { addChatMsg("bot", t("fc_export_none")); return; }
  try {
    const res = await fetchWithAuth("/notebooks/" + encodeURIComponent(nbId) + "/flashcards/export.apkg");
    await downloadBlob(res, "flashcards.apkg");
    addChatMsg("bot", t("fc_exported"));
  } catch (e) {
    addChatMsg("bot", t("tut_error") + (e.message || String(e)));
  }
}

function startNewChat(opts) {
  // §88 (item 4): a new chat is a clean break — the notebook
  // view closes, and the composer is emptied, so the next send
  // can never land in the previous thread. The scope resets to
  // the whole library ONLY when leaving a notebook thread/view:
  // a scope the user explicitly picked in the main chat (the
  // scope picker) survives New Chat — check 122 pins that a
  // picked notebook scope still sends its context after New
  // Chat. The epoch bump also stops a stale
  // pullChatsFromServer from reopening the old thread after
  // the switch. An in-flight reply to the old thread is NOT
  // cancelled: it is delivered to that thread's stored record
  // (addChatMsg, item 5).
  chatEpoch++;
  saveCurrentChat();
  const wasNotebookThread = !!currentNotebook || (chatId && chatId.indexOf("nb:") === 0);
  closeNotebookView();
  if (wasNotebookThread) currentScope = { type: "library", notebookId: null };
  if (recentSelecting) setRecentSelecting(false);
  chatId = "chat-" + Math.random().toString(16).slice(2, 10) + Date.now().toString(36);
  chatMsgs = [];
  chatTutorSession = newSessionId();
  if (opts && opts.mode) currentMode = opts.mode;
  syncTutorSession();
  addChatMsg("bot", "", { greeting: true });
  renderRecentChats();
  applyModeUI();
  refreshTutorActions();
  $("chat-input").value = "";
  fitChatInput();
  clearChatFile();
  refreshSendButton();
  $("chat-input").focus();
}
function resetChatForUser() {
  chatEpoch++;
  const wasNotebookThread = !!currentNotebook || (chatId && chatId.indexOf("nb:") === 0);
  closeNotebookView();
  if (wasNotebookThread) currentScope = { type: "library", notebookId: null };
  if (recentSelecting) setRecentSelecting(false);
  chatId = "chat-" + Math.random().toString(16).slice(2, 10) + Date.now().toString(36);
  chatMsgs = [];
  chatTutorSession = newSessionId();
  syncTutorSession();
  addChatMsg("bot", "", { greeting: true });
  renderRecentChats();
  applyModeUI();
  refreshTutorActions();
  $("chat-input").value = "";
  fitChatInput();
  clearChatFile();
  refreshSendButton();
}
function restoreChats() {
  const data = loadStoredChats();
  const rec = data.chats.find((c) => c.id === data.activeId);
  if (rec && rec.msgs && rec.msgs.length) { openChat(rec.id); }
  else {
    chatId = "chat-" + Math.random().toString(16).slice(2, 10) + Date.now().toString(36);
    chatTutorSession = newSessionId();
    syncTutorSession();
    addChatMsg("bot", "", { greeting: true });
    renderRecentChats();
    applyModeUI();
  }
  // §88 (item 5): a send that was in flight when the page
  // reloaded is recovered here (or left an interrupted notice
  // when it cannot safely resume).
  resumePendingSend();
}

$("chat-new-btn").addEventListener("click", () => { startNewChat(); });

const CHAT_MAX_UPLOAD_BYTES = 4.5 * 1024 * 1024;
const CHAT_IMG_EXTS = [".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"];
const CHAT_DOC_EXTS = [".pdf", ".txt"];
// Stage C (item 5d): source-code files are plain text too —
// the server already allows them (problem1_rag/pdf_loader.py
// CODE_EXTENSIONS) and the picker's accept list already lets
// the user pick them, but the client gate below rejected
// them. Phase 1: this set is GENERATED from the server's
// CODE_EXTENSIONS (src/tools/gen_code_extensions.py) — never
// edit it by hand; the server is the upload gate and the code
// filter, this is only the picker gate.
// BEGIN GENERATED CODE_EXTENSIONS (src/tools/gen_code_extensions.py)
const CHAT_CODE_EXTS = [
  ".c",
  ".cc",
  ".cpp",
  ".cs",
  ".css",
  ".cxx",
  ".go",
  ".h",
  ".hpp",
  ".html",
  ".java",
  ".js",
  ".json",
  ".jsx",
  ".kt",
  ".kts",
  ".php",
  ".py",
  ".rb",
  ".rs",
  ".scala",
  ".scss",
  ".sh",
  ".sql",
  ".swift",
  ".toml",
  ".ts",
  ".tsx",
  ".yaml",
  ".yml",
];
// END GENERATED CODE_EXTENSIONS
const CHAT_AUDIO_EXTS = [".wav", ".mp3", ".m4a"];
const fileExt = (name) => { const i = (name || "").lastIndexOf("."); return i < 0 ? "" : name.slice(i).toLowerCase(); };
const isImageFile = (f) => CHAT_IMG_EXTS.includes(fileExt(f.name));
const isDocFile = (f) => CHAT_DOC_EXTS.includes(fileExt(f.name));
const isCodeFile = (f) => CHAT_CODE_EXTS.includes(fileExt(f.name));
const isAudioFile = (f) => CHAT_AUDIO_EXTS.includes(fileExt(f.name));
const isSimplifyAsk = (text) =>
  /(^|[\s"'«»(])(بسّط|بسط|simplify)(?=$|[\s"'»\)\.,!?])/i.test(text || "") || /سهّل/.test(text || "");

function chatSourceLabel(source) {
  return { rag: t("chat_src_rag"), tutor: t("chat_src_tutor"), free: t("chat_src_free"), simplify: t("chat_src_simplify"),
    transcript: t("chat_src_transcript"), web: t("chat_src_web"), libraries: t("lib_pill") }[source] || "";
}
function domainOf(link) {
  try { return new URL(link).hostname.replace(/^www\./, ""); }
  catch (e) { return ""; }
}
// §96 (P1-5/P2-11/P2-13): ONE shared message renderer for the
// main log and the notebook log (badge + grounding + citations
// + sources + kind + audio), plus append-only rendering.
// renderChatLog()/renderNotebookLog() still do a full rebuild
// (open thread / language switch / mode switch); addChatMsg()
// appends only the new node instead. Scroll-to-bottom happens
// only when the user was already near the bottom.
// §97 (3c): #chat-log / #notebook-log are NOT scroll
// containers — .chat has no overflow and no fixed height, so
// the PAGE (window) scrolls. log.scrollTop was a no-op, which
// is why a reply at the bottom never appeared until a manual
// scroll (Group C, verified twice) while a scrolled-up log
// trivially "stayed put". Measure and scroll the element
// that actually scrolls: the nearest scrollable ancestor,
// else the document scrolling element. The log itself wins
// when it ever becomes scrollable, so this stays correct if
// the layout changes.
function logScrollEl(log) {
  let el = log;
  while (el) {
    try {
      const cs = getComputedStyle(el);
      if ((cs.overflowY === "auto" || cs.overflowY === "scroll") && el.scrollHeight > el.clientHeight) return el;
    } catch (e) { /* fall through to the document scroller */ }
    el = el.parentElement;
  }
  return (typeof document !== "undefined" && (document.scrollingElement || document.documentElement)) || log;
}
function logNearBottom(log) {
  try {
    const el = logScrollEl(log);
    return el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  } catch (e) { return true; }
}
function scrollLogToBottom(log) {
  try {
    const el = logScrollEl(log);
    el.scrollTop = el.scrollHeight;
  } catch (e) {}
}
// §97 (item 6): floating scroll-to-bottom button (↓), one per
// log. A button shows only when its view is the active tool
// (and, for the notebook, its Chat panel is open) AND its
// log is scrolled up — the SAME near-bottom predicate as
// the §96 scroll gating, so the button and the follow rule
// never disagree. The button is the manual way back down:
// clicking it scrolls to the very bottom, which puts the
// log near the bottom again, so the next message follows
// automatically — no extra state, and it never fights the
// gating. No unread-count badge: plain ↓ only.
function refreshScrollBottomBtns() {
  const pairs = [
    ["chat-scroll-bottom-btn", "chat-log", "tool-chat", null],
    ["nb-scroll-bottom-btn", "notebook-log", "tool-notebook", "nb-panel-chat"],
  ];
  pairs.forEach((p) => {
    const btn = $(p[0]);
    if (!btn) return;
    const tool = $(p[2]);
    const log = $(p[1]);
    const panel = p[3] ? $(p[3]) : null;
    const active = !!tool && tool.classList.contains("active") && (!panel || !panel.hidden);
    btn.hidden = !active || !log || logNearBottom(log);
  });
}
const _chatScrollBtn = $("chat-scroll-bottom-btn");
if (_chatScrollBtn) _chatScrollBtn.addEventListener("click", () => { scrollLogToBottom($("chat-log")); refreshScrollBottomBtns(); });
const _nbScrollBtn = $("nb-scroll-bottom-btn");
if (_nbScrollBtn) _nbScrollBtn.addEventListener("click", () => { scrollLogToBottom($("notebook-log")); refreshScrollBottomBtns(); });
// The page is the scroller (§97 3c), so the window scroll
// event is the signal — plus a refresh after every log
// render/append, since new content changes the distance
// from the bottom too.
window.addEventListener("scroll", refreshScrollBottomBtns, { passive: true });
function docDisplayName(docId) {
  const docs = (_lastDocs && Array.isArray(_lastDocs.documents)) ? _lastDocs.documents : [];
  const row = docs.find((d) => d && d.doc_id === docId);
  return (row && (row.name || row.doc_id)) || docId || "";
}
// §96 (P1-7): citations render as document names + chunk
// numbers, never raw chunk_id/doc_id tokens.
function formatCitation(c) {
  const docId = (c && c.doc_id) || "";
  const name = docDisplayName(docId) || docId;
  const m = String((c && c.chunk_id) || "").match(/#c(\d+)$/);
  return m ? name + " · chunk " + (parseInt(m[1], 10) + 1) : name;
}
// §96 (P1-3): research sources keep their library-vs-web
// distinction instead of flattening to one plain list.
function researchSourceKind(s) {
  if (!s || typeof s !== "object") return "web";
  if (s.kind === "library" || s.origin === "library" || s.source === "library" || s.doc_id) return "library";
  if (typeof s.url === "string" && s.url.indexOf("doc:") === 0) return "library";
  return "web";
}
function normalizeResearchSources(list) {
  return (Array.isArray(list) ? list : []).map((s) => {
    if (typeof s === "string") return { title: s, link: s, kind: "web" };
    return Object.assign({}, s, { kind: researchSourceKind(s) });
  });
}
function researchSourceOf(sources) {
  return (sources || []).some((s) => (s && s.kind) === "library") ? "rag" : "web";
}
// §108 (message actions): per-message buttons — retry/edit on
// user bubbles; copy/regenerate/like/dislike/read-aloud/share
// on bot replies. The bar is built from the message RECORD, so
// a re-render (or reload) restores it with its state (votes).
// The record object IS the chatMsgs entry, so indexOf(m) finds
// the message and its neighbours in the open thread.
function plainTextFromMarkdown(text) {
  let s = String(text == null ? "" : text);
  // Fenced code: keep the code, drop the fences.
  s = s.replace(/```[\s\S]*?```/g, (block) => block.replace(/```[^\n]*\n?/g, ""));
  s = s.replace(/`([^`]*)`/g, "$1");
  s = s.replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1");
  s = s.replace(/\[([^\]]*)\]\([^)]*\)/g, "$1");
  s = s.replace(/^#{1,6}\s+/gm, "");
  s = s.replace(/\*\*([^*]+)\*\*/g, "$1").replace(/__([^_]+)__/g, "$1");
  s = s.replace(/(^|\s)\*([^*\n]+)\*/g, "$1$2").replace(/(^|\s)_([^_\n]+)_/g, "$1$2");
  s = s.replace(/\n{3,}/g, "\n\n");
  return s.trim();
}
// Copy a reply's readable text. Mirrors copyCodeText (same
// clipboard + fallback path) and sets the same harness hook
// with the copied string. The button shows a brief check-icon
// state (SVG, same stroke language as the action icons).
function copyMessageText(btn, text) {
  window.__lastCopiedText = text;
  const done = () => {
    if (!btn || !btn.isConnected) return;
    btn.innerHTML = MSG_ICONS.check;
    btn.classList.add("copied");
    btn.setAttribute("aria-label", t("msg_copied"));
    btn.title = t("msg_copied");
    setTimeout(() => {
      if (!btn.isConnected) return;
      btn.innerHTML = MSG_ICONS[btn.dataset.icon] || "";
      btn.classList.remove("copied");
      btn.setAttribute("aria-label", btn.dataset.label || "");
      btn.title = btn.dataset.label || "";
    }, 1500);
  };
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done, () => fallbackCopy(text, done));
      return;
    }
  } catch (e) {}
  fallbackCopy(text, done);
}
// Message action icons — polished inline SVG in the app's own
// design language (thin outline stroke, uniform width, muted
// color via currentColor), same stroke treatment as the chevron
// SVG in the libraries bar. No text/emoji glyphs anywhere in
// the action rows: the buttons carry an <svg> only, so they
// render identically in both languages and at any font size.
const MSG_ICON_ATTRS = 'width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"';
const MSG_ICONS = {
  copy: '<svg ' + MSG_ICON_ATTRS + '><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>',
  regenerate: '<svg ' + MSG_ICON_ATTRS + '><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>',
  retry: '<svg ' + MSG_ICON_ATTRS + '><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>',
  edit: '<svg ' + MSG_ICON_ATTRS + '><path d="M17 3a2.828 2.828 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5L17 3z"/></svg>',
  like: '<svg ' + MSG_ICON_ATTRS + '><path d="M14 9V5a3 3 0 0 0-3-3l-4 9v11h11.28a2 2 0 0 0 2-1.7l1.38-9a2 2 0 0 0-2-2.3z"/><path d="M7 22H4a2 2 0 0 1-2-2v-7a2 2 0 0 1 2-2h3"/></svg>',
  dislike: '<svg ' + MSG_ICON_ATTRS + '><path d="M10 15v4a3 3 0 0 0 3 3l4-9V2H6.72a2 2 0 0 0-2 1.7l-1.38 9a2 2 0 0 0 2 2.3z"/><path d="M17 2h3a2 2 0 0 1 2 2v7a2 2 0 0 1-2 2h-3"/></svg>',
  "read-aloud": '<svg ' + MSG_ICON_ATTRS + '><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14M15.54 8.46a5 5 0 0 1 0 7.07"/></svg>',
  check: '<svg ' + MSG_ICON_ATTRS + '><polyline points="20 6 9 17 4 12"/></svg>'
};
function buildMessageActions(m, div, displayText) {
  const bar = document.createElement("div");
  bar.className = "msg-actions";
  const mk = (action, iconName, label) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "msg-action";
    b.dataset.action = action;
    b.dataset.icon = iconName;
    b.dataset.label = label;
    b.innerHTML = MSG_ICONS[iconName] || "";
    b.setAttribute("aria-label", label);
    b.title = label;
    return b;
  };
  if (m.who === "user") {
    const retry = mk("retry", "retry", t("msg_retry"));
    retry.addEventListener("click", async () => {
      if (busyThreads.has(chatId)) { addChatMsg("bot", t("msg_resend_busy"), {}); return; }
      const i = chatMsgs.indexOf(m);
      if (i < 0) return;
      // Delete the following bot reply, if one exists, then
      // re-run the same text through the normal send path —
      // no second user bubble (routeText never adds one).
      // A failed resend must never fail silently: the deleted
      // reply is kept so it can be restored, and the user gets
      // an honest error instead of a vanished answer.
      let deleted = null;
      if (chatMsgs[i + 1] && chatMsgs[i + 1].who === "bot") deleted = chatMsgs.splice(i + 1, 1)[0];
      saveCurrentChat();
      renderChatLog();
      const ok = await resendChatMessage(m.text || "", { mode: m.chat_mode || m.mode || currentMode });
      if (!ok) {
        if (deleted) { chatMsgs.splice(i + 1, 0, deleted); saveCurrentChat(); renderChatLog(); }
        addChatMsg("bot", t("msg_resend_busy"), {});
      }
    });
    const edit = mk("edit", "edit", t("msg_edit"));
    edit.addEventListener("click", () => {
      if (busyThreads.has(chatId)) return;
      const ta = document.createElement("textarea");
      ta.className = "msg-edit-input";
      ta.value = m.text || "";
      ta.rows = 2;
      ta.setAttribute("aria-label", t("msg_edit_ph"));
      const row = document.createElement("div");
      row.className = "msg-edit-row";
      const save = document.createElement("button");
      save.type = "button"; save.className = "secondary"; save.dataset.edit = "save";
      save.textContent = t("msg_save");
      const cancel = document.createElement("button");
      cancel.type = "button"; cancel.className = "secondary"; cancel.dataset.edit = "cancel";
      cancel.textContent = t("msg_cancel");
      row.appendChild(save); row.appendChild(cancel);
      // The editor replaces the whole bubble; cancel restores
      // via a full re-render (the record is unchanged).
      div.innerHTML = "";
      div.appendChild(ta); div.appendChild(row);
      ta.focus(); ta.setSelectionRange(ta.value.length, ta.value.length);
      const autogrow = () => { ta.style.height = "auto"; ta.style.height = Math.min(ta.scrollHeight, 150) + "px"; };
      ta.addEventListener("input", autogrow); autogrow();
      cancel.addEventListener("click", () => { renderChatLog(); });
      save.addEventListener("click", async () => {
        const next = ta.value.trim();
        if (!next || next === (m.text || "")) { renderChatLog(); return; }
        // A send may have started while the editor was open
        // (the composer stays live) — never delete the old
        // reply into a busy thread; say so honestly instead.
        if (busyThreads.has(chatId)) { renderChatLog(); addChatMsg("bot", t("msg_resend_busy"), {}); return; }
        const i = chatMsgs.indexOf(m);
        if (i < 0) { renderChatLog(); return; }
        const oldText = m.text;
        m.text = next;
        let deleted = null;
        if (chatMsgs[i + 1] && chatMsgs[i + 1].who === "bot") deleted = chatMsgs.splice(i + 1, 1)[0];
        saveCurrentChat();
        renderChatLog();
        const ok = await resendChatMessage(next, { mode: m.chat_mode || m.mode || currentMode });
        if (!ok) {
          // Defense in depth: a failed resend restores the
          // deleted reply AND the original question, and says
          // so — never a duplicated or vanished answer.
          m.text = oldText;
          if (deleted) chatMsgs.splice(i + 1, 0, deleted);
          saveCurrentChat();
          renderChatLog();
          addChatMsg("bot", t("msg_resend_busy"), {});
        }
      });
    });
    bar.appendChild(retry);
    bar.appendChild(edit);
    return bar;
  }
  // Bot reply: copy / regenerate / like / dislike / read aloud.
  // Regenerate only exists when a user message precedes this
  // reply (a greeting has none to re-run). Share was removed
  // in the follow-up round (user request) — no share button.
  // Stage F9: the interrupted notice carries a TEXT retry
  // button (not just the icon-only regenerate): it re-sends
  // the user message the notice follows, with the same
  // delete-and-restore defence as regenerate, and the bar is
  // forced visible ("always") so the button is seen without
  // hovering.
  const idx = chatMsgs.indexOf(m);
  let prevUser = null;
  for (let i = idx - 1; i >= 0; i--) { if (chatMsgs[i].who === "user") { prevUser = chatMsgs[i]; break; } }
  const resendPrevUser = async () => {
    if (busyThreads.has(chatId)) { addChatMsg("bot", t("msg_resend_busy"), {}); return; }
    const j = chatMsgs.indexOf(m);
    if (j < 0 || !prevUser) return;
    const deleted = chatMsgs.splice(j, 1)[0];
    saveCurrentChat();
    renderChatLog();
    const ok = await resendChatMessage(prevUser.text || "", { mode: prevUser.chat_mode || prevUser.mode || currentMode });
    if (!ok) {
      // Defense in depth: a failed resend restores the
      // deleted reply and says so — never a vanished answer.
      chatMsgs.splice(j, 0, deleted);
      saveCurrentChat();
      renderChatLog();
      addChatMsg("bot", t("msg_resend_busy"), {});
    }
  };
  if (m.interrupted && prevUser) {
    const retryBtn = document.createElement("button");
    retryBtn.type = "button";
    retryBtn.className = "msg-retry-text";
    retryBtn.textContent = t("chat_interrupted_retry");
    retryBtn.addEventListener("click", resendPrevUser);
    bar.appendChild(retryBtn);
    bar.classList.add("always");
  }
  const copy = mk("copy", "copy", t("msg_copy"));
  copy.addEventListener("click", () => copyMessageText(copy, plainTextFromMarkdown(displayText || "")));
  let regen = null;
  if (prevUser) {
    regen = mk("regenerate", "regenerate", t("msg_regenerate"));
    regen.addEventListener("click", resendPrevUser);
  }
  const like = mk("like", "like", t("msg_like"));
  const dislike = mk("dislike", "dislike", t("msg_dislike"));
  // Votes live on the stored record (local persistence only —
  // no server endpoint): toggling updates the record + saves
  // it, and paints the state in place — never a re-render, so
  // a streaming reply and the typing indicator are untouched.
  const paintVote = () => {
    like.classList.toggle("active", m.vote === "like");
    dislike.classList.toggle("active", m.vote === "dislike");
    // Stage F9: an interrupted notice keeps its bar visible
    // for its retry button even with no vote — paintVote
    // must not strip the "always" the notice added.
    bar.classList.toggle("always", !!m.vote || !!m.interrupted);
  };
  like.addEventListener("click", () => { m.vote = m.vote === "like" ? null : "like"; saveCurrentChat(); paintVote(); });
  dislike.addEventListener("click", () => { m.vote = m.vote === "dislike" ? null : "dislike"; saveCurrentChat(); paintVote(); });
  paintVote();
  const read = mk("read-aloud", "read-aloud", t("msg_read_aloud"));
  read.addEventListener("click", () => speakReply(displayText || "", m.lang));
  bar.appendChild(copy);
  if (regen) bar.appendChild(regen);
  bar.appendChild(like);
  bar.appendChild(dislike);
  bar.appendChild(read);
  return bar;
}
function buildMessageNode(m, opts) {
  opts = opts || {};
  const div = document.createElement("div");
  div.className = "msg " + m.who + (m.partial ? " partial" : "");
  const text = (opts.text !== undefined) ? opts.text : (m.text || "");
  div.dir = isArabicText(text) ? "rtl" : "ltr";
  const hasCards = m.who === "bot" && Array.isArray(m.cards) && m.cards.length > 0;
  const parsedCards = !hasCards && m.who === "bot" ? parseFlashcardsText(m.text) : null;
  if (parsedCards) { m.cards = parsedCards; if (!m.kind) m.kind = "flashcards"; }
  const showDeck = hasCards || !!parsedCards;
  let html = showDeck ? "" : (m.who === "bot" ? md(text) : renderUserText(text));
  // §91 (2b + deepthink): the message's OWN mode first
  // (chat_mode, then mode), falling back to the thread's
  // latest mode — never to "free" for a mode-scoped answer.
  const msgMode = ((m.chat_mode || m.mode) || "").trim() || null;
  const effMode = msgMode || latestMsgMode(chatMsgs, currentMode);
  if (m.who === "bot" && m.thinking) {
    const effort = (m.deepthinkEffort || "").trim();
    html += '<details class="thinking"' + (effort ? ' data-effort="' + esc(effort) + '"' : "") + '><summary>' + esc(t("chat_thinking")) + ((effort && DEEPTHINK_EFFORTS.indexOf(effort) !== -1) ? " · " + esc(t("effort_" + effort)) : "") + '</summary><div class="thinking-body">' + esc(m.thinking) + '</div></details>';
  } else if (m.who === "bot" && m.deepthinkNote) {
    // §91 (deepthink): DeepThink was on but no reasoning
    // trace came back — say so honestly instead of showing
    // a plain answer as if it were an Ultra answer.
    html += '<div class="deepthink-note">' + esc(m.deepthinkNote) + '</div>';
  }
  // Stage C (item 5b): a streamed partial that never
  // completed is labelled as partial, never shown as a
  // finished reply.
  if (m.who === "bot" && m.partial) {
    html += '<div class="partial-note">' + esc(t("chat_partial")) + '</div>';
  }
  // §98 (C3): the server may flag an answer as stale
  // (stale_context:true on /qa/ask or /agent/chat) — render a
  // small note near the answer. Absent flag = no note.
  if (m.who === "bot" && m.staleContext) {
    html += '<div class="stale-note">' + esc(t("stale_note")) + '</div>';
  }
  let src = chatSourceLabel(m.source);
  // §91 (2b): a quiz answer used to read "شات حر" — its
  // source was stamped "free" by askAgentChat's ternary.
  // A mode-scoped BOT answer shows its own mode's badge.
  // Bot-only: a user bubble must stay bare text (the badge
  // leaked into it and broke exact-text matching). And the
  // §90 general-knowledge deck keeps its DELIBERATE
  // "Free chat" source — that label is the honest marking,
  // not the meaningless default.
  const isGeneralDeck = m.kind === "flashcards" && m.grounding && m.grounding.grounded === false;
  // §94 (item 7): the mode override fires only when the
  // message carries NO source at all (a mode-scoped answer
  // whose provenance the ternary could not name, e.g. a quiz
  // answer). A message WITH source "free" keeps its Free
  // chat badge — it is a free answer, and re-badging it with
  // the thread's mode would hide that (a free fallback
  // inside a documents thread is stamped with the thread's
  // mode, so without this guard its in-chat badge would read
  // "المستندات" for model knowledge).
  if (m.who === "bot" && !m.source && msgMode && msgMode !== "free" && !isGeneralDeck) src = modeLabel(msgMode);
  const g = m.grounding;
  // §91 (2b): the "⚠ غير موثّق" badge only means something
  // for answers that claim grounding (free / documents, or
  // an explicit §90 ungrounded deck). A quiz answer's
  // grounded:false just means "no RAG retrieval ran" —
  // stamping it "not verified" is the same mis-badge.
  // §100 (guard badge): a prompt-guard refusal is not a model
  // answer — the badge claims "from the model's knowledge",
  // so it never renders on a guard-refused message. The mode
  // badge above still renders (thread's mode, not a claim).
  const showUngrounded = g && g.grounded === false && !m.guardRefused &&
    (effMode === "free" || effMode === "documents" || m.kind === "flashcards" || m.source === "rag");
  if (src || g || (m.citations && m.citations.length) || (m.sources && m.sources.length)) {
    html += '<div class="src-row">';
    if (src) html += badge(src, "blue");
    if (g && g.grounded === true) html += '<span class="g-badge grounded" data-g-kind="grounded" data-g-source="' + esc(g.source || "") + '">' + esc(badgeText("grounded", g.source || "")) + '</span>';
    else if (showUngrounded) html += '<span class="g-badge ungrounded" data-g-kind="ungrounded" data-g-source="">' + esc(badgeText("ungrounded", "")) + '</span>';
    html += '</div>';
  }
  // Stage F11 (sources-only-in-pill): the inline `.cite`
  // line is gone — sources appear ONLY in the pill, never in
  // the normal reply. A message with sources renders the
  // pill from them; a message with citations but no sources
  // (a documents answer, or a legacy stored one) keeps its
  // citations inside the pill, built from formatCitation —
  // when both exist the sources win and the citations are
  // not rendered twice.
  if (m.sources && m.sources.length) {
    const libSrcs = m.sources.filter((s) => researchSourceKind(s) === "library");
    const webSrcs = m.sources.filter((s) => researchSourceKind(s) !== "library");
    const srcItem = (s) => {
      // Stage F10 fix: research sources carry `url`, chat
      // search sources carry `link` — the pill must link
      // either (the old appended-markdown text used to carry
      // the research link; the pill is now the only link).
      const href = (s.link || s.url || "").trim();
      const title = ((s.title || "").trim()) || domainOf(href) || href || (s.doc_id || "");
      return '<li>' + (href ? '<a href="' + esc(href) + '" target="_blank" rel="noopener">' + esc(title) + '</a>' : esc(title)) + '</li>';
    };
    // Stage F10 (sources pill): the sources list is a
    // DeepSeek-style pill — a rounded button under the answer
    // with the count ("المصادر (40)") — tapping it opens the
    // titled-link list. The old plain <details> summary is
    // gone everywhere; the pill changes the container, not
    // the links (title visible, URL as href, exactly as
    // before). Library and web sources keep their groups
    // inside the panel.
    let items = "";
    if (libSrcs.length && webSrcs.length) {
      items += '<div class="src-group"><strong>' + esc(t("research_lib")) + '</strong><ul>' + libSrcs.map(srcItem).join("") + '</ul></div>';
      items += '<div class="src-group"><strong>' + esc(t("research_web")) + '</strong><ul>' + webSrcs.map(srcItem).join("") + '</ul></div>';
    } else {
      items += '<ul>' + m.sources.map(srcItem).join("") + '</ul>';
    }
    html += sourcesPillHtml(items, m.sources.length);
  } else if (m.citations && m.citations.length) {
    const items = '<ul>' + m.citations.map((c) => '<li>' + esc(formatCitation(c)) + '</li>').join("") + '</ul>';
    html += sourcesPillHtml(items, m.citations.length);
  }
  // Stage F10: a stream that failed and fell back is
  // visible — the note says the reply arrived in one go
  // instead of word by word (the answer itself is
  // complete). Set by the caller that did the fallback.
  if (m.who === "bot" && m.streamFallback) {
    html += '<div class="stream-note">' + esc(t("stream_fallback_note")) + '</div>';
  }
  // Phase 7 (libraries): a libraries answer carries its
  // structured payload in m.lib (citations, groups, themes,
  // bibliography, provider state) — rendered as source cards
  // below the answer, never flattened into the plain citation
  // line above (library citations have no doc_id, so
  // formatCitation would render them as empty names).
  if (m.who === "bot" && m.lib) html += libMessageHtml(m.lib, m.text);
  if (m.who === "bot" && m.kind) html += '<div class="nb-kind">' + esc(t("nb_kind_" + m.kind)) + '</div>';
  // §96 (P1-7): m.meta is stored but never rendered — the
  // source badge already says RAG/free; raw tokens like
  // "free-fallback" / "abstention" are not user-facing text.
  div.innerHTML = html;
  if (showDeck) div.appendChild(buildFlashcardDeck(m));
  // §97 (item 11): the new Studio kinds render their
  // structured data (tree / slides / tables+charts) from
  // the message, like the deck above.
  if (m.who === "bot" && m.kind === "mindmap" && m.tree) {
    // Studio round: the graphical node-link map replaces the
    // old collapsible tree; the tree stays only as the fallback
    // when the graph cannot render (empty tree) or the module
    // failed to load.
    const graph = (typeof buildMindmapGraph === "function") ? buildMindmapGraph(m.tree) : null;
    div.appendChild(graph || buildMindmapTree(m.tree));
  }
  if (m.who === "bot" && m.kind === "slides" && Array.isArray(m.slides) && m.slides.length) div.appendChild(buildSlideViewer(m));
  if (m.who === "bot" && m.kind === "datatable" && ((Array.isArray(m.tables) && m.tables.length) || (Array.isArray(m.charts) && m.charts.length))) div.appendChild(buildDatatableView(m));
  // Decision 76: an audio-overview message carries the player
  // (server audio) or a Listen button (browser voice fallback)
  // — the same rendering the notebook log uses.
  // §91 (voice): whenever server audio exists, render a real
  // player LABELLED with the engine/voice that spoke (never
  // a silent browser-voice swap). The fallback button only
  // appears when server audio genuinely failed, with the
  // honest failure note next to it; a voice-mode replay goes
  // through speakReply (server /tts first), not straight to
  // the browser voice.
  if (m.who === "bot" && m.audio) {
    const audio = document.createElement("audio");
    audio.controls = true;
    audio.src = m.audio.url || ("data:" + (m.audio.mime || "audio/mpeg") + ";base64," + (m.audio.base64 || ""));
    // Perf §3.6a: pressing play on this player stops the
    // streamed chained player, so the two never talk over
    // each other.
    audio.addEventListener("play", () => stopStreamAudio());
    div.appendChild(audio);
    const label = document.createElement("span");
    label.className = "audio-label";
    label.textContent = audioVoiceLabel(m.audio);
    div.appendChild(label);
    // §97 (item 3e, reconciliation): when the server says
    // gTTS spoke because Orpheus failed, show the reason
    // under the player — the label already names the actual
    // engine (gtts), the note says why it isn't Orpheus.
    // audio_error stays null on a gTTS-fallback success
    // (§91 contract), so the note comes from voice_note,
    // never from an error field.
    if (m.audio.voiceNote && typeof m.audio.voiceNote === "string" && m.audio.voiceNote.trim()) {
      const vnote = document.createElement("div");
      vnote.className = "audio-note";
      vnote.textContent = m.audio.voiceNote;
      div.appendChild(vnote);
    }
    // Perf §3.6a: the stream cut off after some chunks played
    // — the message says so honestly, next to the player.
    if (m.streamCutoff) {
      const cnote = document.createElement("div");
      cnote.className = "audio-note";
      cnote.textContent = t("audio_stream_cutoff");
      div.appendChild(cnote);
    }
    // Website tiny-voca: the Egyptian voice ALONGSIDE the
    // server player — the script text IS this message's text
    // (runUnifiedAudio / runNotebookAudio post d.script as
    // the message), so no server change is needed. The button
    // stays hidden until the lazy support check passes; the
    // server player is untouched and stays the default. Only
    // Arabic scripts qualify (tiny-voca is Egyptian +
    // code-switched English).
    if (isArabicText(text)) {
      const tvBtn = document.createElement("button");
      tvBtn.type = "button";
      tvBtn.className = "secondary tinyvoca-btn";
      tvBtn.hidden = true;
      tvBtn.textContent = t("audio_listen_tinyvoca");
      const tvLabel = document.createElement("span");
      tvLabel.className = "audio-label tinyvoca-label";
      tvLabel.hidden = true;
      const tvNote = (step) => {
        if (div.querySelector(".tinyvoca-note")) return;
        const note = document.createElement("div");
        note.className = "audio-note tinyvoca-note";
        note.textContent = t("audio_tinyvoca_fallback") + (step ? " (" + step + ")" : "");
        div.appendChild(note);
      };
      tvBtn.addEventListener("click", async () => {
        if (tvBtn.disabled) return;
        tvBtn.disabled = true;
        const r = await playTinyVocaText(text, m.lang, () => {
          tvLabel.textContent = tinyVocaLabel(TINY_VOCA_VOICE);
          tvLabel.hidden = false;
        });
        tvBtn.disabled = false;
        if (!r.ok) {
          // Fall back to the server player in this same
          // message, with the honest note — never silence.
          tvNote(r.step);
          const player = div.querySelector("audio");
          if (player) { try { await player.play(); } catch (e) {} }
        } else if (r.partial) {
          tvNote(r.step);
        }
      });
      div.appendChild(tvBtn);
      div.appendChild(tvLabel);
      tinyVocaAvailable().then((ok) => { if (ok) tvBtn.hidden = false; });
    }
  } else if (m.who === "bot" && Array.isArray(m.audioChunks) && m.audioChunks.length) {
    // Perf §3.6a: a streamed overview whose chunks could not
    // be combined into one blob (WAV) — replay through the
    // chained player instead of a <audio> element. The
    // tiny-voca option is NOT offered here: the script text
    // may be the generic ready-line, not the spoken script.
    const replay = document.createElement("button");
    replay.type = "button";
    replay.className = "secondary";
    replay.textContent = t("audio_stream_replay");
    const rlabel = document.createElement("span");
    rlabel.className = "audio-label";
    rlabel.textContent = audioVoiceLabel(m.audioVoice || null);
    replay.addEventListener("click", () => {
      stopStreamAudio();
      for (const c of m.audioChunks) queueStreamAudioChunk(c);
    });
    div.appendChild(replay);
    div.appendChild(rlabel);
    if (m.streamCutoff) {
      const cnote = document.createElement("div");
      cnote.className = "audio-note";
      cnote.textContent = t("audio_stream_cutoff");
      div.appendChild(cnote);
    }
  } else if (m.who === "bot" && m.speak) {
    if (m.audio_failed) {
      const note = document.createElement("div");
      note.className = "audio-note";
      note.textContent = t("audio_server_failed");
      div.appendChild(note);
    }
    const listen = document.createElement("button");
    listen.type = "button";
    listen.className = "secondary";
    if (m.audio_failed || m.kind === "audio") {
      listen.textContent = t("nb_audio_listen");
      // Website tiny-voca: when the Egyptian voice is
      // supported, this Listen offers it instead of the
      // browser voice (the server audio already failed for
      // this message, so the browser voice stays the fallback
      // here — there is no server player to fall back to).
      let useTinyVoca = false;
      listen.addEventListener("click", async () => {
        if (useTinyVoca) {
          const r = await playTinyVocaText(text, m.lang, null);
          if (r.ok) {
            if (r.partial && !div.querySelector(".tinyvoca-note")) {
              const note = document.createElement("div");
              note.className = "audio-note tinyvoca-note";
              note.textContent = t("audio_tinyvoca_fallback") + (r.step ? " (" + r.step + ")" : "");
              div.appendChild(note);
            }
            return;
          }
          if (!div.querySelector(".tinyvoca-note")) {
            const note = document.createElement("div");
            note.className = "audio-note tinyvoca-note";
            note.textContent = t("audio_tinyvoca_fallback") + (r.step ? " (" + r.step + ")" : "");
            div.appendChild(note);
          }
        }
        speakText(text, m.lang);
      });
      if (isArabicText(text)) {
        tinyVocaAvailable().then((ok) => {
          if (ok) { useTinyVoca = true; listen.textContent = t("audio_listen_tinyvoca"); }
        });
      }
    } else {
      listen.textContent = t("audio_listen");
      listen.addEventListener("click", () => speakReply(text, m.lang));
    }
    div.appendChild(listen);
  }
  // §108 (message actions): retry/edit on user bubbles;
  // copy/regenerate/like/dislike/read-aloud/share on bot
  // replies. Built from the message record, so a re-render
  // (or reload) restores them with their state (votes).
  div.appendChild(buildMessageActions(m, div, text));
  return div;
}
let _chatLogRendered = -1;
function renderChatLog() {
  const log = $("chat-log");
  const wasNear = logNearBottom(log);
  log.querySelectorAll(".typing").forEach((n) => n.remove());
  // §89 defect 1: pause a playing overview BEFORE wiping
  // the log — destroying a playing <audio> without pausing
  // it can leave the detached element sounding while the
  // next message's audio plays.
  pauseLogAudio();
  log.innerHTML = "";
  chatMsgs.forEach((m) => {
    const text = m.greeting ? modeGreeting(currentMode) : m.text;
    log.appendChild(buildMessageNode(m, { text }));
  });
  _chatLogRendered = chatMsgs.length;
  // Per-mode empty state: the mode's suggestion chips. Clicking
  // a chip SENDS it — it is a real prompt, not a label.
  if (!chatMsgs.some((m) => m.who === "user")) {
    const chips = document.createElement("div");
    chips.className = "chat-chips";
    modeChips(currentMode).forEach((c) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "chip-btn";
      b.textContent = c;
      b.addEventListener("click", () => {
        $("chat-input").value = c;
        sendChat();
      });
      chips.appendChild(b);
    });
    log.appendChild(chips);
  }
  if (wasNear) scrollLogToBottom(log);
  // §88 (item 5): the send button follows the OPEN thread's
  // busy state — opening a thread with a send in flight shows
  // it disabled, opening any other thread leaves it enabled.
  refreshSendButton();
  refreshScrollBottomBtns();
}
// §96 (P1-5): append only the new message — the log is in
// sync when it already rendered every message except this
// one; anything else (a mutated message, a stale log) falls
// back to the full rebuild. The typing indicator is removed
// first (the reply replaces it), and the suggestion chips go
// away once the first user message exists.
function appendChatMsgNode(msg) {
  const log = $("chat-log");
  if (_chatLogRendered !== chatMsgs.length - 1) { renderChatLog(); return; }
  const wasNear = logNearBottom(log);
  log.querySelectorAll(".typing").forEach((n) => n.remove());
  pauseLogAudio();
  if (msg.who === "user") { const chips = log.querySelector(".chat-chips"); if (chips) chips.remove(); }
  const text = msg.greeting ? modeGreeting(currentMode) : msg.text;
  log.appendChild(buildMessageNode(msg, { text }));
  _chatLogRendered = chatMsgs.length;
  if (wasNear) scrollLogToBottom(log);
  refreshSendButton();
  refreshScrollBottomBtns();
}
function addChatMsg(who, text, opts) {
  opts = opts || {};
  const msg = Object.assign({ who, text, source: null, grounding: null, citations: null, sources: null, meta: null, greeting: false }, opts);
  delete msg.threadId;
  // §88 (item 5): a message for a thread that is no longer
  // open — an in-flight reply whose user switched threads, or
  // a resumed send for another thread — is appended to that
  // thread's stored record, never to the thread now on screen.
  if (opts.threadId && opts.threadId !== chatId) {
    appendStoredMsg(opts.threadId, msg);
    return;
  }
  // §89 defect 3: an identical user message added twice in a
  // row with no bot reply between them (a double invocation
  // slipping past the send guards, or a re-send after a
  // reload) renders once. The §88 backstop's 2 s window and
  // its in-memory marker did not survive a reload, so the
  // check is on the open thread's own messages, not on a
  // timer — a repeat after a bot reply is a genuine re-ask
  // and still renders.
  if (who === "user") {
    const last = chatMsgs[chatMsgs.length - 1];
    if (last && last.who === "user" && last.text === text) return;
  }
  chatMsgs.push(msg);
  appendChatMsgNode(msg);
  // The notebook Chat tab shows the same unified thread.
  if (currentNotebook) appendNotebookMsgNode(msg);
  saveCurrentChat();
}
function appendStoredMsg(threadId, msg) {
  const data = loadStoredChats();
  const rec = data.chats.find((c) => c.id === threadId);
  if (!rec) return;
  if (msg.who === "user") {
    const last = (rec.msgs || [])[(rec.msgs || []).length - 1];
    if (last && last.who === "user" && last.text === msg.text) return;
  }
  rec.msgs = dedupeChatMsgs((rec.msgs || []).concat([msg])).slice(-CHAT_MSGS_MAX);
  rec.title = rec.title || chatTitle(rec.msgs);
  rec.mode = latestMsgMode(rec.msgs, rec.mode, !!rec.notebook_id);
  rec.updated = Date.now();
  // Perf §3.1c: this thread now holds full bodies again.
  rec.metaOnly = false;
  storeChatThread(data, threadId);
  renderRecentChats();
  syncThreadToServer(threadId);
}
function syncThreadToServer(threadId) {
  if (!isSignedIn() || !threadId) return;
  const data = loadStoredChats();
  const rec = data.chats.find((c) => c.id === threadId);
  if (!rec) return;
  api("/chat/sessions/" + encodeURIComponent(threadId), {
    method: "PUT", headers: { "Content-Type": "application/json" },
    // Fix round (edit-resend): carry this copy's timestamp,
    // so a legitimate trim is not rejected by the server's
    // shorter-array guard (§96 _is_stale_upsert).
    body: JSON.stringify({ title: rec.title || "", messages: rec.msgs || [], notebook_id: rec.notebook_id || null, mode: rec.mode || "free", scope: rec.scope || null, updated_at: new Date(rec.updated || Date.now()).toISOString(), version: nextChatVersion(threadId) })
  }).then((res) => { if (res && typeof res.version === "number") noteChatVersion(threadId, res.version); }).catch(() => {});
}
function appendStoredBotMsg(threadId, text, opts) {
  appendStoredMsg(threadId, Object.assign({ who: "bot", text, source: null, grounding: null, citations: null, sources: null, meta: null, greeting: false }, opts || {}));
}
// §108 (double typing): one indicator per send. addChatTyping
// is called by both a send entry point (sendChat, tutor
// actions, dictation) and the routed path (sendLibraries),
// so a libraries turn used to show TWO "Typing..." bubbles.
// A per-thread refcount shares the one already showing:
// each caller gets a handle, the bubble detaches only when
// the last handle is released. Handles close over their own
// record, so a stale handle can never detach a newer bubble,
// and a direct log clear (querySelectorAll(".typing").remove())
// is tolerated — the next add sees el.isConnected false and
// starts a fresh record.
const _chatTypingRecs = new Map(); // thread key -> {el, count, key}
function releaseChatTypingRec(rec) {
  if (!rec || rec.count <= 0) return;
  rec.count--;
  if (rec.count <= 0) {
    if (_chatTypingRecs.get(rec.key) === rec) _chatTypingRecs.delete(rec.key);
    if (rec.el.isConnected) rec.el.remove();
  }
}
// Stage F10 (sources pill, shared): `itemsHtml` is the
// rendered list items (srcItem / citation HTML); `count` is
// the number of sources. The pill button and the hidden
// panel are paired by data-sources-index — the delegated
// click handler in core.js toggles the panel the button
// owns. Returns "" for an empty list. Used by render.js
// (chat sources) and libraries.js (library citations /
// research bibliography), so the pill is identical
// everywhere sources appear.
let _sourcesPillIndex = 0;
function sourcesPillHtml(itemsHtml, count) {
  if (!itemsHtml || !count) return "";
  const idx = _sourcesPillIndex++;
  return '<div class="sources-pill-wrap"><button class="sources-pill" data-sources-index="' + idx + '" type="button" aria-expanded="false">' + esc(t("chat_sources")) + " (" + count + ")</button>" +
    '<div class="sources-list" data-sources-panel="' + idx + '" hidden>' + itemsHtml + '</div></div>';
}
window.sourcesPillHtml = sourcesPillHtml;
