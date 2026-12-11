// web/js/modes.js — Phase 3 split of web/index.html (old lines 5816-6683).
// Classic script, defer, load order = file order (see web/index.html).
"use strict";

// --- Unified modes (7) ------------------------------------------
// One chat screen, 7 modes. The switcher renders from
// GET /agent/modes when the server answers, with this hardcoded
// list as the fallback (same 7 modes, same groups). Mode is a
// property of the MESSAGE, not of the conversation (change 2):
// the slider picks the mode for the NEXT message only; the
// chat record keeps the LATEST mode used in the conversation
// (its history badge shows that mode) and the server session
// mode is the latest mode too. Switching modes NEVER opens,
// creates or resumes another conversation — one chat is one
// history entry no matter how many modes are used inside it.
// The tutor's state is keyed by the conversation's thread id
// (chatTutorSession), which stays the same across mode
// switches, so the tutor resumes in the SAME conversation.
// Search + DeepThink are composable pills in free, documents
// and deep_research only.
// Change 7: "simplify" joins the list (Problem 4 engine as a
// mode, with a per-message simplify_level). "Document
// Questions" was investigated and NOT added: the standalone
// "أسئلة المستندات" was the same feature as Documents mode —
// both ask a question over the whole library
// via POST /qa/ask, with cited answers and an abstention when
// the answer is not in the documents, and neither scopes the
// question to ONE document (the library list has delete
// buttons only, no per-document ask). Documents mode is
// strictly more capable (library + notebook scope picker),
// so a document_questions mode would duplicate it. If the
// server ever registers such a mode, the slider renders it
// from GET /agent/modes automatically — the client never
// hardcodes the server list.
const MODE_FALLBACK = [
  { id: "free", label_ar: "محادثة حرة", label_en: "Free chat", group: "chat", pills: ["deepthink", "search", "documents"],
    placeholder_en: "Type a message…", placeholder_ar: "اكتب رسالة…",
    greeting_en: null, greeting_ar: null,
    chips_en: ["Explain photosynthesis", "What is deep learning?", "Simplify this text for me"],
    chips_ar: ["اشرح لي التمثيل الضوئي", "ما هو التعلم العميق؟", "بسّط لي هذا النص"] },
  { id: "documents", label_ar: "المستندات", label_en: "Documents", group: "search", pills: ["deepthink", "search", "documents"],
    placeholder_en: "Ask about your documents…", placeholder_ar: "اسأل عن مستنداتك…",
    greeting_en: "Ask me anything about your documents.", greeting_ar: "اسألني أي شيء عن مستنداتك.",
    chips_en: ["How many days of annual leave?", "Summarize my documents", "What are the key points?"],
    chips_ar: ["كم يوم إجازة سنوية؟", "لخّص لي مستنداتي", "ما النقاط الأساسية؟"] },
  { id: "tutor", label_ar: "المدرس", label_en: "Tutor", group: "learn", pills: ["deepthink", "documents", "search"],
    placeholder_en: "Ask your tutor…", placeholder_ar: "اسأل المدرّس…",
    greeting_en: null, greeting_ar: null,
    chips_en: ["Explain mitosis", "Quiz me on photosynthesis", "Make a study plan for physics"],
    chips_ar: ["اشرح لي الانقسام", "اختبرني في التمثيل الضوئي", "اعمل لي خطة مذاكرة للفيزياء"] },
  { id: "deep_research", label_ar: "بحث معمّق", label_en: "Deep research", group: "search", pills: ["deepthink", "search", "documents"],
    placeholder_en: "What should I research in depth?", placeholder_ar: "ما الموضوع الذي أبحث فيه بعمق؟",
    greeting_en: "What should I research in depth?", greeting_ar: "ما الموضوع الذي أبحث فيه بعمق؟",
    chips_en: ["Research black holes", "The future of AI in medicine", "Compare YOLO and R-CNN"],
    chips_ar: ["ابحث في الثقوب السوداء", "مستقبل الذكاء الاصطناعي في الطب", "قارن بين YOLO و R-CNN"] },
  { id: "writing", label_ar: "الكتابة", label_en: "Writing", group: "create", pills: ["deepthink", "documents", "search"],
    placeholder_en: "What should we write?", placeholder_ar: "ماذا نكتب؟",
    greeting_en: "What should we write together?", greeting_ar: "ماذا نكتب معاً؟",
    chips_en: ["Help me draft a cover letter", "Write an email about the meeting"],
    chips_ar: ["ساعدني أكتب خطاب تقديم", "اكتب بريداً عن الاجتماع"] },
  // Libraries mode (2026-12-08, his request: "عايز المكتبات
  // يكون وضع منفصل زي المدرس والمحادثة الحرة"): a sixth
  // slider mode. The client routes a libraries turn to the
  // live Shamela / Turath endpoints instead of /agent/chat.
  // The three-way source selector stays hidden here (the
  // libraries bar carries the scope instead — same precedent
  // as Documents mode), and DeepThink shows like in tutor
  // and free chat. The bar is this mode's composer control
  // and is visible ONLY here.
  { id: "libraries", label_ar: "المكتبات", label_en: "Libraries", group: "search", pills: ["deepthink", "search", "documents"],
    placeholder_en: "Ask the libraries…", placeholder_ar: "اسأل في المكتبات…",
    greeting_en: null, greeting_ar: null,
    chips_en: ["What are the pillars of prayer per school?", "Compare views on a valid sale", "Research the nullifiers of Islam"],
    chips_ar: ["ما أركان الصلاة حسب كل مذهب؟", "قارن بين أقوال العلماء في شروط البيع", "ابحث في نواقض الإسلام"] },
  // Coding mode (2026-12-08, his pick: in-app chat mode for
  // now; the local agent that edits files on his PC is later).
  // Chat-based only: explain / write / debug / review /
  // refactor / convert — never edits files, never runs a
  // shell. Code files uploaded to the library are retrieved
  // as context; code blocks render syntax-highlighted.
  { id: "coding", label_ar: "البرمجة", label_en: "Coding", group: "create", pills: ["deepthink", "documents", "search"],
    placeholder_en: "Ask about code…", placeholder_ar: "اسأل عن الكود…",
    greeting_en: null, greeting_ar: null,
    chips_en: ["Explain this function", "Help me fix this error", "Review this code"],
    chips_ar: ["اشرح لي هذه الدالة", "ساعدني أصلح هذا الخطأ", "راجع لي هذا الكود"] },
];

// A Studio kind label for the modes that render one (nb_kind_*).
const KIND_FOR_MODE = { deep_research: "research", audio_overview: "audio", flashcards: "flashcards", quiz: "quiz", study_plan: "plan", summarize: "summary" };
let serverModes = null;
let notebookContextCache = {};
let recentModeFilter = "all";
let recentSelecting = false;
const recentSelected = new Set();
function updateRecentSelectBar() {
  const bar = $("recent-select-bar");
  if (!bar) return;
  bar.hidden = !recentSelecting;
  const n = recentSelected.size;
  const cnt = $("recent-select-count");
  if (cnt) cnt.textContent = n ? t("recent_selected_n", { n }) : t("recent_select");
  const del = $("recent-select-delete");
  if (del) del.disabled = n === 0;
  // §104: the select-all toggle is derived state, never stored —
  // it reads "all selected" from the current filter's selectable
  // set on every call, so a manual (de)select afterwards flips
  // it back without any extra bookkeeping. No data-i18n on the
  // button: its label depends on state, and this function runs
  // on every render (including language switch, via
  // renderRecentChats), so the label re-localizes by itself.
  const allBtn = $("recent-select-all");
  if (allBtn) {
    const selectable = selectableChatIds();
    const allSelected = selectable.length > 0 && selectable.every((id) => recentSelected.has(id));
    allBtn.disabled = selectable.length === 0;
    allBtn.textContent = allSelected ? t("recent_deselect_all") : t("recent_select_all");
  }
}
// §104: every chat the current history filter covers, from the
// local store — the store is kept whole (§98), so this is the
// full set, not just the rows currently shown (_recentVisible
// limits display only). With a mode filter on, select-all
// covers that mode's chats only.
function selectableChatIds() {
  const data = loadStoredChats();
  return (data.chats || [])
    .filter((c) => recentModeFilter === "all" || chatModeOf(c) === recentModeFilter)
    .map((c) => c.id);
}
// §104: "تحديد الكل" — a toggle. When not everything in the
// current view is selected, it selects all of it; when it is,
// it deselects all of it. Selecting first loads every
// remaining server page (loadAllServerChats), so the selection
// is the true server-wide set for the filter — never the
// already-pulled page alone. On any load failure it selects
// nothing new and says so: a partial select-all would be the
// §91 incident class (the user believing all chats are
// selected while some are not). Deletion itself is unchanged:
// deleteSelectedChats still snapshots exact titles, shows the
// exact count, re-validates, and deletes by id through the
// §91 soft-delete path.
async function toggleSelectAll() {
  if (!recentSelecting) return;
  let selectable = selectableChatIds();
  if (!selectable.length) return;
  if (selectable.every((id) => recentSelected.has(id))) {
    for (const id of selectable) recentSelected.delete(id);
    renderRecentChats();
    return;
  }
  if (!await loadAllServerChats()) { showRecentError(t("recent_select_all_failed")); return; }
  selectable = selectableChatIds();
  for (const id of selectable) recentSelected.add(id);
  renderRecentChats();
}
function setRecentSelecting(on) {
  // Drawer round: selection is entered ONLY by long-pressing
  // a chat row (the header Select button was removed) — there
  // is no header button to hide or relabel here anymore. The
  // bar's Cancel is the single visible exit.
  recentSelecting = !!on;
  if (!recentSelecting) recentSelected.clear();
  updateRecentSelectBar();
  renderRecentChats();
}
async function deleteSelectedChats() {
  if (!recentSelected.size) return;
  const ids = [...recentSelected];
  // §91 (1c): capture id + title at SELECTION time, show the
  // EXACT titles in the confirm dialog (never just a count —
  // the live incident's dialog said only "حذف 4 محادثات؟"),
  // and re-validate at confirm time: if the list shifted
  // underneath (a pull re-render, a save), abort and say what
  // mismatched instead of deleting. Never delete by index.
  const data = loadStoredChats();
  const byId = new Map((data.chats || []).map((c) => [c.id, c]));
  const snapshot = ids.map((id) => {
    const rec = byId.get(id);
    return { id, title: (rec && rec.title) || t("nav_new_chat") };
  });
  const shown = snapshot.map((s) => s.title).slice(0, 5).join(" · ") +
    (snapshot.length > 5 ? " … (+" + (snapshot.length - 5) + ")" : "");
  // §88: native confirm() auto-dismisses in the cloud browser,
  // so this returned early there and the button did nothing.
  // The in-page dialog above always reaches the user.
  if (!await askConfirm(t("recent_delete_titles_q", { n: snapshot.length, titles: shown }))) return;
  const v = validateDeleteSnapshot(snapshot);
  if (!v.ok) {
    await askConfirm(t("recent_delete_mismatch", { detail: v.mismatches.join("؛ ") }), { okLabel: t("confirm_ok") });
    return;
  }
  await deleteChats(ids);
}
async function deleteChats(ids) {
  const set = new Set(ids);
  const data = loadStoredChats();
  const wasOpen = set.has(chatId);
  const prevActiveId = data.activeId;
  // §98 (F-23): keep the deleted records so a failed server
  // DELETE can roll them back — exactly like single delete.
  const deletedRecs = data.chats.filter((c) => set.has(c.id));
  const openRec = wasOpen ? deletedRecs.find((c) => c.id === chatId) || null : null;
  data.chats = data.chats.filter((c) => !set.has(c.id));
  if (data.activeId && set.has(data.activeId)) data.activeId = null;
  storeChats(data);
  // §91 (1d): tombstone every deleted id before the server
  // calls, so an in-flight pull can never bring one back.
  markChatsDeleted(ids);
  let failed = [];
  if (isSignedIn()) {
    const results = await Promise.all(ids.map(async (id) => {
      try { await api("/chat/sessions/" + encodeURIComponent(id), { method: "DELETE" }); return { id, ok: true }; }
      catch (e) { return { id, ok: false }; }
    }));
    failed = results.filter((r) => !r.ok).map((r) => r.id);
  }
  if (failed.length) {
    // §98 (F-23): mirror the single-delete rollback — ONLY
    // the failed ids come back (their tombstones are
    // cancelled, their local copies restored); the ids the
    // server did delete stay deleted. The failure is surfaced
    // with the count, never swallowed.
    const failedSet = new Set(failed);
    const d2 = loadStoredChats();
    for (const rec of deletedRecs) {
      if (failedSet.has(rec.id) && !d2.chats.some((c) => c.id === rec.id)) d2.chats.unshift(rec);
    }
    d2.chats.sort((a, b) => (b.updated || 0) - (a.updated || 0));
    if (prevActiveId && failedSet.has(prevActiveId)) d2.activeId = prevActiveId;
    storeChats(d2);
    unmarkChatsDeleted(failed);
    if (wasOpen && openRec && failedSet.has(chatId)) {
      chatId = openRec.id;
      chatMsgs = (openRec.msgs || []).map((m) => Object.assign({ who: "bot", text: "", source: null, grounding: null, citations: null, meta: null, greeting: false }, m));
      renderChatLog();
    }
    renderRecentChats();
    // §98 (F-23): the error goes up AFTER setRecentSelecting —
    // that call re-renders the list, which clears shown errors.
    setRecentSelecting(false);
    showRecentError(t("recent_delete_failed") + " (" + failed.length + "/" + ids.length + ")");
    return;
  }
  setRecentSelecting(false);
  if (wasOpen) { chatId = null; chatMsgs = []; startNewChat(); }
  else renderRecentChats();
}
// §92: the slider keeps only 6 modes — old threads (and the
// stored last-mode) may still carry one of the 9 removed ids.
// They map to the kept mode that now owns the feature, so old
// chats still open and render with a kept-mode badge instead of
// falling back to Free chat. Flashcards is scope-dependent: a
// notebook-scoped flashcards thread was a documents-first
// thread; anywhere else it was a free chat.
const LEGACY_MODE_BADGE_MAP = {
  socratic: "tutor", quiz: "tutor", study_plan: "tutor",
  flashcards: "free", audio_overview: "documents", voice: "free",
  translate: "free", summarize: "free", simplify: "free",
};
function mapLegacyMode(id, notebookScoped) {
  if (!id || typeof id !== "string") return id;
  if (id === "flashcards" && notebookScoped) return "documents";
  return LEGACY_MODE_BADGE_MAP[id] || id;
}
function modeDef(id) {
  id = mapLegacyMode(id, false);
  const list = serverModes || MODE_FALLBACK;
  return list.find((m) => m.id === id) || MODE_FALLBACK.find((m) => m.id === id) || MODE_FALLBACK[0];
}
function allModes() { return serverModes || MODE_FALLBACK; }
function modeLabel(id) { const d = modeDef(id); return uiLang === "ar" ? (d.label_ar || d.label_en || id) : (d.label_en || d.label_ar || id); }
function modePlaceholder(id) { const d = modeDef(id); return uiLang === "ar" ? (d.placeholder_ar || d.placeholder || d.placeholder_en || "") : (d.placeholder_en || d.placeholder || d.placeholder_ar || ""); }
function modeChips(id) {
  const d = modeDef(id);
  // Server shape (GET /agent/modes): suggestions:[{ar, en}] x3.
  // Fallback list: chips_en / chips_ar.
  if (Array.isArray(d.suggestions) && d.suggestions.length) {
    return d.suggestions.map((s) => (typeof s === "string" ? s : (uiLang === "ar" ? (s.ar || s.en || "") : (s.en || s.ar || "")))).filter(Boolean);
  }
  const c = uiLang === "ar" ? (d.chips_ar || d.chips) : (d.chips_en || d.chips);
  return Array.isArray(c) ? c : [];
}
function modeGreeting(id) {
  const d = modeDef(id);
  const g = uiLang === "ar" ? (d.greeting_ar || d.greeting) : (d.greeting_en || d.greeting);
  if (g) return g;
  return id === "tutor" ? t("tut_greeting") : t("chat_greeting");
}
function modePills(id) {
  const d = modeDef(id);
  // Server shape: pills:{search:bool, deepthink:bool, documents:bool}.
  // Fallback list: pills:["deepthink", "search", "documents"].
  if (d.pills && typeof d.pills === "object" && !Array.isArray(d.pills)) {
    return ["search", "deepthink", "documents"].filter((p) => d.pills[p]);
  }
  return Array.isArray(d.pills) ? d.pills : [];
}
// §101 (item 2, requirement change 2026-12-07): DeepThink
// works in tutor and writing too now — Mahmoud asked for it
// explicitly ("انا عايز التفكير العميق يشتغل مع المدرس
// والكتابة عادي"), reversing the §100 "search only,
// DeepThink stays OFF" reading. Search and DeepThink are
// gated separately — both gates now cover all six modes
// (libraries mode, 2026-12-08: DeepThink shows there too,
// like tutor and free chat).
// pillsAllowed is the DeepThink gate; searchAllowed is the
// Search gate.
function pillsAllowed(id) { return ["free", "documents", "deep_research", "tutor", "writing", "libraries", "coding"].includes(id); }
function searchAllowed(id) { return ["free", "documents", "deep_research", "tutor", "writing", "libraries", "coding"].includes(id); }
// §86: the Documents pill is allowed in EVERY mode —
// documents-first with a free fallback is a property of the
// message, not of the mode. (Search and DeepThink used to be
// restricted per mode; since §100/§101 both cover all five.)
function pillEnabled(id, pill) {
  if (pill === "documents") return true;
  if (pill === "search") return searchAllowed(id) && modePills(id).includes(pill);
  return pillsAllowed(id) && modePills(id).includes(pill);
}
// §86 (old-history badges): the badge derives from the
// thread's OWN messages — the latest message that carries a
// mode — never from the stored rec.mode. Old threads carry a
// stored mode written by the pre-redesign save bug (the mode
// merely selected when the thread was saved), so reading it
// shows the shifted badge live while new threads are correct.
// The stored mode is only a fallback for threads whose
// messages predate per-message modes entirely. `chat_mode`
// wins over `mode` on a message, mirroring the server's
// _latest_message_mode in problem1_rag/chat_sync.py.
function threadModeFromMsgs(msgs, fallback, notebookScoped) {
  // §96 (Group E item 1): the thread badge comes from the
  // THREAD'S mode — the mode of its FIRST message that carries
  // one (the mode the chat was created/sent in). No reply —
  // whatever its source or mode — may re-badge the thread: a
  // web-grounded reply in a Documents thread, or a RAG reply
  // in a Tutor thread, used to flip the sidebar badge to the
  // last message's mode. Greetings carry no mode of their own
  // and are skipped. The stored rec.mode is only a fallback
  // for threads whose messages predate per-message modes.
  if (Array.isArray(msgs)) {
    for (let i = 0; i < msgs.length; i++) {
      const m = msgs[i];
      if (!m || m.greeting) continue;
      for (const k of ["chat_mode", "mode"]) {
        if (typeof m[k] === "string" && m[k].trim()) return mapLegacyMode(m[k].trim(), notebookScoped);
      }
    }
  }
  return mapLegacyMode(fallback, notebookScoped);
}
function chatModeOf(c) {
  // §96 (Group E item 1): ONE derivation for the thread's
  // badge, used by the history list, the filter and
  // saveCurrentChat alike — the thread's own mode (first
  // message), never the last message's source/mode. Two
  // threads that share a title (same first user message)
  // legitimately show different badges — they are different
  // threads.
  return threadModeFromMsgs(c && c.msgs, (c && c.mode) || (c && c.notebook_id ? "documents" : "free"), !!(c && c.notebook_id));
}
// latestMsgMode keeps two narrow uses: the in-chat fallback
// mode for a reply that carries no mode of its own, and
// openChat's composer restore (the mode the user was LAST
// using in the thread). It must never feed the thread badge
// — that is chatModeOf / threadModeFromMsgs above.
function latestMsgMode(msgs, fallback, notebookScoped) {
  if (Array.isArray(msgs)) {
    for (let i = msgs.length - 1; i >= 0; i--) {
      const m = msgs[i];
      if (!m) continue;
      for (const k of ["chat_mode", "mode"]) {
        if (typeof m[k] === "string" && m[k].trim()) return mapLegacyMode(m[k].trim(), notebookScoped);
      }
    }
  }
  return mapLegacyMode(fallback, notebookScoped);
}
function getCurrentMode() { return currentMode; }
function getModes() { return allModes().map((m) => m.id); }
function getDocScope() { return currentScope; }
// Change 7: simplify level. The level rides on the next
// /agent/chat request as `simplify_level` when the mode is
// simplify; it persists per user like the pills. Default
// "simple" (the middle level). No language is hardcoded
// here — the server answers in the message's language.
const SIMPLIFY_LEVELS = ["very_simple", "simple", "medium"];
let simplifyLevel = "simple";
try {
  const stored = localStorage.getItem("documind-simplify-level");
  if (SIMPLIFY_LEVELS.includes(stored)) simplifyLevel = stored;
} catch (e) {}
function getSimplifyLevel() { return simplifyLevel; }
function setSimplifyLevel(level) {
  if (!SIMPLIFY_LEVELS.includes(level)) return;
  simplifyLevel = level;
  try { localStorage.setItem("documind-simplify-level", simplifyLevel); } catch (e) {}
}
// §96 (P2-2): the stored simplify level maps to the
// /learn/simplify age group — the free-text path used to
// hardcode "7-9" and ignore the stored level entirely.
function simplifyAgeGroup(level) {
  return { very_simple: "5-7", simple: "7-9", medium: "10-12" }[level] || "7-9";
}
try {
  const last = localStorage.getItem("documind-last-mode");
  // Documents-pill migration (decision 81 -> unified modes):
  // the old pill is gone; a user who had it ON starts in
  // Documents mode instead of losing the preference.
  const docPillWasOn = localStorage.getItem("documind-documents") === "on";
  // §92: a stored legacy mode maps through the same table
  // (or falls back to "free" via the default below).
  const mappedLast = last ? mapLegacyMode(last, false) : null;
  if (mappedLast && MODE_FALLBACK.some((m) => m.id === mappedLast)) currentMode = mappedLast;
  else if (docPillWasOn) currentMode = "documents";
} catch (e) {}
modesReady = true;
async function loadModes() {
  try {
    const d = await cachedApi("/agent/modes");
    if (d && Array.isArray(d.modes) && d.modes.length) {
      serverModes = d.modes.map((m) => {
        const fb = MODE_FALLBACK.find((x) => x.id === m.id) || {};
        return Object.assign({}, fb, m);
      });
      renderModeSlider();
      applyModeUI();
    }
  } catch (e) {}
}
// Change 1: the mode slider. One pill per mode, in registry
// order, inside the top nav. Rebuilt only when the mode list
// or the UI language changes (rebuilding would reset the
// scroll position); the active pill is toggled by
// applyModeUI() below.
let _modeSliderKey = null;
function renderModeSlider() {
  const track = $("mode-slider-track");
  if (!track) return;
  // §100 bug 2: exactly one pill per mode id — first
  // occurrence wins, registry order kept. Mahmoud saw
  // tutor twice in one screenshot and free chat twice in
  // another on his phone, the duplicate changing as the
  // row scrolled; the server returns 5 unique modes
  // (verified live against GET /agent/modes) and the
  // full-interaction harness probe (check 437) keeps 5,
  // so no double-render path was reproducible here — the
  // render already clears first (innerHTML = "") and has
  // a single writer and a single track. This dedupe is a
  // structural guarantee that a duplicated id in the list
  // can never reach the slider as two pills; the live
  // re-verify on his phone after the push is still the
  // confirmation step.
  const modes = [];
  const seenModeIds = new Set();
  allModes().forEach((m) => {
    if (m && m.id && !seenModeIds.has(m.id)) { seenModeIds.add(m.id); modes.push(m); }
  });
  const key = modes.map((m) => m.id).join(",") + "|" + uiLang;
  if (key === _modeSliderKey && track.children.length) return;
  _modeSliderKey = key;
  track.innerHTML = "";
  modes.forEach((m) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "mode-chip";
    b.dataset.mode = m.id;
    b.textContent = modeLabel(m.id);
    b.addEventListener("click", () => setMode(m.id));
    track.appendChild(b);
  });
  // Mark the active pill here — do NOT call applyModeUI()
  // from this builder: it runs at top level, before `let
  // notebooks` is initialised, and applyModeUI reads it via
  // renderDocScopeOptions(). applyModeUI() re-toggles the
  // active pill on every later call anyway.
  track.querySelectorAll(".mode-chip[data-mode]").forEach((b) => {
    const on = b.dataset.mode === currentMode;
    b.classList.toggle("active", on);
    b.setAttribute("aria-current", on ? "true" : "false");
  });
}
function renderDocScopeOptions() {
  const sel = $("doc-scope-select");
  if (!sel) return;
  const prev = sel.value || (currentScope.type === "notebook" ? "nb:" + currentScope.notebookId : "library");
  sel.innerHTML = "";
  const lib = document.createElement("option");
  lib.value = "library";
  lib.textContent = t("mode_scope_library");
  sel.appendChild(lib);
  notebooks.forEach((n) => {
    const o = document.createElement("option");
    o.value = "nb:" + n.id;
    o.textContent = "▤ " + n.title;
    sel.appendChild(o);
  });
  sel.value = [...sel.options].some((o) => o.value === prev) ? prev : "library";
}
function setDocScope(type, notebookId) {
  if (type === "notebook" && notebookId) currentScope = { type: "notebook", notebookId };
  else currentScope = { type: "library", notebookId: null };
  applyModeUI();
  saveCurrentChat();
}
let _scrollModePillNext = false;
function applyModeUI() {
  if (!modesReady) return;
  const chatActive = $("tool-chat") && $("tool-chat").classList.contains("active");
  const slider = $("mode-slider");
  if (slider) slider.hidden = !chatActive;
  renderModeSlider();
  let activePill = null;
  document.querySelectorAll("#mode-slider-track .mode-chip[data-mode]").forEach((b) => {
    const on = b.dataset.mode === currentMode;
    b.classList.toggle("active", on);
    b.setAttribute("aria-current", on ? "true" : "false");
    if (on) activePill = b;
  });
  // §96 (P3-4): the active pill scrolls into view only when
  // the user explicitly switched modes (setMode sets the
  // flag) — "nearest" still only scrolls when out of view.
  if (activePill && _scrollModePillNext && activePill.scrollIntoView) {
    try { activePill.scrollIntoView({ behavior: "smooth", inline: "nearest", block: "nearest" }); } catch (e) {}
  }
  _scrollModePillNext = false;
  const input = $("chat-input");
  if (input) input.placeholder = modePlaceholder(currentMode) || t("chat_ph");
  const dt = $("pill-deepthink");
  // Libraries mode (2026-12-08): DeepThink is AVAILABLE here,
  // like tutor and free chat — the pill shows, and the flag
  // now rides on libraries turns too (sendLibraries sends
  // deepthink + deepthink_effort to /libraries/compare,
  // /libraries/research and /qa/ask, and renders the
  // thinking trace / honesty note from the response).
  // The old Phase 7 rule hid the pill while the libraries
  // override was on, because the libraries endpoints took
  // no deepthink flag — that is no longer true.
  if (dt) dt.hidden = !pillEnabled(currentMode, "deepthink");
  // §92: the pill row is never hidden now — the source selector
  // is in every mode except deep_research (where DeepThink still
  // shows), and DeepThink is in every mode (§101 item 2: tutor
  // and writing included). Switching modes also refreshes
  // the source's effective state (stored choice, else the
  // per-mode default).
  refreshSource();
  // Libraries mode (2026-12-08): the bar follows the mode,
  // and the source selector's visibility is decided in
  // applyPills (hidden in Libraries mode).
  refreshLibrariesBar();
  applyPills();
  const scopeRow = $("doc-scope-row");
  if (scopeRow) scopeRow.hidden = currentMode !== "documents";
  // §96 (P2-14): the old simplify level row is deleted —
  // simplify is no longer a mode (§97 removed the composer
  // tools row too). The stored level still rides on
  // free-text simplify sends (routeText maps it to an age
  // group); the row's buttons are gone, so there is no UI to
  // keep in sync.
  renderDocScopeOptions();
  const badge = $("mode-scope-badge");
  if (badge) {
    const nb = currentScope.type === "notebook" ? notebooks.find((n) => n.id === currentScope.notebookId) : null;
    badge.hidden = !nb;
    if (nb) badge.textContent = "▤ " + nb.title;
  }
  const tutRow = $("tutor-upload-row");
  // §100 (Item 3): the upload button is gone — the row shows
  // only when a previously uploaded doc is loaded (see
  // renderTutorDoc, same rule).
  if (tutRow) tutRow.hidden = !(currentMode === "tutor" && tutorDoc);
  const top = $("topbar-title");
  if (top && chatActive) top.textContent = modeLabel(currentMode);
}
function setMode(id, opts) {
  opts = opts || {};
  if (!allModes().some((m) => m.id === id)) return;
  // Change 2: mode is a property of the MESSAGE. Switching
  // modes only picks the mode for the NEXT message — it never
  // opens, creates or resumes another conversation, and the
  // thread id (chatId + chatTutorSession) never changes here.
  // The tutor's structured state is keyed by that same thread
  // id, so switching to tutor and back resumes it in this
  // conversation. The record's `mode` (history badge) is NOT
  // updated here — under the §96 thread-mode rule the badge
  // is the mode the thread was created in, so switching
  // modes (with or without sending) never re-badges it.
  currentMode = id;
  try { localStorage.setItem("documind-last-mode", currentMode); } catch (e) {}
  if (currentMode === "tutor") syncTutorSession();
  // §96 (P3-4): only an explicit user switch scrolls the
  // active pill into view — applyModeUI also runs on open,
  // reload and every save, where the scroll is a yank.
  _scrollModePillNext = true;
  applyModeUI();
  renderChatLog();
  refreshTutorActions();
}
async function notebookContext(id) {
  if (notebookContextCache[id]) return notebookContextCache[id];
  try {
    const d = await api("/notebooks/" + encodeURIComponent(id) + "/context");
    const text = d && d.text ? d.text : null;
    if (text) notebookContextCache[id] = text;
    return text;
  } catch (e) { return null; }
}
const _scopeSel = $("doc-scope-select");
if (_scopeSel) _scopeSel.addEventListener("change", () => {
  const v = _scopeSel.value;
  if (v && v.indexOf("nb:") === 0) setDocScope("notebook", v.slice(3));
  else setDocScope("library", null);
});
const _scopeBadge = $("mode-scope-badge");
if (_scopeBadge) _scopeBadge.addEventListener("click", () => setMode("documents"));
renderModeSlider();
loadModes();

// --- Decision 74-memory-UI, item B: composer pills ------------------
// DeepThink, persisted per user in localStorage. The flag rides
// on the next /agent/chat request only; the global defaults
// never change.
// §94 (item 2): DeepThink defaults to OFF on a fresh load —
// no stored choice means off, full stop. Nothing in the
// code turns it on except an explicit user pick (the pill
// toggle or a level in the effort picker), and once picked
// the choice persists as before. A fresh profile therefore
// never gets a ~90 s Ultra answer by surprise; a stored
// "on" from an earlier session (including a verification
// session that picked Ultra) is an explicit pick, and is
// respected — it is not a default.
let pillDeepthink = false;
try {
  pillDeepthink = localStorage.getItem("documind-deepthink") === "on";
} catch (e) {}
// §92: ONE source per message — the two independent composer
// pills (Search ON/OFF + Documents ON/OFF) are replaced by a
// three-way selector: الموديل | بحث | المستندات. Exactly one
// segment is selected at a time; the choice persists per user
// in localStorage under "documind-source". Migration on load:
// when that key is absent, the old keys decide —
// documind-search "on" wins (the old §86 rule was Search wins
// over Documents), else documind-documents-pill "on" — else
// "model"; the new key is written and the old keys removed.
// An EXPLICIT pick is tracked separately under
// "documind-source-explicit" ("1"): it is set whenever the
// user clicks a selector segment, and a migration from an old
// pill that was "on" counts as explicit too. A stored
// "search"/"documents" also counts as explicit (only a click
// or a migration-on could have written it); a stored "model"
// with no marker is a fresh default, NOT an explicit pick.
// The rule: an explicit stored choice wins in every mode
// EXCEPT Documents mode, which is always documents-first
// (§100 Fix 2 — the selector is hidden there, so no stored
// pick may silently force a free answer); with no explicit
// choice the per-mode default governs (documents in Documents
// mode, model elsewhere) — so a fresh user in Documents mode
// still gets المستندات. "model" on its own is the
// no-forced-source value, never a stored override.
// pillSearch/pillDocuments below are DERIVED from the effective
// source for the current mode — routeText and askAgentChat read
// them, nothing toggles them directly any more.
const SOURCE_VALUES = ["model", "search", "documents"];
let sourceSel = "model";
let sourceExplicit = false;
let pillSearch = false;
let pillDocuments = false;
try {
  const _storedSrc = localStorage.getItem("documind-source");
  if (SOURCE_VALUES.includes(_storedSrc)) {
    sourceSel = _storedSrc;
    sourceExplicit = localStorage.getItem("documind-source-explicit") === "1" || sourceSel !== "model";
  } else {
    const _oldSearchOn = localStorage.getItem("documind-search") === "on";
    const _oldDocsOn = localStorage.getItem("documind-documents-pill") === "on";
    if (_oldSearchOn) sourceSel = "search";
    else if (_oldDocsOn) sourceSel = "documents";
    else sourceSel = "model";
    sourceExplicit = _oldSearchOn || _oldDocsOn;
    localStorage.setItem("documind-source", sourceSel);
    if (sourceExplicit) localStorage.setItem("documind-source-explicit", "1");
    localStorage.removeItem("documind-search");
    localStorage.removeItem("documind-documents-pill");
  }
} catch (e) {}
function effectiveSourceFor(mode) {
  // Deep research never takes a forced source: research always
  // uses web + library by design, and the selector is hidden.
  if (mode === "deep_research") return "model";
  // Libraries mode never takes a forced source either: the
  // libraries bar carries the scope instead, and the selector
  // is hidden (same precedent as Documents / deep_research).
  if (mode === "libraries") return "model";
  // §100 (Fix 2, live 2026-12-07): Documents mode is always
  // documents-first — the selector is hidden there, so a stored
  // explicit model pick can no longer silently force free
  // answers with no visible control. This supersedes the §92
  // exception ("explicit الموديل in Documents mode gets a free
  // answer"). The stored pick is kept and still applies in
  // other modes.
  if (mode === "documents") return "documents";
  // §100 (Items 4/5): tutor and writing DO search now (user
  // request 2026-12-07), and DeepThink works there too (§101
  // item 2, his requirement change the same day). The old
  // "never search" rule is gone for them, and so is the
  // "DeepThink stays off" rule. Explicit pick wins everywhere
  // else; otherwise the per-mode default governs (model
  // everywhere except Documents mode).
  return sourceExplicit ? sourceSel : "model";
}
function refreshSource() {
  const eff = effectiveSourceFor(currentMode);
  pillSearch = eff === "search";
  pillDocuments = eff === "documents";
}
function setSource(v) {
  if (!SOURCE_VALUES.includes(v)) return;
  sourceSel = v;
  // Every click is an explicit pick — it wins in every mode
  // from now on, except Documents mode, which is always
  // documents-first (§100 Fix 2); the pick still applies
  // everywhere else.
  sourceExplicit = true;
  try {
    localStorage.setItem("documind-source", sourceSel);
    localStorage.setItem("documind-source-explicit", "1");
  } catch (e) {}
  refreshSource();
  applyPills();
}
refreshSource();
// Libraries mode (2026-12-08): live Shamela / Turath search,
 // routed from routeText when the current mode is "libraries".
 // There is NO toggle state anymore — the mode IS the toggle:
 // "libraries on" is exactly currentMode === "libraries", so
 // no libActive variable exists (it used to drift out of sync
 // with currentMode, which openChat / startNewChat / notebook
 // opens assign directly). The scope/mode picks persist per
 // user in localStorage (same pattern as the source selector);
 // the book filter is a one-off per question and is NOT
 // persisted. Declared here, next to the source-selector
 // state, so applyModeUI / applyPills can never run before it.
 // Migration: a user who had the old toggle ON when this
 // landed restores into Libraries mode (the toggle was the
 // live state; last-mode alone would lose it), then the old
 // key is removed.
const LIB_SCOPES = ["all", "shamela", "turath"];
const LIB_MODES = ["question", "compare", "research"];
let libScope = "all";
let libMode = "question";
// §107: the details rows are COLLAPSED by default; the
// collapsed/expanded pick persists like scope/mode.
let libDetailsOpen = false;
let libProvidersLoaded = false;
let libProviderStatus = null; // {name: "ok"|"error"|"disabled"|"unknown"} — bar indicators
try {
  if (localStorage.getItem("documind-libraries") === "on") {
    currentMode = "libraries";
    localStorage.setItem("documind-last-mode", "libraries");
  }
  localStorage.removeItem("documind-libraries");
  const _libScope = localStorage.getItem("documind-lib-scope");
  if (LIB_SCOPES.includes(_libScope)) libScope = _libScope;
  const _libMode = localStorage.getItem("documind-lib-mode");
  if (LIB_MODES.includes(_libMode)) libMode = _libMode;
  libDetailsOpen = localStorage.getItem("documind-lib-details") === "open";
} catch (e) {}
// §86: DeepThink effort (low / medium / high / ultra), persisted
// per user like the other pills. Default when DeepThink is
// turned on: high — the DeepThink ON behaviour before this
// change. The level rides on the message as deepthink_effort.
const DEEPTHINK_EFFORTS = ["low", "medium", "high", "ultra"];
let pillEffort = "high";
try {
  const _storedEffort = localStorage.getItem("documind-deepthink-effort");
  if (DEEPTHINK_EFFORTS.indexOf(_storedEffort) !== -1) pillEffort = _storedEffort;
} catch (e) {}
function applyPills() {
  const dt = $("pill-deepthink");
  if (dt) dt.setAttribute("aria-pressed", pillDeepthink ? "true" : "false");
  // §92: the source selector shows the EFFECTIVE source for the
  // current mode — never a disabled segment as selected. Hidden
  // in deep_research and in Documents mode (§100 Fix 2: the
  // user asked for no source buttons there — Documents mode is
  // always documents-first). Libraries mode (2026-12-08): also
  // hidden — the libraries bar carries the scope instead, and
  // the stored source pick is kept, not lost, so it still
  // applies when Libraries mode is left. No segment is disabled
  // any more: search is allowed in every mode now (§100 Items
  // 4/5), so the stored preference is never lost, only hidden.
  const eff = effectiveSourceFor(currentMode);
  const sel = $("source-selector");
  if (sel) sel.hidden = currentMode === "deep_research" || currentMode === "documents" || currentMode === "libraries";
  document.querySelectorAll("#source-selector .source-seg").forEach((b) => {
    const v = b.dataset.source;
    b.disabled = false;
    b.setAttribute("aria-checked", v === eff ? "true" : "false");
  });
  // §86: the DeepThink pill shows the chosen level while it is
  // on; off it shows the plain label.
  // §97 (item 5): ON shows the level name ONLY ("Ultra" /
  // "فائق") — the "DeepThink · " prefix made the pill so wide
  // on a 360px phone that the source selector wrapped to a
  // second row. The accessible name keeps the full
  // "DeepThink · {level}" (aria-label below), and
  // aria-pressed still carries the on/off state, so nothing
  // that reads the pill's state breaks. applyLang()
  // re-applies the plain data-i18n text first and
  // applyModeUI() calls this after, so a language switch
  // keeps the level name.
  const dtLabel = $("pill-deepthink-label");
  if (dtLabel) dtLabel.textContent = pillDeepthink
    ? t("effort_" + pillEffort)
    : t("pill_deepthink");
  if (dt) dt.setAttribute("aria-label", pillDeepthink
    ? t("pill_deepthink") + " · " + t("effort_" + pillEffort)
    : t("pill_deepthink"));
  // The picker's active row follows the stored level; the
  // picker closes when its pill is hidden (mode switch).
  const picker = $("deepthink-effort-picker");
  if (picker) {
    picker.querySelectorAll("[data-effort]").forEach((b) =>
      b.classList.toggle("active", pillDeepthink && b.dataset.effort === pillEffort));
    if (dt && dt.hidden) picker.hidden = true;
  }
}
function openEffortPicker() {
  const picker = $("deepthink-effort-picker");
  if (picker) { applyPills(); picker.hidden = false; }
}
function closeEffortPicker() {
  const picker = $("deepthink-effort-picker");
  if (picker) picker.hidden = true;
}
function setDeepthinkEffort(level) {
  // Choosing a level turns DeepThink on at that level;
  // "off" turns it off. Both the flag and the level persist.
  if (level === "off") {
    pillDeepthink = false;
    try { localStorage.setItem("documind-deepthink", "off"); } catch (e) {}
  } else if (DEEPTHINK_EFFORTS.indexOf(level) !== -1) {
    pillEffort = level;
    pillDeepthink = true;
    try {
      localStorage.setItem("documind-deepthink", "on");
      localStorage.setItem("documind-deepthink-effort", level);
    } catch (e) {}
  }
  closeEffortPicker();
  applyPills();
}
function togglePill(which) {
  // §92: DeepThink is the only toggle pill left — the
  // Search/Documents pills are the source selector now.
  if (which !== "deepthink") return;
  pillDeepthink = !pillDeepthink;
  try { localStorage.setItem("documind-deepthink", pillDeepthink ? "on" : "off"); } catch (e) {}
  // Turning DeepThink on opens the level picker (default
  // High is already applied); turning it off closes it.
  if (pillDeepthink) openEffortPicker(); else closeEffortPicker();
  applyPills();
}

// §92: the marker the server prepends to a /qa/ask free
// fallback — kept: routeDocuments' free fallback still uses
// it. (The Documents pill itself is gone; its state is the
// source selector now.)
function documentsFallbackMarker(text) {
  // Same marker the server prepends to a /qa/ask free fallback
  // (problem1_rag/app.py FREE_FALLBACK_MARKER[_AR]), in the
  // question's language (Arabic-script presence decides).
  return /[\u0600-\u06FF]/.test(text || "") ? "المستندات لم تغطِّ هذا — إجابة من معرفة النموذج" : "The documents didn't cover this — answering from the model's general knowledge";
}
