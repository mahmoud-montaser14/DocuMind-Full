// web/js/send.js — Phase 3 split of web/index.html (old lines 10786-11774).
// Classic script, defer, load order = file order (see web/index.html).
"use strict";
function quizQuestionText(q) {
  if (!q) return "";
  if (typeof q === "string") return q;
  return q.question || q.text || q.prompt || "";
}
function formatQuizQuestion(q, i) {
  const text = quizQuestionText(q);
  if (!text) return "";
  let out = (i + 1) + ". " + text;
  const opts = (q && (q.options || q.choices)) || null;
  if (Array.isArray(opts) && opts.length) {
    const letters = ["a", "b", "c", "d", "e", "f"];
    out += "\n" + opts.map((o, j) => {
      const t = typeof o === "string" ? o : (o.text || o.label || o.option || "");
      const letter = (typeof o === "object" && o !== null && (o.label || o.key)) ? String(o.label || o.key) : letters[j];
      return letter + ") " + t;
    }).join("\n");
  }
  return out;
}
// Stage F10 (session context): the thread's recent user
// messages, newest last, each capped at 500 chars — the
// server resolves the session language from these (F9's
// language.py), so a stateless endpoint (libraries, deep
// research, /qa/ask) answers in the language the whole
// session speaks, not the current message alone. Ten
// messages is enough for a majority vote without bloating
// the request.
function sessionUserMessages() {
  const out = [];
  for (const m of (chatMsgs || [])) {
    if (m && m.who === "user" && (m.text || "").trim()) out.push(String(m.text).slice(0, 500));
  }
  return out.slice(-10);
}
window.sessionUserMessages = sessionUserMessages;
// Stage F10 (attachments as working material): an attached
// file's extracted text, cached per thread — the send that
// carries the attachment stores it, and FOLLOW-UP turns in
// the same thread send it again, so "write the letter now"
// after attaching a CV still sees the CV. The cache is
// client-side only (the file is already in the library);
// replacing it with a newer attachment is the user's
// signal that the material changed.
const _attachedMaterial = new Map(); // threadId -> {text, source}
function rememberAttachedMaterial(threadId, text, source) {
  if (!threadId || !(text || "").trim()) return;
  _attachedMaterial.set(threadId, { text: String(text), source: source || "" });
}
function attachedMaterialFor(threadId) {
  return (threadId && _attachedMaterial.get(threadId)) || null;
}
window.rememberAttachedMaterial = rememberAttachedMaterial;
window.attachedMaterialFor = attachedMaterialFor;
// Unified send pipeline: every mode goes through here with
// `mode` as the primary signal (the old pill flags ride along
// only as aliases where the mode allows them). askTutorChat is
// kept as a thin wrapper for the old call shape.
async function askAgentChat(text, opts) {
  opts = opts || {};
  // §92 (part C): a composer tool (translate / summarize)
  // sends its own chat_mode on the request (opts.toolMode)
  // while the message stays stored/rendered in the CURRENT
  // mode — the tool never changes currentMode and never
  // creates a mode badge. `mode` is the SENT mode (request
  // body, pill gating); `storedMode` is the mode the
  // messages are stamped with. Without a tool they are the
  // same value, so every existing caller is unaffected.
  const storedMode = opts.mode || currentMode || "free";
  const mode = opts.toolMode || storedMode;
  // Documents never goes to /agent/chat — the server answers
  // documents-mode messages there with needs_documents and an
  // empty reply. Search the library / notebook instead.
  if (mode === "documents") {
    await routeDocuments(text, { mode: storedMode });
    return { needsDocuments: false };
  }
  // Change 2: mode is per-MESSAGE. Every outgoing message
  // carries `chat_mode` (the new contract; the backend reads
  // it and echoes it back, and the session mode is the latest
  // mode). `mode` is sent alongside with the same value so the
  // 0f85ac9 server — which reads `mode` — keeps working until
  // the backend switch lands; it is an alias, not a second
  // signal. The SAME session_id (chatTutorSession) rides on
  // every message of the conversation, tutor included, so the
  // tutor's state resumes in this thread.
  const body = { session_id: chatTutorSession, message: text, mode, chat_mode: mode };
  body.free = mode === "free";
  if (mode === "free" || mode === "documents" || mode === "voice") {
    const mems = formatMemories();
    if (mems) body.memories = mems;
  }
  // §92: ONE source per message — the selector's effective
  // source for this mode. model sets NEITHER flag; search sets
  // force_search (only where the mode allows search); documents
  // sets use_documents (where the pill is enabled). Exactly one
  // flag ever rides on a message, never both. DeepThink is its
  // own composable pill in all six modes (§101 item 2 +
  // libraries mode).
  const effSource = effectiveSourceFor(mode);
  // §96 (Group F item 3): a composer tool (translate /
  // summarize / simplify) answers from the pasted text only —
  // no search or library flag may ride on a tool send, or the
  // server's searched answer comes back wearing a web badge
  // the tool never earned. toolMode "free" is the §95
  // free-fallback mechanism, not a composer tool, and keeps
  // its flags.
  const isComposerTool = !!opts.toolMode && opts.toolMode !== "free";
  if (!isComposerTool && effSource === "search" && searchAllowed(mode)) body.force_search = true;
  if (pillDeepthink && pillEnabled(mode, "deepthink")) {
    body.deepthink = true;
    // §86: the chosen effort rides with the message; the
    // server defaults it to high when it is absent.
    body.deepthink_effort = pillEffort;
  }
  // §91: opts.noDocuments (the needs_documents retry below)
  // suppresses it — a plain retry must not ask for documents
  // again, or it would get the same non-answer.
  if (!isComposerTool && effSource === "documents" && pillEnabled(mode, "documents") && !opts.noDocuments) body.use_documents = true;
  // Change 7: the simplify level rides with the message.
  // §92 (part C): the summarize tool's "simple" level rides
  // as opts.simplifyLevel; a plain simplify send keeps the
  // stored global level.
  if (mode === "simplify") body.simplify_level = opts.simplifyLevel || simplifyLevel;
  if (opts.checkDocuments) body.check_documents = true;
  if (opts.context) {
    body.context = opts.context.text;
    if (opts.context.source) body.context_source = opts.context.source;
  } else if (!opts.toolMode && !["free", "tutor", "documents", "voice", "simplify"].includes(mode) && currentScope.type === "notebook" && currentScope.notebookId) {
    // Prompt modes needing notebook context (quiz, study plan,
    // writing, ...) fetch it from the notebook and send it
    // with the message. Simplify is excluded: the pasted text
    // IS the input — notebook context would pollute it.
    // §92 (part C): a tool send is excluded the same way —
    // the pasted input is the whole job, never the notebook.
    const ctx = await notebookContext(currentScope.notebookId);
    if (ctx) body.context = ctx;
  }
  // Stage F10 (attachments as working material): when the
  // caller sent no explicit context, the thread's cached
  // attached material rides along — an attached file is
  // working material for the turn AND its follow-ups, with
  // no relevance gate (the attachment itself is the
  // relevance signal). An explicit context wins over the
  // cache; the notebook-context branch above already set
  // body.context when it applied.
  if (!body.context) {
    const material = attachedMaterialFor(opts.threadId || chatId);
    if (material) { body.context = material.text; body.context_source = material.source; }
  }
  // Perf §3.2a: stream the reply when the server offers it —
  // token deltas render into the pending bubble as they arrive
  // and the `done` payload is processed EXACTLY like the
  // non-stream response below. ANY stream failure falls back
  // to the existing non-stream call; the bubble is hidden
  // before any final delivery, so a fallback never duplicates
  // it. The bubble stays up while the fallback runs, so the
  // user still sees what arrived instead of a dead gap.
  let d = null;
  const acc = { text: "", threadId: opts.threadId || chatId, mode: storedMode };
  let streamFailed = false;
  try {
    d = await streamJsonEvents("/agent/chat/stream", body, (type, data) => { if (type === "progress") sseChatProgress(acc, opts.threadId || null, type, data); else sseChatToken(acc, opts.threadId || null, type, data); });
  } catch (e) {
    // Perf §106 (F-106-4) + Stage F10: the fallback must
    // leave a trace — a silently failing stream looks
    // exactly like "no streaming" in a live-verify.
    // noteStreamFailure records it on
    // window.__lastStreamFailure and warns; the reply is
    // stamped streamFallback so the bubble carries an
    // honest note. The user still gets exactly one reply.
    streamFailed = true;
    noteStreamFailure("/agent/chat/stream", e);
    try {
      d = await api("/agent/chat", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body) });
    } finally {
      hideStreamBubble();
    }
  }
  hideStreamBubble();
  // Decision 81: the server says this message is about the
  // user's documents — no reply was generated; the caller
  // runs the library search instead. Nothing is rendered or
  // extracted here; the RAG path does both.
  // §91 (Search silence, live 2026-12-07): Search ON gave NO
  // answer at all, twice — typing vanished, no error, only
  // the question left. Mechanism: with Search AND Documents
  // both on, this request carries use_documents, the server
  // answers needs_documents — and the Search branch in
  // routeText IGNORED the return value, so nothing ever
  // rendered. A needs_documents that no caller handles must
  // never be silent: callers that run the library search
  // themselves pass handleNeedsDocuments:true; every other
  // caller gets ONE plain retry (no document flags at all —
  // the Search answer comes back), and if the server still
  // insists, an honest message is rendered instead of
  // silence. Never a bare return with nothing shown.
  if (d && d.data && d.data.free_chat && d.data.free_chat.needs_documents) {
    if (opts.handleNeedsDocuments) return { needsDocuments: true };
    if (opts._retriedFree) {
      const msg = t("chat_needs_docs_failed");
      addChatMsg("bot", msg, { mode: storedMode, threadId: opts.threadId || null });
      return { needsDocuments: false, reply: msg };
    }
    return askAgentChat(text, Object.assign({}, opts, { checkDocuments: false, noDocuments: true, _retriedFree: true }));
  }
  // mode_marker: the server cannot do this mode here (deep_research
  // and audio_overview redirect to the notebook endpoints). Follow
  // it by running the real endpoint directly instead of showing
  // the redirect text.
  if (d && d.tool === "mode_marker" && d.data && d.data.mode_marker) {
    const mm = d.data.mode_marker.mode;
    if (mm === "deep_research") { await runUnifiedResearch(text, opts.threadId); return { needsDocuments: false }; }
    if (mm === "audio_overview") { await runUnifiedAudio(text, opts.threadId); return { needsDocuments: false }; }
    addChatMsg("bot", d.reply || t("tut_no_reply"), { kind: KIND_FOR_MODE[mm] || null, mode: storedMode, threadId: opts.threadId });
    return { needsDocuments: false };
  }
  const g = d.grounding || (d.data && d.data.grounding) || {};
  const search = (d.data && d.data.free_chat && d.data.free_chat.search) || null;
  const searchSources = (search && search.used && Array.isArray(search.sources)) ? search.sources : null;
  // §91 (deepthink): the server returns the trace top-level
  // ("thinking", the free path's contract) — read it there
  // first, then the nested free_chat field. The trace is
  // only surfaced when DeepThink was actually requested for
  // this message (body.deepthink, same condition as the
  // request below); when it was requested and NO trace came
  // back, the message carries an honest note instead of a
  // silently plain answer — the note is already in the reply
  // text (the server appends it there; Stage C item 4), so
  // the client adds only the generic backstop note when the
  // server reports no deepthink_status at all. Never invent
  // a thinking block client-side.
  const thinking = d.thinking || (d.data && d.data.free_chat && d.data.free_chat.thinking) || null;
  const deepthinkSent = !!(pillDeepthink && pillEnabled(mode, "deepthink"));
  // Stage C (item 4): the server NEVER sends deepthink_note
  // (Stage B left it unsent deliberately) — the honest note
  // is already appended into the reply text, so reading the
  // field here could only render the note twice. Any truthy
  // deepthink_status means the server handled the turn: "ok"
  // (trace above), "reasoning_failed" / "no_thinking" (note
  // in the text), or "not_attempted" (reasoning was never
  // attempted on this reroute — e.g. the Documents-pill
  // reroute — so a "no reasoning trace" note would be
  // wrong). The generic note is only a backstop for a server
  // that reports no status at all.
  const dtStatus = d.deepthink_status || (d.data && d.data.free_chat && d.data.free_chat.deepthink_status) || null;
  // §100 (guard badge): a prompt-guard refusal is not a model
  // answer at all — the trace action `prompt_guard_blocked`
  // is emitted only by the two guard refusals (handle_message
  // and _node_free), so it marks one precisely. Detected from
  // the trace, never the mode: "rule-based-fallback" also
  // covers simplify / mode-marker / graceful-error replies.
  const guardBlocked = Array.isArray(d.trace) &&
    d.trace.some((s) => s && s.action === "prompt_guard_blocked");
  const msgOpts = {
    // §88 (item 5): the reply belongs to the thread the send
    // started in, even if the user has switched threads since.
    threadId: opts.threadId || null,
    // §91 (2b): prompt modes (quiz, study plan, ...) used to
    // fall through this ternary to "free", so their answers
    // wore the "Free chat" badge. Only tutor / documents /
    // simplify / free have a source label of their own; the
    // rest carry no source and the renderer badges them by
    // their own mode instead.
    source: (opts.toolMode && opts.toolMode !== "free") ? null : ((search && search.used) ? "web" : (storedMode === "tutor" ? "tutor" : (storedMode === "documents" ? "rag" : (storedMode === "simplify" ? "simplify" : (storedMode === "free" ? "free" : null))))),
    grounding: g.grounded === true ? { grounded: true, source: g.source || "" } : (g.grounded === false ? { grounded: false, source: "" } : null),
    // §100 (guard badge): the refusal is not model knowledge —
    // the renderer suppresses the "غير موثّق" badge for it
    // (see showUngrounded). The mode badge above still renders.
    guardRefused: guardBlocked,
    sources: searchSources,
    thinking: thinking,
    deepthinkEffort: d.deepthink_effort || (deepthinkSent ? pillEffort : null),
    // §91 (reconciliation): the server owns the honesty note
    // when it reports a deepthink_status — the note is already
    // in the reply text, so adding the client generic note
    // would show it twice. The generic note is only a backstop
    // for a server that reports no status at all (Stage C:
    // that includes "not_attempted" — a status, so no note).
    deepthinkNote: (!thinking && deepthinkSent && !dtStatus) ? t("deepthink_no_thinking") : null,
    // §98 (C3): stale_context rides on the message so the
    // renderer can note it; absent/false = no note.
    staleContext: d.stale_context === true || (d.data && d.data.stale_context) === true,
    // Stage F10: the stream failed and the answer arrived
    // via the non-stream fallback — the renderer notes it
    // honestly instead of pretending it streamed.
    streamFallback: streamFailed,
    meta: null,
    kind: KIND_FOR_MODE[storedMode] || null,
  };
  // Badge the conversation on `chat_mode`. The response's `mode`
  // keeps its OLD meaning (the tool mode: "llm" /
  // "rule-based-fallback" / "free") and must never be used here.
  msgOpts.mode = storedMode;
  // §92 (tool): the server echoes the TOOL mode back as
  // chat_mode — never let that re-badge the thread or flip
  // currentMode to translate / summarize.
  if (!opts.toolMode && d.chat_mode && allModes().some((m) => m.id === d.chat_mode)) {
    msgOpts.mode = d.chat_mode;
    if (d.chat_mode !== storedMode) { currentMode = d.chat_mode; applyModeUI(); refreshTutorActions(); }
  }
  // §94 (item 7): a free fallback stamped with the thread's
  // mode keeps its honest provenance — the answer came from
  // model knowledge, so its source stays "free" even though
  // its mode is the thread's (the in-chat badge keeps saying
  // Free chat; only the thread badge follows the mode).
  // §95 (item 2): "free" is the label only when the answer
  // really came from model knowledge. A toolMode-free send
  // whose effective source was search carries force_search,
  // and its reply carries search.used — that answer is web
  // knowledge, so it keeps the "web" label the ternary above
  // gave it instead of being clobbered to "free".
  if (opts.toolMode === "free" && storedMode !== "free" && !(search && search.used)) msgOpts.source = "free";
  // §96 (Group F item 3): a composer tool's reply must
  // reflect the tool, never a web or RAG badge it did not
  // earn — even if the server searched anyway, the reply is a
  // summary/translation of pasted text. The renderer then
  // badges it by its own mode (the in-chat badge), with no
  // sources list and no grounded badge.
  if (isComposerTool) { msgOpts.source = null; msgOpts.grounding = null; msgOpts.sources = null; }
  // Stage F10: a caller may stamp the reply's source
  // explicitly — the free-mode simplify shortcut rides as a
  // simplify tool send (streamed) but keeps its "المبسّط"
  // badge instead of the composer's null source.
  if (opts.source) msgOpts.source = opts.source;
  if (d.scope) msgOpts.scope = d.scope;
  if (mode === "voice" && !opts.noSpeak) msgOpts.speak = true;
  let replyText = d.reply || t("tut_no_reply");
  // §86: the client-side free fallback after a RAG abstention
  // with the pill ON carries the same marker the server's
  // /qa/ask free fallback prepends — the documents did not
  // cover this question, so the answer is free knowledge.
  if (opts.freeFallbackMarker) replyText = documentsFallbackMarker(text) + "\n\n" + replyText;
  // Quiz flow: the generate step returns data.quiz, each grade
  // returns data.evaluation + data.quiz.
  const quiz = d.data && d.data.quiz;
  const ev = d.data && d.data.evaluation;
  if (ev) {
    const fb = ev.feedback ? String(ev.feedback) : "";
    const sc = (typeof ev.score === "number" && typeof ev.total === "number") ? (" (" + ev.score + "/" + ev.total + ")") : "";
    const mark = ev.correct === true ? "✓ " : (ev.correct === false ? "✗ " : "");
    // §95 (item 1): _node_grade already builds the reply from
    // the feedback (reply = feedback + the next question), so
    // appending the evaluation block again showed the same
    // feedback text twice. Append only what the reply does not
    // already contain: the feedback when it is absent, the
    // score when it is absent (the server reply never carries
    // the score, so it still renders), the summary when it is
    // absent. Substring checks, never a comparison against
    // fixed wording.
    const fbInReply = !!fb && replyText.indexOf(fb) !== -1;
    if (!fbInReply && (fb || sc)) replyText += "\n\n" + mark + fb + sc;
    else if (fbInReply && sc && replyText.indexOf(sc) === -1) replyText += "\n\n" + mark + sc;
    if (ev.summary && replyText.indexOf(ev.summary) === -1) replyText += "\n" + ev.summary;
  }
  if (quiz && Array.isArray(quiz.questions) && quiz.questions.length) {
    const firstQ = quizQuestionText(quiz.questions[0]);
    if (firstQ && replyText.indexOf(firstQ) === -1) {
      replyText += "\n\n" + quiz.questions.map((q, i) => formatQuizQuestion(q, i)).filter(Boolean).join("\n\n");
    }
  }
  addChatMsg("bot", replyText, msgOpts);
  // Change 5: the voice reply is spoken in the language the
  // server used for it (d.language when present) — never a
  // hardcoded en-US. speakReply() tries the server Orpheus
  // voice first for short replies (§86) and falls back to
  // the browser voice; speakText() detects from the text when
  // no language is given.
  // §93: opts.noSpeak — the live-voice loop speaks the reply
  // itself via speakReplyAwait (completion-tracked /tts); the
  // legacy mode="voice" auto-speak below stays as it is.
  if (mode === "voice" && d.reply && !opts.noSpeak) speakReply(d.reply, d.language || null);
  if (mode === "free" || mode === "documents" || mode === "voice") maybeExtractMemories(text);
  // §86: the rendered reply rides along so a caller that fell
  // back to the RAG path (voice mode) can speak it.
  return { needsDocuments: false, reply: replyText };
}
async function askTutorChat(text, context, opts) {
  return askAgentChat(text, Object.assign({}, opts || {}, { mode: currentMode, context: context || null }));
}
// §107: notebook follow-up intents — a short message that
// modifies the previous Studio action instead of asking a
// new document question. "عايزة بالعربي" after an audio
// overview regenerates that overview in Arabic; it is NOT a
// new RAG question (the old path sent it to /qa/ask, which
// refused it as an ungrounded question).
//
// Intent-based, not a topic pattern list: the decision is
// structural — (1) the thread's latest bot message is an
// action output, (2) the message is terse, (3) it asks
// nothing (no question mark), (4) after stripping the
// modification's own words (the dimension it names +
// request scaffolding + words of the action's own topic)
// nothing of substance remains. The vocabularies below are
// the feature's own value domain — the dimensions a
// modification can name (language × length × redo) and the
// grammatical scaffolding of a request (want-verbs,
// politeness, pronouns, degree words, references to the
// output itself) — not topic keywords. Pure functions: the
// harness asserts them on listed AND unlisted phrasings.
const FOLLOWUP_LANG_AR = ["بالعربي", "بالعربية", "عربي", "العربية", "arabic", "in arabic"];
const FOLLOWUP_LANG_EN = ["بالإنجليزي", "بالإنجليزية", "إنجليزي", "الإنجليزية", "english", "in english"];
const FOLLOWUP_LEN_SHORT = ["اختصر", "مختصر", "أقصر", "أصغر", "shorter", "brief", "short"];
const FOLLOWUP_LEN_LONG = ["أطول", "أكثر تفصيلا", "longer", "more detail", "long"];
const FOLLOWUP_REDO = ["تاني", "مرة تانية", "أعد", "أعيد", "عيد", "again", "repeat", "redo"];
const FOLLOWUP_SCAFFOLD = [
  "عايز", "عايزة", "عاوز", "عاوزة", "عايزه", "عايزها", "عايزاه", "عايزين", "عاوزاه",
  "خلي", "خليه", "خليها", "ممكن", "please", "would you",
  "ده", "دي", "دا", "هذا", "هذه", "ذلك", "this", "that", "it", "ه", "ها",
  "أكتر", "أكثر", "أقل", "شوية", "more", "less",
  "الملخص", "ملخص", "الشرح", "شرح", "الصوت", "الملف", "التسجيل", "الصوتي",
  "overview", "audio", "summary", "recording",
  // A lone "و" joins two dimensions ("بالعربي و مختصر") —
  // it is a conjunction, never substance. A "و" prefixed to
  // a word is stripped by _followUpWords below.
  "و",
];
function _followUpNormalize(text) {
  return String(text || "").toLowerCase()
    .replace(/[ً-ْٰ]/g, "") // Arabic diacritics
    .replace(/[^a-z0-9\u0600-\u06ff\u0750-\u077f\s]/g, " ")
    .replace(/\s+/g, " ").trim();
}
function _followUpWords(text) {
  const n = _followUpNormalize(text);
  if (!n) return [];
  // Arabic clitic "و" (and) glued to a word — "وإنجليزي",
  // "وعايزة" — is stripped so the word matches the
  // vocabularies; a lone "و" is scaffolding (see above).
  // The same normalisation runs on the action's topic, so
  // both sides compare stripped.
  return n.split(" ").map((w) => (w.length > 1 && w.charAt(0) === "و") ? w.slice(1) : w);
}
function _followUpHasPhrase(normSpaced, phrase) {
  return (" " + normSpaced + " ").indexOf(" " + phrase + " ") !== -1;
}
function lastNotebookAction(msgs) {
  if (!Array.isArray(msgs)) return null;
  for (let i = msgs.length - 1; i >= 0; i--) {
    const m = msgs[i];
    if (!m || m.who !== "bot") continue;
    // The latest bot message decides: an action output is a
    // follow-up target; any other reply means the user has
    // moved on (do NOT scan further back).
    if (m.kind === "audio" || m.mode === "audio_overview" || m.chat_mode === "audio_overview") {
      return { kind: "audio_overview", topic: (m.topic || null), notebookId: (m.notebookId || null), lang: (m.lang || null) };
    }
    return null;
  }
  return null;
}
function classifyNotebookFollowUp(text, lastAction) {
  if (!lastAction || lastAction.kind !== "audio_overview") return null;
  const clean = String(text || "").trim();
  if (!clean || clean.length > 80) return null;
  if (/[؟?]/.test(clean)) return null;
  const words = _followUpWords(clean);
  if (!words.length || words.length > 8) return null;
  const norm = words.join(" ");
  // Multi-word dimensions first ("in arabic", "مرة تانية",
  // "more detail") so their words are consumed as one unit.
  const consumed = new Set();
  const takePhrase = (phrase) => {
    if (_followUpHasPhrase(norm, phrase)) {
      phrase.split(" ").forEach((w) => consumed.add(w));
      return true;
    }
    return false;
  };
  let langAr = false, langEn = false, shortHit = false, longHit = false, redoHit = false;
  if (takePhrase("in arabic")) langAr = true;
  if (takePhrase("in english")) langEn = true;
  if (takePhrase("مرة تانية")) redoHit = true;
  if (takePhrase("أكثر تفصيلا")) longHit = true;
  if (takePhrase("more detail")) longHit = true;
  // Multi-word scaffolding ("can you", "a bit") is consumed
  // the same way, so its words do not count as substance.
  takePhrase("can you");
  takePhrase("could you");
  takePhrase("would you");
  takePhrase("a bit");
  const has = (list) => words.some((w) => list.indexOf(w) !== -1);
  if (has(FOLLOWUP_LANG_AR)) langAr = true;
  if (has(FOLLOWUP_LANG_EN)) langEn = true;
  if (has(FOLLOWUP_LEN_SHORT)) shortHit = true;
  if (has(FOLLOWUP_LEN_LONG)) longHit = true;
  if (has(FOLLOWUP_REDO)) redoHit = true;
  if (langAr && langEn) return null; // both languages named — ambiguous
  if (shortHit && longHit) return null; // both lengths named — ambiguous
  const lang = langAr ? "ar" : (langEn ? "en" : null);
  const length = shortHit ? "short" : (longHit ? "long" : null);
  if (!lang && !length && !redoHit) return null; // no modification dimension
  // Strip the dimension's words, the request scaffolding,
  // and the action's own topic words; anything left is
  // substance (a new request about something else).
  const topicWords = new Set(_followUpWords(lastAction.topic || ""));
  const dimWords = new Set([...FOLLOWUP_LANG_AR, ...FOLLOWUP_LANG_EN, ...FOLLOWUP_LEN_SHORT, ...FOLLOWUP_LEN_LONG, ...FOLLOWUP_REDO]);
  const scaffold = new Set(FOLLOWUP_SCAFFOLD);
  for (const w of words) {
    if (consumed.has(w) || dimWords.has(w) || scaffold.has(w) || topicWords.has(w)) continue;
    return null;
  }
  return { kind: "audio_overview", lang, length, redo: redoHit, topic: lastAction.topic || null, notebookId: lastAction.notebookId || null };
}
async function routeText(text, opts) {
  opts = opts || {};
  // §88 (item 5): a resumed / in-flight send carries its
  // thread (and mode / notebook scope) with it, so its reply
  // lands in that thread even when another thread is open.
  const tid = opts.threadId || null;
  // undefined = use the live scope (a normal send); a value
  // (id or null) = the resumed send's recorded scope.
  const nbId = opts.notebookId;
  const mode = opts.mode || currentMode;
  // §107: notebook follow-up — a short message that modifies
  // the previous Studio action (audio overview) re-runs that
  // action with the new constraint instead of going to /qa/ask
  // (which would refuse it as an ungrounded question).
  // Notebook scope only, before the mode dispatch so it
  // works whatever mode the thread is in. The topic is the
  // action's own topic (an auto-fill, never a language
  // instruction), and the classifier's lang/length ride as
  // explicit constraints.
  if (currentScope.type === "notebook" || nbId) {
    const act = lastNotebookAction(chatMsgs);
    const follow = act ? classifyNotebookFollowUp(text, act) : null;
    if (follow) {
      await runUnifiedAudio(follow.topic || chatTitle(chatMsgs) || null, tid, follow.notebookId || nbId, { lang: follow.lang || undefined, length: follow.length || undefined, topic_source: "title" });
      return;
    }
  }
  // Libraries mode (2026-12-08): the mode IS the toggle — a
  // message sent while the current mode is "libraries" goes
  // to the live Shamela / Turath endpoints instead of the
  // mode's normal path (same detour pattern as the Documents
  // pill). The thread's mode is stamped on the reply, never
  // rewritten. Branching on `mode` (not currentMode) keeps a
  // resumed libraries send on the libraries path even if the
  // user switched modes mid-flight.
  if (mode === "libraries") { await sendLibraries(text, { threadId: tid, mode, libMode: opts.libMode, libScope: opts.libScope, libBookId: opts.libBookId }); return; }
  if (mode === "free") {
    if (isSimplifyAsk(text)) {
      // Stage F10: the shortcut used to call /learn/simplify
      // directly — one non-streamed call whose validated
      // output cannot stream token-by-token (its per-sentence
      // validation runs after generation, so raw tokens would
      // show text the validator then discards). It now rides
      // the agent's simplify node, which streams through
      // /agent/chat/stream — the same simplify behaviour as
      // the simplify mode, stamped "simplify" in a free
      // thread (toolMode keeps the thread's mode).
      await askAgentChat(text, { mode: "free", toolMode: "simplify", threadId: tid, source: "simplify" });
      return;
    }
    if (supabaseCfg && supabaseCfg.supabase_configured && !isSignedIn()) {
      // §86: the Documents pill can still route this through
      // the RAG path (the server returns needs_documents) —
      // honour it, so a signed-out pill-ON message is not
      // silently swallowed (routeDocuments falls back to the
      // free chat when there is no library to search).
      const r0 = await askAgentChat(text, { mode: "free", threadId: tid });
      if (r0 && r0.needsDocuments) await routeDocuments(text, { mode: "free", freeFallback: pillDocuments, forceLibrary: true, threadId: tid });
      return;
    }
    // Search pill ON: force a web search for this message — skip
    // the RAG attempt and go straight to the free chat, which
    // carries force_search. Pill OFF keeps the current behaviour.
    if (pillSearch) {
      await askAgentChat(text, { mode: "free", threadId: tid });
      return;
    }
    // §86: Documents pill ON — documents-first. askAgentChat
    // carries use_documents; the server answers memory intents
    // from memory and returns needs_documents for the rest, and
    // the caller runs the library search with a free fallback
    // (whole library: no notebook picker outside Documents
    // mode). Pill OFF keeps the decision-81 behaviour below.
    if (pillDocuments) {
      // §91: this caller runs the library search itself, so
      // it opts into receiving needsDocuments (every other
      // caller gets askAgentChat's auto-retry instead).
      const r = await askAgentChat(text, { mode: "free", threadId: tid, handleNeedsDocuments: true });
      if (r && r.needsDocuments) await routeDocuments(text, { mode: "free", freeFallback: true, forceLibrary: true, threadId: tid });
      return;
    }
    // Decision 81: the main chat is free by default — the
    // library is searched only when the mode is Documents, or
    // when the message itself is about the user's documents
    // (the server's smart router decides; askAgentChat sends
    // check_documents and reports needsDocuments).
    // §100 (Fix 1, live 2026-12-07): an EXPLICIT model pick
    // wins over the router — with الموديل explicitly selected
    // the message is never routed to RAG, so no check_documents
    // rides on it and the router cannot override the pick. A
    // fresh / default user (no explicit pick) keeps the
    // Decision 81 behaviour below.
    const explicitModel = sourceExplicit && sourceSel === "model";
    const checked = await askAgentChat(text, { mode: "free", checkDocuments: !explicitModel, threadId: tid, handleNeedsDocuments: true });
    if (checked && checked.needsDocuments) {
      await routeDocuments(text, { mode: "free", notebookId: nbId, forceLibrary: !!opts.forceLibrary, threadId: tid });
    }
    return;
  }
  if (mode === "tutor") {
    // Strict tutor: no memories, no free fallback. Search IS
    // allowed (§100 Item 4) and DeepThink IS allowed (§101
    // item 2) — both picks ride via askAgentChat below.
    // §86: the one exception is the Documents pill, which the
    // server cannot honour in the tutor (it never reaches the
    // free node) — so the client runs the documents-first call
    // directly for that message, whole library, free fallback.
    // Pill OFF keeps the strict tutor exactly as before.
    if (pillDocuments) {
      await routeDocuments(text, { mode: "tutor", freeFallback: true, forceLibrary: true, threadId: tid });
      return;
    }
    await askAgentChat(text, { mode: "tutor", threadId: tid });
    return;
  }
  if (mode === "documents") {
    // §86: the toggle defaults ON here; OFF means a free answer
    // with NO retrieval at all for that message (decision 81
    // intact — the library is searched only when asked).
    // §95 (item 2): the source selector governs only the
    // retrieval flags, never the message's mode. An explicit
    // search/model pick in Documents mode used to send the
    // message as mode "free", flipping the badge, the page
    // title and the answer to free. Send with the thread mode
    // stamped and the wire mode free (the §94 pattern in
    // routeDocuments): the answer is honestly labelled model
    // knowledge (or web search when that source was picked),
    // and the thread stays a documents thread.
    if (!pillDocuments) {
      await askAgentChat(text, { mode: "documents", toolMode: "free", threadId: tid });
      return;
    }
    await routeDocuments(text, { mode: "documents", freeFallback: true, notebookId: nbId, forceLibrary: !!opts.forceLibrary, threadId: tid });
    return;
  }
  if (mode === "simplify") {
    // Change 7: the passage is the message; the level rides
    // as simplify_level on the /agent/chat body (askAgentChat
    // adds it). This does NOT take the free-chat shortcut
    // (isSimplifyAsk -> /learn/simplify with a fixed age
    // group) — the mode, the level and chat_mode are the
    // contract here.
    await askAgentChat(text, { mode: "simplify", threadId: tid });
    return;
  }
  // Deep research, flashcards and audio overview NEVER go to
  // /agent/chat — the server answers those with a mode_marker
  // redirect there. The real endpoints take the topic directly
  // (notebook_id only when a notebook is scoped).
  // §86: with the Documents pill ON the message is answered
  // documents-first instead (whole library, free fallback) —
  // those endpoints take no free-text context, so feeding them
  // the chunks would need a contract change; the uniform
  // documents-first answer is the pill's behaviour in every
  // mode, and the endpoint runs again once the pill is off.
  // §94 (item 8): deep research NEVER takes a forced source
  // — it always uses web + library, and the stored source
  // selector must not leak a stale pick into it. The old
  // pillDocuments detour answered a research ask
  // documents-first whenever the derived pill flag was stale
  // (a resumed deep_research send replayed while the current
  // mode still carried a documents pick took the detour) —
  // the research endpoint runs here unconditionally.
  if (mode === "deep_research") {
    await runUnifiedResearch(text, tid, nbId);
    return;
  }
  if (mode === "flashcards") {
    if (pillDocuments) { await routeDocuments(text, { mode, freeFallback: true, forceLibrary: true, threadId: tid }); return; }
    await runUnifiedFlashcards(text, tid, nbId);
    return;
  }
  if (mode === "audio_overview") {
    if (pillDocuments) { await routeDocuments(text, { mode, freeFallback: true, forceLibrary: true, threadId: tid }); return; }
    await runUnifiedAudio(text, tid, nbId);
    return;
  }
  // Prompt modes (quiz, study_plan, writing, summarize,
  // translate, socratic, voice, deep_research on the library):
  // one /agent/chat call with the mode; notebook context is
  // attached by askAgentChat when a notebook is scoped.
  // §86: with the Documents pill ON the server returns
  // needs_documents for these modes too (use_documents rides
  // on the message) — run the library search with a free
  // fallback instead of the mode's chain for this message.
  // Voice speaks the documents-first answer, as it would its
  // own reply — short answers via the server Orpheus voice
  // first (§86), longer ones via the browser voice.
  // §91: this caller runs the library search itself, so it
  // opts into receiving needsDocuments (see askAgentChat).
  const r = await askAgentChat(text, { mode, threadId: tid, handleNeedsDocuments: true });
  if (r && r.needsDocuments) {
    const ans = await routeDocuments(text, { mode, freeFallback: pillDocuments, forceLibrary: true, threadId: tid });
    if (mode === "voice" && ans) speakReply(ans, null);
  }
}
// Documents mode (and the notebook chat): the library search,
// run only when the user asked for it. A RAG abstention falls
// back to the free chat with the retrieved context when it is
// relevant — except in a notebook scope, where the abstention
// IS the honest answer and never falls back (check 28b).
// §86 (Documents pill): opts.freeFallback sends free_fallback
// on /qa/ask — the server answers freely with the marker
// instead of abstaining. opts.forceLibrary scopes the search
// to the whole library even when a notebook is picked (the
// scope rule: only Documents mode uses the scope picker).
// Stage F10: opts.materialContext is an attached file's
// extracted text — working material that rides UNGATED into
// the free fallback (the attachment itself is the relevance
// signal); the relevance gate only decides about retrieved
// chunks when there is no material.
// Returns the rendered answer text (or null when the answer
// came from a free-chat fallback that rendered itself), so
// voice mode can speak it.
async function routeDocuments(text, opts) {
  opts = opts || {};
  const tid = opts.threadId || null;
  const freeFallback = !!opts.freeFallback;
  // §94 (item 7): the mode the free-fallback replies are
  // stamped with — the mode the user asked in (the thread's
  // mode), passed in by the caller. A free fallback inside a
  // documents thread is a free ANSWER, but the thread stays a
  // documents thread: stamping the reply "free" flipped the
  // history badge to Free chat on the next render/reload.
  // The request still goes out as a free ask (toolMode
  // "free" — the §92 tool mechanism); only the stamp
  // follows the thread. Defaults to "free" for callers that
  // never pass a mode (a free-mode send).
  // §95 (item 2): the same stamp covers the DIRECT RAG
  // answers below — they used to hardcode mode "documents",
  // so a RAG answer inside a tutor / flashcards / audio /
  // prompt-mode thread re-badged that thread to Documents.
  // The retrieval source (the library) is carried by
  // source "rag" on the message, never by its mode.
  const threadMode = (typeof opts.mode === "string" && opts.mode.trim()) ? opts.mode.trim() : "free";
  const nbId = opts.forceLibrary ? null : (opts.notebookId || (currentScope.type === "notebook" ? currentScope.notebookId : null));
  const noFallback = !!opts.noFallback || !!nbId;
  let docs = null;
  // Perf §3.4b: the documents list is already in memory
  // (_lastDocs, refreshed by loadDocs() after every upload) —
  // the pre-call re-fetched it before every RAG turn. Only
  // when nothing was ever loaded (a failed load at startup)
  // fetch once, and keep it for the next turn.
  docs = _lastDocs;
  if (!docs) {
    try { docs = await api("/qa/documents?limit=100"); _lastDocs = docs; } catch (e) { docs = null; }
  }
  if (docs && docs.total_documents) {
    try {
      const body = { question: text };
      if (nbId) { body.notebook_id = nbId; body.scope = { type: "notebook", notebook_id: nbId }; }
      else body.scope = { type: "library" };
      if (freeFallback) body.free_fallback = true;
      // Stage F10 (session context): the thread's recent
      // user messages ride along so /qa/ask answers in the
      // session's language (F9's language.py), not the
      // current question's script alone.
      body.session_messages = sessionUserMessages();
      // Perf §3.4a: stream the answer like /agent/chat above
      // — token deltas into the pending bubble, the `done`
      // payload processed exactly like the non-stream response
      // below; ANY stream failure falls back to /qa/ask.
      let d = null;
      const acc = { text: "", threadId: tid, mode: threadMode };
      let streamFailed = false;
      try {
        d = await streamJsonEvents("/qa/ask/stream", body, (type, data) => { if (type === "progress") sseChatProgress(acc, tid, type, data); else sseChatToken(acc, tid, type, data); });
      } catch (e) {
        // Perf §106 (F-106-4) + Stage F10: see askAgentChat
        // — the fallback must leave a trace, and the reply
        // is stamped streamFallback so the bubble notes it.
        streamFailed = true;
        noteStreamFailure("/qa/ask/stream", e);
        try {
          d = await api("/qa/ask", { method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body) });
        } finally {
          hideStreamBubble();
        }
      }
      hideStreamBubble();
      // §86: the server's free fallback already carries the
      // marker in the answer text — render it as-is, with no
      // abstention check (a free answer is never an abstention).
      if (d && d.free_fallback === true) {
        addChatMsg("bot", d.answer, { source: "free", citations: d.citations || [], meta: d.mode || null, mode: threadMode, threadId: tid, staleContext: d.stale_context === true, streamFallback: streamFailed });
        maybeExtractMemories(text);
        return d.answer;
      }
      if (!isRagAbstention(d)) {
        // §100 (F-07): a derived number in this grounded
        // answer carries the "unsourced" mark (checked
        // against the retrieved chunks it was generated
        // from). The free-fallback branch above is NOT
        // marked — it is labelled model knowledge, not a
        // grounded answer.
        const marked = markUnsourcedNumbers(d.answer, d.retrieved);
        addChatMsg("bot", marked, { source: "rag", citations: d.citations || [], meta: d.mode || null, mode: threadMode, threadId: tid, staleContext: d.stale_context === true, streamFallback: streamFailed });
        maybeExtractMemories(text);
        return marked;
      }
      // §86: with the pill ON the abstention is NEVER shown —
      // not even in a notebook scope (check 28b's "the
      // abstention IS the honest answer" applies only when the
      // pill is OFF). Fall back to the free chat with the
      // marker, like the server's free fallback. This branch
      // is defence-in-depth: a server with free_fallback
      // support never returns an abstention for a pill-ON
      // message, but an older deployment might.
      if (freeFallback) {
        // §91: a free fallback after a documents attempt is a
        // PLAIN free ask — it must not carry use_documents
        // (that would just get needs_documents back and cost
        // a second call; the retry in askAgentChat is only the
        // safety net for callers that forget this flag).
        // §94 (item 7): sent as free, stamped with the
        // thread's mode (see threadMode above). Stage F10:
        // opts.materialContext (an attached file's text) is
        // working material — it rides UNGATED; only when
        // there is none does the relevance gate decide
        // whether the retrieved chunks ride along.
        const fb = await askAgentChat(text, { mode: threadMode, toolMode: "free", context: opts.materialContext || (docContextRelevant(text, d) ? ragContext(d) : null), freeFallbackMarker: true, threadId: tid, noDocuments: true });
        return (fb && fb.reply) || null;
      }
      if (noFallback) {
        addChatMsg("bot", d.answer, { source: "rag", citations: d.citations || [], meta: d.mode || null, mode: threadMode, threadId: tid, streamFallback: streamFailed });
        return d.answer;
      }
      // §94 (item 7): sent as free, stamped with the
      // thread's mode (see threadMode above).
      const fb2 = await askAgentChat(text, { mode: threadMode, toolMode: "free", context: opts.materialContext || (docContextRelevant(text, d) ? ragContext(d) : null), threadId: tid, noDocuments: true });
      return (fb2 && fb2.reply) || null;
    } catch (e) {
      if (noFallback) {
        addChatMsg("bot", (e && e.signedOut) ? t("auth_need_sign_in") : t("tut_error") + (e.message || String(e)), { threadId: tid });
        return null;
      }
    }
  } else if (noFallback) {
    addChatMsg("bot", t("nb_no_docs"), { threadId: tid });
    return null;
  }
  // §94 (item 7): sent as free, stamped with the thread's
  // mode (see threadMode above).
  const fb3 = await askAgentChat(text, { mode: threadMode, toolMode: "free", threadId: tid, noDocuments: true });
  return (fb3 && fb3.reply) || null;
}
async function askRag(text, opts) {
  return routeDocuments(text, opts || {});
}
// §108 (composer): the input is an auto-growing textarea —
// one row by default, growing with content up to ~5 lines
// (~150px), then scrolling internally. Reset to "auto" first
// so it can shrink again; an empty value stays one row. The
// scrollHeight > 0 guard keeps jsdom (scrollHeight 0) from
// collapsing the field to 0px.
const CHAT_INPUT_MAX_HEIGHT = 150;
function fitChatInput() {
  const el = $("chat-input");
  if (!el) return;
  el.style.height = "auto";
  if (el.value && el.scrollHeight > 0) el.style.height = Math.min(el.scrollHeight, CHAT_INPUT_MAX_HEIGHT) + "px";
}
async function sendChat() {
  // §88 (items 3 + 5): the busy flag is per-thread and is set
  // BEFORE the user bubble renders — the old code rendered
  // first and set the global flag after, so a second
  // invocation in the gap could add the bubble twice, and the
  // global flag blocked every other chat's send button while
  // one reply generated. threadId is captured up front and
  // rides through the whole pipeline, so the reply lands in
  // this thread even if the user switches threads mid-flight.
  const threadId = chatId;
  if (busyThreads.has(threadId)) return;
  const input = $("chat-input");
  const text = input.value.trim();
  const file = chatFile;
  if (!text && !file) { addChatMsg("bot", t("chat_err_empty")); return; }
  let userText = text;
  if (file) userText = (userText ? userText + "\n" : "") + t("chat_attached_file", { name: file.name });
  busyThreads.add(threadId);
  refreshSendButton();
  if (!file) savePendingSend(Object.assign({ threadId, text, mode: currentMode, scope: { type: currentScope.type, notebookId: currentScope.notebookId || null }, startedAt: Date.now() },
    // Stage F9: a libraries send records its sub-mode /
    // scope / book, so a reload resumes the exact turn the
    // user sent (not whatever the bar shows afterwards).
    currentMode === "libraries" ? { libMode, libScope, libBookId: libBookId() } : {}));
  // Change 2: the mode is a property of the MESSAGE — stamp
  // the mode this message is sent in onto the stored message.
  addChatMsg("user", userText, { mode: currentMode, threadId });
  input.value = "";
  fitChatInput();
  clearChatFile();
  const typing = addChatTyping(threadId);
  try {
    if (!file && isRememberAsk(text)) {
      typing.remove();
      await handleRememberAsk(text, threadId);
      return;
    }
    if (file && isImageFile(file)) {
      typing.remove();
      addChatMsg("bot", t("chat_img_phase2", { name: file.name }), { threadId });
      if (text) { const t2 = addChatTyping(threadId); try { await routeText(text, { threadId }); } finally { t2.remove(); } }
      return;
    }
    if (file && isAudioFile(file)) {
      let sendFile = file;
      if (![".wav", ".mp3"].includes(fileExt(file.name))) {
        try { sendFile = new File([await blobToWav16k(file)], file.name.replace(/\.[^.]+$/, "") + ".wav", { type: "audio/wav" }); }
        catch (e) { typing.remove(); addChatMsg("bot", t("chat_audio_convert_failed", { name: file.name }), { threadId }); return; }
      }
      let job;
      try { job = await transcribeAudioFile(sendFile); }
      catch (e) { typing.remove(); addChatMsg("bot", t("tut_error") + (e.message || String(e)), { threadId }); return; }
      typing.remove();
      const transcript = (job.result && job.result.transcript) || "";
      addChatMsg("bot", t("chat_transcript_of", { name: file.name }) + "\n" + (transcript || t("aud_empty")), { source: "transcript", threadId });
      const effective = [transcript, text].filter(Boolean).join(" ");
      if (!effective) return;
      const t2 = addChatTyping(threadId);
      try { await routeText(effective, { threadId }); } finally { t2.remove(); }
      return;
    }
    // Stage C (item 5d): code files upload as document
    // sources exactly like .pdf/.txt (the server decodes
    // them as UTF-8 through the same path) — without this
    // the accepted attachment was silently ignored.
    if (file && (isDocFile(file) || isCodeFile(file))) {
      if (supabaseCfg && supabaseCfg.supabase_configured && !isSignedIn()) {
        typing.remove();
        addChatMsg("bot", t("auth_need_sign_in"), { threadId });
        return;
      }
      const fd = new FormData(); fd.append("files", file);
      let up;
      try { up = await api("/qa/upload", { method: "POST", body: fd }); }
      catch (e) { typing.remove(); addChatMsg("bot", (e && e.signedOut) ? t("auth_need_sign_in") : t("tut_error") + (e.message || String(e)), { threadId }); return; }
      typing.remove();
      // Stage F10 (attachments as working material): the
      // upload returns the file's extracted text
      // (up.text, capped 12,000 chars) — cache it per
      // thread so this turn AND its follow-ups carry the
      // file as working material. The library snapshot is
      // stale after an upload: force the re-fetch so the
      // RAG path below sees the new document.
      _lastDocs = null;
      const material = (up && up.text) ? { text: up.text, source: file.name } : null;
      if (material) rememberAttachedMaterial(threadId, material.text, material.source);
      if (!text) {
        addChatMsg("bot", t("chat_uploaded_noq", { name: file.name, c: up.chunks_indexed }), { threadId });
        return;
      }
      const t2 = addChatTyping(threadId);
      try {
        // Stage F10: the file is MATERIAL, not only a
        // document to ask questions about. A generative
        // task (write / explain / code / ...) gets the
        // file's text as the agent's working material
        // with NO relevance gate — the attachment itself
        // is the relevance signal — so a CV attached in
        // Writing mode produces a letter from the CV's
        // facts, never a [Your Name] template. The RAG
        // path stays for questions ABOUT the document
        // (documents / free / research / ... modes).
        if (material && ["writing", "tutor", "coding", "voice", "summarize", "translate", "quiz", "study_plan", "socratic"].includes(currentMode)) {
          await askAgentChat(text, { mode: currentMode, context: material, threadId, noDocuments: true });
        } else {
          await routeDocuments(text, { mode: currentMode, freeFallback: currentMode === "documents" ? true : pillDocuments, forceLibrary: true, threadId, materialContext: material });
        }
      } catch (e) { addChatMsg("bot", t("tut_error") + (e.message || String(e)), { threadId }); }
      finally { t2.remove(); }
      return;
    }
    try { await routeText(text, { threadId }); } finally { typing.remove(); }
  } catch (e) {
    typing.remove();
    addChatMsg("bot", t("tut_error") + (e.message || String(e)), { threadId });
  } finally {
    busyThreads.delete(threadId);
    clearPendingSend(threadId);
    refreshSendButton();
  }
}
// §88 (item 5): recover a send that was in flight when the
// page reloaded. The pending record holds the thread, the
// text, the mode and the scope; the user bubble is already in
// that thread, so the recovery re-runs only the generation —
// never a second bubble. Modes whose server state is not
// safe to replay (tutor, quiz: a repeated answer could be
// graded twice) are NOT auto-resumed — the thread gets an
// interrupted notice instead, and the user retries by sending
// again. File sends were never persisted (the file is gone
// after a reload), so they hit the same notice path only when
// a pending record exists for them — which it never does;
// that limit is documented, not silently papered over.
// §89 defect 2: the notice / error used to go to storage
// only (appendStoredBotMsg), so on the thread that is open
// after a reload the user saw nothing until they reopened
// it; and the record used to be cleared BEFORE the resumed
// generation ran, so a second reload during it lost the
// recovery for good. Notices now go through addChatMsg
// (open thread renders, other threads store), and the record
// stays live until the generation settles.
async function resumePendingSend() {
  let p = null;
  try { p = loadPendingSend(); } catch (e) { return false; }
  if (!p || !p.threadId || !p.text) return false;
  const data = loadStoredChats();
  const rec = data.chats.find((c) => c.id === p.threadId);
  if (!rec || !Array.isArray(rec.msgs)) { clearPendingSend(p.threadId); return false; }
  const userIdx = rec.msgs.map((m) => m.who).lastIndexOf("user");
  if (userIdx < 0) { clearPendingSend(p.threadId); return false; }
  if ((rec.msgs[userIdx].text || "") !== p.text) { clearPendingSend(p.threadId); return false; }
  // Stage C (item 5b): a persisted PARTIAL reply is not an
  // answer — the generation never finished, so the pending
  // send still resumes (and drops the partial first, below,
  // so the fresh reply does not duplicate it).
  if (rec.msgs.slice(userIdx + 1).some((m) => m.who === "bot" && (m.text || "").trim() && !m.partial)) { clearPendingSend(p.threadId); return false; }
  if (!PENDING_RESUME_MODES.includes(p.mode)) {
    addChatMsg("bot", t("chat_interrupted"), { threadId: p.threadId, interrupted: true });
    clearPendingSend(p.threadId);
    return true;
  }
  // Stage F9: a stale record never auto-resumes — the user
  // gets the notice (with its one-tap retry button) instead
  // of a silent re-run of an old, possibly expensive turn.
  if (!isPendingSendFresh(p)) {
    addChatMsg("bot", t("chat_interrupted"), { threadId: p.threadId, interrupted: true });
    clearPendingSend(p.threadId);
    return true;
  }
  busyThreads.add(p.threadId);
  refreshSendButton();
  try {
    // Stage C (item 5b): the resumed generation supersedes
    // any partial persisted before the reload.
    dropStreamPartial(p.threadId);
    await routeText(p.text, { threadId: p.threadId, mode: p.mode || "free",
      notebookId: p.scope && p.scope.type === "notebook" ? p.scope.notebookId : null,
      forceLibrary: !(p.scope && p.scope.type === "notebook"),
      libMode: p.libMode, libScope: p.libScope, libBookId: p.libBookId });
  } catch (e) {
    addChatMsg("bot", t("tut_error") + (e.message || String(e)), { threadId: p.threadId });
  } finally {
    clearPendingSend(p.threadId);
    busyThreads.delete(p.threadId);
    refreshSendButton();
  }
  return true;
}
// §108 (message actions): re-run a message's generation
// WITHOUT adding a second user bubble — the retry, edit-save
// and regenerate actions all funnel here. Modeled on
// resumePendingSend (same guards, same routeText entry, same
// typing-indicator discipline): the busy flag is per-thread,
// the pending-send record is saved so a reload mid-flight
// recovers it, and the reply lands in this thread even if the
// user switches threads. Returns false when nothing was sent
// (busy thread or empty text).
async function resendChatMessage(text, opts) {
  opts = opts || {};
  const threadId = opts.threadId || chatId;
  if (busyThreads.has(threadId)) return false;
  if (!text || !String(text).trim()) return false;
  const mode = opts.mode || currentMode;
  busyThreads.add(threadId);
  refreshSendButton();
  // Stage C (item 5b): a retry / edit-resend supersedes any
  // partial persisted from the interrupted attempt.
  dropStreamPartial(threadId);
  savePendingSend(Object.assign({ threadId, text, mode, scope: { type: currentScope.type, notebookId: currentScope.notebookId || null }, startedAt: Date.now() },
    // Stage F9: see sendChat — a libraries resend records
    // its sub-mode / scope / book for the same resume.
    mode === "libraries" ? { libMode, libScope, libBookId: libBookId() } : {}));
  const typing = addChatTyping(threadId);
  try {
    await routeText(text, { threadId, mode,
      notebookId: opts.notebookId !== undefined ? opts.notebookId : (currentScope && currentScope.type === "notebook" ? currentScope.notebookId : null),
      forceLibrary: opts.forceLibrary });
  } catch (e) {
    addChatMsg("bot", t("tut_error") + (e.message || String(e)), { threadId });
  } finally {
    typing.remove();
    clearPendingSend(threadId);
    busyThreads.delete(threadId);
    refreshSendButton();
  }
  return true;
}
// §92 (part C): tutor actions + listen button.
// (The composer tools row — translate / summarize pills —
// was removed in §97 at the user's instruction; the
// askAgentChat opts.toolMode handling stays, still used by
// the routeDocuments "free" fallbacks.)
// Tutor actions show in tutor mode ONLY. Called from
// setMode's tail and every other place currentMode is
// assigned (openChat / openNotebook / closeNotebookView /
// startNewChat / resetChatForUser / the server-mode echo in
// askAgentChat) — never from applyModeUI.
function refreshTutorActions() {
  const row = $("tutor-actions-row");
  if (row) row.hidden = currentMode !== "tutor";
}
async function sendTutorAction(kind) {
  if (currentMode !== "tutor") return;
  const threadId = chatId;
  if (busyThreads.has(threadId)) return;
  // The topic is the conversation's title (first user
  // message); with no title yet the bare ask lets the tutor
  // ask for the topic. No question count is passed — the
  // quiz starts with the §91 default of 10 questions.
  const topic = chatTitle(chatMsgs);
  const text = kind === "quiz"
    ? (topic ? "اختبرني في " + topic : "اختبرني")
    : (topic ? "اعمل خطة دراسة لـ " + topic : "اعمل خطة دراسة");
  busyThreads.add(threadId);
  refreshSendButton();
  savePendingSend({ threadId, text, mode: "tutor", scope: { type: currentScope.type, notebookId: currentScope.notebookId || null }, startedAt: Date.now() });
  addChatMsg("user", text, { mode: "tutor", threadId });
  const typing = addChatTyping(threadId);
  try {
    await routeText(text, { threadId });
  } catch (e) {
    typing.remove();
    addChatMsg("bot", t("tut_error") + (e.message || String(e)), { threadId });
  } finally {
    typing.remove();
    busyThreads.delete(threadId);
    clearPendingSend(threadId);
    refreshSendButton();
  }
}
// "اسمع الملخص" (Documents mode): the audio overview for the
// current scope — the notebook when one is scoped, else the
// whole library. The topic is the conversation title when
// there is one; runUnifiedAudio falls back to the notebook
// title, else the whole-library meta question (§100 — a null
// topic 400s on the server).
async function sendListenSummary() {
  const btn = $("doc-listen-btn");
  if (!btn || btn.disabled) return;
  const nbId = currentScope.type === "notebook" ? currentScope.notebookId : null;
  btn.disabled = true;
  try {
    await runUnifiedAudio(chatTitle(chatMsgs) || null, chatId, nbId);
  } catch (e) {
    addChatMsg("bot", t("tut_error") + (e.message || String(e)), { threadId: chatId });
  } finally {
    btn.disabled = false;
  }
}
const _tutorQuizBtn = $("tutor-quiz-btn");
if (_tutorQuizBtn) _tutorQuizBtn.addEventListener("click", () => { sendTutorAction("quiz"); });
const _tutorPlanBtn = $("tutor-plan-btn");
if (_tutorPlanBtn) _tutorPlanBtn.addEventListener("click", () => { sendTutorAction("plan"); });
const _docListenBtn = $("doc-listen-btn");
if (_docListenBtn) _docListenBtn.addEventListener("click", () => { sendListenSummary(); });
refreshTutorActions();
refreshScrollBottomBtns();
$("chat-send-btn").addEventListener("click", () => { sendChat(); });
$("chat-input").addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); if (!chatBusy) $("chat-send-btn").click(); } });
$("chat-input").addEventListener("input", fitChatInput);
const pillDt = $("pill-deepthink");
if (pillDt) pillDt.addEventListener("click", () => togglePill("deepthink"));
// §86: the caret opens the level picker WITHOUT toggling the
// pill (so the level can change while DeepThink is on); the
// picker rows choose a level (or Off), and a click outside
// the picker / pill or Escape closes it.
const pillDtCaret = $("pill-deepthink-caret");
if (pillDtCaret) pillDtCaret.addEventListener("click", (ev) => {
  ev.stopPropagation();
  const picker = $("deepthink-effort-picker");
  if (picker && picker.hidden) openEffortPicker(); else closeEffortPicker();
});
const effortPicker = $("deepthink-effort-picker");
if (effortPicker) effortPicker.querySelectorAll("[data-effort]").forEach((b) =>
  b.addEventListener("click", () => setDeepthinkEffort(b.dataset.effort)));
document.addEventListener("click", (ev) => {
  const picker = $("deepthink-effort-picker");
  if (!picker || picker.hidden) return;
  if (picker.contains(ev.target)) return;
  const pill = $("pill-deepthink");
  if (pill && pill.contains(ev.target)) return;
  closeEffortPicker();
});
document.addEventListener("click", (ev) => {
  const menu = $("chat-mic-menu");
  if (!menu || menu.hidden) return;
  if (menu.contains(ev.target)) return;
  const split = $("mic-split");
  if (split && split.contains(ev.target)) return;
  closeMicMenu();
});
document.addEventListener("keydown", (ev) => {
  if (ev.key === "Escape") { closeEffortPicker(); closeMicMenu(true); closeAddSourceSheet(true); }
});
// §92: the source selector segments pick the one source for
// the next message (a disabled segment cannot be picked —
// setSource guards it too).
document.querySelectorAll("#source-selector .source-seg").forEach((b) =>
  b.addEventListener("click", () => setSource(b.dataset.source)));
// §96 (P2-7): arrow keys move across the radiogroup, RTL-aware
// (ArrowRight moves visually right, which is the previous
// segment in RTL). Disabled segments are skipped; the move
// picks the source and focuses the segment.
$("source-selector").addEventListener("keydown", (e) => {
  if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
  const segs = [...document.querySelectorAll("#source-selector .source-seg")].filter((b) => !b.disabled);
  if (segs.length < 2) return;
  const rtl = document.documentElement.dir === "rtl";
  const step = (e.key === "ArrowRight" ? 1 : -1) * (rtl ? -1 : 1);
  const cur = segs.findIndex((b) => b.getAttribute("aria-checked") === "true");
  const next = segs[(cur < 0 ? 0 : cur + step + segs.length) % segs.length];
  e.preventDefault();
  setSource(next.dataset.source);
  next.focus();
});
