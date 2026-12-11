// web/js/composer.js — Phase 3 split of web/index.html (old lines 10427-10785 (minus lines 10451-10452, moved to boot.js)).
// Classic script, defer, load order = file order (see web/index.html).
"use strict";
function addChatTyping(threadId) {
  // §88 (item 5): no typing indicator in a thread the send
  // does not belong to — the caller gets a no-op remover.
  if (threadId && threadId !== chatId) return { remove() {} };
  const key = threadId || "";
  const rec = _chatTypingRecs.get(key);
  if (rec && rec.el.isConnected) {
    rec.count++;
    return { remove() { releaseChatTypingRec(rec); } };
  }
  const log = $("chat-log");
  const div = document.createElement("div");
  div.className = "msg bot typing";
  div.innerHTML = '<span class="dot"></span><span class="dot"></span><span class="dot"></span><span class="typing-label">' + esc(t("tut_typing")) + '</span>';
  const wasNear = logNearBottom(log);
  log.appendChild(div);
  if (wasNear) scrollLogToBottom(log);
  const fresh = { el: div, count: 1, key };
  _chatTypingRecs.set(key, fresh);
  return { remove() { releaseChatTypingRec(fresh); } };
}
function refreshChatTypingLabels() {
  document.querySelectorAll("#chat-log .typing-label").forEach((el) => { el.textContent = t("tut_typing"); });
}

function clearChatFile() {
  chatFile = null;
  $("chat-file").value = "";
  $("chat-attach").hidden = true;
  $("chat-attach-name").textContent = "";
  const hint = $("chat-attach-hint");
  if (hint) hint.hidden = true;
}
$("chat-attach-btn").addEventListener("click", () => $("chat-file").click());
$("chat-file").addEventListener("change", () => {
  const f = $("chat-file").files[0];
  if (!f) return;
  if (!isImageFile(f) && !isDocFile(f) && !isCodeFile(f) && !isAudioFile(f)) {
    addChatMsg("bot", t("chat_err_filetype", { name: f.name }));
    $("chat-file").value = "";
    return;
  }
  chatFile = f;
  $("chat-attach-name").textContent = f.name + " (" + (f.size / 1024).toFixed(0) + " KB)";
  $("chat-attach").hidden = false;
  // §96 (P2-21): image Q&A is not implemented yet — say so in
  // the attach bar before sending, instead of letting the
  // send fail or silently ignore the image. Docs/audio keep
  // working; the picker stays.
  const hint = $("chat-attach-hint");
  if (hint) {
    if (isImageFile(f)) { hint.textContent = t("chat_img_phase2_short"); hint.hidden = false; }
    else hint.hidden = true;
  }
  $("chat-input").focus();
});
$("chat-attach-remove").addEventListener("click", clearChatFile);

let mediaRecorder = null, micChunks = [], micStream = null, micRecording = false;
function refreshChatComposer() {
  const micBtn = $("chat-mic-btn");
  const label = micBtn.querySelector("span");
  if (label) label.textContent = micRecording ? t("chat_mic_stop") : t("chat_mic");
  micBtn.classList.toggle("mic-rec", micRecording);
}
function pickMimeType() {
  if (typeof MediaRecorder === "undefined") return null;
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus", ""];
  for (const mt of candidates) {
    try { if (!mt || MediaRecorder.isTypeSupported(mt)) return mt; } catch (e) {}
  }
  return "";
}
async function blobToWav16k(blob) {
  const AC = window.AudioContext || window.webkitAudioContext;
  if (!AC) throw new Error("no AudioContext");
  const ctx = new AC();
  try {
    if (ctx.resume) { try { await ctx.resume(); } catch (e) {} }
    const buf = await ctx.decodeAudioData(await blob.arrayBuffer());
    const targetRate = 16000;
    const n = buf.length, nCh = buf.numberOfChannels;
    const mono = new Float32Array(n);
    for (let c = 0; c < nCh; c++) {
      const ch = buf.getChannelData(c);
      for (let i = 0; i < n; i++) mono[i] += ch[i] / nCh;
    }
    const ratio = buf.sampleRate / targetRate;
    const outLen = Math.max(1, Math.floor(n / ratio));
    const pcm = new Int16Array(outLen);
    for (let i = 0; i < outLen; i++) {
      const s = Math.max(-1, Math.min(1, mono[Math.min(n - 1, Math.floor(i * ratio))] || 0));
      pcm[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
    }
    const header = new ArrayBuffer(44);
    const v = new DataView(header);
    const wstr = (off, str) => { for (let i = 0; i < str.length; i++) v.setUint8(off + i, str.charCodeAt(i)); };
    wstr(0, "RIFF"); v.setUint32(4, 36 + pcm.length * 2, true); wstr(8, "WAVE");
    wstr(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
    v.setUint32(24, targetRate, true); v.setUint32(28, targetRate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    wstr(36, "data"); v.setUint32(40, pcm.length * 2, true);
    return new Blob([header, pcm.buffer], { type: "audio/wav" });
  } finally {
    if (ctx.close) { try { await ctx.close(); } catch (e) {} }
  }
}
// §97 (item 7): mic menu — the caret beside the one mic
// button opens a chooser (dictation / live voice), following
// the DeepThink effort-picker pattern: popup, closes on a
// choice, on Escape, or on a click outside. The menu is a
// chooser, not a persistent state — no active-mode marking.
// The caret is a sibling of the mic button (not inside it),
// so its click needs no stopPropagation: the document
// handler below ignores clicks inside #mic-split, and the
// effort-picker document handler closes that picker.
function openMicMenu() {
  const menu = $("chat-mic-menu");
  if (!menu) return;
  menu.hidden = false;
  const caret = $("chat-mic-caret");
  if (caret) caret.setAttribute("aria-expanded", "true");
}
function closeMicMenu(focusCaret) {
  const menu = $("chat-mic-menu");
  const wasOpen = !!menu && !menu.hidden;
  if (menu) menu.hidden = true;
  const caret = $("chat-mic-caret");
  if (caret) caret.setAttribute("aria-expanded", "false");
  if (focusCaret && wasOpen && caret) caret.focus();
}
// The main mic tap is dictation (unchanged behaviour:
// record → transcribe into the input for editing, never
// auto-sent). Named so the menu's dictation row can run the
// same flow; closing the menu first covers the case where
// the mic is tapped while the menu is open.
async function startDictation() {
  closeMicMenu();
  if (micRecording) { stopMic(); return; }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === "undefined") {
    addChatMsg("bot", t("chat_mic_unsupported"));
    return;
  }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (e) {
    addChatMsg("bot", t("chat_mic_denied"));
    return;
  }
  const mimeType = pickMimeType();
  try {
    mediaRecorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
  } catch (e) {
    stream.getTracks().forEach((tr) => tr.stop());
    addChatMsg("bot", t("chat_mic_failed"));
    return;
  }
  micStream = stream; micChunks = [];
  mediaRecorder.ondataavailable = (e) => { if (e.data && e.data.size) micChunks.push(e.data); };
  mediaRecorder.onerror = () => { stopMic(); addChatMsg("bot", t("chat_mic_failed")); };
  mediaRecorder.onstop = () => { onMicStopped(); };
  try { mediaRecorder.start(); } catch (e) {
    stream.getTracks().forEach((tr) => tr.stop());
    addChatMsg("bot", t("chat_mic_failed"));
    return;
  }
  micRecording = true;
  refreshChatComposer();
  addChatMsg("bot", t("chat_recording"));
}
$("chat-mic-btn").addEventListener("click", startDictation);
const _micCaretBtn = $("chat-mic-caret");
if (_micCaretBtn) _micCaretBtn.addEventListener("click", () => {
  const menu = $("chat-mic-menu");
  if (menu && menu.hidden) openMicMenu(); else closeMicMenu();
});
document.querySelectorAll("#chat-mic-menu [data-mic-mode]").forEach((b) =>
  b.addEventListener("click", () => {
    const mode = b.dataset.micMode;
    closeMicMenu();
    // §93: live voice opens the voice view (idle; it does NOT
    // start recording by itself). The main mic stays
    // dictation-only.
    if (mode === "live") openVoiceLive();
    else startDictation();
  }));
function stopMic() {
  if (mediaRecorder && mediaRecorder.state !== "inactive") { try { mediaRecorder.stop(); } catch (e) {} }
  if (micStream) { micStream.getTracks().forEach((tr) => tr.stop()); micStream = null; }
  micRecording = false;
  refreshChatComposer();
}
async function onMicStopped() {
  const blob = new Blob(micChunks, { type: (mediaRecorder && mediaRecorder.mimeType) || "audio/webm" });
  micChunks = [];
  if (!blob.size) return;
  let wav;
  try { wav = await blobToWav16k(blob); }
  catch (e) { addChatMsg("bot", t("chat_mic_convert_failed")); return; }
  if (wav.size > CHAT_MAX_UPLOAD_BYTES) {
    addChatMsg("bot", t("chat_mic_too_big", { mb: (wav.size / 1024 / 1024).toFixed(1) }));
    return;
  }
  const typing = addChatTyping();
  try {
    const job = await transcribeAudioFile(new File([wav], "recording.wav", { type: "audio/wav" }), { retryGarbage: true });
    typing.remove();
    const transcript = (job.result && job.result.transcript) || "";
    $("chat-input").value = transcript;
    fitChatInput();
    addChatMsg("bot", t("chat_mic_heard") + (transcript || t("aud_empty")), { source: "transcript" });
    $("chat-input").focus();
  } catch (e) {
    typing.remove();
    addChatMsg("bot", t("tut_error") + (e.message || String(e)));
  }
}

// F16 (phone screenshot 2026-12-11): the STT hint was the UI
// language alone — a fresh preview origin defaulted the UI to
// English, so Arabic speech was force-decoded as English and
// came back as Latin gibberish with stray diacritics. The hint
// now follows the strongest signal of what the user is
// SPEAKING: (1) the Egyptian-voice toggle (on = Arabic speech
// expected), (2) the session language (script of the user's
// own recent messages in this thread), (3) the UI language.
// Pure helpers, harness-tested with unlisted cases.
function sessionLangFromMsgs(msgs) {
  const userTexts = (msgs || [])
    .filter((m) => m && m.who === "user" && (m.text || "").trim())
    .slice(-5)
    .map((m) => m.text)
    .join(" ");
  if (!userTexts) return null;
  let ar = 0, lat = 0;
  for (const ch of userTexts) {
    if (/[\u0600-\u06FF]/.test(ch)) ar++;
    else if (/[A-Za-z]/.test(ch)) lat++;
  }
  if (!ar && !lat) return null;
  return ar >= lat ? "ar" : "en";
}
function sttHintLang() {
  if (window.__voiceLiveTinyVoca) return "ar";
  const session = sessionLangFromMsgs(
    typeof chatMsgs !== "undefined" ? chatMsgs : []);
  if (session) return session;
  return /^[a-z]{2}$/i.test(uiLang || "")
    ? String(uiLang).toLowerCase() : null;
}
// F16 garbage detection, principled (script statistics, no
// word list): when Whisper is forced into the wrong language
// it still emits text, but in the wrong SCRIPT or with a
// density of Latin-extended diacritics no real utterance in
// the hinted language carries (Arabic forced through English
// decode: "í zeyja kastu aõ meõ liõa aõ hvāra" — ~11% of
// letters are Latin Extended; real English with a café or a
// naïve sits near 1-2%). Score 0 = clean for the hinted
// language, 1 = certainly wrong-script garbage:
//  - hint "ar": Arabic speech must come back mostly in
//    Arabic script; the Latin-letter share is the score
//    (clean English under an Arabic hint scores 1 — retrying
//    in English and keeping the cleaner transcript decides).
//  - hint "en": the Latin-extended/combining-diacritic share
//    of letters, scaled so ~15% density saturates at 1.
// Short transcripts (<8 letters) never score — too little
// evidence to spend a second STT call.
function transcriptGarbageScore(text, lang) {
  const s = String(text || "");
  let ar = 0, lat = 0, exotic = 0;
  for (const ch of s) {
    if (/[\u0600-\u06FF]/.test(ch)) ar++;
    else if (/[A-Za-z]/.test(ch)) lat++;
    else if (/[\u00C0-\u024F\u0300-\u036F]/.test(ch)) { lat++; exotic++; }
  }
  const letters = ar + lat;
  if (letters < 8) return 0;
  if (lang === "ar") return lat / letters;
  // Saturates at 15% exotic density; the retry threshold
  // (0.5) trips above ~7.5% — above even accent-heavy real
  // English (~6% with café/naïve/façade in one sentence),
  // below forced-decode transliteration (~11%).
  return Math.min(1, (exotic / letters) / 0.15);
}
const STT_GARBAGE_THRESHOLD = 0.5;

async function transcribeAudioFile(file, opts) {
  opts = opts || {};
  const hint = opts.language || sttHintLang();
  const runJob = async (lang) => {
    const fd = new FormData();
    fd.append("file", file);
    // The hint only — the transcript is never relabelled or
    // post-edited client-side. No hint sends nothing: the
    // server fails open to auto-detect.
    if (lang) fd.append("language", lang);
    let job = await api("/audio/jobs", { method: "POST", body: fd });
    const t0 = Date.now();
    while (job.status !== "done" && job.status !== "failed") {
      if (Date.now() - t0 > 300000) throw new Error(t("aud_job_failed"));
      await new Promise((r) => setTimeout(r, 2000));
      job = await api("/audio/jobs/" + job.job_id);
    }
    if (job.status === "failed") throw new Error(job.error || t("aud_job_failed"));
    return job;
  };
  const job = await runJob(hint);
  // F16: one retry in the other language when the transcript
  // looks like wrong-language garbage (mic paths opt in via
  // retryGarbage — file uploads stay single-pass for cost).
  // Keep whichever transcript scores cleaner for ITS hint;
  // a failed retry keeps the first transcript, never an error.
  if (opts.retryGarbage && (hint === "ar" || hint === "en")) {
    const transcript = (job.result && job.result.transcript) || "";
    const score = transcriptGarbageScore(transcript, hint);
    if (score >= STT_GARBAGE_THRESHOLD) {
      const other = hint === "ar" ? "en" : "ar";
      try {
        const retry = await runJob(other);
        const retryText = (retry.result && retry.result.transcript) || "";
        if (retryText &&
            transcriptGarbageScore(retryText, other) < score) {
          return retry;
        }
      } catch (e) { /* first transcript stands */ }
    }
  }
  return job;
}

const RAG_RELEVANCE_THRESHOLD = 0.12;
const RAG_ABSTENTION_TEXT = "I couldn't find this in the uploaded documents.";
function isRagAbstention(d) {
  return !!d && (d.abstained === true ||
    (typeof d.answer === "string" && d.answer.trim() === RAG_ABSTENTION_TEXT));
}
// Decision 81: the retrieved context is offered to the free
// chat after a RAG abstention only when the retrieval was
// actually relevant (best chunk score). No word list: by the
// time this runs the question is already known to be about
// the user's documents (Documents pill, document intent, or
// an attached file), so the score alone decides relevance.
function docContextRelevant(text, d) {
  let best = (d && typeof d.best_score === "number") ? d.best_score : NaN;
  if (Number.isNaN(best)) {
    const scores = ((d && d.retrieved) || []).map((r) => r.score).filter((s) => typeof s === "number");
    best = scores.length ? Math.max.apply(null, scores) : 0;
  }
  return best >= RAG_RELEVANCE_THRESHOLD;
}
function ragContext(d) {
  const chunks = (d && d.retrieved) || [];
  if (!chunks.length) return null;
  const text = chunks.slice(0, 3).map((r) => r.text || "").filter(Boolean).join("\n\n").slice(0, 8000);
  if (!text) return null;
  const source = [...new Set(chunks.slice(0, 3).map((r) =>
    (r.doc_id || "").replace(/^\d+_/, "")).filter(Boolean))].join(", ");
  return { text, source: source || null };
}
// §100 (F-07): a derived number in a GROUNDED chat answer
// must carry the "unsourced" mark — §98 tagged only Studio
// tables/charts, so a number the LLM computed in free text
// (live: 49.38% from a 120/85/200 table) rendered with no
// mark at all, while sourced numbers carried [doc#c0] only.
// The server already returns the retrieved chunks
// (d.retrieved[].text) — the exact context the answer was
// generated from — so the check runs here, at the grounded
// /qa/ask render sites, with the same verbatim rule as the
// server's _number_sourced: a number counts as sourced only
// when it appears verbatim (digit-boundary match) in that
// context. No retrieved context (free fallback, abstention,
// an old server) means no check — the text returns
// unchanged, never a mark on every number. Fenced/inline
// code and [doc#...] citations are never marked; a
// line-start "1." / "1)" ordinal is structure, not a value
// (a mid-line "Total 7." IS a value and is marked), and a
// version-like "1.2.3" is never marked. The mark is plain
// text, so it survives md() and a page text search, like the
// server's saved .txt mark. The server mirrors this in Python
// (_mark_unsourced_numbers) for the notebook actions.
// §108 (libraries marking mirror of the server fix in
// problem1_rag/notebooks.py): classical evidence writes ١٣ where
// an answer writes 13 — fold Arabic-Indic (٠-٩) and Extended
// Arabic-Indic (۰-۹) digits to Western digits before matching,
// so the two spellings of the same number count as the same
// number (a "13" the evidence states as ١٣ is sourced, never
// «غير موثّق»).
const AR_DIGITS = "٠١٢٣٤٥٦٧٨٩";
const AR_DIGITS_EXT = "۰۱۲۳۴۵۶۷۸۹";
function foldArabicDigits(s) {
  return String(s).replace(/[٠-٩۰-۹]/g, (d) => {
    const i = AR_DIGITS.indexOf(d);
    if (i !== -1) return String(i);
    return String(AR_DIGITS_EXT.indexOf(d));
  });
}
function numberSourcedInText(canonical, contextText) {
  if (!contextText) return false;
  const flat = foldArabicDigits(contextText.replace(/,/g, "").replace(/٬/g, ""));
  canonical = foldArabicDigits(canonical);
  const variants = new Set([canonical]);
  const num = Number(canonical);
  if (Number.isFinite(num)) {
    if (Number.isInteger(num)) variants.add(String(Math.trunc(num)));
    variants.add(num.toFixed(1));
  }
  for (const v of variants) {
    const escV = v.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    if (new RegExp("(?<!\\d)" + escV + "(?!\\d)").test(flat)) return true;
  }
  return false;
}
function markUnsourcedNumbers(answer, retrieved) {
  if (!answer) return answer;
  const chunks = Array.isArray(retrieved) ? retrieved : [];
  const contextText = chunks.map((r) => (r && r.text) || "").filter(Boolean).join("\n\n");
  if (!contextText) return answer;
  const mark = t("nb_unsourced");
  const parts = String(answer).split(/(```[\s\S]*?```|`[^`\n]+`|\[doc#[^\]]*\]|\[L\d+\])/);
  const numRe = /(?<![\d.])\d[\d,]*(?:\.\d+)?%?(?!\d)/g;
  for (let i = 0; i < parts.length; i += 2) {
    const part = parts[i];
    parts[i] = part.replace(numRe, function (tok, offset, str) {
      const after = str.slice(offset + tok.length);
      if (after.startsWith(" (" + mark + ")") || after.startsWith(" (غير موثّق)") || after.startsWith(" (Unsourced)")) return tok;
      const lineStart = str.lastIndexOf("\n", offset - 1) + 1;
      const atLineStart = /^\s*$/.test(str.slice(lineStart, offset));
      if (after.charAt(0) === ".") {
        // "1.2.3" is version-like; a line-start "1." is a
        // list ordinal — neither is a value. A mid-line
        // "Total 7." is a sentence-final value and falls
        // through to the sourced check.
        if ((after.length > 1 && /\d/.test(after.charAt(1))) || atLineStart) return tok;
      }
      // Line-start "1)" ordinal: structure, not a value. The same
      // holds for a line-start "1-" / "1–" / "1—" ordinal — Arabic
      // lists are commonly written "١- ..." / "1- ...", and the
      // number there is the item's position, never a value to
      // source-check (live failure: "1 (غير موثّق)- النية ..."
      // stamped a list ordinal as unverified).
      if (tok.indexOf(".") === -1 && tok.indexOf("%") === -1 && [")", "-", "–", "—"].includes(after.charAt(0)) && atLineStart) return tok;
      const canonical = tok.replace(/,/g, "").replace(/%$/, "");
      if (numberSourcedInText(canonical, contextText)) return tok;
      return tok + " (" + mark + ")";
    });
  }
  return parts.join("");
}
