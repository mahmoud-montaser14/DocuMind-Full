// web/js/tts.js — Phase 3 split of web/index.html (old lines 8786-9500).
// Classic script, defer, load order = file order (see web/index.html).
"use strict";
// Decision 76: Audio Overview — one POST returns the spoken
// script plus server audio when synthesis worked; when it did
// not, the message carries a "Listen" button that speaks the
// script with the browser's SpeechSynthesis instead.
// Change 5: the voice follows the LANGUAGE of the text being
// spoken — the server-provided language when given, otherwise
// detected from the text itself. No hardcoded en-US: an Arabic
// script (or an Arabic voice-mode reply) used to be read aloud
// in an English voice.
function speakText(text, lang) {
  // §91 (voice): a direct browser-voice speak is recorded as
  // such — the overview fallback button calls this directly,
  // and its label already says "browser voice".
  try { window.__lastVoice = { via: "browser", engine: null, voice: null }; } catch (e) {}
  // §89 defect 1: the overview fallback Listen button calls
  // this directly — silence the log players first, same as
  // speakReply(), so a still-playing overview never talks
  // over the browser voice.
  pauseLogAudio();
  try {
    const synth = window.speechSynthesis;
    if (!synth || !text) return;
    synth.cancel();
    const u = new SpeechSynthesisUtterance(text);
    let tag = String(lang || "").trim();
    if (tag === "ar") tag = "ar-EG";
    else if (tag === "en") tag = "en-US";
    else if (!tag) tag = isArabicText(text) ? "ar-EG" : "en-US";
    u.lang = tag;
    try {
      const voices = typeof synth.getVoices === "function" ? synth.getVoices() : [];
      const base = tag.slice(0, 2).toLowerCase();
      const match = voices.find((v) => (v.lang || "").toLowerCase().indexOf(base) === 0);
      if (match) u.voice = match;
    } catch (e) {}
    synth.speak(u);
  } catch (e) {}
}
// §86 Orpheus maximum use: short texts are spoken by the
// server Orpheus voice first (POST /tts, one request, at most
// 200 chars — the Groq per-request cap and the 100
// requests/day budget per model); anything longer, or any
// server failure, falls back to the browser's
// SpeechSynthesis via speakText(), exactly as before. The
// audio-overview Listen button does NOT use this: overview
// scripts are 300-450 words, far over the cap, and already
// carry server audio when synthesis worked.
const ORPHEUS_TTS_MAX_CHARS = 200;
// §89 defect 1: short speech is ONE player, and it silences
// the log players first. The live 6f4f750 verification heard
// the previous step's audio-overview script when pressing a
// flashcard Listen: the overview's <audio controls> player
// was still playing, and speakViaServer() created an
// untracked Audio per click that nothing ever stopped — so
// the overview kept sounding under (or instead of) the card.
// A new Listen now pauses every in-page audio element and
// any short-speech Audio still playing, then plays only the
// text it was given. The /tts request itself was faithful
// (the endpoint synthesises exactly the text it receives,
// no cache) — the staleness was all on the playback side.
let shortSpeechAudio = null;
function pauseLogAudio() {
  // Decision 76 players (<audio controls> in the chat and
  // notebook logs) are separate elements from short speech:
  // starting a Listen must silence a still-playing overview,
  // or the user hears the overview, not the card.
  document.querySelectorAll("#chat-log audio, #notebook-log audio").forEach((a) => {
    try { if (typeof a.pause === "function") a.pause(); } catch (e) {}
  });
}
function stopShortSpeech() {
  try { if (shortSpeechAudio && typeof shortSpeechAudio.pause === "function") shortSpeechAudio.pause(); } catch (e) {}
  shortSpeechAudio = null;
}
// §91 (voice): which voice actually played, observable
// (window.__lastVoice) — the UI never labelled it, so a
// silent fallback to the browser voice was invisible.
// {via:"server", engine, voice} or {via:"browser"}.
async function speakViaServer(text, lang) {
  try {
    const d = await api("/tts", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, lang: lang || null }) });
    // §91: the /tts response is read through the same
    // shape-tolerant extractor as overviews (flat fields
    // today, nested audio + engine/voice in the new
    // contract) — a nested audio object used to be dropped
    // here and the call silently fell back to the browser.
    const audio = extractServerAudio(d);
    if (!audio) return false;
    // A second Listen while the first is still fetching must
    // not let the first one's audio start afterwards: stop
    // whatever is playing before this request's Audio starts.
    stopShortSpeech();
    const a = new Audio(audio.url || ("data:" + (audio.mime || "audio/wav") + ";base64," + (audio.base64 || "")));
    shortSpeechAudio = a;
    try { window.__lastVoice = { via: "server", engine: audio.engine || null, voice: audio.voice || null }; } catch (e) {}
    await a.play();
    return true;
  } catch (e) {
    shortSpeechAudio = null;
    return false;
  }
}
async function speakReply(text, lang) {
  // §89 defect 1: silence everything already sounding first
  // — a still-playing overview in the log, and a previous
  // short-speech Audio — so only this text is heard.
  pauseLogAudio();
  stopShortSpeech();
  // Cancel any browser speech in progress first, the same
  // way speakText() does — a new reply must never talk over
  // the previous one.
  try { const synth = window.speechSynthesis; if (synth) synth.cancel(); } catch (e) {}
  const clean = String(text || "").replace(/\s+/g, " ").trim();
  if (clean && clean.length <= ORPHEUS_TTS_MAX_CHARS) {
    if (await speakViaServer(clean, lang)) return;
  }
  // §91 (voice): the browser voice is the labelled last
  // resort — recorded as such, never a silent swap.
  try { window.__lastVoice = { via: "browser", engine: null, voice: null }; } catch (e) {}
  speakText(text, lang);
}
// Website tiny-voca — the in-browser Egyptian voice
// (web/tts/tiny-voca.js), offered ALONGSIDE the server
// voices, never instead of them. Rules, mirroring §91:
//  - The option only appears when TinyVoca.supported() is
//    true (checked lazily on the first audio action, cached
//    here and in the orchestrator); anything missing or
//    failing at runtime reads as "unsupported", never a crash.
//  - Only Arabic text qualifies — tiny-voca is Egyptian +
//    code-switched English; long pure English stays Orpheus.
//  - The server audio path is always the default and the
//    fallback: a tiny-voca failure before the first chunk
//    plays falls back to the server voice for that request
//    with an honest note; a failure after playback started
//    lets the queued chunks finish, then notes it — never
//    silence with no explanation.
//  - The voice that actually spoke is recorded in
//    window.__lastVoice like the server voices ({via:
//    "tiny-voca", engine, voice}), and labelled "tiny-voca ·
//    مصرية" in the Orpheus "engine · voice" pattern.
const TINY_VOCA_VOICE = "arzcs_female"; // default; arzcs_male is the other voice the orchestrator supports
let _tinyVocaSupported = null; // tri-state cache: null = unchecked
async function tinyVocaAvailable() {
  if (_tinyVocaSupported !== null) return _tinyVocaSupported;
  let ok = false;
  try {
    const tv = window.TinyVoca;
    if (tv && typeof tv.supported === "function") ok = (await tv.supported()) === true;
  } catch (e) { ok = false; }
  _tinyVocaSupported = ok;
  return ok;
}
// Test hook (the harness resets the cache between the
// supported / unsupported checks); harmless in production.
window.__tinyVocaResetCache = () => { _tinyVocaSupported = null; };
function tinyVocaLabel(voice) {
  return "tiny-voca · " + t(voice === "arzcs_male" ? "audio_tinyvoca_voice_male" : "audio_tinyvoca_voice_female");
}
// Speak text through tiny-voca. Playback of the first chunk
// starts as soon as it is ready (onFirstAudio); the rest of
// the chunks are queued behind it in order. Resolves when
// synthesis finishes: {ok:true} when at least the first chunk
// played (partial:true when a later chunk failed — the queued
// audio keeps playing), {ok:false} when nothing played at all
// (the caller falls back to the server audio path). onEngine
// fires when the first chunk actually starts playing, so the
// caller can label the voice that is speaking; onDone fires
// when the queue drains (or immediately when nothing played).
function tinyVocaSpeak(text, lang, opts) {
  opts = opts || {};
  const onEngine = opts.onEngine;
  const onDone = opts.onDone;
  const tv = window.TinyVoca;
  const clean = String(text || "").replace(/\s+/g, " ").trim();
  let doneFired = false;
  const finish = (result) => {
    if (doneFired) return result;
    doneFired = true;
    try { if (typeof onDone === "function") onDone(result); } catch (e) {}
    return result;
  };
  if (!tv || typeof tv.synthesizeChunks !== "function" || !clean) {
    return Promise.resolve(finish({ ok: false, partial: false, step: "unavailable", message: "" }));
  }
  // §89 defect 1, same as speakReply: silence everything
  // already sounding first, so only this text is heard.
  pauseLogAudio();
  stopShortSpeech();
  try { const synth = window.speechSynthesis; if (synth) synth.cancel(); } catch (e) {}
  const chunks = (typeof tv.splitText === "function") ? tv.splitText(clean) : [clean];
  const queue = [];
  let next = 0;
  let current = null;
  let lastAudio = null;
  let started = false;
  let synthDone = false;
  let failedAfterStart = false;
  let engineFired = false;
  const pump = () => {
    if (current) return; // one chunk playing at a time
    if (next < queue.length) {
      const blob = queue[next++];
      const a = new Audio(URL.createObjectURL(blob));
      current = a;
      lastAudio = a;
      shortSpeechAudio = a;
      try { window.__lastVoice = { via: "tiny-voca", engine: "tiny-voca", voice: TINY_VOCA_VOICE }; } catch (e) {}
      if (!engineFired) {
        engineFired = true;
        try { if (typeof onEngine === "function") onEngine({ engine: "tiny-voca", voice: TINY_VOCA_VOICE }); } catch (e) {}
      }
      if (typeof a.addEventListener === "function") {
        a.addEventListener("ended", () => { if (current === a) { current = null; pump(); } });
        a.addEventListener("error", () => { if (current === a) { current = null; if (shortSpeechAudio === a) shortSpeechAudio = null; pump(); } });
      }
      let pr = null;
      try { pr = a.play(); } catch (e) { current = null; pump(); return; }
      if (pr && typeof pr.then === "function") pr.catch(() => { if (current === a) { current = null; pump(); } });
      return;
    }
    if (synthDone) {
      if (shortSpeechAudio === lastAudio) shortSpeechAudio = null;
      current = null;
      finish({ ok: started, partial: failedAfterStart });
    }
    // Else: waiting on later chunks — the resolve handler
    // pumps again when they arrive.
  };
  // F15: queue each chunk the moment it is ready (onChunk),
  // not when the whole synthesis resolves — with a small
  // first chunk, waiting for all blobs would leave a gap
  // after chunk 1. queuedUpTo dedupes onFirstAudio vs
  // onChunk for chunk 0 and covers orchestrators that only
  // fire onFirstAudio (the rest queue on resolve, as before).
  let queuedUpTo = 0;
  const enqueue = (blob, i) => {
    if (i < queuedUpTo) return;
    queue.push(blob);
    queuedUpTo = i + 1;
    if (!started) started = true;
    pump();
  };
  return tv.synthesizeChunks(chunks, TINY_VOCA_VOICE,
    (firstBlob) => enqueue(firstBlob, 0),
    (blob, i) => enqueue(blob, i)
  ).then((blobs) => {
    for (let i = queuedUpTo; i < blobs.length; i++) queue.push(blobs[i]);
    synthDone = true;
    if (!started) return finish({ ok: false, partial: false, step: "no-audio", message: "" });
    pump();
    return { ok: true, partial: false };
  }).catch((err) => {
    synthDone = true;
    const step = (err && err.step) || "unknown";
    const message = (err && err.message) || "";
    try { console.error("[tiny-voca] failed at step=" + step + ": " + message); } catch (e2) {}
    try { window.__tinyVocaLastError = { step, message }; } catch (e2) {}
    if (!started) return finish({ ok: false, partial: false, step, message });
    // Playback already started: let the queued chunks finish
    // (pump drains them and fires onDone), and report the
    // partial failure so the caller can show the honest note.
    failedAfterStart = true;
    pump();
    return { ok: true, partial: true, step, message };
  });
}
// Fire-and-forget wrapper for buttons (no end-of-playback wait).
function playTinyVocaText(text, lang, onEngine) {
  return tinyVocaSpeak(text, lang, { onEngine });
}
// Completion-tracked tiny-voca speech for the live voice loop:
// same {ok, via, engine, voice, partial} shape as
// speakReplyAwait, resolving when playback ENDS (or when
// nothing could play, with {ok:false} and no browser voice
// touched — the loop then shows the honest step-naming note
// and re-arms; it never falls back to the server path).
function speakTinyVocaAwait(text, lang, onEngine) {
  return new Promise((resolve) => {
    tinyVocaSpeak(text, lang, {
      onEngine,
      onDone: (r) => resolve(r.ok
        ? { ok: true, via: "tiny-voca", engine: "tiny-voca", voice: TINY_VOCA_VOICE, partial: !!r.partial, step: r.step || null, message: r.message || "" }
        : { ok: false, via: null, engine: null, voice: null, partial: false, step: r.step || "unknown", message: r.message || "" }),
    });
  });
}
// §93: live two-way voice conversation (turn-based loop).
// record → Groq whisper STT → askAgentChat (mode "voice",
// noSpeak) → speak the excerpt → re-arm the mic. The loop
// NEVER calls speechSynthesis: a TTS failure is an honest
// note, never a silent browser-voice swap. One /tts request
// per server turn (the 100/day Orpheus budget); a tiny-voca
// turn makes none.
const voiceLive = { active: false, state: "idle", stream: null, recorder: null, busy: false };
window.__voiceLive = voiceLive;
// Website tiny-voca in the live loop: when on, an Arabic reply
// excerpt speaks with the Egyptian voice instead of /tts —
// tiny-voca ONLY (his instruction 2026-12-10: "شغل ال
// tiny-voca بس"): a failure never falls back to /tts for that
// turn. Opt-in per session — every session starts on Orpheus.
let voiceLiveTinyVoca = false;
function syncTinyVocaToggle() {
  // F16: mirror on window so composer.js (STT hint priority)
  // can read the toggle without a TDZ hazard on this let.
  try { window.__voiceLiveTinyVoca = voiceLiveTinyVoca; } catch (e) {}
  const b = $("voice-tinyvoca-btn");
  if (!b) return;
  b.setAttribute("aria-pressed", voiceLiveTinyVoca ? "true" : "false");
  b.classList.toggle("active", voiceLiveTinyVoca);
}
// §94 (item 9): the voice this loop speaks with. The loop
// always calls the server /tts endpoint with no voice
// parameter, and the server's default voice is Orpheus
// "fahad" (server contract, problem1_rag/tests/test_tts.py:
// /tts defaults to voice fahad; test_fix91_voice.py: the
// client can show it). The label shows that KNOWN default
// from the moment the view opens; a successful turn replaces
// it with the engine/voice the server actually used, and a
// TTS failure clears it — never a label for a voice that
// never spoke.
const VOICE_LIVE_DEFAULT = { engine: "orpheus", voice: "fahad" };
let voiceLiveChunks = [];
let voiceLiveSession = 0; // bumped on open/close; async continuations check it
function voiceLiveNote(text) {
  const n = $("voice-note");
  if (n) n.textContent = text || "";
}
// §107: the live-voice failure note names the failing step.
// The tiny-voca pipeline tags every failure (ort-script,
// diacritize, ort-session, ...) and /tts returns its own
// cause (audio_error); the old note showed only the generic
// "couldn't play" and both steps were lost — that is why the
// phone failure stayed undiagnosed. Each known step has a
// short label (voice_step_<step> in i18n); an unknown step
// rides raw in parentheses so it is never hidden. Pure: the
// harness asserts the note text for known and unknown steps.
function voiceStepLabel(step) {
  if (!step) return "";
  // Step tags use hyphens (ort-session, tts-failed); the i18n
  // keys use underscores (voice_step_ort_session) — normalise
  // before lookup, or every hyphenated step rides raw.
  const key = "voice_step_" + String(step).replace(/-/g, "_");
  const s = t(key);
  return s === key ? String(step) : s;
}
function voiceFailureNote(tvStep, tvMessage, ttsStep, ttsMessage) {
  let note = t("voice_tts_failed");
  const bits = [];
  if (tvStep) bits.push("tiny-voca: " + voiceStepLabel(tvStep));
  if (ttsStep) bits.push(t("audio_server_voice") + ": " + voiceStepLabel(ttsStep));
  if (bits.length) note += " (" + bits.join("؛ ") + ")";
  return note;
}
function voiceLiveSetState(s) {
  voiceLive.state = s;
  const view = $("voice-view");
  if (view) view.dataset.state = s;
  const st = $("voice-state");
  if (st) st.textContent = t("voice_state_" + s);
  const rec = $("voice-rec-btn");
  if (rec) {
    const label = rec.querySelector("span") || rec;
    label.textContent = s === "listening" ? t("voice_tap_to_stop") : t("voice_tap_to_talk");
    rec.classList.toggle("recording", s === "listening");
    rec.setAttribute("aria-label", label.textContent);
  }
}
function voiceLiveAddTurn(who, text) {
  const log = $("voice-transcript");
  if (!log) return;
  const div = document.createElement("div");
  div.className = "voice-turn " + (who === "user" ? "user" : "bot");
  div.textContent = text; // textContent, never innerHTML: no HTML injection
  div.dir = isArabicText(text) ? "rtl" : "ltr";
  log.appendChild(div);
  log.scrollTop = log.scrollHeight;
}
function openVoiceLive() {
  const view = $("voice-view");
  if (!view) return;
  voiceLiveSession++;
  voiceLive.active = true;
  voiceLive.busy = false;
  const log = $("voice-transcript");
  if (log) log.innerHTML = "";
  voiceLiveNote("");
  // §94 (item 9): the known default voice, from the moment
  // the view opens — the view used to show no engine/voice
  // name at all until a turn had played.
  const vl = $("voice-voice-label");
  if (vl) vl.textContent = audioVoiceLabel(VOICE_LIVE_DEFAULT);
  // Website tiny-voca: the Egyptian option appears only when
  // supported; each session starts on Orpheus (opt-in).
  voiceLiveTinyVoca = false;
  syncTinyVocaToggle();
  const tvb = $("voice-tinyvoca-btn");
  if (tvb) tinyVocaAvailable().then((ok) => { if (voiceLive.active) tvb.hidden = !ok; });
  view.hidden = false;
  _dialogOpened("voice-view", closeVoiceLive);
  voiceLiveSetState("idle");
}
function voiceLiveStopStream() {
  if (voiceLive.recorder && voiceLive.recorder.state !== "inactive") {
    try { voiceLive.recorder.stop(); } catch (e) {}
  }
  voiceLive.recorder = null;
  if (voiceLive.stream) {
    voiceLive.stream.getTracks().forEach((tr) => { try { tr.stop(); } catch (e) {} });
    voiceLive.stream = null;
  }
}
function closeVoiceLive() {
  voiceLiveSession++;
  voiceLive.active = false;
  voiceLive.busy = false;
  voiceLiveTinyVoca = false;
  syncTinyVocaToggle();
  // The recorder's onstop fires async after stop(); it calls
  // voiceLiveOnRecording, which returns early now that
  // active is false — so closing never re-arms or speaks.
  voiceLiveStopStream();
  stopShortSpeech();
  try { const synth = window.speechSynthesis; if (synth) synth.cancel(); } catch (e) {}
  const view = $("voice-view");
  if (view) view.hidden = true;
  _dialogClosed("voice-view");
  voiceLiveSetState("idle");
}
async function voiceLiveStartRecording() {
  if (!voiceLive.active) return false;
  if (voiceLive.recorder && voiceLive.recorder.state !== "inactive") return true;
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === "undefined") {
    voiceLiveSetState("error");
    voiceLiveNote(t("chat_mic_unsupported"));
    return false;
  }
  if (!voiceLive.stream) {
    try {
      voiceLive.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (e) {
      voiceLiveSetState("error");
      voiceLiveNote(t("chat_mic_denied"));
      return false;
    }
    if (!voiceLive.active) { voiceLiveStopStream(); return false; }
  }
  const mimeType = pickMimeType();
  let rec;
  try {
    rec = mimeType ? new MediaRecorder(voiceLive.stream, { mimeType }) : new MediaRecorder(voiceLive.stream);
  } catch (e) {
    voiceLiveSetState("error");
    voiceLiveNote(t("chat_mic_failed"));
    return false;
  }
  voiceLiveChunks = [];
  voiceLive.recorder = rec;
  rec.ondataavailable = (e) => { if (e.data && e.data.size) voiceLiveChunks.push(e.data); };
  rec.onerror = () => { if (voiceLive.active) { voiceLiveSetState("error"); voiceLiveNote(t("chat_mic_failed")); } };
  rec.onstop = () => {
    const blob = new Blob(voiceLiveChunks, { type: (rec.mimeType) || "audio/webm" });
    voiceLiveChunks = [];
    voiceLive.recorder = null;
    voiceLiveOnRecording(blob);
  };
  try { rec.start(); } catch (e) {
    voiceLive.recorder = null;
    voiceLiveSetState("error");
    voiceLiveNote(t("chat_mic_failed"));
    return false;
  }
  voiceLiveSetState("listening");
  return true;
}
function voiceLiveStopRecording() {
  const rec = voiceLive.recorder;
  if (!rec || rec.state === "inactive") return;
  voiceLiveSetState("thinking");
  try { rec.stop(); } catch (e) {}
  // onstop fires async → voiceLiveOnRecording(blob).
}
function voiceLiveRearm(session) {
  if (!voiceLive.active) return;
  if (session !== undefined && session !== voiceLiveSession) return;
  voiceLiveStartRecording();
}
async function voiceLiveOnRecording(blob) {
  if (!voiceLive.active) return;
  const session = voiceLiveSession;
  if (!blob || !blob.size) {
    voiceLiveNote(t("voice_not_heard"));
    voiceLiveRearm(session);
    return;
  }
  voiceLive.busy = true;
  voiceLiveSetState("thinking");
  let transcript = "";
  try {
    const wav = await blobToWav16k(blob);
    if (!voiceLive.active || session !== voiceLiveSession) return;
    const job = await transcribeAudioFile(new File([wav], "recording.wav", { type: "audio/wav" }), { retryGarbage: true });
    transcript = ((job.result && job.result.transcript) || "").trim();
  } catch (e) {
    if (!voiceLive.active || session !== voiceLiveSession) return;
    voiceLiveNote(t("tut_error") + (e.message || String(e)));
    voiceLive.busy = false;
    voiceLiveRearm(session);
    return;
  }
  if (!voiceLive.active || session !== voiceLiveSession) return;
  if (!transcript) {
    voiceLiveNote(t("voice_not_heard"));
    voiceLive.busy = false;
    voiceLiveRearm(session);
    return;
  }
  voiceLiveNote("");
  voiceLiveAddTurn("user", transcript);
  addChatMsg("user", transcript, { mode: "voice", threadId: chatId });
  const typing = addChatTyping(chatId);
  // §96 (P3-5): a concurrent normal send holds this thread —
  // fail fast with voice_busy and re-arm instead of polling
  // up to 10 s for it to free; stacking a second send would
  // double the reply in the thread.
  if (!voiceLive.active || session !== voiceLiveSession) { try { typing.remove(); } catch (e) {} return; }
  if (busyThreads.has(chatId)) {
    try { typing.remove(); } catch (e) {}
    voiceLiveNote(t("voice_busy"));
    voiceLive.busy = false;
    voiceLiveRearm(session);
    return;
  }
  let reply = "";
  let askErr = null;
  try {
    const r = await askAgentChat(transcript, { mode: "voice", threadId: chatId, noSpeak: true });
    reply = (r && r.reply) || "";
  } catch (e) {
    askErr = e;
  } finally {
    try { typing.remove(); } catch (e) {}
  }
  if (!voiceLive.active || session !== voiceLiveSession) return;
  if (!reply) {
    voiceLiveNote(askErr ? (t("tut_error") + (askErr.message || String(askErr))) : t("tut_no_reply"));
    voiceLive.busy = false;
    voiceLiveRearm(session);
    return;
  }
  voiceLiveAddTurn("bot", reply);
  const ex = voiceSpeakableExcerpt(reply);
  if (!ex.excerpt) {
    // Nothing speakable (e.g. the reply is only a table) —
    // the text stays visible in the transcript; say so.
    voiceLiveNote(t("voice_truncated"));
    voiceLive.busy = false;
    voiceLiveRearm(session);
    return;
  }
  voiceLiveSetState("speaking");
  const lang = isArabicText(reply) ? "ar" : "en";
  // §97 (3e): the label names the engine that is ACTUALLY
  // speaking, from the moment playback starts — the
  // onEngine callback fires when the /tts audio starts, so
  // a gTTS turn never plays under the stale "orpheus ·
  // fahad" default. The post-turn update below stays as the
  // backstop (same value); a failed turn still clears it.
  // Website tiny-voca: when the toggle is on and the excerpt
  // is Arabic, the Egyptian voice speaks — tiny-voca ONLY
  // (his instruction 2026-12-10: "شغل ال tiny-voca بس"). A
  // tiny-voca failure shows the honest step-naming note and
  // re-arms — it NEVER falls back to the server /tts path for
  // that turn. Toggle off (or a non-Arabic excerpt) speaks
  // via the server /tts path exactly as before. A failure
  // AFTER playback started (partial) keeps the queued audio
  // and is noted like a truncation — the full reply text
  // stays visible in the transcript.
  let spoken;
  let serverAttempted = false;
  let tvFailStep = "";
  let tvFailMessage = "";
  if (voiceLiveTinyVoca && isArabicText(ex.excerpt)) {
    spoken = await speakTinyVocaAwait(ex.excerpt, lang, () => {
      if (!voiceLive.active || session !== voiceLiveSession) return;
      const lbl = $("voice-voice-label");
      if (lbl) lbl.textContent = tinyVocaLabel(TINY_VOCA_VOICE);
    });
    if (!voiceLive.active || session !== voiceLiveSession) return;
    if (!spoken.ok) {
      tvFailStep = spoken.step || "unknown";
      tvFailMessage = spoken.message || "";
    }
  } else {
    serverAttempted = true;
    spoken = await speakReplyAwait(ex.excerpt, lang, (eng) => {
      if (!voiceLive.active || session !== voiceLiveSession) return;
      const lbl = $("voice-voice-label");
      if (lbl) lbl.textContent = audioVoiceLabel({ engine: (eng && eng.engine) || null, voice: (eng && eng.voice) || null });
    });
  }
  if (!voiceLive.active || session !== voiceLiveSession) return;
  if (spoken && spoken.ok) {
    const lbl = $("voice-voice-label");
    if (lbl) lbl.textContent = spoken.via === "tiny-voca"
      ? tinyVocaLabel(TINY_VOCA_VOICE)
      : audioVoiceLabel({ engine: spoken.engine || null, voice: spoken.voice || null });
    // A partial tiny-voca turn (playback started, a later
    // chunk failed) is noted like a truncation — the full
    // reply text stays visible in the transcript.
    // F15: a tiny-voca turn also reports its measured
    // time-to-first-audio in the note (window.__tinyVocaTimings
    // carries the per-stage breakdown) — latency he can see
    // and quote, not impressions.
    const cutShort = ex.truncated || !!spoken.partial;
    let noteText = cutShort ? t("voice_truncated") : "";
    if (spoken.via === "tiny-voca") {
      const tm = window.__tinyVocaTimings;
      if (tm && typeof tm.timeToFirstAudioMs === "number") {
        const timingNote = t("voice_first_audio",
          { s: (tm.timeToFirstAudioMs / 1000).toFixed(1) });
        noteText = noteText ? noteText + " " + timingNote : timingNote;
      }
    }
    voiceLiveNote(noteText);
  } else {
    // TTS failed: the text reply stays visible; no browser
    // voice, ever — note it honestly and re-arm.
    // §94 (item 9): clear the voice label too — the server
    // did not speak, so no voice name may stand (not even
    // the default: it would imply the default voice spoke).
    // §107 + Stage F11: the note NAMES the failing step —
    // only ONE engine is attempted per turn now (tiny-voca
    // only with the toggle on, server only with it off), so
    // the note names that engine's step only; the full
    // {step, message} pair is kept on
    // window.__voiceLiveLastError for the phone diagnostic,
    // with the un-attempted engine recorded as null — never
    // the other engine's step. The old generic note hid both.
    const lbl = $("voice-voice-label");
    if (lbl) lbl.textContent = "";
    try {
      window.__voiceLiveLastError = {
        tinyVoca: tvFailStep ? { step: tvFailStep, message: tvFailMessage || "" } : null,
        tts: (serverAttempted && spoken && spoken.step) ? { step: spoken.step, message: spoken.message || "" } : null,
      };
    } catch (e) {}
    voiceLiveNote(voiceFailureNote(tvFailStep, tvFailMessage,
      serverAttempted ? (spoken && spoken.step) : "",
      serverAttempted ? (spoken && spoken.message) : ""));
  }
  voiceLive.busy = false;
  voiceLiveRearm(session);
}
// Pure: strip markdown, then take complete sentences that
// fit within ORPHEUS_TTS_MAX_CHARS (200). A trailing
// fragment with no terminator counts only when it IS the
// whole reply (e.g. "Hello"); a table-only reply has no
// speakable sentence and returns an empty excerpt.
function voiceSpeakableExcerpt(text) {
  let s = String(text || "");
  s = s.replace(/```[\s\S]*?```/g, " ");
  s = s.split("\n").filter((line) => {
    const l = line.trim();
    if (!l) return false;
    if (/^\|/.test(l)) return false; // table row
    if (/^[:|\-\s]+$/.test(l) && /-/.test(l)) return false; // | --- | separator
    return true;
  }).join("\n");
  s = s.replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1").replace(/\[([^\]]*)\]\([^)]*\)/g, "$1");
  s = s.replace(/^#{1,6}\s*/gm, "")
    .replace(/(\*\*|__)(.*?)\1/g, "$2")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1$2")
    .replace(/(^|[^_])_([^_\n]+)_/g, "$1$2")
    .replace(/`([^`]*)`/g, "$1")
    .replace(/~~([^~]*)~~/g, "$1");
  s = s.replace(/^\s*(?:[-*+]|\d+[.)])\s+/gm, "").replace(/^\s*>\s?/gm, "");
  s = s.replace(/\s+/g, " ").trim();
  if (!s) return { excerpt: "", truncated: true };
  const parts = s.match(/[^.!?؟۔]+[.!?؟۔]+|[^.!?؟۔]+$/g) || [];
  let out = "";
  let truncated = false;
  for (let i = 0; i < parts.length; i++) {
    const seg = parts[i].trim();
    if (!seg) continue;
    const hasTerminator = /[.!?؟۔]$/.test(seg);
    if (!hasTerminator && parts.length !== 1) { truncated = true; continue; }
    const candidate = out ? out + " " + seg : seg;
    if (candidate.length > ORPHEUS_TTS_MAX_CHARS) { truncated = true; break; }
    out = candidate;
  }
  if (!out) return { excerpt: "", truncated: true };
  return { excerpt: out, truncated: truncated || out.length < s.length };
}
// Completion-tracked server TTS: POST /tts only (never
// speakReply/speakText — those fall back to the browser
// voice). Resolves when playback ENDS (Audio `ended`),
// or on `error` / any /tts failure with {ok:false} and no
// speechSynthesis touched. Records window.__lastVoice like
// speakViaServer does. onEngine (optional) fires with
// {engine, voice} the moment playback STARTS, so a caller
// can label the voice that is actually speaking instead of
// waiting for the turn to end (§97 3e).
// F16: name the REAL /tts failure cause. Anonymous /tts
// answers 401 (auth configured, no token) or 503 (auth
// unconfigured) — both mean "sign in", and the old note
// ("server speech request failed") hid that completely on
// the phone. Pure mapping, harness-tested.
function ttsFailureStep(err) {
  if (err && (err.signedOut || err.status === 401 || err.status === 503)) {
    return "tts-signin";
  }
  return "tts-request";
}
function speakReplyAwait(text, lang, onEngine) {
  stopShortSpeech();
  pauseLogAudio();
  // §107: a failure carries its step, like the tiny-voca
  // path does — the caller shows WHICH stage failed instead
  // of a bare {ok:false}. Steps: "tts-request" (the /tts
  // call itself threw: network / HTTP / signed-out),
  // "tts-failed" (the server answered audio_status failed —
  // audio_error carries its honest cause: Orpheus budget,
  // gTTS failure, timeout), "tts-no-audio" (status ok but
  // no audio extracted), "tts-playback" (Audio failed to
  // play). The old code dropped all of it.
  const fail = (step, message) => ({ ok: false, via: null, engine: null, voice: null, partial: false, step, message: message || "" });
  return api("/tts", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, lang: lang || null }) }).then((d) => {
    if (!d || d.audio_status === "failed") return fail("tts-failed", (d && d.audio_error) || "");
    const audio = extractServerAudio(d);
    if (!audio) return fail("tts-no-audio");
    return new Promise((resolve) => {
      let done = false;
      const finish = (result) => {
        if (done) return;
        done = true;
        if (shortSpeechAudio === a) shortSpeechAudio = null;
        resolve(result);
      };
      const a = new Audio(audio.url || ("data:" + (audio.mime || "audio/wav") + ";base64," + (audio.base64 || "")));
      shortSpeechAudio = a;
      try { window.__lastVoice = { via: "server", engine: audio.engine || null, voice: audio.voice || null }; } catch (e) {}
      try { if (typeof onEngine === "function") onEngine({ engine: audio.engine || null, voice: audio.voice || null }); } catch (e) {}
      const okResult = { ok: true, via: "server", engine: audio.engine || null, voice: audio.voice || null, partial: false };
      const hasEvents = typeof a.addEventListener === "function";
      if (hasEvents) {
        a.addEventListener("ended", () => finish(okResult));
        a.addEventListener("error", () => finish({ ok: false, via: "server", engine: audio.engine || null, voice: audio.voice || null, partial: true, step: "tts-playback", message: "" }));
      }
      let playResult;
      try { playResult = a.play(); } catch (e) {
        finish(fail("tts-playback", e && e.message));
        return;
      }
      if (playResult && typeof playResult.then === "function") {
        playResult.then(() => {
          // No `ended` event exists (e.g. the jsdom test stub):
          // resolve once playback has started.
          if (!hasEvents) finish(okResult);
        }).catch((e) => finish(fail("tts-playback", e && e.message)));
      } else if (!hasEvents) {
        finish(okResult);
      }
    });
  }).catch((e) => fail(ttsFailureStep(e), (e && e.message) || ""));
}
$("voice-end-btn").addEventListener("click", () => closeVoiceLive());
$("voice-tinyvoca-btn").addEventListener("click", () => {
  if (!voiceLive.active) return;
  voiceLiveTinyVoca = !voiceLiveTinyVoca;
  syncTinyVocaToggle();
  // §107 + F15: turning the Egyptian voice on warms the
  // whole synthesis chain in the background — ONNX session
  // (the 23 MB model download) AND espeak (41 MB arz_dict
  // fetch + init, which used to land on the first spoken
  // turn) — so the first turn does not pay them mid-turn.
  // A warm-up failure is noted with its step right away, so
  // the user sees the cause before speaking instead of after
  // a silent turn. Warming only on opt-in: users who never
  // turn it on never pay the downloads.
  if (voiceLiveTinyVoca && window.TinyVoca && typeof window.TinyVoca.init === "function") {
    try {
      // F16: first download shows honest progress in the
      // note (model + pronunciation data, cached after) —
      // on a slow connection the old silent wait read as a
      // hang, then a hard failure at the 60 s timeout.
      const r = window.TinyVoca.init((p) => {
        if (!voiceLive.active || !voiceLiveTinyVoca) return;
        if (p && p.phase === "download") {
          voiceLiveNote(t("voice_downloading_voice",
            { pct: Math.round((p.fraction || 0) * 100) }));
        }
      });
      if (r && typeof r.then === "function") r.then((ok) => {
        if (!ok && voiceLive.active) {
          const last = (window.TinyVoca && window.TinyVoca.lastError) || null;
          voiceLiveNote(voiceFailureNote((last && last.step) || "unknown", (last && last.message) || "", "", ""));
        }
      }).catch(() => {});
    } catch (e) {}
  }
});
$("voice-close-btn").addEventListener("click", () => closeVoiceLive());
$("voice-rec-btn").addEventListener("click", () => {
  if (!voiceLive.active) return;
  if (voiceLive.state === "listening") voiceLiveStopRecording();
  else if (voiceLive.state === "idle" || voiceLive.state === "error") voiceLiveStartRecording();
});
async function runNotebookAudio() {
  if (nbBusy || !currentNotebook || notebookDocs.length === 0) return;
  nbBusy = true;
  setNotebookActionsEnabled();
  const btn = $("nb-audio-btn");
  const label = btn.querySelector(".nb-studio-label") || btn;
  label.textContent = t("nb_generating");
  const typing = addNotebookTyping();
  try {
    // Live fix (§100): the Studio button posted no topic and the
    // server answered "topic must not be empty" — the notebook
    // title is the topic when the user did not give one (same
    // fix as runNotebookFlashcards). §107: the title is an
    // auto-fill, not the user's words — topic_source "title",
    // so it never votes on the overview's language.
    const nb = notebooks.find((n) => n.id === currentNotebook);
    const d = await getAudioOverview(currentNotebook, (nb && nb.title) || null, { topic_source: "title" });
    typing.remove();
    addNotebookMsg("bot", d.script || t("tut_no_reply"), audioMsgOpts(d));
  } catch (e) {
    typing.remove();
    addNotebookMsg("bot", (e && e.signedOut) ? t("auth_need_sign_in") : t("tut_error") + (e.message || String(e)));
  } finally {
    nbBusy = false;
    label.textContent = t("nb_studio_audio");
    setNotebookActionsEnabled();
    refreshStudioOutputs();
    await loadNotebooks(); // §98 (F-13)
  }
}
