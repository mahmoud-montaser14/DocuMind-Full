// web/js/api.js — Phase 3 split of web/index.html (old lines 3220-3687).
// Classic script, defer, load order = file order (see web/index.html).
"use strict";




async function api(path, options) {
  // F16: /tts and /audio/* are account-only server-side
  // (require_account_user) but were missing here, so no
  // Bearer token ever rode along — even signed-in users hit
  // the anonymous 401/503 and the voice note blamed the
  // server generically (phone screenshot 2026-12-11).
  const isAuthed = /^\/(qa|chat|memory|notebooks|quota|agent|tts|audio)(\/|$)/.test(path);
  // §94 (item 6): whether a session was live when this call
  // started. A 401 for a user who was ALREADY signed out (no
  // session at all) must not wipe the open thread — there is
  // no session to clear and no user switch; the caller handles
  // the signed-out error in the thread it belongs to (the
  // Documents fallback answers free there). Only a session
  // that JUST died gets the reset (its thread belonged to the
  // signed-in user). Live, the unconditional reset blanked
  // the main area after every signed-out Documents send and
  // the answer only appeared after reopening the chat.
  const hadSession = !!authSession();
  if (isAuthed) {
    const s = authSession();
    if (s && s.access_token && s.expires_at && s.expires_at - Date.now() < 60000) {
      await refreshAuth();
    }
  }
  let res = await fetchWithAuth(path, options);
  if (res.status === 401 && isAuthed) {
    if (await refreshAuth()) {
      res = await fetchWithAuth(path, options);
    }
    if (res.status === 401) {
      saveCurrentChat();
      clearAuthSession();
      userMemories = [];
      if (hadSession) resetChatForUser();
      syncTopbar();
      const err = new Error(t("auth_need_sign_in"));
      err.signedOut = true;
      throw err;
    }
  }
  let data = null;
  try { data = await res.json(); } catch (e) { data = null; }
  if (!res.ok) {
    const detail = data && data.detail ? data.detail : t("api_error", { status: res.status });
    const err = new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    // F16: carry the HTTP status so callers can name the real
    // cause (401/503 on /tts = sign in, not "server failed").
    err.status = res.status;
    throw err;
  }
  return data;
}

let supabaseCfg = null;
function authSession() {
  try { return JSON.parse(localStorage.getItem("documind-auth") || "null"); } catch (e) { return null; }
}
function saveAuthSession(s) { try { localStorage.setItem("documind-auth", JSON.stringify(s)); } catch (e) {} }
function clearAuthSession() { try { localStorage.removeItem("documind-auth"); } catch (e) {} }
function isSignedIn() {
  const s = authSession();
  return !!(supabaseCfg && supabaseCfg.supabase_configured && s && s.access_token);
}
function jwtPayload(token) {
  try {
    const part = (token || "").split(".")[1];
    if (!part) return null;
    return JSON.parse(atob(part.replace(/-/g, "+").replace(/_/g, "/")));
  } catch (e) { return null; }
}
function sessionName(d, payload, fallback) {
  const meta = (d && d.user && d.user.user_metadata) || (payload && payload.user_metadata) || {};
  return meta.full_name || meta.name || (payload && payload.name) || (fallback && fallback.name) || null;
}
async function refreshAuth() {
  if (!supabaseCfg) {
    try {
      const r = await fetch("/config");
      if (r.ok) supabaseCfg = await r.json();
    } catch (e) {}
  }
  const s = authSession();
  if (!s || !s.refresh_token || !supabaseCfg || !supabaseCfg.supabase_configured) return false;
  try {
    const res = await fetch(supabaseCfg.supabase_url + "/auth/v1/token?grant_type=refresh_token", {
      method: "POST",
      headers: { "apikey": supabaseCfg.supabase_anon_key, "Content-Type": "application/json" },
      body: JSON.stringify({ refresh_token: s.refresh_token })
    });
    if (!res.ok) { clearAuthSession(); syncTopbar(); return false; }
    const d = await res.json();
    const payload = jwtPayload(d.access_token);
    saveCurrentChat();
    const prevUserId = chatUserId();
    saveAuthSession({
      access_token: d.access_token,
      refresh_token: d.refresh_token || s.refresh_token,
      user: (d.user && d.user.id) ? { id: d.user.id, email: d.user.email, name: sessionName(d, payload, s.user) } : (payload ? { id: payload.sub, email: payload.email, name: sessionName(d, payload, s.user) } : (s.user || null)),
      expires_at: Date.now() + (d.expires_in || 3600) * 1000
    });
    if (chatUserId() !== prevUserId) { resetChatForUser(); pullChatsFromServer(); loadMemories(); loadNotebooks(); }
    syncTopbar();
    return true;
  } catch (e) { return false; }
}
function fetchWithAuth(path, options) {
  const opts = Object.assign({}, options);
  // Fix round 6: dynamic user data must never be served from
  // the HTTP cache — a stale cached GET /memory made a deleted
  // memory reappear in the UI until a fresh app load.
  opts.cache = "no-store";
  if (/^\/(qa|chat|memory|notebooks|quota|agent|tts|audio)(\/|$)/.test(path)) {
    const s = authSession();
    if (s && s.access_token) {
      opts.headers = Object.assign({}, opts.headers, { "Authorization": "Bearer " + s.access_token });
    }
  }
  return fetch(path, opts);
}

// Perf §3.1b: client cache for idempotent GETs. In-memory +
// localStorage, versioned so a deploy can invalidate stale
// reads, TTL per endpoint (quota is the most staleness-
// sensitive at 60 s; config/modes/voices at 5 min). Only the
// four idempotent config-ish GETs use it — dynamic user data
// keeps cache:"no-store" (fix round 6). A failed fetch returns
// the cached copy when one exists (stale-while-error), else
// throws like before.
const PERF_CACHE_VERSION = "perf-v1";
const PERF_CACHE_TTL_MS = { "/config": 300000, "/agent/modes": 300000, "/quota": 60000, "/audio/voices": 300000 };
const _perfCacheMem = new Map();
function perfCacheKey(path) { return "documind-cache:" + PERF_CACHE_VERSION + ":" + path; }
function perfCacheRead(path) {
  const ttl = PERF_CACHE_TTL_MS[path];
  if (!ttl) return null;
  const mem = _perfCacheMem.get(path);
  if (mem && (Date.now() - mem.at) < ttl) return mem.data;
  try {
    const raw = localStorage.getItem(perfCacheKey(path));
    if (!raw) return null;
    const entry = JSON.parse(raw);
    if (!entry || entry.v !== PERF_CACHE_VERSION || typeof entry.at !== "number" || (Date.now() - entry.at) >= ttl) return null;
    _perfCacheMem.set(path, { at: entry.at, data: entry.data });
    return entry.data;
  } catch (e) { return null; }
}
function perfCacheWrite(path, data) {
  const at = Date.now();
  _perfCacheMem.set(path, { at, data });
  try { localStorage.setItem(perfCacheKey(path), JSON.stringify({ v: PERF_CACHE_VERSION, at, data })); } catch (e) {}
}
function perfCacheClear(path) {
  _perfCacheMem.delete(path);
  try { localStorage.removeItem(perfCacheKey(path)); } catch (e) {}
}
async function cachedApi(path, opts) {
  opts = opts || {};
  if (!opts.force) {
    const hit = perfCacheRead(path);
    if (hit !== null && hit !== undefined) return hit;
  }
  try {
    const d = await api(path, opts);
    perfCacheWrite(path, d);
    return d;
  } catch (e) {
    const hit = perfCacheRead(path);
    if (hit !== null && hit !== undefined) return hit;
    throw e;
  }
}
// Harness hook: clear the whole perf cache between checks.
window.__perfCacheClearAll = () => { for (const k of Object.keys(PERF_CACHE_TTL_MS)) perfCacheClear(k); };

// Perf §3.2a/§3.4a: SSE consumer for the streaming endpoints.
// Contract (stream worker): text/event-stream; events `token`
// {text} (incremental deltas), `done` (the FULL final JSON
// payload, exactly as the non-stream endpoint returns),
// `error` {message}. The event name may arrive as an `event:`
// line or as a `type` field inside the JSON data — both are
// accepted. ANY failure (non-200, no stream body, an `error`
// event, the stream ending with no `done`) throws, and the
// caller falls back to the existing non-stream call.
async function fetchStream(path, options) {
  const isAuthed = /^\/(qa|chat|memory|notebooks|quota|agent|tts|audio)(\/|$)/.test(path);
  if (isAuthed) {
    const s = authSession();
    if (s && s.access_token && s.expires_at && s.expires_at - Date.now() < 60000) {
      await refreshAuth();
    }
  }
  let res = await fetchWithAuth(path, options);
  if (res.status === 401 && isAuthed) {
    if (await refreshAuth()) {
      res = await fetchWithAuth(path, options);
    }
    if (res.status === 401) {
      // The signed-out reset belongs to api(), which the
      // caller's non-stream fallback runs — report it here.
      const err = new Error(t("auth_need_sign_in"));
      err.signedOut = true;
      throw err;
    }
  }
  return res;
}
async function streamJsonEvents(path, body, onEvent) {
  const res = await fetchStream(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!res.ok) throw new Error("stream failed (" + res.status + ")");
  if (!res.body || typeof res.body.getReader !== "function") throw new Error("stream body unavailable");
  const reader = res.body.getReader();
  const decoder = (typeof TextDecoder !== "undefined") ? new TextDecoder() : null;
  let buf = "";
  let donePayload = null, sawDone = false;
  const decodeChunk = (value) => {
    if (typeof value === "string") return value;
    if (decoder) { try { return decoder.decode(value, { stream: true }); } catch (e) {} }
    // No TextDecoder: byte-wise decode (last resort).
    let s = "";
    const bytes = value instanceof Uint8Array ? value : new Uint8Array(value || []);
    for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
    return s;
  };
  const handleFrame = (frame) => {
    let name = null;
    const dataLines = [];
    for (const line of frame.split("\n")) {
      if (line.indexOf("event:") === 0) name = line.slice(6).trim();
      else if (line.indexOf("data:") === 0) dataLines.push(line.slice(5).replace(/^ /, ""));
      // ":" comment lines are ignored.
    }
    if (!dataLines.length) return;
    const raw = dataLines.join("\n");
    let data = raw;
    try { data = JSON.parse(raw); } catch (e) {}
    const type = name || (data && typeof data === "object" && typeof data.type === "string" ? data.type : null) || "message";
    if (type === "done") {
      sawDone = true;
      // Tolerate a wrapped shape {type:"done", payload:{...}}.
      donePayload = (data && typeof data === "object" && data.type === "done" && data.payload && typeof data.payload === "object") ? data.payload : data;
      return;
    }
    if (type === "error") {
      const msg = (data && typeof data === "object" && data.message) ? String(data.message) : "stream error";
      throw new Error(msg);
    }
    if (typeof onEvent === "function") onEvent(type, data);
  };
  while (true) {
    let chunk;
    try { chunk = await reader.read(); } catch (e) { throw new Error("stream read failed"); }
    if (chunk.done) break;
    buf += decodeChunk(chunk.value);
    buf = buf.replace(/\r\n/g, "\n");
    const parts = buf.split("\n\n");
    buf = parts.pop();
    for (const frame of parts) { if (frame.trim()) handleFrame(frame); }
  }
  if (decoder) { try { buf += decoder.decode(); } catch (e) {} }
  if (buf.trim()) handleFrame(buf);
  if (!sawDone) throw new Error("stream ended without done");
  return donePayload;
}
// Perf: one token delta, from either event shape — {text} or a
// bare string. Anything else is not a token.
function sseTokenText(type, data) {
  if (type !== "token") return "";
  if (data && typeof data === "object") return typeof data.text === "string" ? data.text : "";
  return typeof data === "string" ? data : "";
}
// Perf: the shared onToken handler for a chat stream —
// accumulates into acc.text and renders the pending bubble.
function sseChatToken(acc, threadId, type, data) {
  const delta = sseTokenText(type, data);
  if (!delta) return;
  acc.text += delta;
  if (!_streamBubble) showStreamBubble(threadId);
  updateStreamBubble(acc.text);
  // Stage C (item 5b): persist the streamed partial,
  // throttled — a mid-stream reload must never show zero
  // replies. Local-only (no server PUT): the final delivery
  // below syncs the finished reply as before.
  persistStreamPartial(acc, threadId);
}
// Perf §106 (F-106-1): a `progress` event — the turn entered a
// long silent phase (tutor search/explain/quiz, DeepThink
// reasoning). Shows the localised stage label in the pending
// bubble so the wait is honest instead of a dead "يكتب…". Ignored
// once real tokens have arrived (tokens supersede the stage), and
// never persisted: the bubble is DOM-only until `done`.
function sseChatProgress(acc, threadId, type, data) {
  if (type !== "progress" || !data || typeof data.stage !== "string") return;
  if (acc.text) return;
  if (!_streamBubble) showStreamBubble(threadId, t("stream_stage_" + data.stage));
  else updateStreamBubbleText(t("stream_stage_" + data.stage));
}
// Perf §3.2a/§3.4a: the pending streaming bubble — DOM-only,
// never in chatMsgs until the `done` payload is delivered
// through the normal addChatMsg path (so a mid-stream reload,
// a thread switch, or a fallback never persists or duplicates
// a partial reply). Token deltas re-render the accumulated
// text with the existing md() renderer, throttled to
// animation frames; md() is idempotent on full text, so
// re-rendering is safe for markdown/tables.
let _streamBubble = null; // {nodes: [...], text: "", raf: false, timer: null, lastPaint: 0}
// Perf §106 (F-106-3): the bubble accepts an initial plain-text
// label (a progress stage) as well as token text; either way the
// nodes start with visible content — never an empty bubble.
function showStreamBubble(threadId, initialText) {
  // The send's thread is not on screen — tokens only
  // accumulate; the final delivery routes to the stored
  // record through the normal path.
  // Stage C (item 5b): remember which thread this stream
  // belongs to, so hideStreamBubble can drop its partial.
  _streamBubbleThread = threadId || chatId || null;
  if (threadId && threadId !== chatId) return;
  hideStreamBubble();
  const nodes = [];
  const mk = (log) => {
    if (!log) return;
    log.querySelectorAll(".typing").forEach((n) => n.remove());
    const div = document.createElement("div");
    div.className = "msg bot streaming";
    if (initialText) div.textContent = initialText;
    log.appendChild(div);
    nodes.push(div);
    if (logNearBottom(log)) scrollLogToBottom(log);
  };
  mk($("chat-log"));
  if (currentNotebook) mk($("notebook-log"));
  pauseLogAudio();
  _streamBubble = { nodes, text: "", raf: false, timer: null, lastPaint: 0 };
}
// Perf §106 (F-106-1): re-label the bubble with plain stage text
// (no md() — a stage label is not markdown). Used by
// sseChatProgress when the bubble already exists.
function updateStreamBubbleText(text) {
  if (!_streamBubble) return;
  for (const n of _streamBubble.nodes) {
    if (!n.isConnected) continue;
    n.textContent = text;
  }
}
function updateStreamBubble(text) {
  if (!_streamBubble) return;
  _streamBubble.text = text;
  // First token paints SYNCHRONOUSLY — the bubble must show
  // something even if no frame or timer ever fires.
  if (!_streamBubble.lastPaint) {
    _paintStreamBubble();
    return;
  }
  if (_streamBubble.raf || _streamBubble.timer) return;
  _streamBubble.raf = true;
  const render = () => {
    if (!_streamBubble) return;
    _streamBubble.raf = false;
    _streamBubble.timer = null;
    _paintStreamBubble();
  };
  // Throttle full md() re-renders to ~80 ms apart: tokens arrive
  // every few ms at Groq speed and a full re-parse per token is
  // wasted work. rAF is the preferred scheduler, but a 250 ms
  // setTimeout watchdog guarantees a paint even in a tab where
  // rAF never fires (backgrounded/headless — the cloud-browser
  // live-verify showed the bubble painting nothing until `done`).
  const sincePaint = Date.now() - _streamBubble.lastPaint;
  if (sincePaint >= 80) {
    if (typeof requestAnimationFrame === "function") requestAnimationFrame(render);
    else setTimeout(render, 0);
    _streamBubble.timer = setTimeout(render, 250);
  } else {
    _streamBubble.timer = setTimeout(render, 80 - sincePaint);
  }
}
function _paintStreamBubble() {
  if (!_streamBubble) return;
  _streamBubble.lastPaint = Date.now();
  const html = md(_streamBubble.text);
  for (const n of _streamBubble.nodes) {
    if (!n.isConnected) continue;
    n.innerHTML = html;
    const log = n.parentElement;
    if (log && logNearBottom(log)) scrollLogToBottom(log);
  }
}
function hideStreamBubble() {
  if (!_streamBubble) return;
  if (_streamBubble.timer) { try { clearTimeout(_streamBubble.timer); } catch (e) {} }
  for (const n of _streamBubble.nodes) { try { n.remove(); } catch (e) {} }
  _streamBubble = null;
  // Stage C (item 5b): the bubble is hidden only when the
  // stream is done or falling back — either way a delivery
  // follows, so any persisted partial is superseded. Drop it
  // here (one place, every stream path) instead of at each
  // delivery site; a stream that is still running re-creates
  // it on the next token.
  dropStreamPartial(_streamBubbleThread);
}
// Stage F10: a stream failure must be VISIBLE, not a silent
// fallback that looks exactly like "no streaming". Record
// it durably on window (a live phone check can read
// window.__lastStreamFailure) and keep the console trace —
// the callers still fall back to the non-stream call, but
// they now also stamp streamFallback: true on the reply, so
// the bubble carries an honest note. The fallback still
// delivers a complete answer; the failure is no longer
// invisible.
function noteStreamFailure(endpoint, error) {
  const record = { endpoint, error: String((error && error.message) || error || "stream error"), at: Date.now() };
  window.__lastStreamFailure = record;
  console.warn("[stream] " + endpoint + " failed, falling back to non-stream: " + record.error);
  return record;
}
window.noteStreamFailure = noteStreamFailure;
let _streamBubbleThread = null;
// Stage C (item 5b): throttled persistence of the streamed
// partial reply. The bubble is DOM-only until `done`, so a
// reload mid-stream used to leave the thread with the user
// question and zero replies. The partial is stored as a bot
// message flagged partial:true (rendered with the partial
// note, never as a finished reply) and updated in place —
// never appended twice. Local-only: it rides in the thread
// record, not in a server PUT; the finished reply's normal
// save+sync replaces it. At most one write per second.
function persistStreamPartial(acc, threadId) {
  if (!acc || !(acc.text || "").trim()) return;
  const now = Date.now();
  if (acc._lastPartialSave && now - acc._lastPartialSave < 1000) return;
  acc._lastPartialSave = now;
  const tid = threadId || acc.threadId || chatId;
  if (!tid) return;
  const msg = { who: "bot", text: acc.text, partial: true, mode: acc.mode || null, source: null, grounding: null, citations: null, sources: null, meta: null, greeting: false };
  if (tid === chatId) {
    const last = chatMsgs[chatMsgs.length - 1];
    if (last && last.who === "bot" && last.partial) last.text = acc.text;
    else chatMsgs.push(msg);
    const data = loadStoredChats();
    const rec = data.chats.find((c) => c.id === tid);
    if (!rec) return;
    rec.msgs = dedupeChatMsgs(chatMsgs.slice(-CHAT_MSGS_MAX));
    rec.updated = now;
    storeChatThread(data, tid);
  } else {
    const data = loadStoredChats();
    const rec = data.chats.find((c) => c.id === tid);
    if (!rec) return;
    const msgs = rec.msgs || [];
    const last = msgs[msgs.length - 1];
    if (last && last.who === "bot" && last.partial) last.text = acc.text;
    else { msgs.push(msg); rec.msgs = msgs.slice(-CHAT_MSGS_MAX); }
    rec.updated = now;
    storeChatThread(data, tid);
  }
}
// Stage C (item 5b): drop the trailing partial(s) of one
// thread — the generation that supersedes them has finished
// (or is about to start again). Open thread: remove from
// chatMsgs + any rendered node; other thread: same on the
// stored record. A non-partial reply is never touched.
function dropStreamPartial(threadId) {
  const tid = threadId || chatId;
  if (!tid) return;
  if (tid === chatId) {
    let removed = false;
    for (let i = chatMsgs.length - 1; i >= 0; i--) {
      if (chatMsgs[i].who === "bot" && chatMsgs[i].partial) { chatMsgs.splice(i, 1); removed = true; }
      else break;
    }
    if (!removed) return;
    document.querySelectorAll("#chat-log .msg.partial, #notebook-log .msg.partial").forEach((n) => { try { n.remove(); } catch (e) {} });
    _chatLogRendered = chatMsgs.length;
    const data = loadStoredChats();
    const rec = data.chats.find((c) => c.id === tid);
    if (rec) { rec.msgs = dedupeChatMsgs(chatMsgs.slice(-CHAT_MSGS_MAX)); rec.updated = Date.now(); storeChatThread(data, tid); }
  } else {
    const data = loadStoredChats();
    const rec = data.chats.find((c) => c.id === tid);
    if (!rec || !Array.isArray(rec.msgs)) return;
    let removed = false;
    for (let i = rec.msgs.length - 1; i >= 0; i--) {
      if (rec.msgs[i].who === "bot" && rec.msgs[i].partial) { rec.msgs.splice(i, 1); removed = true; }
      else break;
    }
    if (!removed) return;
    rec.updated = Date.now();
    storeChatThread(data, tid);
  }
}
