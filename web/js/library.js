// web/js/library.js — Phase 3 split of web/index.html (old lines 3975-4288).
// Classic script, defer, load order = file order (see web/index.html).
"use strict";

function renderHealth() {
  const el = $("health");
  const okKey = "health_ok";
  const downKey = "health_down";
  if (lastHealth === null) { el.innerHTML = esc(t("health_checking")); return; }
  if (lastHealth === false) { el.innerHTML = '<span class="bad">' + esc(t(downKey)) + '</span>'; return; }
  const h = lastHealth;
  el.innerHTML = '<span class="ok">' + esc(t(okKey)) + '</span> · ' +
    esc(h.llm_available ? h.llm_model : t("health_llm_off"));
}
api("/health").then((h) => { lastHealth = h; renderHealth(); }).catch(() => { lastHealth = false; renderHealth(); });
// §98 (C2): minimal quota indicator — GET /quota returns
// {"groq_tpd_used","groq_tpd_limit":200000,"groq_reset",
// "orpheus_remaining","orpheus_limit":100,"note":"server-side
// estimate only"}. Rendered defensively: if the endpoint 404s
// or errors, the indicator simply stays hidden — never an
// error state. Unobtrusive, in the sidebar footer under #health.
let _quota = null;
async function loadQuota() {
  let q = null;
  try { q = await cachedApi("/quota"); } catch (e) { q = null; }
  // §98 (C2): a 404/error hides the indicator entirely (and
  // clears any stale reading) — never an error state.
  if (!q || typeof q !== "object") { _quota = null; renderQuota(); return; }
  _quota = q;
  renderQuota();
}
function renderQuota() {
  const el = $("quota-indicator");
  if (!el) return;
  if (!_quota) { el.hidden = true; el.textContent = ""; return; }
  const q = _quota;
  const parts = [];
  if (typeof q.groq_tpd_used === "number") parts.push(t("quota_groq", { used: q.groq_tpd_used, limit: q.groq_tpd_limit || 200000 }));
  if (typeof q.orpheus_remaining === "number") parts.push(t("quota_orpheus", { n: q.orpheus_remaining, limit: q.orpheus_limit || 100 }));
  if (!parts.length) { el.hidden = true; return; }
  el.textContent = parts.join(" · ") + (q.groq_reset ? " · " + t("quota_reset", { when: q.groq_reset }) : "");
  el.hidden = false;
}
loadQuota();

function ragAudioExt(name) {
  const i = (name || "").lastIndexOf(".");
  return i < 0 ? "" : name.slice(i).toLowerCase();
}
function ragSegmentText(job) {
  const res = (job && job.result) || {};
  const segs = Array.isArray(res.segments) ? res.segments : [];
  const fmt = (s) => {
    s = Math.max(0, Math.floor(s || 0));
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), ss = s % 60;
    const mm = h ? String(m).padStart(2, "0") : String(m);
    return "[" + (h ? h + ":" + mm : mm) + ":" + String(ss).padStart(2, "0") + "]";
  };
  const lines = segs
    .filter((g) => g && !g.unclear && (g.text || "").trim())
    .map((g) => fmt(g.start) + " " + g.text.trim());
  if (lines.length) return lines.join("\n");
  return (res.transcript || "").trim();
}

function linkStatusMessage(d, url) {
  const isYT = /(?:youtu\.be|youtube\.com)/i.test(url || "");
  if (d.source === "transcript") return t(d.refreshed ? "nb_link_refreshed_transcript" : "nb_link_added_transcript", { name: d.doc_id });
  if (d.refreshed) return t(isYT && d.transcript_error ? "nb_link_refreshed_page_fallback_reason" : "nb_link_refreshed", { name: d.doc_id, reason: d.transcript_error || "" });
  if (isYT) return t(d.transcript_error ? "nb_link_added_page_fallback_reason" : "nb_link_added_page_fallback", { name: d.doc_id, reason: d.transcript_error || "" });
  return t("nb_link_added", { name: d.doc_id });
}

let _lastDocs = null;
let _libDeleteArmed = null;
function disarmLibDelete() {
  if (_libDeleteArmed) {
    _libDeleteArmed.textContent = "×";
    _libDeleteArmed.classList.remove("armed");
    delete _libDeleteArmed.dataset.armed;
    _libDeleteArmed = null;
  }
}
document.addEventListener("click", () => disarmLibDelete());

// Decision 87 (Library view): the library list renders here —
// name, chunk count, added date, per-doc delete with a
// two-click confirmation (first click arms, second deletes).
// _lastDocs is still kept fresh: the notebook library picker
// reads it, so the delete must refresh it via loadDocs().
function formatAddedDate(v) {
  const dt = new Date(v);
  return isNaN(dt.getTime()) ? String(v) : dt.toLocaleDateString();
}
function renderDocsList(d) {
  const box = $("lib-docs");
  _libDeleteArmed = null;
  _lastDocs = d;
  if (!box) return;
  if (!d.documents.length) { box.innerHTML = '<p class="muted">' + esc(t("lib_no_docs")) + '</p>'; return; }
  box.innerHTML = '<table><tr><th>' + esc(t("lib_th_doc")) + '</th><th>' + esc(t("lib_th_chunks")) + '</th><th>' + esc(t("lib_th_added")) + '</th><th></th></tr>' +
    d.documents.map((x) => "<tr><td>" + esc(x.name || x.doc_id) + "</td><td>" + esc(x.chunks) + "</td><td>" + esc(x.added_at ? formatAddedDate(x.added_at) : "—") + '</td><td><button class="secondary" data-del="' + esc(x.doc_id) + '" title="' + esc(t("lib_delete")) + '">×</button></td></tr>').join("") +
    '</table><p class="muted">' + esc(t("lib_docs_summary", { n: d.total_documents, c: d.total_chunks })) + '</p>';
  box.querySelectorAll("[data-del]").forEach((b) => b.addEventListener("click", async (ev) => {
    ev.stopPropagation();
    if (b.dataset.armed !== "1") {
      disarmLibDelete();
      b.dataset.armed = "1";
      b.textContent = t("lib_delete_confirm");
      b.classList.add("armed");
      _libDeleteArmed = b;
      return;
    }
    _libDeleteArmed = null;
    try { await api("/qa/documents/" + encodeURIComponent(b.dataset.del), { method: "DELETE" }); loadDocs(); }
    catch (e) { showError(box, e); }
  }));
}

async function loadDocs() {
  const box = $("lib-docs");
  _libDeleteArmed = null;
  try {
    // §98 (N-07): paginated list — never assume the full list
    // comes back in one call (server default 100, max 200).
    const d = await api("/qa/documents?limit=100");
    renderDocsList(d);
  } catch (e) {
    if (e && e.signedOut) {
      if (box) box.innerHTML = '<p class="muted">' + esc(t("auth_need_sign_in")) + '</p><button class="primary" id="lib-docs-signin-btn">' + esc(t("auth_sign_in")) + '</button>';
      const sb = $("lib-docs-signin-btn");
      if (sb) sb.addEventListener("click", () => openAuthModal("signin"));
      return;
    }
    if (box) showError(box, e);
  }
}
loadDocs();

// Decision 87: library-level link add — the same POST /qa/links
// extraction as the notebook quick-add link (Jina Reader for
// pages, transcript first for YouTube), into the library, no
// notebook. The result message reuses linkStatusMessage, so
// transcript/page/fallback errors are reported honestly.
$("lib-link-btn").addEventListener("click", async () => {
  const box = $("lib-upload-result");
  const input = $("lib-link");
  const url = input.value.trim();
  if (!/^https?:\/\//i.test(url)) { box.innerHTML = '<div class="error">' + esc(t("nb_link_invalid")) + '</div>'; return; }
  box.innerHTML = '<p class="muted">' + esc(t("nb_quick_uploading")) + '</p>';
  try {
    const d = await api("/qa/links", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ url }) });
    input.value = "";
    box.innerHTML = '<div class="card">' + esc(linkStatusMessage(d, url)) + '</div>';
    await loadDocs();
  } catch (e) {
    if (e && e.signedOut) { box.innerHTML = '<p class="muted">' + esc(t("auth_need_sign_in")) + '</p>'; return; }
    box.innerHTML = '<div class="error">' + esc(t("nb_link_failed", { err: (e && e.message) || "" })) + '</div>';
  }
});

// Decision 87: upload row — the same POST /qa/upload path as
// chat attach / notebook quick-add (audio is transcribed
// client-side first via transcribeAudioFile, then uploaded as
// .txt). The list refreshes from the server afterwards.
$("lib-upload-btn").addEventListener("click", async () => {
  const files = [...$("lib-files").files];
  const box = $("lib-upload-result");
  if (!files.length) { box.innerHTML = '<div class="error">' + esc(t("lib_err_nofile")) + '</div>'; return; }
  const docs = [], audios = [];
  for (const f of files) ([".wav", ".mp3"].includes(ragAudioExt(f.name)) ? audios : docs).push(f);
  const skipped = [];
  const fd = new FormData();
  // §96 (P3-7): the label promises .pdf/.txt max 10 MB — check
  // docs client-side before POST, like the audio path does,
  // and report skipped files instead of letting the server
  // reject the whole batch.
  const LIB_MAX_DOC_BYTES = 10 * 1024 * 1024;
  for (const f of docs) {
    if (f.size > LIB_MAX_DOC_BYTES) { skipped.push(t("lib_doc_too_big", { name: f.name })); continue; }
    fd.append("files", f);
  }
  for (let i = 0; i < audios.length; i++) {
    const f = audios[i];
    if (f.size > CHAT_MAX_UPLOAD_BYTES) { skipped.push(t("rag_audio_too_big", { name: f.name })); continue; }
    box.innerHTML = '<p class="muted">' + esc(t("lib_transcribing", { name: f.name, i: i + 1, n: audios.length })) + '</p>';
    let text = "";
    try {
      const job = await transcribeAudioFile(f);
      text = ragSegmentText(job);
    } catch (e) { skipped.push(t("rag_audio_failed", { name: f.name })); continue; }
    if (!text) { skipped.push(t("rag_audio_empty", { name: f.name })); continue; }
    fd.append("files", new File([text], f.name + ".txt", { type: "text/plain" }));
  }
  if (![...fd.keys()].length) {
    box.innerHTML = skipped.map((s) => '<div class="error">' + esc(s) + '</div>').join("");
    return;
  }
  box.innerHTML = '<p class="muted">' + esc(t("lib_uploading")) + '</p>';
  try {
    const d = await api("/qa/upload", { method: "POST", body: fd });
    box.innerHTML = '<div class="card">' + esc(t("lib_uploaded", { n: d.documents.length, c: d.chunks_indexed, t: d.total_chunks })) + '</div>'
      + (skipped.length ? '<p class="muted">' + skipped.map(esc).join("<br>") + '</p>' : "");
    await loadDocs();
  } catch (e) {
    if (e && e.signedOut) { box.innerHTML = '<p class="muted">' + esc(t("auth_need_sign_in")) + '</p>'; return; }
    showError(box, e);
  }
});
$("lib-docs-btn").addEventListener("click", loadDocs);


let audioPoll = null;
function renderAudioStatus(s) {
  const box = $("audio-status");
  const line = s.transcribing ? t("aud_job_status", { status: s.status }) : t("aud_job_status2", { status: s.status });
  box.innerHTML = '<p class="muted">' + esc(line) + '</p>';
}
$("audio-btn").addEventListener("click", async () => {
  const f = $("audio-file").files[0];
  const statusBox = $("audio-status"), box = $("audio-result");
  if (!f) { showError(statusBox, new Error(t("aud_err_nofile"))); return; }
  const participants = $("audio-participants").value.split(",").map((s) => s.trim()).filter(Boolean);
  const fd = new FormData(); fd.append("file", f);
  // §97 (Task 2): same UI-language hint as
  // transcribeAudioFile — Arabic audio transcribes in Arabic
  // script, never Latin transliteration; a bad value sends
  // nothing and the server auto-detects.
  if (/^[a-z]{2}$/i.test(uiLang || "")) fd.append("language", String(uiLang).toLowerCase());
  if (participants.length) fd.append("participants", JSON.stringify(participants));
  $("audio-btn").disabled = true;
  statusBox.innerHTML = '<p class="muted">' + esc(t("aud_uploading")) + '</p>'; box.innerHTML = "";
  try {
    const job = await api("/audio/jobs", { method: "POST", body: fd });
    lastAudioStatus = { job_id: job.job_id, status: job.status, transcribing: true };
    renderAudioStatus(lastAudioStatus);
    if (audioPoll) clearInterval(audioPoll);
    audioPoll = setInterval(async () => {
      try {
        const j = await api("/audio/jobs/" + job.job_id);
        lastAudioStatus = { job_id: j.job_id, status: j.status, transcribing: j.status !== "done" && j.status !== "failed" };
        renderAudioStatus(lastAudioStatus);
        if (j.status === "done") { clearInterval(audioPoll); $("audio-btn").disabled = false; lastAudio = j.result; renderAudio(j.result); }
        if (j.status === "failed") { clearInterval(audioPoll); $("audio-btn").disabled = false; showError(statusBox, new Error(j.error || t("aud_job_failed"))); }
      } catch (e) { clearInterval(audioPoll); $("audio-btn").disabled = false; showError(statusBox, e); }
    }, 2000);
  } catch (e) { $("audio-btn").disabled = false; showError(statusBox, e); }
});

function renderAudio(r) {
  const box = $("audio-result");
  const dur = r.duration_s == null ? t("aud_dur_unknown") : t("aud_dur_s", { s: r.duration_s.toFixed(1) });
  let html = '<div class="result"><div class="card">' +
    badge(r.mode, "blue") + badge(t("aud_asr_badge", { m: r.asr_model }), "grey") +
    '<p>' + esc(r.message || "") + '</p>' +
    '<p class="muted">' + esc(t("aud_file_line", { f: r.filename, fmt: r.audio_format, dur: dur, t: r.transcription_time_s })) + '</p>';
  if (r.diarization && r.diarization.enabled)
    html += '<p><b>' + esc(t("aud_speakers")) + '</b> ' + esc((r.diarization.speakers || []).join(", ") || t("aud_no_speakers")) + '</p>';
  if (r.separation && r.separation.enabled)
    html += '<p class="muted">' + esc(t("aud_sep", { x: r.separation.error || t("aud_sep_applied") })) + '</p>';
  html += '<p><b>' + esc(t("aud_transcript")) + '</b></p><p class="answer">' + esc(r.transcript || t("aud_empty")) + '</p>';
  if (r.segments && r.segments.length) {
    html += '<p><b>' + esc(t("aud_segments")) + '</b></p>' + r.segments.map((s) =>
      '<div class="seg' + (s.unclear ? " unclear" : "") + '">' +
      '<span class="who">' + esc(s.speaker || "") + '</span> ' +
      '<span class="when">' + (s.start != null ? Number(s.start).toFixed(1) + "s–" + Number(s.end).toFixed(1) + "s" : "") + '</span>' +
      (s.unclear ? ' ' + badge(t("aud_unclear"), "amber") : "") +
      '<div>' + esc(s.text || "") + '</div></div>').join("");
  }
  const n = r.notes || {};
  html += '<p><b>' + esc(t("aud_notes")) + '</b></p>';
  if (n.summary) html += '<p>' + esc(n.summary) + '</p>';
  if (n.key_points && n.key_points.length)
    html += '<p><b>' + esc(t("aud_keypoints")) + '</b></p><ul>' + n.key_points.map((k) => "<li>" + esc(k) + "</li>").join("") + '</ul>';
  if (n.decisions && n.decisions.length)
    html += '<p><b>' + esc(t("aud_decisions")) + '</b></p><ul>' + n.decisions.map((k) => "<li>" + esc(typeof k === "string" ? k : k.text || JSON.stringify(k)) + "</li>").join("") + '</ul>';
  if (n.action_items && n.action_items.length)
    html += '<p><b>' + esc(t("aud_actions")) + '</b></p><table><tr><th>' + esc(t("aud_act_action")) + '</th><th>' + esc(t("aud_act_owner")) + '</th><th>' + esc(t("aud_act_due")) + '</th></tr>' +
      n.action_items.map((a) => "<tr><td>" + esc(a.text) + "</td><td>" + esc(a.owner || "—") + "</td><td>" + esc(a.due || "—") + "</td></tr>").join("") + '</table>';
  if (n.follow_up_questions && n.follow_up_questions.length)
    html += '<p><b>' + esc(t("aud_followup")) + '</b></p><ul>' + n.follow_up_questions.map((k) => "<li>" + esc(k) + "</li>").join("") + '</ul>';
  if (n.reason) html += '<p class="muted">' + esc(n.reason) + '</p>';
  html += '</div></div>';
  box.innerHTML = html;
}

async function loadVoices() {
  const box = $("voices-list");
  try {
    const d = await cachedApi("/audio/voices");
    box.innerHTML = d.voices.length
      ? '<ul>' + d.voices.map((v) => "<li>" + esc(v) + ' <button class="secondary" data-del="' + esc(v) + '">' + esc(t("aud_delete")) + '</button></li>').join("") + '</ul>'
      : '<p class="muted">' + esc(t("aud_no_voices")) + '</p>';
    box.querySelectorAll("[data-del]").forEach((b) => b.addEventListener("click", async () => {
      try { await api("/audio/voices/" + encodeURIComponent(b.dataset.del), { method: "DELETE" }); perfCacheClear("/audio/voices"); loadVoices(); }
      catch (e) { showError($("voice-result"), e); }
    }));
  } catch (e) { showError(box, e); }
}
$("voices-refresh-btn").addEventListener("click", () => { perfCacheClear("/audio/voices"); loadVoices(); });
loadVoices();
$("voice-enroll-btn").addEventListener("click", async () => {
  const name = $("voice-name").value.trim();
  const f = $("voice-file").files[0];
  const box = $("voice-result");
  if (!name || !f) { box.innerHTML = '<div class="error">' + esc(t("aud_err_enrol")) + '</div>'; return; }
  const fd = new FormData(); fd.append("name", name); fd.append("file", f);
  box.innerHTML = '<p class="muted">' + esc(t("aud_enrolling")) + '</p>';
  try {
    const d = await api("/audio/voices", { method: "POST", body: fd });
    box.innerHTML = '<div class="card">' + esc(d.message || t("aud_enrolled")) + '</div>';
    perfCacheClear("/audio/voices"); loadVoices();
  } catch (e) { showError(box, e); }
});

const isArabicText = (s) => /[\u0600-\u06FF]/.test(s || "");
function newSessionId() { return "web-" + Math.random().toString(16).slice(2, 10) + Date.now().toString(36); }
