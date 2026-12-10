// web/js/memories.js — Phase 3 split of web/index.html (old lines 5547-5815 (plus lines 3904-3907, moved here from auth.js)).
// Classic script, defer, load order = file order (see web/index.html).
"use strict";

let userMemories = [];
let memoryEnabled = true;
// Decision 83: the Memory screen opens from the profile sheet,
// not from the sidebar — remember the tool it was opened over,
// so Back returns there (with the sheet on top).
let memoryReturnTool = "chat";
// Fix round 5 (live, 2026-12-06): a failed memories/summary
// fetch used to render as the honest empty state ("nothing
// saved yet") — the exact false empty the live screen showed
// over a saved memory. The flags below keep a fetch failure
// visible as an error instead, and loadMemories keeps the
// previously loaded list rather than blanking it.
let memoryLoadError = false;
let memorySummaryError = false;
let memoryProfile = { preferred_name: "", profession: "", about: "" };
async function loadMemorySettings() {
  if (!isSignedIn()) { memoryEnabled = true; return; }
  try {
    const d = await api("/memory/settings");
    memoryEnabled = d.enabled !== false;
  } catch (e) { memoryEnabled = true; }
}
async function loadMemories() {
  loadMemorySettings();
  if (!isSignedIn()) {
    userMemories = []; memoryLoadError = false;
    const loading = $("memory-list-loading");
    if (loading) loading.hidden = true;
    renderMemories(); return;
  }
  try {
    const d = await api("/memory");
    userMemories = Array.isArray(d.memories) ? d.memories : [];
    memoryLoadError = false;
  } catch (e) { memoryLoadError = true; }
  // Fix round 6: the list fetch resolved (or failed) — the
  // loading state ends here, never the empty state.
  const loading = $("memory-list-loading");
  if (loading) loading.hidden = true;
  renderMemories();
}
function formatMemories() {
  if (memoryEnabled === false) return "";
  return userMemories.slice(0, 20).map((m) => "- " + m.content).join("\n");
}
const REMEMBER_RE = /^\s*(please\s+)?(remember|افتكر|احفظ|تذكر|اتذكر)(?=$|[\s.,!؟،:;])/i;
function isRememberAsk(text) { return REMEMBER_RE.test(text || ""); }
async function handleRememberAsk(text, threadId) {
  if (!isSignedIn()) { addChatMsg("bot", t("memory_need_sign_in"), { threadId }); return; }
  const typing = addChatTyping(threadId);
  try {
    const d = await api("/memory", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
    if (d.saved) {
      await loadMemories();
      addChatMsg("bot", t("memory_saved", { content: d.content || "" }), { threadId });
    } else if (d.reason === "secret") {
      addChatMsg("bot", t("memory_secret"), { threadId });
    } else if (d.reason === "disabled") {
      addChatMsg("bot", t("memory_disabled_note"), { threadId });
    } else {
      addChatMsg("bot", t("memory_nothing"), { threadId });
    }
  } catch (e) {
    addChatMsg("bot", t("tut_error") + (e.message || String(e)), { threadId });
  } finally { typing.remove(); }
}
// §96 (P2-12): ONE shared memory row builder for the account
// sheet list and the Memory screen list (was a ~60-line
// duplicated builder in each).
function buildMemoryRow(m) {
  const row = document.createElement("div");
  row.className = "account-memory-row";
  const span = document.createElement("span");
  span.className = "account-memory-text";
  span.textContent = m.content;
  const del = document.createElement("button");
  del.type = "button";
  del.className = "account-memory-del";
  del.textContent = "×";
  del.setAttribute("aria-label", t("account_memory_delete"));
  del.dataset.id = m.id;
  del.addEventListener("click", async (event) => {
    // Fix round 6 (live 2026-12-06, data loss): clicking ×
    // deleted the WRONG memory. Resolve the row by its stable
    // id AT CLICK TIME, read from the button itself — never by
    // a closure over a possibly stale render, never by list
    // position — and re-fetch the list from the server after
    // the delete, so the rendered rows can never disagree with
    // the database (and a deleted row can never reappear from
    // a stale copy).
    const id = event.currentTarget.dataset.id;
    try { await api("/memory/" + encodeURIComponent(id), { method: "DELETE" }); }
    catch (e) { return; }
    userMemories = userMemories.filter((x) => x.id !== id);
    renderMemories();
    renderMemoryList();
    loadMemoryProfile();
    await loadMemories();
    renderMemoryList();
    loadMemorySummary();
  });
  row.appendChild(span);
  row.appendChild(del);
  return row;
}
function renderMemories() {
  const list = $("account-memory-list"), empty = $("account-memory-empty");
  if (!list || !empty) return;
  empty.hidden = userMemories.length !== 0 && !memoryLoadError;
  empty.textContent = memoryLoadError ? t("memory_load_error") : t("account_memory_empty");
  list.innerHTML = "";
  userMemories.forEach((m) => list.appendChild(buildMemoryRow(m)));
}

// --- Decision 74-memory-UI: Memory screen ---------------------------
// The screen reads the caller's profile values from the saved
// profile memories (memory_value is the raw field value) and
// renders the server-composed summary. When the toggle is off
// the fields are disabled and nothing is saved or used.
function loadMemoryProfile() {
  memoryProfile = { preferred_name: "", profession: "", about: "" };
  userMemories.forEach((m) => {
    if (m.memory_type !== "profile") return;
    if (m.memory_key === "name") memoryProfile.preferred_name = m.memory_value || "";
    if (m.memory_key === "profession") memoryProfile.profession = m.memory_value || "";
    if (m.memory_key === "about") memoryProfile.about = m.memory_value || "";
  });
}
function renderMemoryScreen() {
  const toggle = $("memory-toggle");
  if (toggle) toggle.setAttribute("aria-pressed", memoryEnabled ? "true" : "false");
  const off = !memoryEnabled;
  ["memory-name", "memory-profession", "memory-about"].forEach((id) => {
    const el = $(id);
    if (el) el.disabled = off;
  });
  const save = $("memory-profile-save");
  if (save) save.disabled = off;
  const name = $("memory-name");
  if (name) name.value = memoryProfile.preferred_name || "";
  const prof = $("memory-profession");
  if (prof) prof.value = memoryProfile.profession || "";
  const about = $("memory-about");
  if (about) about.value = memoryProfile.about || "";
  renderMemoryList();
}
async function loadMemorySummary() {
  const sectionsBox = $("memory-summary-sections");
  const empty = $("memory-summary-empty");
  const updated = $("memory-updated");
  const loading = $("memory-summary-loading");
  const hideLoading = () => { if (loading) loading.hidden = true; };
  if (!sectionsBox) return;
  sectionsBox.innerHTML = "";
  if (updated) updated.hidden = true;
  if (!isSignedIn()) {
    hideLoading();
    if (empty) { empty.hidden = false; empty.textContent = t("memory_need_sign_in"); }
    return;
  }
  if (!memoryEnabled) {
    hideLoading();
    if (empty) { empty.hidden = false; empty.textContent = t("memory_disabled_note"); }
    return;
  }
  try {
    const d = await api("/memory/summary?lang=" + encodeURIComponent(uiLang === "ar" ? "ar" : "en"));
    if (!d.sections || !d.sections.length) {
      hideLoading();
      memorySummaryError = false;
      if (empty) { empty.hidden = false; empty.textContent = t("memory_summary_empty"); }
      return;
    }
    hideLoading();
    memorySummaryError = false;
    if (empty) empty.hidden = true;
    d.sections.forEach((s) => {
      const div = document.createElement("div");
      div.className = "memory-summary-section";
      const h = document.createElement("h3");
      h.textContent = s.title;
      const p = document.createElement("p");
      p.textContent = s.text;
      div.appendChild(h);
      div.appendChild(p);
      sectionsBox.appendChild(div);
    });
    if (updated && d.updated_at) {
      updated.hidden = false;
      updated.textContent = t("memory_updated", { when: new Date(d.updated_at).toLocaleString() });
    }
  } catch (e) {
    // Fix round 5: a failed summary fetch is an error, never
    // the honest empty state — the live screen showed "nothing
    // saved yet" over a saved memory because the fetch failed.
    hideLoading();
    memorySummaryError = true;
    if (empty) { empty.hidden = false; empty.textContent = t("memory_summary_error"); }
  }
}
function renderMemoryList() {
  const list = $("memory-list"), empty = $("memory-list-empty");
  if (!list || !empty) return;
  empty.hidden = userMemories.length !== 0 && !memoryLoadError;
  empty.textContent = memoryLoadError ? t("memory_load_error") : t("account_memory_empty");
  list.innerHTML = "";
  userMemories.forEach((m) => list.appendChild(buildMemoryRow(m)));
}
async function openMemoryScreen() {
  closeAccountSheet();
  // Decision 83: the Memory screen is no longer a sidebar tool —
  // it opens from the profile sheet. Remember the tool it was
  // opened over, so Back returns there (with the sheet) — but
  // never clobber it when the screen is re-opened while already
  // showing (a re-fetch), or Back would return to itself.
  const activeSection = document.querySelector("section.tool.active");
  const activeTool = activeSection
    ? activeSection.id.replace(/^tool-/, "") : "chat";
  if (activeTool !== "memory") memoryReturnTool = activeTool;
  document.querySelectorAll("section.tool").forEach((s) => s.classList.toggle("active", s.id === "tool-memory"));
  document.body.classList.remove("nav-open");
  syncTopbar();
  // Fix round 4 (live, 2026-12-06): the screen re-fetches the
  // caller's saved memories from the server every time it
  // opens. It used to render whatever stale list happened to
  // be in memory, so a fact saved in the chat never showed up
  // here — including after a full page reload.
  // Fix round 6: the first open STILL rendered "nothing saved
  // yet" over rows that existed — the section was activated
  // before the fetches completed (and the summary fetch was not
  // even awaited), while the empty texts sat visible by default
  // in the static HTML. Show a loading state first, await BOTH
  // fetches, then render — the empty text appears only when a
  // fetch confirms zero rows.
  const summaryLoading = $("memory-summary-loading");
  if (summaryLoading) summaryLoading.hidden = false;
  const listLoading = $("memory-list-loading");
  if (listLoading) listLoading.hidden = false;
  const summaryEmpty = $("memory-summary-empty");
  if (summaryEmpty) summaryEmpty.hidden = true;
  const listEmpty = $("memory-list-empty");
  if (listEmpty) listEmpty.hidden = true;
  await loadMemories();
  await loadMemorySettings();
  loadMemoryProfile();
  renderMemoryScreen();
  await loadMemorySummary();
}
function closeMemoryScreen() {
  // Decision 83: Back returns to the profile sheet, over the
  // tool the Memory screen was opened from — never a dead end.
  const tool = memoryReturnTool || "chat";
  document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tool === tool));
  document.querySelectorAll("section.tool").forEach((s) => s.classList.toggle("active", s.id === "tool-" + tool));
  syncTopbar();
  openAccountSheet();
}
// Phase 3 split: these two wirings live here, not in auth.js with the
// other account-sheet wirings, because they pass openMemoryScreen /
// closeMemoryScreen as BARE references — evaluated at load time, so
// they must run after those functions are defined. The single file
// used to cover this by whole-script hoisting; separate scripts do
// not hoist across each other (verified by /tmp/phase3/analyze2.js).
const memRowBtn = $("account-memory-open-row");
if (memRowBtn) memRowBtn.addEventListener("click", openMemoryScreen);
const memBackBtn = $("memory-back-btn");
if (memBackBtn) memBackBtn.addEventListener("click", closeMemoryScreen);
async function maybeExtractMemories(text) {
  // Phase 2 extraction (decision 74-fix): after a free-chat
  // message, the server extracts saveable facts. Fire-and-
  // forget — it never blocks the reply. The server enforces
  // the toggle; the client skips the call entirely when off.
  if (!isSignedIn() || memoryEnabled === false) return;
  try {
    const d = await api("/memory/extract", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) });
    if (d && d.extracted) await loadMemories();
  } catch (e) {}
}
