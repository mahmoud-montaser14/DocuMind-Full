// web/js/auth.js — Phase 3 split of web/index.html (old lines 3688-3974 (minus lines 3904-3907, moved to memories.js)).
// Classic script, defer, load order = file order (see web/index.html).
"use strict";
async function loadConfig() {
  try { supabaseCfg = await cachedApi("/config"); }
  catch (e) { supabaseCfg = { supabase_configured: false }; }
  syncTopbar();
  loadDocs();
  if (isSignedIn()) { pullChatsFromServer(); loadMemories(); loadNotebooks(); }
}
function handleOAuthCallback() {
  if (!location.hash || location.hash.length < 2) return;
  const params = new URLSearchParams(location.hash.slice(1));
  const access_token = params.get("access_token");
  if (!access_token) return;
  const refresh_token = params.get("refresh_token");
  const expires_in = parseInt(params.get("expires_in") || "3600", 10) || 3600;
  const payload = jwtPayload(access_token);
  saveAuthSession({
    access_token,
    refresh_token,
    user: payload ? { id: payload.sub, email: payload.email, name: sessionName(null, payload, null) } : null,
    expires_at: Date.now() + expires_in * 1000
  });
  history.replaceState(null, "", location.pathname + location.search);
}
handleOAuthCallback();
loadConfig();

function showError(container, err) {
  container.innerHTML = '<div class="error">' + esc(err.message || String(err)) + '</div>';
}
function badge(text, kind) { return '<span class="badge ' + kind + '">' + esc(text) + '</span>'; }

function syncTopbar() {
  const active = document.querySelector("#tabs button.active");
  if (active) $("topbar-title").textContent = active.textContent.trim();
  renderSidebarAccount();
  renderAccountSheet();
  renderAuthModal();
}

function renderSidebarAccount() {
  const signin = $("sidebar-signin-btn"), avatar = $("sidebar-avatar-btn");
  if (!signin || !avatar) return;
  if (!supabaseCfg || !supabaseCfg.supabase_configured) {
    signin.hidden = true; avatar.hidden = true; return;
  }
  const signedIn = isSignedIn();
  signin.hidden = signedIn;
  avatar.hidden = !signedIn;
  if (signedIn) {
    const email = accountSessionEmail();
    $("sidebar-initial").textContent = email ? email[0].toUpperCase() : "?";
    $("sidebar-initial").title = email ? t("auth_welcome", { email }) : "";
  } else {
    $("sidebar-initial").textContent = "";
    $("sidebar-initial").title = "";
  }
}

function accountSessionEmail() {
  const s = authSession();
  const payload = s && s.access_token ? jwtPayload(s.access_token) : null;
  return (payload && payload.email) || (s && s.user && s.user.email) || "";
}
function accountDisplayName() {
  const s = authSession();
  const payload = s && s.access_token ? jwtPayload(s.access_token) : null;
  const name = sessionName(null, payload, s && s.user);
  if (name) return name;
  const email = accountSessionEmail();
  return email ? email.split("@")[0] : "";
}
function accountInitials(name, email) {
  const parts = (name || "").trim().split(/\s+/).filter(Boolean);
  if (parts.length >= 2) return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
  if (parts.length === 1) return parts[0][0].toUpperCase();
  return email ? email[0].toUpperCase() : "?";
}

function renderAccountSheet() {
  const sheet = $("account-sheet");
  if (!sheet) return;
  renderMemories();
  if (!isSignedIn()) return;
  const email = accountSessionEmail();
  const name = accountDisplayName();
  $("account-avatar-big").textContent = accountInitials(name, email);
  $("account-name").textContent = name;
  $("account-email").textContent = email;
  $("account-lang-en").classList.toggle("active", uiLang === "en");
  $("account-lang-ar").classList.toggle("active", uiLang === "ar");
  $("account-theme-light").classList.toggle("active", uiTheme === "light");
  $("account-theme-dark").classList.toggle("active", uiTheme === "dark");
  $("account-sheet-close-btn").setAttribute("aria-label", t("account_close"));
}
function openAccountSheet() {
  if (!isSignedIn()) return;
  $("account-sheet").hidden = false;
  _dialogOpened("account-sheet", closeAccountSheet);
  renderAccountSheet();
  loadMemories();
  $("account-sheet-close-btn").focus();
}
function closeAccountSheet() {
  const sheet = $("account-sheet");
  if (sheet) sheet.hidden = true;
  _dialogClosed("account-sheet");
}

let authMode = "signin";
function renderAuthModal() {
  const modal = $("auth-modal");
  if (!modal) return;
  $("auth-tab-signin").classList.toggle("active", authMode === "signin");
  $("auth-tab-signup").classList.toggle("active", authMode === "signup");
  $("auth-subtitle").textContent = t(authMode === "signin" ? "auth_subtitle_signin" : "auth_subtitle_signup");
  $("auth-password-label").textContent = t(authMode === "signin" ? "auth_password" : "auth_password_min");
  $("auth-submit-btn").textContent = t(authMode === "signin" ? "auth_sign_in" : "auth_create_account");
  $("auth-switch").textContent = t(authMode === "signin" ? "auth_no_account" : "auth_have_account");
}
function openAuthModal(mode) {
  if (mode) authMode = mode;
  const err = $("auth-error");
  err.hidden = true;
  err.textContent = "";
  renderAuthModal();
  $("auth-modal").hidden = false;
  _dialogOpened("auth-modal", closeAuthModal);
  $("auth-email").focus();
}
function closeAuthModal() { $("auth-modal").hidden = true; _dialogClosed("auth-modal"); }
function showAuthError(msg) {
  const err = $("auth-error");
  err.textContent = msg;
  err.hidden = false;
}
function finishSignIn(d) {
  const payload = jwtPayload(d.access_token);
  saveCurrentChat();
  saveAuthSession({
    access_token: d.access_token,
    refresh_token: d.refresh_token,
    user: (d.user && d.user.id) ? { id: d.user.id, email: d.user.email, name: sessionName(d, payload, null) } : (payload ? { id: payload.sub, email: payload.email, name: sessionName(d, payload, null) } : null),
    expires_at: Date.now() + (d.expires_in || 3600) * 1000
  });
  closeAuthModal();
  resetChatForUser();
  pullChatsFromServer();
  loadMemories();
  loadNotebooks();
  syncTopbar();
  loadDocs();
}
async function authEmail() {
  const email = $("auth-email").value.trim();
  const password = $("auth-password").value;
  // §96 (P2-20): an empty/invalid email used to report the
  // password error — validate each field with its own message.
  if (!email || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) { showAuthError(t("auth_email_invalid")); return; }
  if (password.length < 6) { showAuthError(t("auth_password_min")); return; }
  if (!supabaseCfg || !supabaseCfg.supabase_configured) return;
  $("auth-submit-btn").disabled = true;
  try {
    if (authMode === "signup") {
      const res = await fetch(supabaseCfg.supabase_url + "/auth/v1/signup", {
        method: "POST",
        headers: { "apikey": supabaseCfg.supabase_anon_key, "Content-Type": "application/json" },
        body: JSON.stringify({ email, password })
      });
      let d = null;
      try { d = await res.json(); } catch (e) { d = null; }
      if (!res.ok) {
        const msg = (d && d.message) || "";
        showAuthError(/already registered/i.test(msg) ? t("auth_email_exists") : (msg || t("auth_invalid")));
        return;
      }
      if (d && d.access_token) { finishSignIn(d); return; }
      showAuthError(t("auth_check_email"));
      return;
    }
    const res = await fetch(supabaseCfg.supabase_url + "/auth/v1/token?grant_type=password", {
      method: "POST",
      headers: { "apikey": supabaseCfg.supabase_anon_key, "Content-Type": "application/json" },
      body: JSON.stringify({ email, password })
    });
    let d = null;
    try { d = await res.json(); } catch (e) { d = null; }
    if (!res.ok) { showAuthError(t("auth_invalid")); return; }
    finishSignIn(d);
  } catch (e) {
    showAuthError(t("auth_invalid"));
  } finally {
    $("auth-submit-btn").disabled = false;
  }
}
async function signOut() {
  closeAccountSheet();
  const s = authSession();
  if (s && s.access_token && supabaseCfg && supabaseCfg.supabase_configured) {
    try {
      await fetch(supabaseCfg.supabase_url + "/auth/v1/logout", {
        method: "POST",
        headers: { "apikey": supabaseCfg.supabase_anon_key, "Authorization": "Bearer " + s.access_token }
      });
    } catch (e) {}
  }
  saveCurrentChat();
  clearAuthSession();
  userMemories = [];
  resetChatForUser();
  syncTopbar();
  loadDocs();
}
$("sidebar-signin-btn").addEventListener("click", () => openAuthModal("signin"));
$("sidebar-avatar-btn").addEventListener("click", openAccountSheet);
$("account-sheet-close-btn").addEventListener("click", closeAccountSheet);
$("account-signout-btn").addEventListener("click", signOut);
const memToggle = $("memory-toggle");
if (memToggle) memToggle.addEventListener("click", async () => {
  const next = !memoryEnabled;
  try {
    const d = await api("/memory/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ enabled: next }) });
    memoryEnabled = d.enabled !== false;
  } catch (e) { return; }
  // Fix round 4: re-fetch the list after the toggle changes,
  // so turning memory back on shows the memories saved
  // earlier instead of a stale list.
  await loadMemories();
  renderMemories();
  renderMemoryScreen();
  loadMemorySummary();
});
const memSaveBtn = $("memory-profile-save");
if (memSaveBtn) memSaveBtn.addEventListener("click", async () => {
  const status = $("memory-profile-status");
  const body = {
    preferred_name: ($("memory-name") && $("memory-name").value || "").trim(),
    profession: ($("memory-profession") && $("memory-profession").value || "").trim(),
    about: ($("memory-about") && $("memory-about").value || "").trim(),
  };
  try {
    const d = await api("/memory/profile", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (d.saved) {
      memoryProfile = d.profile || body;
      await loadMemories();
      loadMemoryProfile();
      renderMemoryScreen();
      loadMemorySummary();
      if (status) status.textContent = t("memory_profile_saved");
    } else if (d.reason === "secret") {
      if (status) status.textContent = t("memory_secret");
    } else if (d.reason === "disabled") {
      if (status) status.textContent = t("memory_disabled_note");
    }
  } catch (e) {
    if (status) status.textContent = t("tut_error") + (e.message || String(e));
  }
});
$("account-sheet").addEventListener("click", (e) => { if (e.target === $("account-sheet")) closeAccountSheet(); });
$("auth-close-btn").addEventListener("click", closeAuthModal);
$("auth-modal").addEventListener("click", (e) => { if (e.target === $("auth-modal")) closeAuthModal(); });
$("auth-tab-signin").addEventListener("click", () => { authMode = "signin"; renderAuthModal(); });
$("auth-tab-signup").addEventListener("click", () => { authMode = "signup"; renderAuthModal(); });
$("auth-switch").addEventListener("click", () => { authMode = authMode === "signin" ? "signup" : "signin"; renderAuthModal(); });
$("auth-submit-btn").addEventListener("click", authEmail);
$("auth-email").addEventListener("keydown", (e) => { if (e.key === "Enter") authEmail(); });
$("auth-password").addEventListener("keydown", (e) => { if (e.key === "Enter") authEmail(); });
$("auth-google-btn").addEventListener("click", () => {
  if (!supabaseCfg || !supabaseCfg.supabase_configured) return;
  location.href = supabaseCfg.supabase_url + "/auth/v1/authorize?provider=google&redirect_to=" + encodeURIComponent(location.origin + "/");
});
document.querySelectorAll("#tabs button").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#tabs button").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll("section.tool").forEach((s) => s.classList.remove("active"));
    btn.classList.add("active");
    $("tool-" + btn.dataset.tool).classList.add("active");
    document.body.classList.remove("nav-open");
    syncTopbar();
    applyModeUI();
  });
});
$("nav-toggle").addEventListener("click", () => document.body.classList.toggle("nav-open"));
$("nav-backdrop").addEventListener("click", () => document.body.classList.remove("nav-open"));
