// web/js/boot.js — Phase 3 split of web/index.html (old lines 12218-12267 (the old boot tail; a separate defer script because an inline script would run BEFORE the deferred modules) (plus lines 10451-10452, moved here from composer.js)).
// Classic script, defer, load order = file order (see web/index.html).
"use strict";
// Phase 3 split: the two load-time restore calls live here, not in
// composer.js with the other chat-init code, because restoreChats()
// transitively calls send.js (resumePendingSend) and libraries.js
// (refreshLibrariesBar via applyModeUI, libMessageHtml via
// buildMessageNode) — all defined in modules that load AFTER composer.js.
// The single file used to cover this by whole-script hoisting; separate
// scripts do not hoist across each other (verified by
// /tmp/phase3/analyze3.js — the only sync-transitive hazard cluster
// left after the memRowBtn move). They run first here, before the
// other boot calls, as they did in the old file (old lines 10451-10452).
migrateLegacyChats();
restoreChats();
// §107: ONE delegated click handler on the bar container for
// the scope segments, the mode segments and the details
// toggle (replacing the per-button listeners). Delegation
// keeps taps working even if a segment node is ever
// re-created, and a tap on a segment's inner <span> still
// resolves via closest(). (The old Libraries pill kept its
// own direct listener here; the pill is gone — the mode
// slider is the only entry now.)
$("libraries-bar").addEventListener("click", (ev) => {
  const scopeBtn = ev.target && ev.target.closest ? ev.target.closest("[data-lib-scope]") : null;
  if (scopeBtn) { libSetScope(scopeBtn.dataset.libScope); return; }
  const modeBtn = ev.target && ev.target.closest ? ev.target.closest("[data-lib-mode]") : null;
  if (modeBtn) { libSetMode(modeBtn.dataset.libMode); return; }
  if (ev.target && ev.target.closest && ev.target.closest("#lib-details-toggle")) {
    libSetDetailsOpen(!libDetailsOpen);
  }
});
// §96 (P2-7) pattern for the two new radiogroups: arrow keys
// move across the segments, RTL-aware.
function libRadiogroupKeys(id, attr, setter) {
  const el = $(id);
  if (!el) return;
  el.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    const segs = [...el.querySelectorAll("[" + attr + "]")];
    if (segs.length < 2) return;
    const rtl = document.documentElement.dir === "rtl";
    const step = (e.key === "ArrowRight" ? 1 : -1) * (rtl ? -1 : 1);
    const cur = segs.findIndex((b) => b.getAttribute("aria-checked") === "true");
    const next = segs[(cur < 0 ? 0 : cur + step + segs.length) % segs.length];
    e.preventDefault();
    setter(next.getAttribute(attr));
    next.focus();
  });
}
libRadiogroupKeys("lib-scope-selector", "data-lib-scope", libSetScope);
libRadiogroupKeys("lib-mode-selector", "data-lib-mode", libSetMode);
refreshLibrariesBar();
applyPills();


(function initApp() {
  let storedLang = null, storedTheme = null;
  try {
    storedLang = localStorage.getItem("documind-lang");
    storedTheme = localStorage.getItem("documind-theme");
  } catch (e) {}
  // F16: stored preference wins; first visit follows the
  // browser language (Arabic phone → Arabic UI) instead of
  // always English.
  applyLang(storedLang === "ar" || storedLang === "en"
    ? storedLang
    : browserDefaultLang(
        (navigator.languages && navigator.languages.length)
          ? navigator.languages : [navigator.language]));
  applyTheme(storedTheme === "dark" ? "dark" : "light");
})();
