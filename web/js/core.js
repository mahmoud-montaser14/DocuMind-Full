// web/js/core.js — Phase 3 split of web/index.html (old lines 1582-2002 + 3093-3219 (i18n.js loads between the two parts)).
// Classic script, defer, load order = file order (see web/index.html).
"use strict";
"use strict";
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));

// Change 3: the copy button copies the RAW code string the
// model emitted. The exact string rides on the button itself
// (a data-code attribute, URI-encoded) — never the DOM text
// (so a citation strip or any renderer reflow can never change
// what is copied), and never a shared JS store (the main log
// and the notebook log render the same thread, and either
// render would orphan the other's ids).
function unesc(s) {
  return String(s == null ? "" : s)
    .replace(/&amp;/g, "&").replace(/&lt;/g, "<").replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"').replace(/&#39;/g, "'");
}

// Change 4: LaTeX -> clean readable plain text, used when the
// KaTeX library failed to load (or a render throws). Never
// shows raw $$ \text{...} $$: "Confidence = P(Object) ×
// IoU(True Box, Predicted Box)".
function latexToText(tex) {
  let s = unesc(tex);
  const sym = { times: "×", cdot: "·", div: "÷", pm: "±", mp: "∓", leq: "≤", geq: "≥", neq: "≠", approx: "≈", infty: "∞", pi: "π", alpha: "α", beta: "β", gamma: "γ", delta: "δ", theta: "θ", lambda: "λ", mu: "μ", sigma: "σ", phi: "φ", omega: "ω", sum: "Σ", prod: "∏", rightarrow: "→", leftarrow: "←", Rightarrow: "⇒", to: "→", in: "∈" };
  s = s.replace(/\\(?:text|mathrm|mathbf|mathit|textbf|textit|operatorname)\s*\{([^{}]*)\}/g, "$1");
  s = s.replace(/\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}/g, "$1/$2");
  s = s.replace(/\\sqrt\s*\{([^{}]*)\}/g, "√($1)");
  s = s.replace(/\^\{([^{}]*)\}/g, "^$1").replace(/_\{([^{}]*)\}/g, "_$1");
  s = s.replace(/\\(?:left|right)\s*([()\[\]|])/g, "$1");
  s = s.replace(/\\(times|cdot|div|pm|mp|leq|geq|neq|approx|infty|pi|alpha|beta|gamma|delta|theta|lambda|mu|sigma|phi|omega|sum|prod|rightarrow|leftarrow|Rightarrow|to|in)\b/g, (m, c) => sym[c] || "");
  s = s.replace(/\\[a-zA-Z]+/g, "");
  s = s.replace(/[{}]/g, "");
  return s.replace(/\s+/g, " ").trim();
}

// Perf §3.1a: KaTeX loads lazily, on first math content —
// the synchronous <head> scripts gated first paint for a
// feature most answers never use. renderMath() triggers the
// load and returns the plain-text fallback for this render;
// when the library arrives, upgradeMathFallbacks() re-renders
// the fallback spans in place (no log rebuild, no audio
// pause). A failed CDN load leaves the fallback text — never
// raw LaTeX, never a hang: the promise resolves false.
const KATEX_CSS_URL = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css";
const KATEX_JS_URL = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js";
let _katexState = "idle"; // idle | loading | ready | failed
let _katexWaiters = [];
function ensureKaTeX() {
  if (typeof window !== "undefined" && window.katex && typeof window.katex.renderToString === "function") { _katexState = "ready"; return Promise.resolve(true); }
  if (_katexState === "ready") return Promise.resolve(true);
  if (_katexState === "failed") return Promise.resolve(false);
  if (_katexState === "loading") return new Promise((res) => _katexWaiters.push(res));
  _katexState = "loading";
  return new Promise((resolve) => {
    _katexWaiters.push(resolve);
    const done = (ok) => {
      _katexState = ok ? "ready" : "failed";
      const w = _katexWaiters; _katexWaiters = [];
      w.forEach((r) => { try { r(ok); } catch (e) {} });
      if (ok) upgradeMathFallbacks();
    };
    try {
      const link = document.createElement("link");
      link.rel = "stylesheet"; link.href = KATEX_CSS_URL;
      document.head.appendChild(link);
      const s = document.createElement("script");
      s.src = KATEX_JS_URL; s.async = true;
      s.onload = () => done(true);
      s.onerror = () => done(false);
      document.head.appendChild(s);
    } catch (e) { done(false); }
  });
}
function upgradeMathFallbacks() {
  if (typeof window === "undefined" || !window.katex || typeof window.katex.renderToString !== "function") return;
  document.querySelectorAll(".math-fallback[data-tex]").forEach((el) => {
    let raw = "";
    try { raw = decodeURIComponent(el.getAttribute("data-tex") || ""); } catch (e) { return; }
    const display = el.classList.contains("math-display");
    try {
      el.innerHTML = window.katex.renderToString(raw, { displayMode: display, throwOnError: false });
      el.classList.remove("math-fallback");
      el.removeAttribute("data-tex");
    } catch (e) {}
  });
}

// Change 4: render one math span. KaTeX when it loaded,
// clean plain text otherwise — never raw LaTeX.
function renderMath(tex, display) {
  const raw = unesc(tex);
  const cls = "math-" + (display ? "display" : "inline");
  if (typeof window !== "undefined" && window.katex && typeof window.katex.renderToString === "function") {
    try {
      return '<span class="' + cls + '" dir="ltr">' +
        window.katex.renderToString(raw, { displayMode: !!display, throwOnError: false }) + "</span>";
    } catch (e) { /* fall through to the plain-text form */ }
  }
  // Perf §3.1a: no KaTeX yet — start the lazy load and render
  // the plain-text fallback for now. The raw TeX rides on
  // data-tex (URL-encoded, so it is attribute-safe) and the
  // upgrade pass converts this span in place when the
  // library arrives.
  try { ensureKaTeX(); } catch (e) {}
  return '<span class="' + cls + ' math-fallback" dir="ltr" data-tex="' + encodeURIComponent(raw) + '">' + esc(latexToText(raw)) + "</span>";
}

// Coding mode: a fenced block, syntax-highlighted when the
// vendored highlight.js loaded AND it knows the fence's
// language — otherwise the plain escaped code (the old
// behaviour, byte-identical). highlight() returns escaped
// HTML, so the highlighted form is safe to inject; an
// unknown language never auto-detects (a wrong guess is
// worse than plain text). The copy button still carries the
// RAW code in data-code, never the highlighted markup.
function highlightCode(lang, escapedCode, rawCode) {
  try {
    const hljs = (typeof window !== "undefined") ? window.hljs : null;
    const name = String(lang || "").toLowerCase();
    if (hljs && typeof hljs.highlight === "function" &&
        name && typeof hljs.getLanguage === "function" &&
        hljs.getLanguage(name)) {
      return { html: hljs.highlight(rawCode, { language: name }).value,
               highlighted: true };
    }
  } catch (e) { /* fall through to plain text */ }
  return { html: escapedCode, highlighted: false };
}

function codeBlockHtml(lang, escapedCode, rawCode) {
  const label = String(lang || "").replace(/[^a-zA-Z0-9_+#.-]/g, "") || "code";
  const hl = highlightCode(lang, escapedCode, rawCode);
  return '<div class="code-block" dir="ltr"><div class="code-block-head"><span class="code-lang">' + esc(label) + '</span>' +
    '<button type="button" class="code-copy" data-code="' + encodeURIComponent(rawCode) + '">' + esc(t("code_copy")) + "</button></div>" +
    "<pre><code" + (hl.highlighted ? ' class="hljs"' : "") + ">" + hl.html + "</code></pre></div>";
}

// Change 3: the copy action. window.__lastCopiedCode is the
// harness hook — the copied string itself, for assertion.
function copyCodeText(btn, code) {
  window.__lastCopiedCode = code;
  const done = () => {
    btn.textContent = t("code_copied");
    setTimeout(() => { btn.textContent = t("code_copy"); }, 1500);
  };
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(code).then(done, () => fallbackCopy(code, done));
      return;
    }
  } catch (e) {}
  fallbackCopy(code, done);
}
function fallbackCopy(code, done) {
  try {
    const ta = document.createElement("textarea");
    ta.value = code;
    ta.style.position = "fixed"; ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  } catch (e) {}
  done();
}
document.addEventListener("click", (e) => {
  const btn = e.target && e.target.closest ? e.target.closest(".code-copy") : null;
  if (!btn) return;
  const raw = btn.getAttribute("data-code");
  if (raw === null) return;
  let code = "";
  try { code = decodeURIComponent(raw); } catch (err) { code = raw; }
  copyCodeText(btn, code);
});

// Stage F10 (sources pill): one delegated handler for every
// pill — chat, deep research, libraries — toggles the panel
// the button owns (paired by data-sources-index) and keeps
// aria-expanded honest. The panel starts hidden.
document.addEventListener("click", (e) => {
  const btn = e.target && e.target.closest ? e.target.closest(".sources-pill") : null;
  if (!btn) return;
  const idx = btn.getAttribute("data-sources-index");
  const panel = idx === null ? null : document.querySelector('[data-sources-panel="' + idx + '"]');
  if (!panel) return;
  const open = panel.hidden;
  panel.hidden = !open;
  btn.setAttribute("aria-expanded", String(open));
});

// Coding mode: a user message that pastes code — the fence
// renders as the same highlighted code block bot replies
// get, everything else as plain escaped text. Without a
// fence the output is byte-identical to esc(text), so
// non-code user messages render exactly as before.
function renderUserText(text) {
  const src = String(text == null ? "" : text);
  if (src.indexOf("```") === -1) return esc(src);
  const parts = src.split(/^```(\S*)\s*\n([\s\S]*?)^```[ \t]*$/gm);
  if (parts.length < 4) return esc(src);
  let out = "";
  for (let i = 0; i < parts.length; i++) {
    if (i % 3 === 0) { out += esc(parts[i]); continue; }
    const lang = parts[i] || "";
    const code = parts[i + 1] || "";
    out += codeBlockHtml(lang, esc(code), code);
    i += 1;
  }
  return out;
}

function olLiteralNum(s) {
  // A list item's literal number as a JS number, Western or
  // Arabic-Indic digits ("9" / "٩" -> 9). Anything else -> NaN.
  // Used by md(): the literal is the model's own claim about
  // where a list starts, and the server now renumbers
  // libraries answers deterministically — so a run that starts
  // at literal 1 IS a new list.
  const ar = "٠١٢٣٤٥٦٧٨٩";
  let n = 0;
  let seen = false;
  for (const ch of String(s || "")) {
    const w = (ch >= "0" && ch <= "9") ? ch.charCodeAt(0) - 48 : ar.indexOf(ch);
    if (w < 0) return NaN;
    seen = true;
    n = n * 10 + w;
  }
  return seen ? n : NaN;
}

function md(text) {
  // Fenced code is extracted FIRST, from the raw text, so a
  // fence is never listified, never linkified, and NEVER
  // math-processed (change 4: math stays out of code; change
  // 3: the stored code is the model's exact string).
  const rawLines = String(text == null ? "" : text).split("\n");
  const fences = [];
  const bodyLines = [];
  let fi = 0;
  while (fi < rawLines.length) {
    const open = rawLines[fi].match(/^\s*```[ \t]*([^\s`]*)/);
    if (open) {
      const buf = [];
      fi++;
      while (fi < rawLines.length && !/^\s*```/.test(rawLines[fi])) { buf.push(rawLines[fi]); fi++; }
      if (fi < rawLines.length) fi++; // skip the closing fence
      fences.push({ lang: open[1] || "", code: buf.join("\n") });
      bodyLines.push("\u0002" + (fences.length - 1) + "\u0002");
    } else {
      bodyLines.push(rawLines[fi]);
      fi++;
    }
  }
  const codes = [];
  const maths = { D: [], I: [] };
  let s = esc(bodyLines.join("\n"));
  s = s.replace(/`([^`\n]+)`/g, function (_, c) { codes.push(c); return "\u0001" + (codes.length - 1) + "\u0001"; });
  // §91 (broken rendering, live study-plan screenshot): the
  // model emits harmless inline HTML — <br>, <b>/<i>, <hr> —
  // and esc() above turned it into visible source text
  // ("• <br> الفرق…"). After escaping, the allowlisted tags
  // become real markup again (their inner text stays
  // escaped), <br>/<hr> become placeholders restored at the
  // end, and every OTHER tag-like fragment is stripped —
  // never displayed as source. Runs AFTER the inline-code
  // stash, so tags inside `backticks` are untouched, and
  // fenced code was extracted before esc(), so it is safe
  // too. A bare "<" that is not tag-shaped ("a < b", "<3")
  // never matches and stays literal text.
  s = s.replace(/&lt;br\s*\/?&gt;/gi, "\u0005");
  s = s.replace(/&lt;hr\s*\/?&gt;/gi, "\u0006");
  s = s.replace(/&lt;(b|strong)&gt;/gi, "<strong>").replace(/&lt;\/(b|strong)&gt;/gi, "</strong>");
  s = s.replace(/&lt;(i|em)&gt;/gi, "<em>").replace(/&lt;\/(i|em)&gt;/gi, "</em>");
  s = s.replace(/&lt;\/?[a-zA-Z][^<>]*?&gt;/g, "");
  s = s.replace(/\*\*([^\n*]+)\*\*/g, "<strong>$1</strong>");
  s = s.replace(/(^|[\s(>])\*([^\n*]+)\*(?=$|[\s).,;:!?])/g, "$1<em>$2</em>");
  // Fix round 3: bare URLs become real links (target _blank) —
  // the Deep Research sources rendered as plain text, so a
  // source URL could not be opened. Runs on the escaped text
  // (an & in a query string is &amp; here, which is correct
  // inside an href); code spans are stashed as placeholders
  // above, so a URL inside backticks is never linkified.
  // Trailing punctuation stays outside the link; a trailing
  // ) is stripped only when it has no matching ( in the URL.
  s = s.replace(/https?:\/\/[^\s<>"']+/g, function (u) {
    let end = u.length;
    while (end > 0 && ".,;:!?".indexOf(u[end - 1]) !== -1) end -= 1;
    let opens = 0, closes = 0;
    for (let i = 0; i < end; i++) {
      if (u[i] === "(") opens += 1;
      else if (u[i] === ")") closes += 1;
    }
    while (end > 0 && u[end - 1] === ")" && closes > opens) {
      end -= 1; closes -= 1;
    }
    const url = u.slice(0, end), tail = u.slice(end);
    return '<a href="' + url + '" target="_blank" rel="noopener">' + url + "</a>" + tail;
  });
  // Change 4: math, on the whole string (display math may span
  // lines). Runs AFTER the inline-code stash and AFTER the
  // URL linkifier, so $ inside `backticks` or a URL is never
  // treated as math — and fenced code was extracted before
  // any of this, so $ inside a fence is never math either.
  // Display $$...$$ first, then inline $...$. An inline
  // $...$ only counts as math when it looks like math (a
  // LaTeX command, ^ _ { } or =) — "$5 and $10" stays literal
  // text, as does a lone "$".
  s = s.replace(/\$\$([\s\S]+?)\$\$/g, function (_, tex) {
    maths.D.push(renderMath(tex, true));
    return "\u0003D" + (maths.D.length - 1) + "\u0003";
  });
  s = s.replace(/\$([^$\n]{1,200}?)\$/g, function (whole, tex) {
    if (!/\\|[\^_{}=]/.test(tex)) return whole;
    maths.I.push(renderMath(tex, false));
    return "\u0003I" + (maths.I.length - 1) + "\u0003";
  });
  const lines = s.split("\n");
  let out = "", list = null, para = [], olNum = 0, curOlLen = 0, lastOlLen = 0;
  const closeList = function () { if (list === "ol") lastOlLen = curOlLen; if (list) { out += "</" + list + ">"; list = null; } curOlLen = 0; };
  const flushPara = function () { if (para.length) { out += "<p>" + para.join("<br>") + "</p>"; para = []; } };
  // §91 (broken rendering): markdown tables. A table is a
  // header row containing "|" followed by a separator row
  // (cells of dashes, optional ":" alignment). Body rows are
  // the following lines that contain "|". Pipes inside code
  // spans are stashed as placeholders above, so they never
  // split a cell; a lone "|" line with no separator after it
  // is ordinary text, not a table. The table renders inside
  // .md-table-wrap, which scrolls on a narrow phone instead
  // of overflowing the chat.
  const tableCells = function (ln) {
    let t = ln.trim();
    if (t.charAt(0) === "|") t = t.slice(1);
    if (t.charAt(t.length - 1) === "|") t = t.slice(0, -1);
    return t.split("|").map((c) => c.trim());
  };
  const isSepRow = function (ln) {
    if (ln.indexOf("|") === -1 && ln.indexOf("-") === -1) return false;
    const cells = tableCells(ln);
    return cells.length > 0 && cells.every((c) => /^:?-+:?$/.test(c));
  };
  const cellAlign = function (sep) {
    if (/^:-+:$/.test(sep)) return "center";
    if (/^-+:$/.test(sep)) return "right";
    return "left";
  };
  for (let li = 0; li < lines.length; li++) {
    const line = lines[li];
    // A fenced block, stashed above: render it verbatim with
    // its language label + copy button (change 3). The stored
    // code is the model's exact string — indentation intact.
    const fenceRef = line.match(/^\u0002(\d+)\u0002$/);
    if (fenceRef) {
      closeList(); flushPara();
      const f = fences[+fenceRef[1]];
      out += codeBlockHtml(f.lang, esc(f.code), f.code);
      continue;
    }
    // §91: a lone <hr> line (placeholder from the inline-HTML
    // handling above) is a block break, not paragraph text.
    if (line.trim() === "\u0006") { closeList(); flushPara(); out += "<hr>"; continue; }
    // §91: table header + separator on the next line.
    if (line.indexOf("|") !== -1 && li + 1 < lines.length && isSepRow(lines[li + 1])) {
      const head = tableCells(line);
      const seps = tableCells(lines[li + 1]);
      const aligns = head.map((_, i) => cellAlign(seps[i] || "---"));
      closeList(); flushPara();
      let table = '<div class="md-table-wrap"><table><thead><tr>';
      head.forEach((c, i) => { table += '<th style="text-align:' + aligns[i] + '">' + c + "</th>"; });
      table += "</tr></thead><tbody>";
      li += 1; // consume the separator row
      while (li + 1 < lines.length && lines[li + 1].indexOf("|") !== -1 && lines[li + 1].trim() !== "") {
        li += 1;
        const row = tableCells(lines[li]);
        table += "<tr>";
        // §96 (P3-3): a body row with MORE cells than the
        // header keeps them (extra columns, left-aligned)
        // instead of silently dropping them.
        for (let i = 0; i < Math.max(head.length, row.length); i++) {
          table += '<td style="text-align:' + (aligns[i] || "left") + '">' + (row[i] || "") + "</td>";
        }
        table += "</tr>";
      }
      table += "</tbody></table></div>";
      out += table;
      continue;
    }
    const h = line.match(/^(#{1,6})\s+(.*)$/);
    const bq = line.match(/^&gt;\s?(.*)$/);
    // §94 (item 3): `* ` is a bullet too — the model's
    // summaries come back as `* ` lines, and the old
    // `[-•]`-only pattern left a literal `*` at the start of
    // every line. A lone `*` (no space after it) never
    // matches, so `*word*` emphasis and `*` alone are
    // untouched; the emphasis pass above already ran, so a
    // `* ` line carrying `*emphasis*` still listifies.
    const ul = line.match(/^\s*[-*•]\s+(.*)$/);
    const ol = line.match(/^\s*([0-9٠-٩]+)[.)]\s+(.*)$/);
    // Unified modes (md diagnosis, proven with a test — see the
    // harness checks 102-105/118): the model's literal numbers
    // are UNRELIABLE (it emits "1." for every item), so the
    // renderer ignores them and auto-numbers sequentially with
    // its own counter. Change 6 (live refinement): the counter
    // resets at a HEADING — but only when the ordered list
    // just before that heading was a genuine multi-item list.
    // §86: a standalone bold-only line ("**...:**") counts as
    // a section title for the same reset (see the `else`
    // branch below) — that is the shape the model actually
    // emits, and the heading rule never saw it live.
    // A new list under a new heading restarts at 1 (a day-2
    // question list must not start at 4); a list split by
    // blank lines or paragraphs WITHIN a section keeps
    // numbering sequentially; and a single numbered line is a
    // section label in the running outline, so it continues
    // (never the all-"1." bug: a multi-item list always shows
    // 1, 2, 3 within itself, and single-item sections number
    // 1, 2, 3 as the outline). Two genuinely separate lists in
    // one section still number continuously — the old
    // trade-off, kept where no heading separates them.
    // Stage F9 (live failure 2026-12-10): the libraries
    // answers separate their sections with PLAIN label lines
    // ("الوجه/المذهب: ...") — neither a heading nor a
    // bold-only line — so the counter never reset and a
    // four-school answer rendered 1–54 even though the server
    // had renumbered every list to start at 1. The literal
    // number now decides it, under the same multi-item guard
    // as headings: a new run whose first item is literally 1
    // restarts the counter (the server's deterministic
    // renumbering makes a literal 1 a reliable new-list
    // signal); a run starting above 1 keeps the running count
    // (a list split by a paragraph continues), and the guard
    // keeps the single-item outline (105e) and the all-"1."
    // output (103) exactly as before — each of those runs is
    // single-item, so no reset fires.
    if (h) {
      closeList(); flushPara();
      if (lastOlLen > 1) olNum = 0;
      lastOlLen = 0;
      out += "<h" + h[1].length + ">" + h[2] + "</h" + h[1].length + ">";
    }
    // §96 (P3-3): blockquotes render as <blockquote>, not as
    // a literal ">" line.
    else if (bq) { closeList(); flushPara(); out += "<blockquote>" + bq[1] + "</blockquote>"; }
    else if (ul) { flushPara(); if (list !== "ul") { closeList(); out += "<ul>"; list = "ul"; } out += "<li>" + ul[1] + "</li>"; }
    else if (ol) { flushPara(); if (list !== "ol") { closeList(); if (lastOlLen > 1 && olLiteralNum(ol[1]) === 1) olNum = 0; out += '<ol start="' + (olNum + 1) + '">'; list = "ol"; } olNum += 1; curOlLen += 1; out += "<li>" + ol[2] + "</li>"; }
    else if (line.trim() === "") { flushPara(); }
    else {
      closeList();
      // §86 (live FAIL 3): the model emits section titles as a
      // standalone BOLD paragraph ("**فوائد التعلم العميق:**"),
      // not a ## heading — that line falls into `para` here and
      // never reset olNum, so the next list continued 4,5,6.
      // A bold-only line counts as a section title for the
      // reset, under the same guard as headings (only after a
      // genuine multi-item list, so a single numbered line
      // still continues the running outline and no list ever
      // shows all "1."s).
      if (/^<strong>[^<]*<\/strong>\s*[:：]?\s*$/.test(line)) {
        if (lastOlLen > 1) olNum = 0;
        lastOlLen = 0;
      }
      para.push(line);
    }
  }
  closeList(); flushPara();
  return out
    .replace(/\u0001(\d+)\u0001/g, function (_, i) { return "<code>" + codes[+i] + "</code>"; })
    .replace(/\u0003([DI])(\d+)\u0003/g, function (_, k, i) { return maths[k][+i]; })
    .replace(/\u0005/g, "<br>")
    .replace(/\u0006/g, "<hr>");
}

let uiLang = "en";
let uiTheme = "light";
// F16 (phone screenshot 2026-12-11): a fresh origin (the
// branch preview) has no stored language, and the UI
// defaulted to English on an Arabic phone — which also
// poisoned the STT hint. First visit now follows the
// browser's language list: any Arabic preference (ar, ar-EG,
// ...) opens Arabic; anything else English. A stored
// preference always wins (boot.js). Pure, harness-tested.
function browserDefaultLang(langs) {
  const list = Array.isArray(langs) ? langs : [langs];
  for (const tag of list) {
    const base = String(tag || "").toLowerCase().split("-")[0];
    if (base === "ar") return "ar";
    if (base) return "en";
  }
  return "en";
}
// Unified modes: the current mode + document scope are declared
// EARLY (not in the modes block below) because loadConfig() runs
// during initial load, before that block executes.
let currentMode = "free";
let currentScope = { type: "library", notebookId: null };
let modesReady = false;

function t(key, vars) {
  let s = (I18N[uiLang] && I18N[uiLang][key]) || I18N.en[key] || key;
  if (vars) for (const k in vars) s = s.split("{" + k + "}").join(String(vars[k]));
  return s;
}
// Stage C (item 2): t() follows the UI language, but a badge
// that annotates an ANSWER must follow the answer's language
// (an Arabic answer with the default English UI used to wear
// an English badge). tLang renders one key in an explicit
// language; the caller decides the language from the answer.
function tLang(key, lang) {
  const l = (lang === "ar" || lang === "en") ? lang : "en";
  return (I18N[l] && I18N[l][key]) || I18N.en[key] || key;
}

let lastHealth = null, lastAudio = null, lastAudioStatus = null;


// §96 (P1-4): a theme toggle is purely cosmetic — it swaps
// the theme class + button states only. It must NOT re-render
// the logs, reload the library/voices, or touch the network
// (the old applyLang() cascade paused playing audio, jumped
// the scroll to the bottom and fired two API calls).
function applyTheme(theme) {
  uiTheme = theme === "dark" ? "dark" : "light";
  document.documentElement.dataset.theme = uiTheme;
  document.documentElement.classList.toggle("dark", uiTheme === "dark");
  const dark = uiTheme === "dark";
  const btnL = $("account-theme-light"), btnD = $("account-theme-dark");
  if (btnL) btnL.classList.toggle("active", !dark);
  if (btnD) btnD.classList.toggle("active", dark);
  try { localStorage.setItem("documind-theme", uiTheme); } catch (e) {}
}
// §96 (P1-4): the text-only half of applyLang — i18n strings,
// dir/lang, slider labels and the hardcoded aria-labels. A
// language switch still needs the data pass below; a theme
// toggle needs neither.
function applyLangText() {
  document.documentElement.lang = uiLang;
  document.documentElement.dir = uiLang === "ar" ? "rtl" : "ltr";
  document.title = t("title");
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    el.textContent = t(el.dataset.i18n);
  });
  document.querySelectorAll("[data-i18n-ph]").forEach((el) => {
    el.placeholder = t(el.dataset.i18nPh);
  });
  // §96 (P2-6): the hardcoded English aria-labels are
  // translated here, with the rest of the visible strings.
  const setAria = (id, key) => { const el = $(id); if (el) el.setAttribute("aria-label", t(key)); };
  setAria("recent-mode-filter", "recent_filter_label");
  setAria("nav-toggle", "nav_menu");
  setAria("source-selector", "source_label");
  setAria("lib-scope-selector", "lib_scope_label");
  setAria("lib-mode-selector", "lib_mode_label");
  setAria("lib-details-toggle", "lib_details_toggle");
  setAria("auth-close-btn", "dialog_close");
  setAria("voice-close-btn", "dialog_close");
  setAria("account-sheet-close-btn", "dialog_close");
  setAria("nb-back-btn", "nav_back");
  setAria("memory-back-btn", "nav_back");
  setAria("chat-scroll-bottom-btn", "scroll_bottom");
  setAria("nb-scroll-bottom-btn", "scroll_bottom");
  // §97 (item 12): the add bar + sheet + recorder icon buttons.
  setAria("nb-add-bar-mic-btn", "nb_add_bar_mic");
  setAria("nb-add-bar-cam-btn", "nb_add_bar_cam");
  setAria("nb-add-sheet-close", "nb_close");
  setAria("nb-recorder-close", "nb_close");
  setAria("nb-recorder-done", "nb_rec_done");
  setAria("chat-mic-caret", "mic_menu_label");
  setAria("chat-mic-menu", "mic_menu_label");
  const picker = $("deepthink-effort-picker");
  if (picker) picker.setAttribute("aria-label", t("effort_title"));
  $("account-lang-en").classList.toggle("active", uiLang === "en");
  $("account-lang-ar").classList.toggle("active", uiLang === "ar");
}

function applyLang(lang) {
  uiLang = (lang === "ar") ? "ar" : "en";
  try { localStorage.setItem("documind-lang", uiLang); } catch (e) {}
  applyLangText();
  renderHealth();
  renderTutorDoc();
  renderChatLog();
  renderRecentChats();
  renderNotebooks();
  if (currentNotebook) { renderNotebookLog(); renderNotebookDocs(); setNotebookActionsEnabled(); }
  refreshChatComposer();
  refreshChatTypingLabels();
  if (lastAudio) renderAudio(lastAudio);
  if (lastAudioStatus) renderAudioStatus(lastAudioStatus);
  loadDocs();
  loadVoices();
  syncTopbar();
  // Fix round 5: the memory lists render their status text
  // from t() on every render, so a language switch re-applies
  // the error text (not the empty text) when a fetch failed.
  renderMemories();
  renderMemoryList();
  if (memorySummaryError) {
    const se = $("memory-summary-empty");
    if (se) { se.hidden = false; se.textContent = t("memory_summary_error"); }
  }
  applyModeUI();
  // §93: a language switch re-applies data-i18n labels,
  // which would reset the voice state line / record button
  // to their idle text mid-session — re-apply the live state.
  // Guarded on window.__voiceLive (not the const) so the
  // startup applyLang() before the §93 block runs is safe.
  if (window.__voiceLive && window.__voiceLive.active) voiceLiveSetState(window.__voiceLive.state);
  renderModeSlider();
}

$("account-lang-en").addEventListener("click", () => applyLang("en"));
$("account-lang-ar").addEventListener("click", () => applyLang("ar"));
$("account-theme-light").addEventListener("click", () => applyTheme("light"));
$("account-theme-dark").addEventListener("click", () => applyTheme("dark"));
