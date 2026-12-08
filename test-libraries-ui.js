/* Phase 7 (libraries) regression harness (jsdom): DocuMind
   Live Multi-Library Arabic RAG frontend.
   Pins that the Libraries pill opens the libraries bar (and
   hides the three-way source selector while it is on), the
   scope selector switches library scope, the mode selector
   switches the endpoint (question -> POST /qa/ask with the
   libraries scope, compare -> POST /libraries/compare,
   research -> POST /libraries/research), the book filter rides
   on the request, provider indicators show a down provider
   honestly, a partial failure renders a warning naming the
   unavailable library, citations render verified vs partial
   distinctly with the edition fallback and only VERIFIED
   source URLs (no constructed links), compare renders one
   card per scholar with agreement/disagreement sections,
   research renders themes + bibliography + coverage note,
   empty and error states render, and a normal send with
   Libraries off still goes to /agent/chat.
   §107: the details rows are COLLAPSED by default behind a
   slim header (summary of the current picks + chevron), the
   two lib selectors wrap instead of overflowing a 360px
   phone, and scope/mode taps go through one delegated
   handler on #libraries-bar — every option is asserted
   selectable before AND after a libraries answer renders,
   and the collapsed/expanded pick persists across reload.
   Run: node test-libraries-ui.js [path-to-index.html]
   Default path is this clone's web/index.html. Do NOT point
   the shared ~/workspace/test-notebooks-ui.js harness at a
   branch file (it targets main, which lacks this feature).
   Kept branch-local (clone root), modeled on the main
   harness's jsdom approach.
*/
const fs = require("fs");
// §98 (C6): jsdom lives in the durable test-harness dir now.
let JSDOM;
try { ({ JSDOM } = require("/home/hatch/workspace/test-harness/node_modules/jsdom")); }
catch (e) { ({ JSDOM } = require("/tmp/node_modules/jsdom")); }

const htmlPath = process.argv[2] ||
  "/home/hatch/workspace/libraries-work/DocuMind-Full/web/index.html";
const html = fs.readFileSync(htmlPath, "utf8");

const b64url = (o) =>
  Buffer.from(JSON.stringify(o)).toString("base64").replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
const fakeJwt = `${b64url({ alg: "none" })}.${b64url({ sub: "user-1", email: "a@test" })}.sig`;

const calls = []; // {method, path, body}
let qaMode = "answer"; // "answer" | "empty" | "error"
let compareMode = "ok"; // "ok" | "error"
let researchMode = "ok"; // "ok" | "error"
let healthMode = "degraded"; // "degraded" | "error" (fetch fails)
let providersMode = "ok"; // "ok" | "error" (fetch fails)

const mkResponse = (data, ok = true, status = 200) => ({ ok, status, json: async () => data });

const CITATIONS = [
  { evidence_id: "L1", citation: "…", book_title: "المغني", author: "ابن قدامة", volume: 4, page: 12, printed_page: 12, edition: "طبعة دار عالم الكتب", publisher: "دار عالم الكتب", source_url: "https://app.turath.io/book/842", source_library: "turath", citation_status: "verified" },
  { evidence_id: "L2", citation: "…", book_title: "التحبير شرح التحرير", author: "المرداوي", volume: 2, page: 1055, printed_page: 1056, edition: null, publisher: null, source_url: null, source_library: "shamela", citation_status: "partial" },
];
const RETRIEVED = [
  { source_library: "turath", book_id: "842", book_title: "المغني", author: "ابن قدامة", volume: 4, page: 12, printed_page: 12, edition: "طبعة دار عالم الكتب", text: "نص المغني عن شروط صحة البيع…", source_url: "https://app.turath.io/book/842", relevance_score: 0.91 },
  { source_library: "shamela", book_id: "6336", book_title: "التحبير شرح التحرير", author: "المرداوي", volume: 2, page: 1055, printed_page: 1056, edition: null, text: "نص التحبير عن البيع…", source_url: null, relevance_score: 0.8 },
];
const GROUPS = [
  { source_library: "turath", book_id: "842", book_title: "المغني", author: "ابن قدامة", edition: "طبعة دار عالم الكتب", publisher: "دار عالم الكتب", editor: null, edition_note: "", evidence_ids: ["L1"], passages: [{ evidence_id: "L1", text: "نص المغني…", volume: 4, volume_label: null, page: 12, printed_page: 12, source_url: "https://app.turath.io/book/842", citation_status: "verified" }] },
  { source_library: "shamela", book_id: "6336", book_title: "التحبير شرح التحرير", author: "المرداوي", edition: null, publisher: null, editor: null, edition_note: "بيانات الطبعة غير متاحة", evidence_ids: ["L2"], passages: [{ evidence_id: "L2", text: "نص التحبير…", volume: 2, volume_label: null, page: 1055, printed_page: 1056, source_url: null, citation_status: "partial" }] },
];
const PROVIDERS_OK = {
  shamela: { status: "success", timing_ms: 100, count: 1 },
  turath: { status: "success", timing_ms: 110, count: 1 },
};
const PROVIDERS_PARTIAL = {
  shamela: { status: "success", timing_ms: 120, count: 1 },
  turath: { status: "error", timing_ms: 0, count: 0, error: "timeout" },
};

const qaAnswer = (body) => ({
  trace_id: "t-qa", answer: "البيع صحيح بشروطه [L1] وعند بعض العلماء [L2].",
  abstained: false, free_fallback: false, best_score: 0.87,
  citations: CITATIONS, mode: "libraries", notebook_id: null,
  scope: { type: "libraries", source_scope: body.scope.source_scope, book_id: body.scope.book_id },
  question: body.question, retrieved: RETRIEVED,
  libraries: { providers: PROVIDERS_PARTIAL, partial_failure: true, source_scope: body.scope.source_scope, book_id: body.scope.book_id },
  insufficient_evidence: false,
});
const qaEmpty = (body) => ({
  trace_id: "t-qa", answer: "لم يعثر البحث الحي على نتائج.", abstained: true,
  free_fallback: false, best_score: 0, citations: [], mode: "libraries",
  scope: { type: "libraries", source_scope: body.scope.source_scope, book_id: body.scope.book_id },
  question: body.question, retrieved: [],
  libraries: { providers: PROVIDERS_OK, partial_failure: false, source_scope: body.scope.source_scope, book_id: body.scope.book_id },
  insufficient_evidence: true,
});
const compareAnswer = (body) => ({
  request_id: "r-c", question: body.question, source_scope: body.source_scope,
  comparison: "موضوع المسألة: شروط صحة البيع.",
  sections: {
    "موضوع المسألة": "المسألة هي شروط صحة البيع.",
    "القول الأول ومصدره": "القول الأول … [L1]",
    "القول الثاني ومصدره": "القول الثاني … [L2]",
    "أوجه الاتفاق": "اتفقا على اشتراط التراضي.",
    "أوجه الاختلاف": "لا يوجد خلاف حقيقي موثق في المصادر المسترجعة",
    "ملاحظات على اختلاف الطبعات أو النقل": "لا ملاحظات.",
    "خلاصة مقارنة": "الخلاصة …",
    "المصادر الأصلية": "انظر المصادر أدناه.",
  },
  disagreement_found: false, groups: GROUPS, citations: CITATIONS, retrieved: RETRIEVED,
  providers: PROVIDERS_OK, partial_failure: false, insufficient_evidence: false,
  generation_failed: false, citations_verified: true,
});
const researchAnswer = (body) => ({
  request_id: "r-r", topic: body.topic, source_scope: body.source_scope,
  queries_used: [body.topic, body.topic], searches_run: 2,
  summary: "ملخص البحث … [L1] [L2]",
  themes: [
    { title: "شروط الصحة", text: "نصوص عن الشروط [L1]", evidence_ids: ["L1"] },
    { title: "أركان البيع", text: "نصوص عن الأركان [L2]", evidence_ids: ["L2"] },
  ],
  bibliography: CITATIONS, groups: GROUPS, citations: CITATIONS, retrieved: RETRIEVED,
  providers: PROVIDERS_OK, partial_failure: false, insufficient_evidence: false,
  generation_failed: false, citations_verified: true,
  coverage_note: "أُجري بحثان واسترجع 4 نصوص؛ هذا الملخص مقتصر على ما أعاده المزوّدان في هذا الطلب وليس تغطية شاملة للموضوع.",
});

const fakeFetch = async (path, opts = {}) => {
  const method = (opts.method || "GET").toUpperCase();
  let body = null;
  try { body = opts.body ? JSON.parse(opts.body) : null; } catch (e) { body = null; }
  calls.push({ method, path, body });
  if (path === "/config") return mkResponse({ supabase_configured: false });
  if (path === "/agent/modes") return mkResponse({ modes: [{ id: "free" }, { id: "documents" }, { id: "tutor" }, { id: "deep_research" }, { id: "writing" }] });
  if (path === "/libraries/providers") {
    if (providersMode === "error") return mkResponse({ detail: "boom" }, false, 502);
    return mkResponse({ request_id: "r1", providers: [
      { name: "shamela", enabled: true, capabilities: { search_books: true, search_in_book: false, get_page: true, get_book_info: true, get_author: true, get_edition_info: false, canonical_urls: true }, base_url: "https://mcp.shamela.ws" },
      { name: "turath", enabled: true, capabilities: { search_books: true, search_in_book: true, get_page: true, get_book_info: true, get_author: true, get_edition_info: true, canonical_urls: true }, base_url: "https://api.turath.io" },
    ], defaults: { request_timeout_s: 20, max_results: 10, cache_ttl_s: 300 } });
  }
  if (path === "/libraries/health") {
    if (healthMode === "error") return mkResponse({ detail: "boom" }, false, 502);
    if (healthMode === "degraded") return mkResponse({ request_id: "r2", overall: "degraded", providers: { shamela: { status: "ok", latency_ms: 120 }, turath: { status: "error" } } });
    return mkResponse({ request_id: "r2", overall: "ok", providers: { shamela: { status: "ok", latency_ms: 120 }, turath: { status: "ok", latency_ms: 90 } } });
  }
  if (path === "/qa/ask" && method === "POST") {
    if (qaMode === "error") return mkResponse({ detail: "search failed" }, false, 500);
    if (qaMode === "empty") return mkResponse(qaEmpty(body));
    return mkResponse(qaAnswer(body));
  }
  if (path === "/libraries/compare" && method === "POST") {
    if (compareMode === "error") return mkResponse({ detail: "compare failed" }, false, 500);
    return mkResponse(compareAnswer(body));
  }
  if (path === "/libraries/research" && method === "POST") {
    if (researchMode === "error") return mkResponse({ detail: "research failed" }, false, 500);
    return mkResponse(researchAnswer(body));
  }
  if (path === "/agent/chat" && method === "POST") {
    return mkResponse({ reply: "Free reply text.", mode: "free", session_id: body && body.session_id });
  }
  return mkResponse({});
};

function makeDom(preset) {
  const dom = new JSDOM(html, {
    url: "https://docu-mind-full.vercel.app/",
    runScripts: "dangerously",
    pretendToBeVisual: true,
    beforeParse(window) {
      window.localStorage.setItem("documind-auth", JSON.stringify({
        access_token: fakeJwt, refresh_token: "fake-refresh",
        user: { id: "user-1", email: "a@test" }, expires_at: Date.now() + 3600 * 1000,
      }));
      for (const [k, v] of Object.entries(preset || {})) window.localStorage.setItem(k, v);
      window.URL.createObjectURL = () => "blob:fake";
      window.URL.revokeObjectURL = () => {};
      window.Audio = class {
        constructor(src) { this.src = src; this.paused = false; this._listeners = {}; this.onended = null; }
        addEventListener(type, fn) { (this._listeners[type] = this._listeners[type] || []).push(fn); }
        removeEventListener() {}
        play() { this.paused = false; return Promise.resolve(); }
        pause() { this.paused = true; }
      };
      if (window.HTMLAudioElement && window.HTMLAudioElement.prototype) {
        window.HTMLAudioElement.prototype.play = function () { return Promise.resolve(); };
      }
      window.navigator.mediaDevices = {
        getUserMedia: async () => ({ getTracks: () => [{ stop() {} }] }),
      };
      window.MediaRecorder = class {
        static isTypeSupported() { return true; }
        constructor() { this.state = "inactive"; }
        start() { this.state = "recording"; }
        stop() { this.state = "inactive"; }
      };
      window.AudioContext = class {
        resume() { return Promise.resolve(); }
        close() { return Promise.resolve(); }
        decodeAudioData() {
          return Promise.resolve({ sampleRate: 16000, length: 1600, numberOfChannels: 1, getChannelData: () => new Float32Array(1600) });
        }
      };
    },
  });
  dom.window.fetch = fakeFetch;
  return dom;
}

const flush = async (ms = 40) => new Promise((r) => setTimeout(r, ms));

let passed = 0, failed = 0;
function check(name, ok, extra) {
  if (ok) { passed++; console.log("PASS", name); }
  else { failed++; console.log("FAIL", name, extra || ""); }
}

(async () => {
  const dom = makeDom();
  const { window } = dom;
  const { document } = window;
  const $ = (id) => document.getElementById(id);
  const hasCall = (method, path) => calls.some((c) => c.method === method && c.path === path);
  const lastCall = (method, path) => [...calls].reverse().find((c) => c.method === method && c.path === path);
  const logText = () => $("chat-log").textContent;
  const logHtml = () => $("chat-log").innerHTML;
  async function send(text) {
    $("chat-input").value = text;
    $("chat-send-btn").click();
    await flush(60);
    await flush(60);
  }
  await flush(60);

  check("1 libraries pill renders in the pills row", !!$("pill-libraries"));
  check("2 libraries bar hidden by default", !!$("libraries-bar") && $("libraries-bar").hidden);
  check("3 source selector visible by default", !!$("source-selector") && !$("source-selector").hidden);

  $("pill-libraries").click();
  await flush(60);
  await flush(60);
  check("4 clicking the pill opens the bar", !!$("libraries-bar") && !$("libraries-bar").hidden);
  check("5 pill aria-pressed tracks the toggle", $("pill-libraries").getAttribute("aria-pressed") === "true");
  check("6 source selector hidden while libraries is on", !!$("source-selector") && $("source-selector").hidden);
  check("7 providers + health fetched on open", hasCall("GET", "/libraries/providers") && hasCall("GET", "/libraries/health"));
  const provDots = [...document.querySelectorAll("#lib-provider-status .lib-provider")];
  check("8 provider indicators show both libraries", provDots.length === 2 &&
    provDots[0].textContent.includes("Shamela") && provDots[1].textContent.includes("Turath"));
  check("9 down provider shown honestly (turath error, shamela ok)",
    provDots[0].querySelector(".lib-dot").className.includes("ok") &&
    provDots[1].querySelector(".lib-dot").className.includes("error") &&
    provDots[1].textContent.includes("unavailable"));
  check("10 deepthink pill hidden while libraries is on", !!$("pill-deepthink") && $("pill-deepthink").hidden);

  const scopeSegs = [...document.querySelectorAll("#lib-scope-selector [data-lib-scope]")];
  check("11 scope selector renders all / shamela / turath", scopeSegs.length === 3 &&
    scopeSegs.map((b) => b.dataset.libScope).join(",") === "all,shamela,turath");
  check("12 scope defaults to all", scopeSegs[0].getAttribute("aria-checked") === "true");
  // §107: details COLLAPSED by default — one slim header row
  // with a one-line summary of the current picks.
  check("41 details collapsed by default, summary shows current picks",
    !!$("lib-details") && $("lib-details").hidden &&
    $("lib-details-toggle").getAttribute("aria-expanded") === "false" &&
    $("lib-details-summary").textContent === "All libraries · General question");
  $("lib-details-toggle").click();
  check("42 expanding shows the details + flips aria-expanded",
    !$("lib-details").hidden &&
    $("lib-details-toggle").getAttribute("aria-expanded") === "true");
  // §107: the lib selectors wrap (no clipping) at 360px while
  // the main three-way source selector is untouched.
  check("43 lib selectors wrap, main source selector still non-shrinking",
    (() => {
      const cs = (el, p) => window.getComputedStyle(el).getPropertyValue(p);
      const scopeOk = cs($("lib-scope-selector"), "flex-wrap") === "wrap" &&
        cs($("lib-scope-selector"), "flex-shrink") === "1" &&
        cs($("lib-scope-selector"), "min-width") === "0px";
      const modeOk = cs($("lib-mode-selector"), "flex-wrap") === "wrap" &&
        cs($("lib-mode-selector"), "flex-shrink") === "1" &&
        cs($("lib-mode-selector"), "min-width") === "0px";
      const mainOk = cs($("source-selector"), "flex-shrink") === "0" &&
        cs($("source-selector"), "flex-wrap") === "nowrap";
      return scopeOk && modeOk && mainOk;
    })());
  scopeSegs[2].click();
  check("13 clicking turath switches scope", scopeSegs[2].getAttribute("aria-checked") === "true" &&
    scopeSegs[0].getAttribute("aria-checked") === "false" &&
    window.localStorage.getItem("documind-lib-scope") === "turath");
  const modeSegs = [...document.querySelectorAll("#lib-mode-selector [data-lib-mode]")];
  check("14 mode selector renders question / compare / research", modeSegs.length === 3 &&
    modeSegs.map((b) => b.dataset.libMode).join(",") === "question,compare,research");
  modeSegs[1].click();
  check("15 clicking compare switches mode", modeSegs[1].getAttribute("aria-checked") === "true" &&
    window.localStorage.getItem("documind-lib-mode") === "compare");
  // §107: the header summary follows scope/mode changes.
  check("44 summary updates when scope/mode change",
    $("lib-details-summary").textContent === "Turath · Comparison");
  $("lib-details-toggle").click();
  check("45 collapsing hides the details again + persists the pick",
    $("lib-details").hidden &&
    $("lib-details-toggle").getAttribute("aria-expanded") === "false" &&
    window.localStorage.getItem("documind-lib-details") === "closed");
  $("lib-details-toggle").click();
  check("16 book filter input present", !!$("lib-book-id"));

  // §107: EVERY scope/mode option is selectable before any
  // libraries answer renders (the dead-taps report), then
  // restore compare + turath for the compare send below.
  check("46 every scope/mode option selectable before an answer renders",
    (() => {
      let ok = true;
      for (const b of scopeSegs) {
        b.click();
        ok = ok && b.getAttribute("aria-checked") === "true" &&
          window.localStorage.getItem("documind-lib-scope") === b.dataset.libScope;
      }
      for (const b of modeSegs) {
        b.click();
        ok = ok && b.getAttribute("aria-checked") === "true" &&
          window.localStorage.getItem("documind-lib-mode") === b.dataset.libMode;
      }
      scopeSegs[2].click();
      modeSegs[1].click();
      return ok && scopeSegs[2].getAttribute("aria-checked") === "true" &&
        modeSegs[1].getAttribute("aria-checked") === "true";
    })());

  $("lib-book-id").value = "842";
  await send("قارن بين أقوال العلماء في شروط صحة البيع");
  const cmp = lastCall("POST", "/libraries/compare");
  check("17 compare mode POSTs /libraries/compare", !!cmp);
  check("18 compare body carries scope + book filter + question",
    !!cmp && cmp.body.source_scope === "turath" && cmp.body.book_id === "842" &&
    typeof cmp.body.question === "string" && cmp.body.question.includes("شروط صحة البيع"));
  check("19 compare renders one card per scholar", document.querySelectorAll("#chat-log .lib-cite").length >= 2 &&
    logText().includes("المغني") && logText().includes("التحبير شرح التحرير"));
  check("20 compare renders agreement + disagreement sections",
    logText().includes("أوجه الاتفاق") && logText().includes("أوجه الاختلاف"));
  check("21 compare disagreement note is honest (no real disagreement)",
    logText().includes("No real disagreement is documented"));
  check("22 scholar card shows the server edition note when edition is missing",
    logText().includes("بيانات الطبعة غير متاحة"));
  check("23 scholar card links only the verified source URL",
    [...document.querySelectorAll("#chat-log .lib-cite a")].every((a) => a.getAttribute("href") === "https://app.turath.io/book/842"));

  modeSegs[0].click();
  scopeSegs[0].click();
  $("lib-book-id").value = "";
  await send("ما هي أقوال العلماء في شروط صحة البيع؟");
  const ask = lastCall("POST", "/qa/ask");
  check("24 question mode POSTs /qa/ask with the libraries scope",
    !!ask && ask.body.scope && ask.body.scope.type === "libraries" &&
    ask.body.scope.source_scope === "all" && ask.body.scope.book_id === null);
  check("25 question answer renders with the libraries badge", logText().includes("البيع صحيح بشروطه"));
  const cites = [...document.querySelectorAll("#chat-log .lib-cite")];
  check("26 citation list renders verified vs partial distinctly",
    cites.some((c) => c.classList.contains("lib-cite-verified")) &&
    cites.some((c) => c.classList.contains("lib-cite-partial")));
  check("26b citation without edition or edition note shows the edition fallback",
    logText().includes("Edition data unavailable"));
  check("27 verified citation links its verified URL, partial has no link",
    !!document.querySelector('#chat-log .lib-cite-verified a') &&
    document.querySelector('#chat-log .lib-cite-verified a').getAttribute("href") === "https://app.turath.io/book/842" &&
    !document.querySelector('#chat-log .lib-cite-partial a'));
  check("28 passage excerpt renders under its citation", logText().includes("نص المغني عن شروط صحة البيع"));
  check("29 partial-failure warning names the unavailable library",
    !!document.querySelector("#chat-log .lib-warning") &&
    document.querySelector("#chat-log .lib-warning").textContent.includes("Turath"));

  // §107: EVERY option still selectable AFTER a libraries
  // answer rendered (the "worked at first, then stopped"
  // report) — then restore research + all for the research
  // send below.
  check("47 every scope/mode option selectable after an answer renders",
    (() => {
      let ok = true;
      for (const b of scopeSegs) {
        b.click();
        ok = ok && b.getAttribute("aria-checked") === "true" &&
          window.localStorage.getItem("documind-lib-scope") === b.dataset.libScope;
      }
      for (const b of modeSegs) {
        b.click();
        ok = ok && b.getAttribute("aria-checked") === "true" &&
          window.localStorage.getItem("documind-lib-mode") === b.dataset.libMode;
      }
      scopeSegs[0].click();
      modeSegs[2].click();
      return ok && scopeSegs[0].getAttribute("aria-checked") === "true" &&
        modeSegs[2].getAttribute("aria-checked") === "true";
    })());

  modeSegs[2].click();
  await send("اجمع أهم النصوص عن شروط صحة البيع");
  const res = lastCall("POST", "/libraries/research");
  check("30 research mode POSTs /libraries/research with the topic",
    !!res && res.body.topic && res.body.topic.includes("شروط صحة البيع") && res.body.source_scope === "all");
  check("31 research renders themes", logText().includes("شروط الصحة") && logText().includes("أركان البيع"));
  check("32 research renders bibliography", logText().includes("Bibliography"));
  check("33 research renders the coverage note", logText().includes("ليس تغطية شاملة"));

  qaMode = "empty";
  modeSegs[0].click();
  await send("سؤال بلا نتائج");
  check("34 empty state renders when no passages are found",
    logText().includes("No passages were found in the selected libraries"));

  qaMode = "error";
  await send("سؤال يفشل");
  check("35 error state renders an honest failure message",
    logText().includes("The library search failed"));

  qaMode = "answer";
  $("pill-libraries").click();
  await flush(30);
  check("36 toggling libraries off restores the source selector",
    $("pill-libraries").getAttribute("aria-pressed") === "false" &&
    !$("source-selector").hidden && $("libraries-bar").hidden);
  check("37 three-way source selector still switches (model/search/documents)",
    (() => {
      $("src-search").click();
      const ok = $("src-search").getAttribute("aria-checked") === "true";
      $("src-model").click();
      return ok && $("src-model").getAttribute("aria-checked") === "true";
    })());
  await send("2+2");
  check("38 normal send with libraries off goes to /agent/chat, not a libraries endpoint",
    hasCall("POST", "/agent/chat") && logText().includes("Free reply text."));
  const hrefs = [...document.querySelectorAll("#chat-log a")].map((a) => a.getAttribute("href"));
  check("39 no fake URLs anywhere in the log (every link is a returned source URL)",
    hrefs.length > 0 && hrefs.every((h) => h === "https://app.turath.io/book/842"));

  // Fresh DOM: both provider checks fail — the bar must say so
  // honestly instead of showing fake availability.
  providersMode = "error";
  healthMode = "error";
  const dom2 = makeDom({ "documind-libraries": "on" });
  const w2 = dom2.window;
  const d2 = w2.document;
  await flush(60);
  check("40 provider check failure shows an honest error, not fake dots",
    d2.getElementById("lib-provider-status") &&
    d2.getElementById("lib-provider-status").textContent.includes("Could not check provider status"));

  // §107: the collapsed/expanded pick persists across a
  // simulated reload (fresh JSDOM seeded from localStorage).
  const dom3 = makeDom({ "documind-libraries": "on", "documind-lib-details": "open" });
  const w3 = dom3.window;
  const d3 = w3.document;
  await flush(60);
  check("48 expanded details persist across reload (seeded open)",
    !d3.getElementById("lib-details").hidden &&
    d3.getElementById("lib-details-toggle").getAttribute("aria-expanded") === "true" &&
    d3.getElementById("lib-details-summary").textContent === "All libraries · General question");
  const dom4 = makeDom({ "documind-libraries": "on" });
  const d4 = dom4.window.document;
  await flush(60);
  check("49 details default collapsed on a fresh load (no stored pick)",
    d4.getElementById("lib-details").hidden &&
    d4.getElementById("lib-details-toggle").getAttribute("aria-expanded") === "false");

  // §107: the Libraries pill mode toggle still works
  // unchanged after all of the above (off -> on -> off), and
  // toggling it preserves the stored details state.
  const storedOpen = window.localStorage.getItem("documind-lib-details") === "open";
  $("pill-libraries").click();
  await flush(30);
  const pillOnOk = $("pill-libraries").getAttribute("aria-pressed") === "true" &&
    !$("libraries-bar").hidden && $("lib-details").hidden === !storedOpen;
  $("pill-libraries").click();
  await flush(30);
  check("50 Libraries pill toggle unchanged (bar + details state survive off/on)",
    pillOnOk && $("pill-libraries").getAttribute("aria-pressed") === "false" &&
    $("libraries-bar").hidden && !$("source-selector").hidden);

  // §108 (composer): the input is an auto-growing textarea
  // (one row by default, up to ~5 lines / 150px, then
  // internal scroll). jsdom has no layout (scrollHeight is
  // 0), so the growth checks stub scrollHeight, then restore
  // the prototype getter.
  const composerInput = $("chat-input");
  check("51 composer input is a textarea with one row by default",
    !!composerInput && composerInput.tagName === "TEXTAREA" &&
    composerInput.getAttribute("rows") === "1");
  check("52 textarea cannot be hand-resized and caps at ~5 lines",
    (() => {
      const cs = (p) => window.getComputedStyle(composerInput).getPropertyValue(p);
      return cs("resize") === "none" && cs("max-height") === "150px";
    })());
  const stubScroll = (v) => Object.defineProperty(composerInput, "scrollHeight", { configurable: true, get: () => v });
  composerInput.value = "سطر أول\nسطر ثانٍ\nسطر ثالث";
  stubScroll(63);
  composerInput.dispatchEvent(new window.Event("input", { bubbles: true }));
  check("53 textarea grows with content on input", composerInput.style.height === "63px");
  stubScroll(500);
  composerInput.dispatchEvent(new window.Event("input", { bubbles: true }));
  check("54 textarea caps at the max height", composerInput.style.height === "150px");
  delete composerInput.scrollHeight;
  // Enter sends (and resets value + height); Shift+Enter
  // does not send and is not prevented (native newline).
  const agentCalls = () => calls.filter((c) => c.method === "POST" && c.path === "/agent/chat").length;
  composerInput.value = "3+3";
  const beforeEnter = agentCalls();
  const enterEv = new window.KeyboardEvent("keydown", { key: "Enter", cancelable: true });
  composerInput.dispatchEvent(enterEv);
  await flush(60);
  await flush(60);
  check("55 Enter sends the message and resets value + height",
    enterEv.defaultPrevented === true && agentCalls() === beforeEnter + 1 &&
    composerInput.value === "" && composerInput.style.height === "auto");
  const beforeShift = agentCalls();
  composerInput.value = "سطر أول";
  const shiftEv = new window.KeyboardEvent("keydown", { key: "Enter", shiftKey: true, cancelable: true });
  composerInput.dispatchEvent(shiftEv);
  await flush(30);
  check("56 Shift+Enter does not send and is not prevented",
    shiftEv.defaultPrevented === false && agentCalls() === beforeShift &&
    composerInput.value === "سطر أول");

  // §108 (double typing): a libraries send shows exactly ONE
  // "Typing..." indicator mid-flight — sendChat's outer one
  // and sendLibraries' inner one share a single bubble.
  $("pill-libraries").click();
  await flush(30);
  modeSegs[0].click();
  scopeSegs[0].click();
  composerInput.value = "ما هي أقوال العلماء في شروط صحة البيع؟";
  const typingBefore = document.querySelectorAll("#chat-log .msg.typing").length;
  $("chat-send-btn").click();
  check("57 libraries send shows exactly one typing indicator mid-flight",
    typingBefore === 0 && document.querySelectorAll("#chat-log .msg.typing").length === 1);
  await flush(60);
  await flush(60);
  check("58 typing indicator is gone after the libraries answer renders",
    document.querySelectorAll("#chat-log .msg.typing").length === 0 &&
    logText().includes("البيع صحيح بشروطه"));

  // §108 (scroll button): the ↓ button is horizontally
  // centered above the composer (align-self: center on the
  // sticky flex item — the equivalent of left: 50% +
  // translateX(-50%) for a column flex child), not parked
  // at the edge. Same rule for the chat and notebook
  // buttons; vertical position (bottom: 120px) and the
  // show/hide behavior are unchanged. jsdom has no layout,
  // so this asserts the centering CSS (the flex algorithm
  // centers the item); the live phone check confirms it
  // visually at 360px.
  check("59 scroll-to-bottom button is horizontally centered, same height as before",
    (() => {
      const cs = (el, p) => window.getComputedStyle(el).getPropertyValue(p);
      const chatOk = cs($("chat-scroll-bottom-btn"), "align-self") === "center" &&
        cs($("chat-scroll-bottom-btn"), "position") === "sticky" &&
        cs($("chat-scroll-bottom-btn"), "bottom") === "120px";
      const nbOk = cs($("nb-scroll-bottom-btn"), "align-self") === "center";
      return chatOk && nbOk;
    })());

  // §108 (expanded bar, phone): at <=400px each lib selector takes
  // the full row width on its own line, so its buttons always have
  // the whole row to wrap within. jsdom does not evaluate media
  // queries, so check 60 asserts the rule exists in the stylesheet
  // text inside a (max-width: 400px) block; the real 360px layout
  // was measured in headless Chromium (AR/EN, 320/360px, 1x/1.25x
  // font — every option fully inside the viewport, selectors at
  // the full row width). Check 61 pins the desktop base rule
  // (shrink-to-fit) unchanged outside the breakpoint.
  check("60 lib selectors are full-width on their own line at phone widths",
    (() => {
      const blocks = [...html.matchAll(/@media \(max-width: 400px\) \{([\s\S]*?)\n  \}/g)].map((m) => m[1]);
      return blocks.some((b) => /#lib-scope-selector, #lib-mode-selector \{ flex: 1 1 100%; \}/.test(b));
    })());
  check("61 lib selectors keep the shrink-to-fit base rule outside the phone breakpoint",
    (() => {
      const cs = (el, p) => window.getComputedStyle(el).getPropertyValue(p);
      return cs($("lib-scope-selector"), "flex-grow") === "0" &&
        cs($("lib-scope-selector"), "flex-basis") === "auto" &&
        cs($("lib-mode-selector"), "flex-grow") === "0" &&
        cs($("lib-mode-selector"), "flex-basis") === "auto";
    })());

  // §108 (libraries marking, JS mirror of the server fix in
  // problem1_rag/notebooks.py): the client re-marks at render,
  // so it needs the same three fixes — (a) a Western "13" the
  // evidence states as ١٣ is sourced, (b) a line-start "1-"
  // ordinal is structure, never marked, (c) the digit inside
  // "[L1]" is an evidence ID, never a value. The mark text is
  // locale-dependent ("Unsourced" / "غير موثّق") — assert
  // against both. A truly unsourced number must still be marked.
  const hasMark = (s) => s.includes("غير موثّق") || s.includes("Unsourced");
  check("62 Western 13 sourced by evidence stating ١٣ is not marked; truly unsourced 99 is",
    typeof window.markUnsourcedNumbers === "function" &&
    !hasMark(window.markUnsourcedNumbers("عدد الأركان 13 عند الشافعية", [{ text: "الأركان ١٣ عند الشافعية" }])) &&
    hasMark(window.markUnsourcedNumbers("عدد الأركان 99 عند الشافعية", [{ text: "الأركان ١٣ عند الشافعية" }])));
  check("63 line-start 1- / 1) ordinals are never marked",
    typeof window.markUnsourcedNumbers === "function" &&
    !hasMark(window.markUnsourcedNumbers("1- النية المقترنة\n2- القيام مع القدرة\n1) تكبيرة الإحرام", [{ text: "نص بلا أرقام تذكر" }])));
  check("64 citation IDs [L1] / [L2] are never marked as values",
    typeof window.markUnsourcedNumbers === "function" &&
    window.markUnsourcedNumbers("النية ركن [L1] والقيام ركن [L2]", [{ text: "نص بلا أرقام تذكر" }]) === "النية ركن [L1] والقيام ركن [L2]");

  // §108 (message actions): retry/edit on user bubbles;
  // copy/regenerate/like/dislike/read-aloud/share on bot
  // replies. Turn Libraries off and open a plain free-mode
  // exchange to exercise them on.
  $("pill-libraries").click();
  await flush(30);
  await send("2+2");
  await flush(60);
  await flush(60);
  const userBubble = () => [...document.querySelectorAll("#chat-log .msg.user")].pop();
  const botBubble = () => [...document.querySelectorAll("#chat-log .msg.bot:not(.typing)")].pop();
  const userAction = (name) => userBubble() ? userBubble().querySelector(`.msg-action[data-action="${name}"]`) : null;
  const botAction = (name) => botBubble() ? botBubble().querySelector(`.msg-action[data-action="${name}"]`) : null;
  const countMsgs = (who) => document.querySelectorAll(`#chat-log .msg.${who}:not(.typing)`).length;

  check("65 message action bars render: retry+edit on the user bubble, six actions on the bot reply",
    !!userBubble() && [...userBubble().querySelectorAll(".msg-action")].map((b) => b.dataset.action).join(",") === "retry,edit" &&
    !!botBubble() && [...botBubble().querySelectorAll(".msg-action")].map((b) => b.dataset.action).join(",") === "copy,regenerate,like,dislike,read-aloud,share");

  botAction("copy").click();
  await flush(30);
  check("66 copy copies the reply's readable plain text and shows the copied state",
    window.__lastCopiedText === "Free reply text." &&
    botAction("copy").classList.contains("copied") && botAction("copy").textContent === "✓");

  botAction("like").click();
  const liked = botAction("like").classList.contains("active") && !botAction("dislike").classList.contains("active");
  botAction("like").click();
  const cleared = !botAction("like").classList.contains("active");
  botAction("dislike").click();
  const disliked = botAction("dislike").classList.contains("active") && !botAction("like").classList.contains("active");
  const storedVote = (() => {
    const data = window.loadStoredChats();
    const rec = (data.chats || []).find((c) => c.id === data.activeId);
    const bot = (rec && rec.msgs || []).filter((m) => m.who === "bot").pop();
    return bot && bot.vote;
  })();
  check("67 like/dislike toggle, are mutually exclusive, and persist in the stored record",
    liked && cleared && disliked && storedVote === "dislike");

  const origSpeak = window.speakReply;
  let spoken = null;
  window.speakReply = (txt) => { spoken = txt; };
  botAction("read-aloud").click();
  await flush(30);
  window.speakReply = origSpeak;
  check("68 read aloud calls the existing TTS path with the reply text",
    spoken === "Free reply text.");

  // No navigator.share in jsdom: share falls back to copying
  // the reply text.
  botAction("share").click();
  await flush(30);
  const shareCopied = window.__lastCopiedText === "Free reply text.";
  let shared = null;
  try {
    Object.defineProperty(window.navigator, "share", { value: async (d) => { shared = d; }, configurable: true });
  } catch (e) {}
  window.__lastCopiedText = null;
  botAction("share").click();
  await flush(30);
  check("69 share uses navigator.share when available, otherwise copies the reply text",
    shareCopied && shared && shared.text === "Free reply text." && window.__lastCopiedText === null);

  const usersBefore = countMsgs("user");
  const botsBefore = countMsgs("bot");
  const callsBeforeRetry = agentCalls();
  userAction("retry").click();
  await flush(60); await flush(60); await flush(60);
  check("70 retry deletes the following bot reply and resends without a duplicate user bubble",
    countMsgs("user") === usersBefore && countMsgs("bot") === botsBefore &&
    agentCalls() === callsBeforeRetry + 1 && logText().includes("Free reply text."));

  const callsBeforeRegen = agentCalls();
  botAction("regenerate").click();
  await flush(60); await flush(60); await flush(60);
  check("71 regenerate deletes the reply and produces a fresh one from the last user message",
    countMsgs("user") === usersBefore && countMsgs("bot") === botsBefore &&
    agentCalls() === callsBeforeRegen + 1 && logText().includes("Free reply text."));

  userAction("edit").click();
  await flush(30);
  const editor = userBubble().querySelector(".msg-edit-input");
  const editorOk = editor && editor.value === "2+2";
  if (editor) {
    editor.value = "3+3";
    editor.dispatchEvent(new window.Event("input", { bubbles: true }));
  }
  const callsBeforeEdit = agentCalls();
  userBubble().querySelector('[data-edit="save"]').click();
  await flush(60); await flush(60); await flush(60);
  check("72 edit saves the new text, deletes the old reply, and resends",
    editorOk && userBubble().textContent.includes("3+3") && !userBubble().textContent.includes("2+2") &&
    countMsgs("bot") === botsBefore && agentCalls() === callsBeforeEdit + 1);

  userAction("edit").click();
  await flush(30);
  const editor2 = userBubble().querySelector(".msg-edit-input");
  if (editor2) editor2.value = "9+9";
  const callsBeforeCancel = agentCalls();
  const botsBeforeCancel = countMsgs("bot");
  userBubble().querySelector('[data-edit="cancel"]').click();
  await flush(30);
  check("73 edit cancel leaves the text and the reply unchanged (no resend)",
    !!editor2 && userBubble().textContent.includes("3+3") && !userBubble().textContent.includes("9+9") &&
    countMsgs("bot") === botsBeforeCancel && agentCalls() === callsBeforeCancel);

  check("74 action bars are 360px-safe: small icon buttons, bar never wider than its bubble",
    (() => {
      const cs = (el, p) => window.getComputedStyle(el).getPropertyValue(p);
      const bar = botBubble().querySelector(".msg-actions");
      const btn = botAction("copy");
      return cs(bar, "display") === "flex" && cs(bar, "max-width") === "100%" &&
        cs(btn, "width") === "28px" && cs(btn, "height") === "28px";
    })());

  console.log(`\n${passed} passed, ${failed} failed`);
  process.exit(failed ? 1 : 0);
})().catch((e) => { console.error("HARNESS ERROR", e); process.exit(2); });
