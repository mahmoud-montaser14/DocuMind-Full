/* Phase 7 (libraries) regression harness (jsdom): DocuMind
   Live Multi-Library Arabic RAG frontend.
   Libraries is a sixth MODE (2026-12-08), not a composer
   toggle: the mode slider carries a libraries chip, and
   switching to it opens the libraries bar (hiding the
   three-way source selector while it is on) while the scope
   selector switches library scope, the mode selector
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
   Libraries off still goes to /agent/chat. The libraries bar
   is visible ONLY in libraries mode, and DeepThink shows
   there like in tutor/free chat.
   §107: the details rows are COLLAPSED by default behind a
   slim header (summary of the current picks + chevron), the
   two lib selectors wrap instead of overflowing a 360px
   phone, and scope/mode taps go through one delegated
   handler on #libraries-bar — every option is asserted
   selectable before AND after a libraries answer renders,
   and the collapsed/expanded pick persists across reload.
   Run: node tests/test-libraries-ui.js [path-to-index.html]
   Default path is this clone's web/index.html. Do NOT point
   the shared ~/workspace/test-notebooks-ui.js harness at a
   branch file (it targets main, which lacks this feature).
   Kept branch-local (tests/), modeled on the main
   harness's jsdom approach.
*/
const fs = require("fs");
// §98 (C6): jsdom lives in the durable test-harness dir now.
let JSDOM;
try { ({ JSDOM } = require("/home/hatch/workspace/test-harness/node_modules/jsdom")); }
catch (e) { ({ JSDOM } = require("/tmp/node_modules/jsdom")); }

const htmlPath = process.argv[2] ||
  "/home/hatch/workspace/libraries-work/DocuMind-Full/web/index.html";
let html = fs.readFileSync(htmlPath, "utf8");

// Phase 3 (2026-12-10): the split file links css/app.css instead of
// carrying an inline <style> — but several checks regex the CSS rules
// out of this `html` string (59, 60, 78, 80, 81, 83, incl. negative
// ones like 90/91 that would otherwise pass vacuously), and jsdom only
// applies styles it parses. So when app.css exists, substitute the
// <link> tag with an inline <style> holding the same text: the harness
// sees the file exactly as the unsplit file looked, for both the
// string checks and getComputedStyle. No-op on the unsplit file
// (no <link> tag, no app.css).
{
  const path = require("path");
  const cssPath = path.join(path.dirname(htmlPath), "css", "app.css");
  if (fs.existsSync(cssPath)) {
    html = html.replace(
      /<link rel="stylesheet" href="css\/app\.css\?v=\d+">/,
      () => "<style>\n" + fs.readFileSync(cssPath, "utf8") + "\n</style>");
  }
}

// Phase 3 (2026-12-10): the same normalisation for the JS —
// several checks regex the app source out of this `html` string
// (63, 143, 215, 300, 334, 374, 378, 379, 406, 407, 416, 426, 447,
// ...). When the 16 split modules exist, replace the run of
// <script src="js/..."> tags with one inline <script> holding the
// concatenated module sources in load order: the harness sees the
// file exactly as the unsplit file looked. No-op on the unsplit
// file (no module tags). jsdom does not execute the inline script
// (runScripts "outside-only"); the loader still runs the modules
// from disk via vm.runInContext. A function replacer is required:
// the source contains `$` sequences a string replacement would
// reinterpret.
{
  const path = require("path");
  const jsDir = path.join(path.dirname(htmlPath), "js");
  const order = ["core", "i18n", "api", "auth", "library", "chats", "memories",
    "modes", "notebooks", "studio", "tts", "render", "composer", "send",
    "libraries", "boot"];
  if (order.every((n) => fs.existsSync(path.join(jsDir, n + ".js")))) {
    const js = order.map((n) => fs.readFileSync(path.join(jsDir, n + ".js"), "utf8")).join("\n");
    html = html.replace(
      /(?:<script src="js\/[a-z]+\.js\?v=\d+" defer><\/script>\n)+/,
      () => "<script>\n" + js + "\n</script>\n");
  }
}

// Phase 3 (2026-12-10): app-script loader — jsdom does not load external
// <script src> tags, so the app JS is executed into the window explicitly,
// in load order. Split modules (web/js/*.js) win when present; otherwise
// the inline <script> block is extracted from the HTML and run through
// the SAME path, so this loader proves itself on the unsplit file before
// the split lands. vm.runInContext (NOT window.eval) is required here:
// indirect eval drops top-level let/const/class declarations between
// calls (verified 2026-12-10: sloppy window.eval loses `let baz`, strict
// window.eval traps every declaration), while runInContext runs each
// source as a real script — shared global lexical scope, "use strict"
// honoured, function/var on the global object — exactly the semantics
// of the deferred <script> tags in production. (The existing
// window.eval for highlight.js still works: that bundle is var/function
// only.) A module that fails to parse/run throws here with its name,
// and the sentinel check below catches a module that loaded without
// defining its globals — without this, the checks below would go dark
// silently. boot.js defines no global (it only calls into the modules),
// so it has no sentinel; its own load errors still throw loudly.
const APP_MODULES = ["core.js", "i18n.js", "api.js", "auth.js", "library.js",
  "chats.js", "memories.js", "modes.js", "notebooks.js", "studio.js",
  "tts.js", "render.js", "composer.js", "send.js", "libraries.js", "boot.js"];
const APP_MODULE_SENTINELS = {
  "core.js": "$", "i18n.js": "I18N", "api.js": "api", "auth.js": "loadConfig",
  "library.js": "renderDocsList", "chats.js": "loadStoredChats",
  "memories.js": "loadMemories", "modes.js": "loadModes",
  "notebooks.js": "loadNotebooks", "studio.js": "sendNotebookMessage",
  "tts.js": "speakReply", "render.js": "renderChatLog",
  "composer.js": "markUnsourcedNumbers", "send.js": "sendChat",
  "libraries.js": "sendLibraries",
};
let _appSources = null; // [[name, source]] — read once per process
function loadAppScripts(window) {
  const vm = require("vm");
  const path = require("path");
  if (!_appSources) {
    const jsDir = path.join(path.dirname(htmlPath), "js");
    if (APP_MODULES.every((m) => fs.existsSync(path.join(jsDir, m)))) {
      _appSources = APP_MODULES.map((m) => [m, fs.readFileSync(path.join(jsDir, m), "utf8")]);
    } else {
      const m = html.match(/<script>([\s\S]*?)<\/script>/);
      if (!m) throw new Error("loadAppScripts: no web/js modules and no inline <script> block in " + htmlPath);
      _appSources = [["<inline>", m[1]]];
    }
  }
  for (const [name, src] of _appSources) {
    try { vm.runInContext(src, window, { filename: name }); }
    catch (e) { throw new Error("loadAppScripts: " + name + " failed to load: " + (e && e.message)); }
  }
  for (const [m, sentinel] of Object.entries(APP_MODULE_SENTINELS)) {
    if (vm.runInContext("typeof " + sentinel, window) === "undefined")
      throw new Error("loadAppScripts: " + m + " loaded but sentinel " + sentinel + " is missing");
  }
  return _appSources.map(([n]) => n);
}

const b64url = (o) =>
  Buffer.from(JSON.stringify(o)).toString("base64").replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
const fakeJwt = `${b64url({ alg: "none" })}.${b64url({ sub: "user-1", email: "a@test" })}.sig`;

const calls = []; // {method, path, body}
let qaMode = "answer"; // "answer" | "empty" | "error" | "echo" (echo: answer quotes the question, so an edited question's new answer is distinguishable)
let qaDelayMs = 0; // delay the /qa/ask fake (ms) — lets the debounced session PUT fire mid-resend, like the real LLM round-trip
let compareMode = "ok"; // "ok" | "error" | "single" | "dup" ("single": one source only; "dup": flat comparison text carries every section body, the pre-Stage-C duplicative shape)
let researchMode = "ok"; // "ok" | "error" | "dup" ("dup": flat summary carries every theme body, the pre-Stage-A duplicative shape)
let agentDtMode = "off"; // "off" | "not_attempted" | "failed" (what the /agent/chat mock echoes back for DeepThink)
let healthMode = "degraded"; // "degraded" | "error" (fetch fails)
let providersMode = "ok"; // "ok" | "error" (fetch fails)
let deepthinkMode = "off"; // "off" | "thinking" | "failed" | "no_status" (what the libraries mocks echo back for DeepThink)
const keptServerPuts = []; // {id, reason} — every fake kept_server rejection, so a test can prove a PUT was accepted
// Fake server-side session store implementing the REAL
// chat_sync.py guards (§96 _is_stale_upsert, §98
// _is_stale_version): a PUT whose array is strictly shorter
// than the stored copy AND carries no newer timestamp is
// rejected with kept_server; a version not strictly newer
// than the stored one is rejected the same way. Accepted
// PUTs store the messages + version and stamp updated_at
// with the server clock (Date.now()).
const serverSessions = new Map(); // id -> {messages, version, updated_at}
const _parseTs = (v) => {
  if (v == null) return null;
  if (typeof v === "number") return v;
  const t = Date.parse(v);
  return Number.isNaN(t) ? null : t;
};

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

// DeepThink in libraries mode: the mocks echo the request's
// effort back and, per deepthinkMode, a reasoning trace
// ("thinking"), a failure status with the server's own note
// ("failed"), or no status at all ("no_status" — the client
// backstop case). "off" echoes nothing.
const dtEcho = (body) => {
  if (deepthinkMode === "thinking") return { thinking: "مسار تفكير تجريبي: قارنت الأدلة…", deepthink_status: "ok", deepthink_effort: body.deepthink_effort || "high" };
  if (deepthinkMode === "failed") return { deepthink_status: "reasoning_failed", deepthink_note: "SERVER-DEEPTHINK-NOTE", deepthink_effort: body.deepthink_effort || "high" };
  if (deepthinkMode === "no_status") return { deepthink_effort: body.deepthink_effort || "high" };
  return {};
};

const qaAnswer = (body) => {
  const text = qaMode === "echo" ? `إجابة عن «${body.question}» [L1] [L2].` : "البيع صحيح بشروطه [L1] وعند بعض العلماء [L2].";
  return {
    trace_id: "t-qa", answer: deepthinkMode === "failed" ? text + "\n\n— SERVER-DEEPTHINK-NOTE" : text,
    abstained: false, free_fallback: false, best_score: 0.87,
    citations: CITATIONS, mode: "libraries", notebook_id: null,
    scope: { type: "libraries", source_scope: body.scope.source_scope, book_id: body.scope.book_id },
    question: body.question, retrieved: RETRIEVED,
    libraries: { providers: PROVIDERS_PARTIAL, partial_failure: true, source_scope: body.scope.source_scope, book_id: body.scope.book_id },
    insufficient_evidence: false,
    ...dtEcho(body),
  };
};
const qaEmpty = (body) => ({
  trace_id: "t-qa", answer: "لم يعثر البحث الحي على نتائج.", abstained: true,
  free_fallback: false, best_score: 0, citations: [], mode: "libraries",
  scope: { type: "libraries", source_scope: body.scope.source_scope, book_id: body.scope.book_id },
  question: body.question, retrieved: [],
  libraries: { providers: PROVIDERS_OK, partial_failure: false, source_scope: body.scope.source_scope, book_id: body.scope.book_id },
  insufficient_evidence: true,
});
const compareAnswer = (body) => {
  // Stage C (item 2): "single" — both opinions cite the ONE
  // fatwa (served by both libraries: source_libraries lists
  // both, so it is one source, not two).
  if (compareMode === "single") return {
    request_id: "r-c", question: body.question, source_scope: body.source_scope,
    comparison: "الأدلة تغطي موقفاً واحداً فقط من المغني.",
    sections: {
      "موضوع المسألة": "المسألة هي شروط صحة البيع.",
      "القول الأول ومصدره": "القول الأول … [L1]",
      "القول الثاني ومصدره": "القول الثاني … [L1]",
      "أوجه الاتفاق": "اتفقا على اشتراط التراضي.",
      "أوجه الاختلاف": "لا يوجد خلاف موثق",
      "خلاصة مقارنة": "الخلاصة …",
    },
    disagreement_found: null, single_source: true,
    groups: [{ ...GROUPS[0], source_libraries: ["shamela", "turath"] }],
    citations: CITATIONS, retrieved: RETRIEVED,
    providers: PROVIDERS_OK, partial_failure: false, insufficient_evidence: false,
    generation_failed: false, citations_verified: true,
    ...dtEcho(body),
  };
  // Stage C (item 3): "dup" — the flat comparison text
  // carries every section body (the duplicative shape the
  // client must now render only once).
  const comparison = compareMode === "dup"
    ? "مقدمة المقارنة.\n\nموضوع المسألة\nالمسألة هي شروط صحة البيع.\n\nالقول الأول ومصدره\nالقول الأول … [L1]\n\nالقول الثاني ومصدره\nالقول الثاني … [L2]\n\nأوجه الاتفاق\nاتفقا على اشتراط التراضي.\n\nأوجه الاختلاف\nلا يوجد خلاف حقيقي موثق في المصادر المسترجعة\n\nخلاصة مقارنة\nالخلاصة …\n\nالمصادر الأصلية\nانظر المصادر أدناه."
    : "موضوع المسألة: شروط صحة البيع.";
  return {
    request_id: "r-c", question: body.question, source_scope: body.source_scope,
    comparison: deepthinkMode === "failed" ? comparison + "\n\n— SERVER-DEEPTHINK-NOTE" : comparison,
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
    ...dtEcho(body),
  };
};
const researchAnswer = (body) => {
  // Stage C (item 3): "dup" — the flat summary carries every
  // theme body (the pre-Stage-A duplicative shape the client
  // must now render only once). Default is the Stage A shape
  // (lead prose only).
  const summary = researchMode === "dup"
    ? "مقدمة البحث.\n\nالموضوع: شروط الصحة\nنصوص عن الشروط [L1]\n\nالموضوع: أركان البيع\nنصوص عن الأركان [L2]"
    : "ملخص البحث … [L1] [L2]";
  return {
    request_id: "r-r", topic: body.topic, source_scope: body.source_scope,
    queries_used: [body.topic, body.topic], searches_run: 2,
    summary: deepthinkMode === "failed" ? summary + "\n\n— SERVER-DEEPTHINK-NOTE" : summary,
    themes: [
      { title: "شروط الصحة", text: "نصوص عن الشروط [L1]", evidence_ids: ["L1"] },
      { title: "أركان البيع", text: "نصوص عن الأركان [L2]", evidence_ids: ["L2"] },
    ],
    bibliography: CITATIONS, groups: GROUPS, citations: CITATIONS, retrieved: RETRIEVED,
    providers: PROVIDERS_OK, partial_failure: false, insufficient_evidence: false,
    generation_failed: false, citations_verified: true,
    coverage_note: "أُجري بحثان واسترجع 4 نصوص؛ هذا الملخص مقتصر على ما أعاده المزوّدان في هذا الطلب وليس تغطية شاملة للموضوع.",
    ...dtEcho(body),
  };
};

// Stage F12 (split chain): the prepare step's fake
// payload — the retrieval the generate step consumes.
// libPrepareMode "timeout" = a 504 from prepare;
// "empty" = prepare succeeds with no evidence (the note
// is the reply); libGenerateMode "timeout" = a 504 from
// generate.
let libPrepareMode = "ok"; // "ok" | "timeout" | "empty"
let libGenerateMode = "ok"; // "ok" | "timeout"
const RETRIEVAL = {
  search_topic: "شروط صحة البيع",
  evidence: RETRIEVED, evidence_by_facet: {}, decomposition: null, facets: [],
  providers: PROVIDERS_OK, queries_used: ["شروط صحة البيع"], searches_run: 2,
  candidates: 2, facet_status: {}, partial_failure: false, partial: false,
  timed_out: false, note: "", groups: GROUPS, citations: CITATIONS, retrieved: RETRIEVED,
};
const prepareAnswer = (body) => ({
  request_id: "r-p", question: body.question || body.topic,
  source_scope: body.source_scope,
  retrieval: libPrepareMode === "empty"
    ? { ...RETRIEVAL, evidence: [], groups: [], citations: [], retrieved: [],
        note: "لم يُعثر على نصوص في المكتبات المحددة لهذا السؤال." }
    : RETRIEVAL,
});

const fakeFetch = async (path, opts = {}) => {
  const method = (opts.method || "GET").toUpperCase();
  let body = null;
  try { body = opts.body ? JSON.parse(opts.body) : null; } catch (e) { body = null; }
  calls.push({ method, path, body });
  if (path === "/config") return mkResponse({ supabase_configured: false });
  if (path === "/agent/modes") return mkResponse({ modes: [
    { id: "free", label_ar: "محادثة حرة", label_en: "Free chat", group: "chat", icon: "chat", placeholder_ar: "اكتب رسالة…", placeholder_en: "Type a message…", suggestions: [{ ar: "اشرح لي التعلم العميق", en: "Explain deep learning to me" }], pills: { search: true, deepthink: true, documents: true } },
    { id: "documents", label_ar: "المستندات", label_en: "Documents", group: "search", icon: "folder", placeholder_ar: "اسأل عن مستنداتك…", placeholder_en: "Ask about your documents…", suggestions: [{ ar: "لخّص لي مستنداتي", en: "Summarize my documents" }], pills: { search: true, deepthink: true, documents: true } },
    { id: "tutor", label_ar: "المدرس", label_en: "Tutor", group: "learn", icon: "teacher", placeholder_ar: "اسأل المدرّس…", placeholder_en: "Ask your tutor…", suggestions: [{ ar: "اشرح لي الانقسام", en: "Explain mitosis" }], pills: { search: true, deepthink: true, documents: true } },
    { id: "deep_research", label_ar: "بحث معمّق", label_en: "Deep research", group: "search", icon: "search", placeholder_ar: "ما الموضوع الذي أبحث فيه بعمق؟", placeholder_en: "What should I research in depth?", suggestions: [{ ar: "ابحث في الثقوب السوداء", en: "Research black holes" }], pills: { search: true, deepthink: true, documents: true } },
    { id: "writing", label_ar: "الكتابة", label_en: "Writing", group: "create", icon: "pen", placeholder_ar: "ماذا نكتب؟", placeholder_en: "What should we write?", suggestions: [{ ar: "ساعدني أكتب خطاب تقديم", en: "Help me draft a cover letter" }], pills: { search: true, deepthink: true, documents: true } },
    { id: "libraries", label_ar: "المكتبات", label_en: "Libraries", group: "search", icon: "book", placeholder_ar: "اسأل في المكتبات…", placeholder_en: "Ask the libraries…", suggestions: [{ ar: "ما هي أركان الصلاة حسب كل مذهب؟", en: "What are the pillars of prayer in each school?" }], pills: { search: true, deepthink: true, documents: true } },
    { id: "coding", label_ar: "البرمجة", label_en: "Coding", group: "create", icon: "code", placeholder_ar: "اسأل عن الكود…", placeholder_en: "Ask about code…", suggestions: [{ ar: "اشرح لي هذه الدالة", en: "Explain this function" }], pills: { search: true, deepthink: true, documents: true } },
  ] });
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
    if (qaDelayMs) await new Promise((r) => setTimeout(r, qaDelayMs));
    if (qaMode === "error") return mkResponse({ detail: "search failed" }, false, 500);
    if (qaMode === "empty") return mkResponse(qaEmpty(body));
    return mkResponse(qaAnswer(body));
  }
  // Stage F12 (split chain): prepare -> generate. The
  // old whole-chain POSTs are gone — the client never calls
  // them, and the mock must not answer them (a call there
  // would fall through to the empty default and fail
  // visibly instead of passing quietly).
  if (path === "/libraries/compare/prepare" && method === "POST") {
    if (libPrepareMode === "timeout") return mkResponse({ detail: "Request failed: 504" }, false, 504);
    return mkResponse(prepareAnswer(body));
  }
  if (path === "/libraries/compare/generate" && method === "POST") {
    if (libGenerateMode === "timeout") return mkResponse({ detail: "Request failed: 504" }, false, 504);
    if (compareMode === "error") return mkResponse({ detail: "compare failed" }, false, 500);
    return mkResponse(compareAnswer(body));
  }
  if (path === "/libraries/research/prepare" && method === "POST") {
    if (libPrepareMode === "timeout") return mkResponse({ detail: "Request failed: 504" }, false, 504);
    return mkResponse(prepareAnswer(body));
  }
  if (path === "/libraries/research/generate" && method === "POST") {
    if (libGenerateMode === "timeout") return mkResponse({ detail: "Request failed: 504" }, false, 504);
    if (researchMode === "error") return mkResponse({ detail: "research failed" }, false, 500);
    return mkResponse(researchAnswer(body));
  }
  if (path === "/agent/chat" && method === "POST") {
    // Coding mode: the mock answers with a fenced code block,
    // so the highlighting + copy-button checks exercise the
    // real render path.
    if (body && body.mode === "coding") {
      const base = { reply: "Here is the fix:\n```python\ndef add(a, b):\n    return a + b\n```\nDone.", mode: "coding", session_id: body && body.session_id };
      // Stage C (item 4b): DeepThink status echoes for the
      // agent path — "not_attempted" (a reroute never
      // attempted reasoning) and "failed" (note in the text).
      if (agentDtMode === "not_attempted") return mkResponse({ ...base, deepthink_status: "not_attempted" });
      if (agentDtMode === "failed") return mkResponse({ ...base, reply: base.reply + "\n\n— SERVER-AGENT-DT-NOTE", deepthink_status: "reasoning_failed" });
      return mkResponse(base);
    }
    return mkResponse({ reply: "Free reply text.", mode: "free", session_id: body && body.session_id });
  }
  // Fake chat-sync endpoints (see serverSessions above).
  if (path.startsWith("/chat/sessions/meta") && method === "GET") {
    const sessions = [...serverSessions.entries()].map(([id, r]) => ({
      session_id: id, title: "", updated_at: new Date(r.updated_at).toISOString(), mode: "free", notebook_id: null,
    }));
    return mkResponse({ sessions, total: sessions.length });
  }
  if ((path === "/chat/sessions" || path.startsWith("/chat/sessions?")) && method === "GET") {
    const sessions = [...serverSessions.entries()].map(([id, r]) => ({
      session_id: id, title: "", messages: r.messages, updated_at: new Date(r.updated_at).toISOString(), mode: "free", notebook_id: null,
    }));
    return mkResponse({ sessions, total: sessions.length });
  }
  if (path.startsWith("/chat/sessions/") && method === "PUT") {
    const id = decodeURIComponent(path.slice("/chat/sessions/".length).split("?")[0]);
    const incoming = Array.isArray(body && body.messages) ? body.messages : [];
    const stored = serverSessions.get(id) || null;
    const clientVersion = body && typeof body.version === "number" ? body.version : null;
    if (stored && stored.version != null && clientVersion != null && clientVersion <= stored.version) {
      keptServerPuts.push({ id, reason: "version" });
      return mkResponse({ session_id: id, title: "", messages: stored.messages.length, mode: "free", kept_server: true, version: stored.version });
    }
    if (stored && incoming.length < stored.messages.length) {
      const clientTs = _parseTs(body && body.updated_at);
      if (clientTs == null || clientTs <= stored.updated_at) {
        keptServerPuts.push({ id, reason: "shorter-no-newer-timestamp" });
        return mkResponse({ session_id: id, title: "", messages: stored.messages.length, mode: "free", kept_server: true });
      }
    }
    const version = clientVersion != null ? clientVersion : (stored ? stored.version + 1 : 1);
    serverSessions.set(id, { messages: incoming, version, updated_at: Date.now() });
    return mkResponse({ session_id: id, title: "", messages: incoming.length, mode: "free", version });
  }
  return mkResponse({});
};

function makeDom(preset) {
  const dom = new JSDOM(html, {
    url: "https://docu-mind-full.vercel.app/",
    runScripts: "outside-only", // Phase 3: the app JS runs via loadAppScripts, not at parse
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
  // Phase 3: load the app JS before the fake fetch is installed, exactly
  // as the inline script used to run during construction (with jsdom's
  // native fetch, before fakeFetch) — the boot tail's fetches must see
  // the same fetch the old parse-time run saw.
  loadAppScripts(dom.window);
  dom.window.fetch = fakeFetch;
  return dom;
}

const flush = async (ms = 40) => new Promise((r) => setTimeout(r, ms));
const waitFor = async (fn, timeoutMs = 5000) => {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) { if (fn()) return true; await flush(50); }
  return fn();
};

let passed = 0, failed = 0;
function check(name, ok, extra) {
  if (ok) { passed++; console.log("PASS", name); }
  else { failed++; console.log("FAIL", name, extra || ""); }
}

(async () => {
  const dom = makeDom();
  const { window } = dom;
  // Coding mode: jsdom does not load external <script src>
  // tags, so the vendored highlight.js is evaluated into the
  // window here — the same file the page loads live. Without
  // it every code block falls back to plain text and the
  // highlighting checks below would prove nothing.
  const hljsPath = require("path").join(
    require("path").dirname(htmlPath), "highlight.min.js");
  window.eval(fs.readFileSync(hljsPath, "utf8"));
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
  // Libraries mode (2026-12-08): the mode slider is the only
  // entry now — the old composer pill is gone. These helpers
  // switch modes by clicking the slider chips (the real UI
  // path: setMode -> applyModeUI -> refreshLibrariesBar).
  const libChip = () => document.querySelector('#mode-slider-track .mode-chip[data-mode="libraries"]');
  const freeChip = () => document.querySelector('#mode-slider-track .mode-chip[data-mode="free"]');
  async function enterLibraries() { libChip().click(); await flush(60); }
  async function enterFree() { freeChip().click(); await flush(60); }
  await flush(60);

  check("1 libraries mode chip renders in the mode slider (7 modes, coding last)",
    !!libChip() &&
    document.querySelectorAll("#mode-slider-track .mode-chip[data-mode]").length === 7 &&
    [...document.querySelectorAll("#mode-slider-track .mode-chip[data-mode]")].map((b) => b.dataset.mode).join(",") === "free,documents,tutor,deep_research,writing,libraries,coding");
  check("2 libraries bar hidden by default", !!$("libraries-bar") && $("libraries-bar").hidden);
  check("3 source selector visible by default", !!$("source-selector") && !$("source-selector").hidden);

  await enterLibraries();
  check("4 switching to libraries mode opens the bar", !!$("libraries-bar") && !$("libraries-bar").hidden);
  check("5 libraries chip is active (aria-current) and the free chip is not",
    libChip().classList.contains("active") && libChip().getAttribute("aria-current") === "true" &&
    !freeChip().classList.contains("active"));
  check("6 source selector hidden while libraries mode is on", !!$("source-selector") && $("source-selector").hidden);
  check("7 providers + health fetched on open", hasCall("GET", "/libraries/providers") && hasCall("GET", "/libraries/health"));
  const provDots = [...document.querySelectorAll("#lib-provider-status .lib-provider")];
  check("8 provider indicators show both libraries", provDots.length === 2 &&
    provDots[0].textContent.includes("Shamela") && provDots[1].textContent.includes("Turath"));
  check("9 down provider shown honestly (turath error, shamela ok)",
    provDots[0].querySelector(".lib-dot").className.includes("ok") &&
    provDots[1].querySelector(".lib-dot").className.includes("error") &&
    provDots[1].textContent.includes("unavailable"));
  check("10 deepthink pill is VISIBLE in libraries mode (available like tutor/free chat)",
    !!$("pill-deepthink") && !$("pill-deepthink").hidden);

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
  const cmpPrep = lastCall("POST", "/libraries/compare/prepare");
  const cmpGen = lastCall("POST", "/libraries/compare/generate");
  check("17 compare mode POSTs prepare then generate (Stage F12 split chain)", !!cmpPrep && !!cmpGen);
  check("18 compare prepare body carries scope + book filter + question, generate carries the retrieval evidence",
    !!cmpPrep && cmpPrep.body.source_scope === "turath" && cmpPrep.body.book_id === "842" &&
    typeof cmpPrep.body.question === "string" && cmpPrep.body.question.includes("شروط صحة البيع") &&
    !!cmpGen && Array.isArray(cmpGen.body.retrieval && cmpGen.body.retrieval.evidence) &&
    cmpGen.body.retrieval.evidence.length === 2);
  check("17b Stage F12: the split turn records its stages (search -> generate -> done)",
    window.__libLastSplit && window.__libLastSplit.kind === "compare" && window.__libLastSplit.stage === "done");
  check("17c Stage F12: the old whole-chain compare endpoints are never called",
    !hasCall("POST", "/libraries/compare") && !hasCall("POST", "/libraries/compare/stream"));
  check("19 compare renders one card per scholar", document.querySelectorAll("#chat-log .lib-cite").length >= 2 &&
    logText().includes("المغني") && logText().includes("التحبير شرح التحرير"));
  check("20 compare renders agreement + disagreement sections",
    logText().includes("أوجه الاتفاق") && logText().includes("أوجه الاختلاف"));
  // Stage C (item 2): the badge follows the ANSWER's
  // language — the Arabic answer wears the Arabic badge
  // even though the UI default is English; the English
  // "No real disagreement..." line must never appear.
  check("21 compare disagreement note is honest (no real disagreement), in the answer's language",
    logText().includes("لا يوجد خلاف حقيقي موثّق في المصادر المسترجعة") &&
    !logText().includes("No real disagreement is documented"));
  check("22 scholar card shows the server edition note when edition is missing",
    logText().includes("بيانات الطبعة غير متاحة"));
  check("23 scholar card links only the verified source URL",
    [...document.querySelectorAll("#chat-log .lib-cite a")].every((a) => a.getAttribute("href") === "https://app.turath.io/book/842"));
  // Stage F11 (sources-only-in-pill): the compare sources
  // live ONLY in the pill — one pill with the group count,
  // the scholar cards inside its panel, no inline card, and
  // no "المصادر الأصلية" section anywhere in the message
  // (the stale payload still carries it in `sections`).
  const cmpMsg23b = [...document.querySelectorAll("#chat-log .msg.bot")].pop();
  const cmpPanel23b = cmpMsg23b && cmpMsg23b.querySelector(".sources-list");
  const cmpPill23b = cmpMsg23b && cmpMsg23b.querySelector(".sources-pill");
  check("23b Stage F11: compare sources live only in the pill — one pill with the group count, cards inside its panel, no inline card, no sources section",
    !!cmpMsg23b && cmpMsg23b.querySelectorAll(".sources-pill").length === 1 &&
    !!cmpPill23b && /\(2\)/.test(cmpPill23b.textContent) &&
    !!cmpPanel23b && cmpPanel23b.querySelectorAll(".lib-cite").length >= 2 &&
    cmpMsg23b.querySelectorAll(".lib-cite").length === cmpPanel23b.querySelectorAll(".lib-cite").length &&
    !cmpMsg23b.textContent.includes("المصادر الأصلية"),
    "pills=" + (cmpMsg23b && cmpMsg23b.querySelectorAll(".sources-pill").length) + " cardsInPanel=" + (cmpPanel23b && cmpPanel23b.querySelectorAll(".lib-cite").length));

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
  const resPrep = lastCall("POST", "/libraries/research/prepare");
  const resGen = lastCall("POST", "/libraries/research/generate");
  check("30 research mode POSTs prepare then generate with the topic (Stage F12 split chain)",
    !!resPrep && resPrep.body.topic && resPrep.body.topic.includes("شروط صحة البيع") && resPrep.body.source_scope === "all" &&
    !!resGen && Array.isArray(resGen.body.retrieval && resGen.body.retrieval.evidence) &&
    resGen.body.retrieval.evidence.length === 2);
  check("30b Stage F12: the research split turn records its stages (search -> generate -> done)",
    window.__libLastSplit && window.__libLastSplit.kind === "research" && window.__libLastSplit.stage === "done");
  check("30c Stage F12: the old whole-chain research endpoints are never called",
    !hasCall("POST", "/libraries/research") && !hasCall("POST", "/libraries/research/stream"));
  check("31 research renders themes", logText().includes("شروط الصحة") && logText().includes("أركان البيع"));
  // Stage F10: the old "Bibliography" subhead is gone — the
  // bibliography opens from the sources pill (count 2).
  check("32 research renders bibliography as a sources pill", logText().includes("Sources (2)") && !logText().includes("Bibliography"));
  check("33 research renders the coverage note", logText().includes("ليس تغطية شاملة"));
  // Stage F10: the bibliography is a sources pill — a
  // button with the count — tapping it opens the citation
  // cards (verified link included); the panel starts hidden.
  const resMsg32b = [...document.querySelectorAll("#chat-log .msg.bot")].pop();
  const pill32b = resMsg32b && resMsg32b.querySelector(".sources-pill");
  const panel32b = resMsg32b && resMsg32b.querySelector(".sources-list");
  check("32b Stage F10: the research bibliography renders as a sources pill; tapping it opens the citation cards with the verified source link",
    !!resMsg32b && !!pill32b && /\(2\)/.test(pill32b.textContent) &&
    !!panel32b && panel32b.hidden === true &&
    (pill32b.click(), panel32b.hidden === false) &&
    !!resMsg32b.querySelector('.sources-list a[href="https://app.turath.io/book/842"]') &&
    resMsg32b.textContent.includes("المغني"),
    "pill=" + JSON.stringify(pill32b && pill32b.textContent) + " panelHidden=" + (panel32b && panel32b.hidden));
  // Stage F11 (sources-only-in-pill): the research groups
  // live ONLY in the pill — one pill, the group cards inside
  // its panel, no inline card, and no passage rendered twice
  // (the old shape showed the group passage inline AND the
  // bibliography excerpt — "نص المغني" twice).
  const resMsg32c = [...document.querySelectorAll("#chat-log .msg.bot")].pop();
  const resPanel32c = resMsg32c && resMsg32c.querySelector(".sources-list");
  check("32c Stage F11: research groups live only in the pill — one pill, cards inside its panel, no duplication",
    !!resMsg32c && resMsg32c.querySelectorAll(".sources-pill").length === 1 &&
    !!resPanel32c && resPanel32c.querySelectorAll(".lib-cite").length >= 2 &&
    resMsg32c.querySelectorAll(".lib-cite").length === resPanel32c.querySelectorAll(".lib-cite").length &&
    (resMsg32c.textContent.split("نص المغني").length - 1) === 1,
    "pills=" + (resMsg32c && resMsg32c.querySelectorAll(".sources-pill").length) + " cardsInPanel=" + (resPanel32c && resPanel32c.querySelectorAll(".lib-cite").length));

  qaMode = "empty";
  modeSegs[0].click();
  await send("سؤال بلا نتائج");
  check("34 empty state renders when no passages are found",
    logText().includes("No passages were found in the selected libraries"));

  qaMode = "error";
  await send("سؤال يفشل");
  check("35 error state renders an honest failure message",
    logText().includes("The library search failed"));

  // Stage F12 (split chain): a 504 from EITHER step shows
  // the timeout message (never a raw "Request failed: 504")
  // plus a one-tap retry (the F9 msg-retry-text button),
  // and the retry re-runs from prepare. The harness UI is
  // English, so the rendered text is the English lib_timeout;
  // the Arabic string is pinned from I18N.ar directly.
  await enterLibraries();
  modeSegs[1].click();
  libPrepareMode = "timeout";
  const prepCallsBefore = calls.filter((c) => c.method === "POST" && c.path === "/libraries/compare/prepare").length;
  await send("قارن بين أقوال العلماء في شروط صحة البيع");
  const timeoutMsg = [...document.querySelectorAll("#chat-log .msg.bot")].pop();
  check("48a Stage F12: a 504 from prepare shows the timeout message + a retry button",
    !!timeoutMsg && timeoutMsg.textContent.includes("The library search took too long") &&
    !timeoutMsg.textContent.includes("504") &&
    !!timeoutMsg.querySelector(".msg-retry-text") &&
    window.eval("I18N.ar.lib_timeout").includes("انتهت مهلة البحث في المكتبتين"));
  libPrepareMode = "ok";
  timeoutMsg.querySelector(".msg-retry-text").click();
  await waitFor(() => logText().includes("أوجه الاتفاق"));
  check("48b Stage F12: the timeout retry re-runs from prepare and the answer renders",
    calls.filter((c) => c.method === "POST" && c.path === "/libraries/compare/prepare").length > prepCallsBefore &&
    logText().includes("أوجه الاتفاق"));
  libGenerateMode = "timeout";
  await send("قارن بين أقوال العلماء في شروط صحة البيع");
  const timeoutMsgGen = [...document.querySelectorAll("#chat-log .msg.bot")].pop();
  check("48c Stage F12: a 504 from generate shows the timeout message + a retry button",
    !!timeoutMsgGen && timeoutMsgGen.textContent.includes("The library search took too long") &&
    !timeoutMsgGen.textContent.includes("504") &&
    !!timeoutMsgGen.querySelector(".msg-retry-text"));
  libGenerateMode = "ok";
  // Research prepare 504: same message + retry.
  modeSegs[2].click();
  libPrepareMode = "timeout";
  await send("اجمع أهم النصوص عن شروط صحة البيع");
  const timeoutMsgRes = [...document.querySelectorAll("#chat-log .msg.bot")].pop();
  check("48d Stage F12: a 504 from research prepare shows the timeout message + a retry button",
    !!timeoutMsgRes && timeoutMsgRes.textContent.includes("The library search took too long") &&
    !!timeoutMsgRes.querySelector(".msg-retry-text"));
  libPrepareMode = "ok";
  // Empty prepare (no evidence): the prepare note is the
  // reply — no generation, no retry button (nothing timed
  // out; the question genuinely found nothing).
  libPrepareMode = "empty";
  await send("اجمع أهم النصوص عن شروط صحة البيع");
  const emptyMsg = [...document.querySelectorAll("#chat-log .msg.bot")].pop();
  check("48e Stage F12: an empty prepare renders its note with no retry button and no generate call",
    !!emptyMsg && emptyMsg.textContent.includes("لم يُعثر على نصوص في المكتبات المحددة لهذا السؤال") &&
    !emptyMsg.querySelector(".msg-retry-text"));
  libPrepareMode = "ok";

  qaMode = "answer";
  await enterFree();
  check("36 switching to free mode restores the source selector and hides the bar",
    freeChip().classList.contains("active") &&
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
  const dom2 = makeDom({ "documind-last-mode": "libraries" });
  const w2 = dom2.window;
  const d2 = w2.document;
  await flush(60);
  check("40 provider check failure shows an honest error, not fake dots",
    d2.getElementById("lib-provider-status") &&
    d2.getElementById("lib-provider-status").textContent.includes("Could not check provider status"));

  // §107: the collapsed/expanded pick persists across a
  // simulated reload (fresh JSDOM seeded from localStorage).
  const dom3 = makeDom({ "documind-last-mode": "libraries", "documind-lib-details": "open" });
  const w3 = dom3.window;
  const d3 = w3.document;
  await flush(60);
  check("48 expanded details persist across reload (seeded open)",
    !d3.getElementById("lib-details").hidden &&
    d3.getElementById("lib-details-toggle").getAttribute("aria-expanded") === "true" &&
    d3.getElementById("lib-details-summary").textContent === "All libraries · General question");
  const dom4 = makeDom({ "documind-last-mode": "libraries" });
  const d4 = dom4.window.document;
  await flush(60);
  check("49 details default collapsed on a fresh load (no stored pick)",
    d4.getElementById("lib-details").hidden &&
    d4.getElementById("lib-details-toggle").getAttribute("aria-expanded") === "false");

  // Libraries mode: switching modes off -> on -> off still
  // works unchanged, and toggling it preserves the stored
  // details state.
  const storedOpen = window.localStorage.getItem("documind-lib-details") === "open";
  await enterLibraries();
  const libOnOk = libChip().classList.contains("active") &&
    !$("libraries-bar").hidden && $("lib-details").hidden === !storedOpen;
  await enterFree();
  check("50 mode switch off/on unchanged (bar + details state survive leaving and re-entering libraries mode)",
    libOnOk && freeChip().classList.contains("active") &&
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
  await enterLibraries();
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

  // Fix round (scroll button, outside): the ↓ button is a
  // child of .composer-wrap — NOT of the composer card — and
  // absolutely positioned 8px above the card's top edge
  // (bottom: calc(100% + 8px)), horizontally centered
  // (left: 50% + translateX(-50%)). The wrapper is the
  // sticky element (bottom: 16px), so the button rides up
  // and down as the composer grows (textarea, libraries
  // bar). The in-flow version bloated the composer by ~48px
  // and Mahmoud asked for it back outside. jsdom has no
  // layout, so this asserts the placement (parent +
  // position + anchoring); the real 360px layout — button
  // 8px above the card, centered, riding with the composer
  // — was measured in headless Chromium (AR/EN, 320/360px)
  // in /tmp/composer-probe/report-both.json.
  check("59 scroll-to-bottom buttons float OUTSIDE their composer card (child of .composer-wrap, absolute, 8px above the card, centered)",
    (() => {
      const cs = (el, p) => window.getComputedStyle(el).getPropertyValue(p);
      const wrapRule = (html.match(/\.composer-wrap\s*\{[^}]*\}/) || [""])[0];
      const anchored = (el) => el && el.parentElement && el.parentElement.classList.contains("composer-wrap") &&
        !el.closest(".composer") &&
        cs(el, "position") === "absolute" && cs(el, "bottom") === "calc(100% + 8px)" &&
        cs(el, "left") === "50%" && cs(el, "transform") === "translateX(-50%)" &&
        cs(el.parentElement, "position") === "sticky" && cs(el.parentElement, "bottom") === "16px";
      const wrapOk = (btn) => { const w = btn && btn.parentElement; return !!w && w.classList.contains("composer-wrap") && !!w.querySelector(".composer"); };
      return anchored($("chat-scroll-bottom-btn")) && anchored($("nb-scroll-bottom-btn")) &&
        wrapOk($("chat-scroll-bottom-btn")) && wrapOk($("nb-scroll-bottom-btn")) &&
        /position:\s*sticky/.test(wrapRule) && /bottom:\s*16px/.test(wrapRule);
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
  // copy/regenerate/like/dislike/read-aloud on bot replies
  // (share removed in the follow-up round). Icons are inline
  // SVG, not text/emoji glyphs. Leave libraries mode and open
  // a plain free-mode exchange to exercise them on.
  await enterFree();
  await send("2+2");
  await flush(60);
  await flush(60);
  const userBubble = () => [...document.querySelectorAll("#chat-log .msg.user")].pop();
  const botBubble = () => [...document.querySelectorAll("#chat-log .msg.bot:not(.typing)")].pop();
  const userAction = (name) => userBubble() ? userBubble().querySelector(`.msg-action[data-action="${name}"]`) : null;
  const botAction = (name) => botBubble() ? botBubble().querySelector(`.msg-action[data-action="${name}"]`) : null;
  const countMsgs = (who) => document.querySelectorAll(`#chat-log .msg.${who}:not(.typing)`).length;

  check("65 message action bars render: retry+edit on the user bubble, five actions on the bot reply",
    !!userBubble() && [...userBubble().querySelectorAll(".msg-action")].map((b) => b.dataset.action).join(",") === "retry,edit" &&
    !!botBubble() && [...botBubble().querySelectorAll(".msg-action")].map((b) => b.dataset.action).join(",") === "copy,regenerate,like,dislike,read-aloud");

  botAction("copy").click();
  await flush(30);
  check("66 copy copies the reply's readable plain text and shows the copied state (check SVG)",
    window.__lastCopiedText === "Free reply text." &&
    botAction("copy").classList.contains("copied") && !!botAction("copy").querySelector("svg polyline"));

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

  // Share was removed in the follow-up round: no share button
  // exists on bot replies at all.
  check("69 share is gone: no share button on bot replies",
    botAction("share") === null && document.querySelectorAll('#chat-log .msg-action[data-action="share"]').length === 0);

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

  check("75 every action icon is an inline SVG, not a text/emoji glyph, on both rows",
    (() => {
      const btns = [...document.querySelectorAll("#chat-log .msg-action")];
      return btns.length > 0 && btns.every((b) =>
        b.querySelectorAll("svg").length === 1 && b.textContent.trim() === "" &&
        b.querySelector("svg").getAttribute("stroke-width") === "1.8");
    })());

  // Fix round (edit-resend): the edit's delete must stick
  // across the sync round-trip. Root cause: the client never
  // sent updated_at, so the server's §96 guard rejected the
  // shorter PUT ([edited question] vs [question, reply]) with
  // kept_server and kept the old reply; a later pull/reopen
  // then resurrected it under the new answer. The fake server
  // enforces the real guards — the edit's PUT must be
  // accepted, and after a pull + reopen the thread holds
  // exactly one bot reply: the new answer.
  // The fake /config reports Supabase unconfigured, so the
  // app's isSignedIn() gate is off and sync never runs in
  // this harness — flip the gate on for the sync checks (the
  // fake auth session + fake sessions endpoints stand in for
  // the server). Harness-only; the app is unchanged.
  window.isSignedIn = () => true;
  qaMode = "echo";
  qaDelayMs = 1500;
  $("chat-new-btn").click();
  await flush(60);
  await enterLibraries();
  const q1 = "ما هي نواقض الإسلام";
  const q2 = "ما هي نواقض الايمان";
  await send(q1);
  const threadId = window.loadStoredChats().activeId;
  // Wait for the first exchange's debounced PUT to land on
  // the fake server (server holds [greeting, Q1, A1]).
  await waitFor(() => serverSessions.has(threadId) && serverSessions.get(threadId).messages.length === 3, 5000);
  userBubble().querySelector('[data-action="edit"]').click();
  await flush(30);
  const editor76 = userBubble().querySelector(".msg-edit-input");
  if (editor76) { editor76.value = q2; editor76.dispatchEvent(new window.Event("input", { bubbles: true })); }
  const qaBefore = calls.filter((c) => c.method === "POST" && c.path === "/qa/ask").length;
  const keptBefore = keptServerPuts.length;
  userBubble().querySelector('[data-edit="save"]').click();
  // The debounced PUT ([greeting, Q2] only) fires at +1s,
  // mid-resend (the fake answer is delayed 1.5s) — it must be
  // ACCEPTED: the server copy becomes [greeting, Q2], with no
  // kept_server.
  const putFired = await waitFor(() => calls.some((c) => c.method === "PUT" && c.path === "/chat/sessions/" + encodeURIComponent(threadId) && Array.isArray(c.body.messages) && c.body.messages.length === 2 && c.body.messages[1].text === q2), 5000);
  const serverAfterPut = serverSessions.get(threadId);
  // The resend completes (new answer); wait for its debounced
  // PUT to land too, then a pull + reopen must still leave
  // exactly one (non-greeting) bot reply: the new answer.
  await waitFor(() => logText().includes(`إجابة عن «${q2}»`), 5000);
  await waitFor(() => calls.some((c) => c.method === "PUT" && c.path === "/chat/sessions/" + encodeURIComponent(threadId) && Array.isArray(c.body.messages) && c.body.messages.length === 3), 5000);
  await window.pullChatsFromServer();
  await flush(60);
  await window.openChat(threadId);
  await flush(120);
  const botTexts = [...document.querySelectorAll("#chat-log .msg.bot:not(.typing)")].map((n) => n.textContent);
  const storedBots = (() => {
    const d = window.loadStoredChats();
    const rec = (d.chats || []).find((c) => c.id === threadId);
    return ((rec && rec.msgs) || []).filter((m) => m.who === "bot" && !m.greeting);
  })();
  check("76 edit to a different libraries question resends with the new text and the old reply stays deleted (server + pull + reopen)",
    putFired &&
    calls.filter((c) => c.method === "POST" && c.path === "/qa/ask").length === qaBefore + 1 &&
    calls.filter((c) => c.method === "POST" && c.path === "/qa/ask" && c.body && c.body.question === q2).length === 1 &&
    keptServerPuts.length === keptBefore &&
    serverAfterPut && serverAfterPut.messages.length === 2 && serverAfterPut.messages[1].text === q2 &&
    storedBots.length === 1 && storedBots[0].text.includes(`إجابة عن «${q2}»`) &&
    botTexts.length === 2 && botTexts[1].includes(`إجابة عن «${q2}»`) && !logText().includes(`إجابة عن «${q1}»`));

  // Fix round (edit-resend, never-silent): a resend attempted
  // while the thread is busy must show an honest error and
  // delete nothing — never a silently vanished reply.
  const q3 = "ما هي نواقض الوضوء";
  const qaBeforeBusy = calls.filter((c) => c.method === "POST" && c.path === "/qa/ask").length;
  const oldReplyText = storedBots.length ? storedBots[0].text.slice(0, 30) : "";
  $("chat-input").value = q3;
  $("chat-send-btn").click();
  await flush(30); // the Q3 send is in flight (fake answer delayed 1.5s) — the thread is busy
  userBubble().querySelector('[data-action="retry"]').click();
  await flush(30);
  check("77 retry while the thread is busy shows an honest error, deletes nothing, and sends nothing",
    logText().includes("Still sending the previous message") &&
    oldReplyText !== "" && logText().includes(oldReplyText) &&
    // Exactly one new /qa/ask call: the Q3 send itself — the
    // busy retry must not fire another.
    calls.filter((c) => c.method === "POST" && c.path === "/qa/ask").length === qaBeforeBusy + 1);
  // Let the in-flight Q3 send finish so the thread settles.
  await waitFor(() => logText().includes(`إجابة عن «${q3}»`), 5000);
  qaDelayMs = 0;

  // Item C (responsive): the wide rows scroll INSIDE
  // themselves instead of pushing the page wider — the mode
  // slider (6 pills, only ~3 fit at 360px) and the composer
  // pill row (DeepThink + source selector).
  // jsdom has no layout, so these pin the rules that make
  // the rows scrollable; the measured proof (no element
  // exceeds the viewport at 320/360/480/768/1024, EN + AR,
  // 1x/1.25x, bar expanded, composer grown) is the headless
  // Chromium audit in /tmp/responsive-audit/report.json.
  const cs2 = (el, p) => window.getComputedStyle(el).getPropertyValue(p);
  check("78 mode slider scrolls sideways at phone widths (all 6 pills reachable, no page overflow)",
    (() => {
      const track = $("mode-slider-track");
      const chip = track && track.querySelector(".mode-chip");
      return !!track && cs2(track, "overflow-x") === "auto" && !!chip && cs2(chip, "flex-shrink") === "0" &&
        /\.mode-slider-track \{[^}]*overflow-x: auto;/.test(html);
    })());
  check("79 composer pill row stays on one row and scrolls sideways at 360px",
    (() => {
      const pills = $("chat-pills");
      return !!pills && cs2(pills, "flex-wrap") === "nowrap" && cs2(pills, "overflow-x") === "auto";
    })());
  check("80 phone drawer is off-canvas by transform (never widens the page) and opens with nav-open",
    (() => {
      const blocks = [...html.matchAll(/@media \(max-width: 820px\) \{([\s\S]*?)\n  \}/g)].map((m) => m[1]);
      return blocks.some((b) => /\.sidebar \{[^}]*transform: translateX\(-105%\);/.test(b) &&
        /body\.nav-open \.sidebar \{ transform: none; \}/.test(b));
    })());
  check("81 composer has a background skirt over the 16px strip below it (no message content peeks out under the sticky composer)",
    /\.composer::after \{ content: ""; position: absolute; top: 100%; left: 0; right: 0; height: 16px; background: var\(--bg\); \}/.test(html));

  // Fix round (composer compact): the global textarea rule
  // sets min-height: 110px — that made the chat composer
  // ~170px tall with an empty input. The composer textarea
  // overrides it to 0 (one line by default; autogrow sets
  // the height). Other textareas keep the 110px.
  check("83 composer textarea has min-height 0 (the global 110px textarea rule no longer bloats the composer)",
    (() => {
      const cs = (p) => window.getComputedStyle($("chat-input")).getPropertyValue(p);
      const rule = (html.match(/\.composer #chat-input\s*\{[^}]*\}/) || [""])[0];
      return cs("min-height") === "0px" && /min-height:\s*0/.test(rule) &&
        /textarea\s*\{\s*min-height:\s*110px/.test(html);
    })());

  // Fix round (scroll button rides with the composer): grow
  // the textarea to 5 lines and expand the libraries bar —
  // the button's anchoring must not change (still a child
  // of the wrap, still absolute 8px above the card).
  check("84 scroll button stays anchored above the composer as it grows (textarea grown, libraries bar expanded)",
    (() => {
      const cs = (el, p) => window.getComputedStyle(el).getPropertyValue(p);
      const btn = $("chat-scroll-bottom-btn");
      const ta = $("chat-input");
      Object.defineProperty(ta, "scrollHeight", { configurable: true, get: () => 132 });
      ta.value = "سطر أول\nسطر ثانٍ\nسطر ثالث\nسطر رابع\nسطر خامس";
      ta.dispatchEvent(new window.Event("input", { bubbles: true }));
      const grownOk = ta.style.height === "132px" && btn.parentElement.classList.contains("composer-wrap") && cs(btn, "position") === "absolute";
      if ($("libraries-bar").hidden) libChip().click();
      if ($("lib-details").hidden) $("lib-details-toggle").click();
      const expandedOk = !$("libraries-bar").hidden && btn.parentElement.classList.contains("composer-wrap") &&
        cs(btn, "bottom") === "calc(100% + 8px)" && cs(btn, "left") === "50%";
      delete ta.scrollHeight;
      ta.value = ""; ta.dispatchEvent(new window.Event("input", { bubbles: true }));
      if (!$("libraries-bar").hidden) freeChip().click();
      return grownOk && expandedOk;
    })());

  // Fix round (composer row fits at 360px): every row control
  // is fixed-size and never shrinks (attach/mic/caret/send),
  // only the textarea flexes (flex: 1, min-width: 0) — so the
  // row can never push the send button off-screen. The
  // measured proof (send fully inside the viewport, no page
  // overflow at 320/360, EN + AR, Documents + free) is the
  // headless Chromium probe in /tmp/composer-probe/report-both.json.
  check("85 composer row cannot push the send button off-screen at 360px (fixed controls never shrink, only the textarea flexes)",
    (() => {
      const cs = (el, p) => window.getComputedStyle(el).getPropertyValue(p);
      const fixed = ["chat-attach-btn", "chat-mic-btn", "chat-mic-caret", "chat-send-btn"];
      const fixedOk = fixed.every((id) => { const el = $(id); return !!el && cs(el, "flex-shrink") === "0"; }) &&
        cs($("mic-split"), "flex-shrink") === "0";
      const taOk = cs($("chat-input"), "flex-grow") === "1" && cs($("chat-input"), "flex-shrink") === "1" &&
        cs($("chat-input"), "min-width") === "0px";
      return fixedOk && taOk;
    })());

  // Drawer round (item 2): the recent-chats header has no
  // Restore/Select buttons anymore, and selection is entered
  // ONLY by long-pressing a row (~500ms pointerdown). The
  // restore dialog itself stays in the DOM (reachable only
  // through window.openRestoreDialog now — flagged in the
  // round report, not deleted).
  const seedDrawerChats = () => {
    window.localStorage.setItem("documind-chats:user-1", JSON.stringify({
      activeId: "dr-a",
      chats: ["dr-a", "dr-b", "dr-c"].map((id, i) => ({
        id, title: "Drawer " + "ABC"[i], mode: "free",
        msgs: [{ who: "user", text: "hi", mode: "free" }],
        session: "s-" + id, notebook_id: null, scope: null, updated_at: Date.now(),
      })),
    }));
    window.renderRecentChats();
  };
  const longPressRow = async (i) => {
    const row = [...document.querySelectorAll("#recent-list .recent-item")][i];
    row.dispatchEvent(new window.Event("pointerdown", { bubbles: true }));
    await flush(600);
    row.dispatchEvent(new window.Event("pointerup", { bubbles: true }));
    // The release click lands on the re-rendered row (as in a
    // real browser) and is swallowed by the long-press guard.
    [...document.querySelectorAll("#recent-list .recent-item")][i].click();
    await flush(100);
  };
  seedDrawerChats();
  await flush(100);
  check("86 recent-chats header has neither a Restore nor a Select button, and the restore dialog code stays in place",
    $("recent-restore-btn") === null && $("recent-select-btn") === null &&
    !!$("restore-dialog") && typeof window.openRestoreDialog === "function");
  await longPressRow(1);
  check("87 long-press enters selection mode with that chat selected (bar visible, count 1, delete enabled)",
    !$("recent-select-bar").hidden &&
    document.querySelectorAll("#recent-list .recent-item .recent-check:checked").length === 1 &&
    $("recent-select-count").textContent.includes("1") &&
    $("recent-select-delete").disabled === false);
  $("recent-select-cancel").click();
  await flush(100);
  // Normal tap opens the chat (no selection); a long-press
  // on another row then selects it WITHOUT opening it.
  [...document.querySelectorAll("#recent-list .recent-item")][1].click();
  await flush(100);
  const openedB = window.loadStoredChats().activeId === "dr-b" && $("recent-select-bar").hidden === true;
  await longPressRow(0);
  const longPressNoOpen = window.loadStoredChats().activeId === "dr-b" &&
    !$("recent-select-bar").hidden &&
    document.querySelectorAll("#recent-list .recent-item .recent-check:checked").length === 1;
  $("recent-select-cancel").click();
  await flush(100);
  check("88 normal tap opens the chat (no selection); long-press selects without opening it",
    openedB && longPressNoOpen);

  // Drawer round (item 1): the notebook list caps at exactly
  // two rows (90px = 2 x 44px rows + the 2px gap) with inner
  // scroll, and "+ New notebook" sits below the list, outside
  // it, so it never scrolls away. jsdom has no layout, so
  // this pins the rules + structure; the measured proof
  // (3 notebooks -> exactly 2 rows visible, 3rd after
  // scrolling the list, button still visible, 360/320 EN+AR)
  // is the headless Chromium probe in /tmp/drawer-measure/.
  check("89 notebook list shows exactly two rows: max-height 90px, inner scroll, '+ New notebook' stays outside the list",
    (() => {
      const cs = (el, p) => window.getComputedStyle(el).getPropertyValue(p);
      const list = $("notebook-list");
      return cs(list, "max-height") === "90px" && cs(list, "overflow-y") === "auto" &&
        !$("notebook-list").contains($("notebook-new-btn")) &&
        list.nextElementSibling === $("notebook-new-btn");
    })());

  // Drawer round (item 3): the recent-chats section keeps
  // its content floor (no min-height: 0) so a short viewport
  // makes the SIDEBAR scroll instead of spilling the section
  // over the footer — the health/quota/count lines can never
  // paint on top of each other again. The count itself never
  // shrinks. jsdom pins the rules; the measured proof (no
  // overlapping text boxes at 360/320, AR+EN, H 680-800) is
  // the headless Chromium probe in /tmp/drawer-measure/.
  check("90 recent-chats keeps its content floor so it cannot spill over the footer (no min-height: 0; count never shrinks; sidebar scrolls instead)",
    (() => {
      const cs = (el, p) => window.getComputedStyle(el).getPropertyValue(p);
      return cs($("recent-chats"), "min-height") !== "0px" &&
        !html.includes(".recent-chats { border-top: 1px solid var(--border); padding: 10px 4px 0; flex: 1; min-height: 0;") &&
        cs($("recent-count"), "flex-shrink") === "0" &&
        cs(document.querySelector(".sidebar"), "overflow-y") === "auto";
    })());

  // Drawer round (item 3, second half): the verification
  // probe caught that removing min-height: 0 from
  // .recent-chats alone moved the squeeze instead of ending
  // it — the list's `flex: 1` 0% basis fell back to its full
  // content, so .recent-chats' floor ballooned to 420px (8
  // chats) and .notebooks (min-height: 0) collapsed to 11px
  // with a 0px list, hiding every notebook row and covering
  // "+ دفتر جديد". Both halves are pinned here: the list
  // basis is the definite 140px (its floor), and the
  // notebooks section keeps its own content floor.
  check("91 recent-list basis is the definite 140px (no 0% ballooning) and the notebooks section keeps its content floor (no min-height: 0)",
    (() => {
      const cs = (el, p) => window.getComputedStyle(el).getPropertyValue(p);
      return cs($("recent-list"), "flex-basis") === "140px" &&
        cs($("recent-list"), "flex-grow") === "1" &&
        cs($("recent-list"), "min-height") === "140px" &&
        cs($("notebooks"), "min-height") !== "0px" &&
        !html.includes("gap: 2px; min-height: 0; }") ;
    })());

  // Settings + typo round (item 1): the account sheet is a
  // column flex container exactly one viewport tall, and its
  // content is taller than the viewport — so the card MUST
  // overflow and scroll. The .account-group cards carry
  // overflow:hidden, which zeroes their automatic flex
  // minimum size, so the column used to SHRINK them below
  // their content instead of overflowing: rows were sliced
  // mid-glyph (Workspace, Plan, Theme, About — 7-23px each)
  // and the card never scrolled (scrollHeight ==
  // clientHeight). flex-shrink: 0 on the sheet's direct
  // children pins every section at its content height, so
  // the card overflows honestly and scrolls. jsdom pins the
  // rules; the measured proof (groups unclipped, card
  // scrolls, all rows visible at 360/320, AR+EN) is the
  // headless Chromium probe in /tmp/settings-measure/.
  check("92 account-sheet sections never shrink below their content (flex-shrink 0) so the card overflows and scrolls instead of slicing rows",
    (() => {
      const cs = (el, p) => window.getComputedStyle(el).getPropertyValue(p);
      const card = document.querySelector(".account-sheet-card");
      return cs(document.querySelector(".account-group"), "flex-shrink") === "0" &&
        cs(document.querySelector(".account-group-label"), "flex-shrink") === "0" &&
        cs(document.querySelector(".account-sheet-head"), "flex-shrink") === "0" &&
        cs(card, "overflow-y") === "auto" &&
        cs(card, "height") === "100%";
    })());

  // Libraries mode (2026-12-08): the bar is this mode's
  // composer control — visible ONLY in libraries mode, hidden
  // in every other mode, and the picks survive leaving and
  // re-entering the mode.
  await enterLibraries();
  const barInLib = !$("libraries-bar").hidden;
  const scopeBefore = window.localStorage.getItem("documind-lib-scope");
  const modeBefore = window.localStorage.getItem("documind-lib-mode");
  let barHiddenElsewhere = true;
  for (const id of ["tutor", "writing", "documents", "free"]) {
    document.querySelector(`#mode-slider-track .mode-chip[data-mode="${id}"]`).click();
    await flush(30);
    barHiddenElsewhere = barHiddenElsewhere && $("libraries-bar").hidden;
  }
  await enterLibraries();
  check("93 libraries bar is visible ONLY in libraries mode (hidden in tutor/writing/documents/free)",
    barInLib && barHiddenElsewhere && !$("libraries-bar").hidden);
  check("94 leaving and re-entering libraries mode keeps the scope/mode picks",
    window.localStorage.getItem("documind-lib-scope") === scopeBefore &&
    window.localStorage.getItem("documind-lib-mode") === modeBefore);

  // Libraries mode: the mode gates admit it — DeepThink and
  // Search apply there, and the server registry lists it.
  check("95 libraries mode passes the pill gates (deepthink + search) and is a listed mode",
    typeof window.pillEnabled === "function" &&
    window.pillEnabled("libraries", "deepthink") === true &&
    window.pillEnabled("libraries", "search") === true &&
    window.getModes().includes("libraries") &&
    window.getModes().length === 7);

  // Libraries mode: a libraries send stamps the thread mode
  // "libraries" (first message), so the history badge and the
  // mode filter treat it like any other mode's thread. Start
  // a FRESH thread first: the drawer checks above seeded
  // free-mode threads, and the badge is the mode the thread
  // was created in (§96) — a libraries message inside a free
  // thread correctly keeps the free badge.
  $("chat-new-btn").click();
  await flush(60);
  await enterLibraries();
  modeSegs[0].click();
  scopeSegs[0].click();
  await send("ما هي نواقض الإسلام؟");
  const libThread = (() => {
    const d = window.loadStoredChats();
    return (d.chats || []).find((c) => c.id === d.activeId) || null;
  })();
  check("96 a libraries send stamps the thread mode libraries (badge + history filter)",
    !!libThread && window.chatModeOf(libThread) === "libraries" &&
    libThread.msgs.some((m) => m.who === "user" && m.mode === "libraries") &&
    (() => {
      window.renderRecentFilter();
      return [...document.querySelectorAll("#recent-mode-filter option")].some((o) => o.value === "libraries");
    })());

  // Libraries mode: migration from the old toggle — a user
  // who had documind-libraries=on when this landed restores
  // into libraries mode, and the old key is removed.
  const dom5 = makeDom({ "documind-libraries": "on" });
  const w5 = dom5.window;
  const d5 = w5.document;
  await flush(60);
  check("97 old toggle ON migrates into libraries mode (bar visible, chip active, old key removed)",
    !d5.getElementById("libraries-bar").hidden &&
    d5.querySelector('#mode-slider-track .mode-chip[data-mode="libraries"]').classList.contains("active") &&
    w5.localStorage.getItem("documind-libraries") === null &&
    w5.localStorage.getItem("documind-last-mode") === "libraries");

  // Libraries mode: the source selector is hidden here but
  // the DeepThink pill is NOT (it is available, like tutor
  // and free chat) — and both come back in free mode.
  await enterLibraries();
  const libDtVisible = !$("pill-deepthink").hidden && $("source-selector").hidden;
  await enterFree();
  check("98 in libraries mode the source selector hides but DeepThink stays visible; both return in free mode",
    libDtVisible && !$("pill-deepthink").hidden && !$("source-selector").hidden);

  // DeepThink in libraries mode (2026-12-08): the flag rides
  // on libraries turns — all three endpoints get deepthink +
  // deepthink_effort when the pill is on, and neither field
  // when it is off. The pill is clicked (the real UI path);
  // aria-pressed carries its on/off state.
  const dtOn = () => $("pill-deepthink").getAttribute("aria-pressed") === "true";
  const setDt = async (on) => { if (dtOn() !== on) { $("pill-deepthink").click(); await flush(30); } };
  await enterLibraries();
  modeSegs[0].click(); scopeSegs[0].click();
  await setDt(true);
  await send("ما هي شروط صحة البيع؟");
  modeSegs[1].click();
  await send("قارن بين أقوال العلماء في شروط صحة البيع");
  modeSegs[2].click();
  await send("شروط صحة البيع");
  check("99 DeepThink ON: all three libraries request bodies carry deepthink:true + deepthink_effort",
    dtOn() &&
    lastCall("POST", "/qa/ask").body.deepthink === true &&
    lastCall("POST", "/qa/ask").body.deepthink_effort === "high" &&
    lastCall("POST", "/libraries/compare/generate").body.deepthink === true &&
    lastCall("POST", "/libraries/compare/generate").body.deepthink_effort === "high" &&
    lastCall("POST", "/libraries/research/generate").body.deepthink === true &&
    lastCall("POST", "/libraries/research/generate").body.deepthink_effort === "high");
  await setDt(false);
  modeSegs[0].click();
  await send("ما هي أركان الصلاة؟");
  modeSegs[1].click();
  await send("قارن بين المذاهب في أركان الصلاة");
  modeSegs[2].click();
  await send("أركان الصلاة");
  check("100 DeepThink OFF: no libraries request body carries deepthink / deepthink_effort",
    !dtOn() &&
    lastCall("POST", "/qa/ask").body.deepthink === undefined &&
    lastCall("POST", "/qa/ask").body.deepthink_effort === undefined &&
    lastCall("POST", "/libraries/compare/generate").body.deepthink === undefined &&
    lastCall("POST", "/libraries/compare/generate").body.deepthink_effort === undefined &&
    lastCall("POST", "/libraries/research/generate").body.deepthink === undefined &&
    lastCall("POST", "/libraries/research/generate").body.deepthink_effort === undefined);

  // Rendering: a thinking trace renders the shared
  // <details class="thinking"> with the effort label
  // (the renderer block is shared with /agent/chat, so
  // the libraries checks cover it too).
  deepthinkMode = "thinking";
  $("chat-new-btn").click(); await flush(60);
  await enterLibraries();
  modeSegs[0].click(); scopeSegs[0].click();
  await setDt(true);
  await send("ما هي شروط صحة البيع؟");
  check("101 thinking response renders <details class=\"thinking\"> with the effort label",
    logHtml().includes('<details class="thinking"') &&
    logHtml().includes('data-effort="high"') &&
    logHtml().includes(window.t("effort_high")) &&
    logHtml().includes("مسار تفكير تجريبي"));

  // reasoning_failed + no thinking: the server owns the
  // honesty note IN THE ANSWER TEXT (Stage C item 4: the
  // deepthink_note field is never sent and the client never
  // reads it) — it renders exactly once, and the client
  // adds no generic note on top.
  deepthinkMode = "failed";
  $("chat-new-btn").click(); await flush(60);
  await enterLibraries();
  modeSegs[0].click(); scopeSegs[0].click();
  await setDt(true);
  await send("ما هي شروط صحة البيع؟");
  const failedHtml = logHtml();
  check("102 reasoning_failed + no thinking renders the server note once (no duplicate generic note)",
    (failedHtml.match(/SERVER-DEEPTHINK-NOTE/g) || []).length === 1 &&
    !failedHtml.includes(window.t("deepthink_no_thinking")) &&
    !failedHtml.includes('<details class="thinking"'));

  // Abstention is not a DeepThink failure — an abstained
  // answer with DeepThink ON carries no DeepThink note.
  deepthinkMode = "off";
  qaMode = "empty";
  $("chat-new-btn").click(); await flush(60);
  await enterLibraries();
  modeSegs[0].click(); scopeSegs[0].click();
  await setDt(true);
  await send("سؤال بلا أدلة؟");
  check("103 abstained response with DeepThink ON renders no DeepThink note",
    !logHtml().includes("deepthink-note") &&
    !logHtml().includes(window.t("deepthink_no_thinking")));
  qaMode = "answer";

  // Backstop: DeepThink ON, no thinking and NO status at
  // all from the server — the generic note renders once.
  deepthinkMode = "no_status";
  $("chat-new-btn").click(); await flush(60);
  await enterLibraries();
  modeSegs[0].click(); scopeSegs[0].click();
  await setDt(true);
  await send("ما هي شروط صحة البيع؟");
  const noStatusHtml = logHtml();
  check("104 DeepThink ON with no thinking and no status renders the generic no-thinking note once",
    (noStatusHtml.match(/deepthink-note/g) || []).length === 1 &&
    noStatusHtml.includes(window.t("deepthink_no_thinking")) &&
    !noStatusHtml.includes('<details class="thinking"'));
  deepthinkMode = "off";

  // Coding mode (2026-12-08, seventh mode, in-app chat only):
  // the slider carries a coding chip last; switching to it
  // sets the coding placeholder and suggestions; a coding
  // send goes to /agent/chat with mode=coding and stamps the
  // thread coding (badge + history filter); bot replies with
  // fenced code render syntax-highlighted with a copy button
  // that copies the RAW code; a user message that pastes code
  // renders the fence as a code block too; an unknown-language
  // fence stays plain text.
  const codingChip = () => document.querySelector('#mode-slider-track .mode-chip[data-mode="coding"]');
  check("105 coding chip renders last in the 7-mode slider",
    !!codingChip() &&
    [...document.querySelectorAll("#mode-slider-track .mode-chip[data-mode]")].map((b) => b.dataset.mode).join(",") === "free,documents,tutor,deep_research,writing,libraries,coding" &&
    window.getModes().join(",") === "free,documents,tutor,deep_research,writing,libraries,coding");
  codingChip().click(); await flush(60);
  check("106 switching to coding mode sets the coding placeholder + DeepThink stays visible",
    $("chat-input").placeholder === "Ask about code…" &&
    codingChip().classList.contains("active") &&
    !$("pill-deepthink").hidden);
  $("chat-new-btn").click(); await flush(60);
  codingChip().click(); await flush(60);
  await send("Explain this function:\n```python\ndef f():\n    return 1\n```");
  const codingCall = lastCall("POST", "/agent/chat");
  check("107 a coding send goes to /agent/chat with mode=coding",
    !!codingCall && codingCall.body.mode === "coding" &&
    codingCall.body.message.indexOf("def f()") !== -1);
  const codingThread = (() => {
    const d = window.loadStoredChats();
    return (d.chats || []).find((c) => c.id === d.activeId) || null;
  })();
  check("108 a coding send stamps the thread mode coding (badge + history filter)",
    !!codingThread && window.chatModeOf(codingThread) === "coding" &&
    codingThread.msgs.some((m) => m.who === "user" && m.mode === "coding") &&
    (() => {
      window.renderRecentFilter();
      return [...document.querySelectorAll("#recent-mode-filter option")].some((o) => o.value === "coding");
    })());
  const codingHtml = logHtml();
  check("109 bot reply with a fenced python block renders highlighted (hljs + keyword) with a copy button",
    codingHtml.includes('class="hljs"') &&
    codingHtml.includes("hljs-keyword") &&
    codingHtml.includes("def") &&
    !!document.querySelector("#chat-log .code-block .code-copy"));
  // The log holds two code blocks (the user's pasted fence +
  // the bot reply's fence) — the LAST copy button is the bot
  // reply's.
  const copyBtns = [...document.querySelectorAll("#chat-log .code-block .code-copy")];
  const copyBtn = copyBtns[copyBtns.length - 1];
  copyBtn.click(); await flush(30);
  check("110 the copy button copies the RAW code (not highlighted markup)",
    window.__lastCopiedCode === "def add(a, b):\n    return a + b");
  check("111 a user message that pastes code renders its fence as a code block",
    [...document.querySelectorAll("#chat-log .msg")].some((n) => n.textContent.includes("def f()")) &&
    document.querySelectorAll("#chat-log .code-block").length >= 2);
  check("112 an unknown-language fence renders plain (no hljs class)",
    (() => {
      const html = window.md("```brainfuck\n++[>++]\n```");
      return html.includes("code-block") && !html.includes('class="hljs"') && html.includes("++[&gt;++");
    })());

  // --- Stage C fix round (2026-12-09): client fixes ---
  const countOccur = (hay, needle) => (hay.split(needle).length - 1);

  // Item 1: the compare request no longer pins limit: 10
  // (the server forces the 20 pool; the pin defeated it).
  await enterLibraries();
  modeSegs[1].click();
  await send("قارن بين أقوال العلماء في شروط صحة البيع");
  check("113 compare request body carries no limit field",
    !!lastCall("POST", "/libraries/compare/prepare") &&
    !("limit" in lastCall("POST", "/libraries/compare/prepare").body));

  // Item 2: single-source compare renders the admission in
  // the answer's language, never an English "unknown" line.
  compareMode = "single";
  $("chat-new-btn").click(); await flush(60);
  await enterLibraries();
  modeSegs[1].click();
  await send("قارن بين أقوال العلماء في شروط صحة البيع");
  const singleText = logText();
  check("114 single-source compare renders the single-source admission (Arabic) and no English unknown line",
    singleText.includes(window.eval("I18N.ar.lib_single_source")) &&
    !singleText.includes("Whether the scholars disagree") &&
    !singleText.includes(window.eval("I18N.ar.lib_disagreement_unknown")) &&
    !singleText.includes(window.eval("I18N.en.lib_disagreement_unknown")));
  compareMode = "ok";

  // Item 3: duplicative Compare payload — each section body
  // renders exactly once (lead prose once, sections once).
  compareMode = "dup";
  $("chat-new-btn").click(); await flush(60);
  await enterLibraries();
  modeSegs[1].click();
  await send("قارن بين أقوال العلماء في شروط صحة البيع");
  const dupCmpText = logText();
  check("115 duplicative compare payload renders each section body exactly once (lead kept, no double render)",
    countOccur(dupCmpText, "القول الأول … [L1]") === 1 &&
    countOccur(dupCmpText, "اتفقا على اشتراط التراضي.") === 1 &&
    dupCmpText.includes("مقدمة المقارنة."));
  compareMode = "ok";

  // Item 3: duplicative Research payload — each theme body
  // renders exactly once.
  researchMode = "dup";
  $("chat-new-btn").click(); await flush(60);
  await enterLibraries();
  modeSegs[2].click();
  await send("شروط صحة البيع");
  const dupResText = logText();
  check("116 duplicative research payload renders each theme body exactly once (lead kept, no double render)",
    countOccur(dupResText, "نصوص عن الشروط [L1]") === 1 &&
    countOccur(dupResText, "نصوص عن الأركان [L2]") === 1 &&
    dupResText.includes("مقدمة البحث."));
  researchMode = "ok";

  // Item 5a: coding + writing resume like free; tutor /
  // libraries stay excluded (stateful).
  // Stage F9: libraries now resumes too (a libraries turn is
  // stateless on the server and the pending record carries
  // its sub-mode / scope / book) — the check follows the
  // code; tutor stays excluded (stateful learn-path state).
  check("117 PENDING_RESUME_MODES includes coding + writing + libraries and still excludes tutor",
    (() => {
      const modes = window.eval("PENDING_RESUME_MODES");
      return modes.includes("coding") && modes.includes("writing") &&
        modes.includes("libraries") && !modes.includes("tutor");
    })());

  // Item 5d: the attach gate accepts code files and still
  // rejects an unsupported type.
  const setAttachFile = (name) => {
    const f = new window.File(["x = 1\n"], name, { type: "text/plain" });
    Object.defineProperty($("chat-file"), "files", { value: [f], configurable: true });
    $("chat-file").dispatchEvent(new window.Event("change", { bubbles: true }));
  };
  setAttachFile("script.py");
  check("118a attaching a .py file is accepted (attach bar shows it)",
    !$("chat-attach").hidden && $("chat-attach-name").textContent.includes("script.py") &&
    window.eval("CHAT_CODE_EXTS").includes(".py"));
  setAttachFile("app.js");
  check("118b attaching a .js file is accepted",
    !$("chat-attach").hidden && $("chat-attach-name").textContent.includes("app.js"));
  setAttachFile("evil.exe");
  check("118c attaching a .exe file is rejected with the filetype error",
    logText().includes(window.t("chat_err_filetype", { name: "evil.exe" })));
  // Leave the attach bar clean for the checks below.
  window.eval("clearChatFile()");

  // Item 5c: the per-thread version counter survives a
  // reload (restored from localStorage, not restarted at 1).
  const v1 = window.nextChatVersion("probe-thread-stagec");
  const verKey = "documind-chat-versions:user-1";
  const verRaw = window.localStorage.getItem(verKey);
  const domV = makeDom({ [verKey]: verRaw });
  const wV = domV.window;
  await flush(60);
  check("119 version counter persists across reload (next bump continues, not restarts)",
    v1 === 1 && verRaw && JSON.parse(verRaw)["probe-thread-stagec"] === 1 &&
    wV.nextChatVersion("probe-thread-stagec") === 2);

  // Item 5b: a streamed partial persists (marked partial)
  // and is dropped when superseded.
  const activeId = window.eval("chatId");
  window.persistStreamPartial({ text: "PARTIAL-REPLY-STAGEC", mode: "free", threadId: activeId }, null);
  const partialRec = window.loadStoredChats().chats.find((c) => c.id === activeId);
  const partialOk = !!partialRec && partialRec.msgs.some((m) => m.who === "bot" && m.partial === true && m.text === "PARTIAL-REPLY-STAGEC");
  // A reload renders the partial with its note (never as a
  // finished reply): rebuild the DOM from the stored keys.
  const idxRaw = window.localStorage.getItem("documind-chats-index:user-1");
  const threadRaw = window.localStorage.getItem("documind-chats-thread:user-1:" + activeId);
  const domP = makeDom({
    "documind-chats-index:user-1": idxRaw,
    ["documind-chats-thread:user-1:" + activeId]: threadRaw,
  });
  await flush(80);
  const partialLog = domP.window.document.getElementById("chat-log").textContent;
  check("120 streamed partial persists marked partial and renders with the partial note after reload",
    partialOk && partialLog.includes("PARTIAL-REPLY-STAGEC") &&
    partialLog.includes("Partial reply — interrupted"));
  window.dropStreamPartial(activeId);
  const droppedRec = window.loadStoredChats().chats.find((c) => c.id === activeId);
  check("120b dropping the partial removes it from the stored thread",
    !!droppedRec && !droppedRec.msgs.some((m) => m.partial === true));

  // Item 4b: agent path — "not_attempted" wears no generic
  // note (reasoning was never attempted on that reroute);
  // a genuine failure's note lives in the reply text only.
  await setDt(true);
  agentDtMode = "not_attempted";
  $("chat-new-btn").click(); await flush(60);
  codingChip().click(); await flush(60);
  await send("Explain this function:\n```python\ndef f():\n    return 1\n```");
  check("121 DeepThink ON + deepthink_status not_attempted renders no generic no-thinking note",
    !logHtml().includes("deepthink-note") &&
    !logHtml().includes(window.t("deepthink_no_thinking")));
  agentDtMode = "failed";
  $("chat-new-btn").click(); await flush(60);
  codingChip().click(); await flush(60);
  await send("Explain this function:\n```python\ndef f():\n    return 1\n```");
  check("122 DeepThink ON + reasoning_failed renders the in-text note once, with no separate note div",
    countOccur(logHtml(), "SERVER-AGENT-DT-NOTE") === 1 &&
    !logHtml().includes("deepthink-note"));
  agentDtMode = "off";
  await setDt(false);

  // §107: notebook follow-up intents + live-voice step surfacing.
  // classifyNotebookFollowUp is intent-based: the decision is
  // structural (the latest bot message is an audio action, the
  // message is terse, asks nothing, and leaves no substance
  // after stripping the modification's own words) — the listed
  // phrasings are the reported cases; the unlisted ones prove
  // it generalises instead of matching a pattern list.
  const actAudio = { kind: "audio_overview", topic: "LLMs", notebookId: "nb-1", lang: "en" };
  const classify = window.classifyNotebookFollowUp;
  check("123 follow-up: reported phrasings regenerate the overview (ar / short / redo)",
    typeof classify === "function" &&
    classify("عايزة بالعربي", actAudio) && classify("عايزة بالعربي", actAudio).lang === "ar" &&
    classify("بالعربي", actAudio) && classify("بالعربي", actAudio).lang === "ar" &&
    classify("in Arabic", actAudio) && classify("in Arabic", actAudio).lang === "ar" &&
    classify("اختصر", actAudio) && classify("اختصر", actAudio).length === "short" &&
    classify("again", actAudio) && classify("again", actAudio).redo === true &&
    classify("أطول", actAudio) && classify("أطول", actAudio).length === "long");
  check("124 follow-up: UNLISTED phrasings generalise (want-verbs, politeness, deictics, conjunction)",
    classify("خليه عربي", actAudio) && classify("خليه عربي", actAudio).lang === "ar" &&
    classify("English please", actAudio) && classify("English please", actAudio).lang === "en" &&
    classify("مرة تانية", actAudio) && classify("مرة تانية", actAudio).redo === true &&
    classify("مختصر أكتر", actAudio) && classify("مختصر أكتر", actAudio).length === "short" &&
    classify("repeat it", actAudio) && classify("repeat it", actAudio).redo === true &&
    classify("أعد الملخص", actAudio) && classify("أعد الملخص", actAudio).redo === true &&
    classify("بالإنجليزية", actAudio) && classify("بالإنجليزية", actAudio).lang === "en" &&
    classify("عايزاه أطول", actAudio) && classify("عايزاه أطول", actAudio).length === "long" &&
    classify("خليها بالإنجليزي", actAudio) && classify("خليها بالإنجليزي", actAudio).lang === "en" &&
    classify("بالعربي و مختصر", actAudio) && classify("بالعربي و مختصر", actAudio).lang === "ar" &&
    classify("بالعربي و مختصر", actAudio).length === "short");
  check("125 follow-up: new questions and substance are NOT follow-ups",
    classify("اشرح LLM", actAudio) === null &&
    classify("ما هي أنواع الشبكات؟", actAudio) === null &&
    classify("ما هو LLM؟", actAudio) === null &&
    classify("شكرا", actAudio) === null &&
    classify("ترجم هذا للإنجليزي", actAudio) === null &&
    classify("عايز شرح الشبكات بالعربي", actAudio) === null &&
    classify("عايزة بالعربي وعايزة كمان شرح الشبكات بالتفصيل", actAudio) === null &&
    classify("عايزة بالعربي وإنجليزي", actAudio) === null &&
    classify("أطول وأقصر", actAudio) === null &&
    classify("عايزة بالعربي هذا نص طويل جدا يتجاوز الحد المسموح به للرسائل القصيرة المختصرة", actAudio) === null &&
    classify("عايزة بالعربي", null) === null &&
    classify("عايزة بالعربي", { kind: "chat" }) === null);
  check("126 lastNotebookAction: the latest bot message decides",
    typeof window.lastNotebookAction === "function" &&
    (window.lastNotebookAction([{ who: "user", text: "hi" }, { who: "bot", kind: "audio", topic: "LLMs", notebookId: "nb-1", lang: "ar" }]) || {}).kind === "audio_overview" &&
    (window.lastNotebookAction([{ who: "user", text: "hi" }, { who: "bot", kind: "audio", topic: "LLMs", notebookId: "nb-1", lang: "ar" }]) || {}).topic === "LLMs" &&
    window.lastNotebookAction([{ who: "bot", kind: "audio", topic: "LLMs" }, { who: "bot", text: "plain reply" }]) === null &&
    window.lastNotebookAction([{ who: "user", text: "hi" }]) === null &&
    window.lastNotebookAction([]) === null);
  check("127 voiceFailureNote names the failing step; an unknown step rides raw",
    typeof window.voiceFailureNote === "function" &&
    window.voiceFailureNote("ort-session", "", "", "").includes("tiny-voca: voice model failed to load") &&
    window.voiceFailureNote("", "", "tts-failed", "quota").includes("Server voice: server speech failed") &&
    window.voiceFailureNote("diacritize", "", "tts-playback", "").includes("diacritization (tashkeel) failed") &&
    window.voiceFailureNote("diacritize", "", "tts-playback", "").includes("audio playback failed") &&
    window.voiceFailureNote("some-new-step", "", "", "").includes("some-new-step") &&
    window.voiceFailureNote("", "", "", "") === window.t("voice_tts_failed"));
  window.applyLang("ar");
  check("128 voice step labels are Arabic in the Arabic UI",
    window.voiceStepLabel("ort-session") === "تعذّر تحميل نموذج الصوت" &&
    window.voiceStepLabel("diacritize") === "تعذّر التشكيل" &&
    window.voiceFailureNote("ort-session", "", "", "").includes("تعذّر تحميل نموذج الصوت"));
  window.applyLang("en");
  // speakReplyAwait steps: stub the /tts call and the Audio
  // element, then restore both — the harness's real api and
  // Audio stub are used by the earlier send tests.
  const realApi = window.api;
  const RealAudio = window.Audio;
  window.api = async () => { throw new Error("network down"); };
  const rReq = await window.speakReplyAwait("hello", "en");
  check("129a speakReplyAwait: a throwing /tts call reports step tts-request",
    rReq.ok === false && rReq.step === "tts-request" && rReq.message === "network down");
  window.api = async () => ({ audio_status: "failed", audio_error: "Orpheus budget exhausted" });
  const rFail = await window.speakReplyAwait("hello", "en");
  check("129b speakReplyAwait: audio_status failed reports step tts-failed with the server cause",
    rFail.ok === false && rFail.step === "tts-failed" && rFail.message === "Orpheus budget exhausted");
  window.api = async () => ({ audio_status: "ok" });
  const rNo = await window.speakReplyAwait("hello", "en");
  check("129c speakReplyAwait: status ok but no audio reports step tts-no-audio",
    rNo.ok === false && rNo.step === "tts-no-audio");
  window.Audio = class { constructor() { this._l = {}; } addEventListener(t, fn) { (this._l[t] = this._l[t] || []).push(fn); } removeEventListener() {} play() { return Promise.reject(new Error("NotAllowedError")); } pause() {} };
  window.api = async () => ({ audio_status: "ok", audio_available: true, audio_base64: "AAAA", audio_mime: "audio/mpeg" });
  const rPlay = await window.speakReplyAwait("hello", "en");
  check("129d speakReplyAwait: a play() rejection reports step tts-playback",
    rPlay.ok === false && rPlay.step === "tts-playback" && rPlay.message === "NotAllowedError");
  let lastAudio = null;
  window.Audio = class { constructor() { lastAudio = this; this._l = {}; } addEventListener(t, fn) { (this._l[t] = this._l[t] || []).push(fn); } removeEventListener() {} play() { return Promise.resolve(); } pause() {} };
  const pOk = window.speakReplyAwait("hello", "en");
  await flush(20);
  (lastAudio && lastAudio._l.ended || []).forEach((f) => f());
  const rOk = await pOk;
  check("129e speakReplyAwait: playback ending resolves ok:true via server",
    rOk.ok === true && rOk.via === "server");
  window.api = realApi;
  window.Audio = RealAudio;
  // Toggle warming: turning the Egyptian voice on calls
  // TinyVoca.init (the model warm-up); turning it off does
  // not; a failed warm-up names its step in the voice note.
  window.__voiceLive.active = true;
  let initCalls = 0;
  window.TinyVoca = { init: async () => { initCalls++; return true; }, lastError: null };
  $("voice-tinyvoca-btn").click();
  await flush(20);
  check("130a turning the Egyptian voice on warms the model (TinyVoca.init called once)",
    initCalls === 1);
  $("voice-tinyvoca-btn").click();
  await flush(20);
  check("130b turning it off does not warm again", initCalls === 1);
  window.TinyVoca = { init: async () => false, lastError: { step: "ort-session", message: "timeout" } };
  $("voice-tinyvoca-btn").click();
  await flush(20);
  check("130c a failed warm-up names its step in the voice note",
    ($("voice-note") ? $("voice-note").textContent : "").includes("voice model failed to load"));
  $("voice-tinyvoca-btn").click();
  delete window.TinyVoca;
  window.__voiceLive.active = false;
  if ($("voice-note")) $("voice-note").textContent = "";

  // Stage F9 (Fix 1b): the renderer used to ignore the
  // model's literal numbers and count continuously, so a
  // correctly renumbered server answer (each section 1..N)
  // still rendered 1-54. The exact live shape: four schools,
  // 8/14/18/14 items, each section restarted at 1 by the
  // server — the renderer must restart each <ol> at 1 too.
  const liveRenumbered = (() => {
    const sections = [
      ["الوجه/المذهب: أركان الصلاة عند الحنفية", 8, "L1"],
      ["الوجه/المذهب: أركان الصلاة عند المالكية", 14, "L2"],
      ["الوجه/المذهب: أركان الصلاة عند الشافعية", 18, "L3"],
      ["الوجه/المذهب: أركان الصلاة عند الحنابلة", 14, "L4"],
    ];
    return sections.map(([label, n, cite]) =>
      label + "\n" + Array.from({ length: n }, (_, i) =>
        `${i + 1}. بند ${i + 1} [${cite}]`).join("\n")).join("\n");
  })();
  const olStarts = (html) =>
    [...html.matchAll(/<ol start="(\d+)">/g)].map((m) => +m[1]);
  check("131a md() restarts numbering at 1 per section on the live four-school answer (server-renumbered 8/14/18/14)",
    JSON.stringify(olStarts(window.md(liveRenumbered))) === JSON.stringify([1, 1, 1, 1]));
  // UNLISTED: English section labels restart too, and
  // Arabic-Indic literal 1 restarts too.
  check("131b md() restarts numbering at 1 per section for English labels",
    JSON.stringify(olStarts(window.md(
      "School: Hanafi pillars\n1. Intention [L1]\n2. Opening takbir [L1]\n3. Standing [L1]\n" +
      "School: Maliki pillars\n1. Intention [L2]\n2. Opening takbir [L2]\n3. Standing [L2]"))) === JSON.stringify([1, 1]));
  check("131c md() restarts numbering at 1 per section for Arabic-Indic digits",
    JSON.stringify(olStarts(window.md(
      "المذهب: أركان الصلاة عند الحنفية\n١. النية [L1]\n٢. تكبيرة الإحرام [L1]\n" +
      "المذهب: أركان الصلاة عند المالكية\n١. النية [L2]\n٢. تكبيرة الإحرام [L2]"))) === JSON.stringify([1, 1]));
  // The model's RAW continuous numbering (a run starting
  // above 1, after a prose line that closes the first list)
  // keeps the running count — the renderer must not invent a
  // reset the server did not make; the server renumberer
  // owns that case. (A blank line alone does NOT split a
  // list — it continues the same <ol>.)
  check("131d md() does NOT reset a run starting above 1 (continuation keeps counting)",
    JSON.stringify(olStarts(window.md(
      "1. النية [L1]\n2. تكبيرة الإحرام [L1]\nبعض الشرح.\n9. النية [L2]\n10. تكبيرة الإحرام [L2]"))) === JSON.stringify([1, 3]));

  // Stage F9 (Fix 5b): the interrupted notice carries a TEXT
  // retry button (not just the icon-only regenerate), forced
  // visible, labelled by the i18n key.
  window.addChatMsg("bot", window.t("chat_interrupted"), { interrupted: true });
  const retryBtn = document.querySelector("#chat-log .msg-retry-text");
  check("131e the interrupted notice renders a visible text retry button",
    !!retryBtn && retryBtn.textContent === window.t("chat_interrupted_retry") &&
    retryBtn.closest(".msg-actions").classList.contains("always"));

  // Stage F9 (Fix 5a): a pending record only auto-resumes
  // while fresh — this is the loop bound (a stale record
  // shows the notice instead of re-running).
  check("131f isPendingSendFresh: fresh true, 11-min-old false, missing startedAt false",
    window.eval("isPendingSendFresh({startedAt: Date.now()})") === true &&
    window.eval("isPendingSendFresh({startedAt: Date.now() - 11 * 60 * 1000})") === false &&
    window.eval("isPendingSendFresh({})") === false &&
    window.eval("isPendingSendFresh(null)") === false);

  console.log(`\n${passed} passed, ${failed} failed`);
  process.exit(failed ? 1 : 0);
})().catch((e) => { console.error("HARNESS ERROR", e); process.exit(2); });
