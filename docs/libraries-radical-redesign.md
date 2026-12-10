# Libraries radical redesign — decompose → per-facet search → structured evidence

**Status:** design only (stage 1 of 3). No code changed, nothing pushed.
**Date:** 2026-12-09. Author: stage-1 probe + design agent.
**Approvals baked in:** radical rebuild approved by Mahmoud 2026-12-09 ~12:41 EET
("عايز حل جزري لموضوع البحث"); evidence raised to **15** by him ~12:43 EET
("تمام وارفع الادلة ل ١٥"); core pipeline shape is **his own proposal** ~12:44 EET
("هو ممكن السؤال يتحلل الاول؟ … يبحث عن المذاهب الإسلامية الاول وبعدها يبحث
عن السؤال داخل مذهب وبعدها يرجع النتائج لل LLM؟").

**The one-sentence design:** decompose the question into facets first; run one
parallel live search per facet (topic + facet) so no facet can be crowded out
by another; assemble per-facet evidence with reserved slots inside a 15-passage
window; hand the LLM evidence that is *labelled by facet*, with coverage judged
per facet by whether an **enumeration** for that facet is present — never by
whether the facet's name was merely mentioned.

---

## 0. Verified premises (all probed live 2026-12-09, scripts `/tmp/stage1_probe*.py`)

### 0.1 The diagnosis is CONFIRMED — all three claims, with exact text

**(a) p.7375 declines to enumerate.** فتاوى الشبكة الإسلامية (Shamela + Turath,
book 27107, p.7375, dpid 36333), full page = snippet = **613 chars**:

> "فإن تقسيم شروط الصلاة إلى شروط صحة وشروط وجوب وشروط صحة ووجوب معا وسرد
> أركانها وواجباتها والفرق بينهما عند من يراه وذكر سنتها يحتاج إلى بحث لا يتسع
> مجال الفتوى ولا طبيعتها له، فمن أراد التعرف عليها بشكل مفصل والوقوف على
> كلام فقهاء المذاهب واختلافهم فيها فليرجع إلى كتب الفقه."

**(b) p.92 lists DIFFERENCES, not pillar lists.** Same book, p.92, dpid 90706,
full page = snippet = **2,165 chars**. It contains one agreement sentence
("يتفقان في سائر أركان الصلاة ماعدا التشهد الأخير والجلوس والصلاة على النبي
…") naming three items, then a numbered list ١–٨ of **differences in
non-pillar rulings** (raising hands, opening duʿāʾ, taʿawwudh/basmala, hand
placement, audible āmīn, sitting posture, taslīm count, hands-vs-knees in
prostration). No complete pillar enumeration for either school.

**(c) p.246 contains a genuine enumeration — and it spans FOUR pages.**
موسوعة أحكام الصلوات الخمس (Turath/Shamela book 30064), p.246 dpid 5833,
full page = snippet = 1,348 chars:

> "…نأتي على ذكر أركان الصلاة: الأول: النية ركن عند المالكية… الثاني: تكبيرة
> الإحرام… الثالث: القيام… الرابع: قراءة القرآن… الخامس: الركوع… السادس: الرفع
> من الركوع…"

Continuation verified live: p.247 (dpid 5834) items السابع (الاعتدال من الركوع)
… التاسع (الرفع من السجود); p.248 (dpid 5835) items العاشر … الخامس عشر
(الخروج من الصلاة بصنع المصلي); p.249 (dpid 5836) item السادس عشر (ترتيب
أركان الصلاة). **The enumeration is 16 items across pp.246–249, with
per-school notes inside each item** — not a per-school list. Any design that
treats "p.246 retrieved" as "Maliki covered" is wrong twice over: it is a
general list, and it is cut at item 6 on the first page.

**Correction to an earlier claim, confirmed:** `enrich_pages` would NOT have
helped for p.7375/p.92 (snippet == full page). It *would* matter for p.246
only in the continuation-page sense (next page, not a fuller same page).

### 0.2 The Hanbali question is SETTLED: complete Hanbali enumerations EXIST and ARE retrievable

The earlier "NO Hanbali pillar-list passage was retrieved anywhere" is now
**superseded — the passages exist; the old single-query retrieval never
surfaced them.** Three independent complete Hanbali enumerations, all verified
live at full-page level:

1. **شرح الزركشي على مختصر الخرقي** (Shamela book 21743, vol 2 p.3,
   dpid 530), full page 910 chars — a compact 8-item list in ONE passage:
   > "وبدأ الخرقي بذكر الأركان لأنها أهم، وعدها ثمانية: تكبيرة الإحرام،
   > وقراءة الفاتحة، والركوع والاعتدال بعده، والسجود والاعتدال بعده،
   > والتشهد الأخير، والسلام"
   Retrieved by the global search AND by a scoped search (see §0.3).
2. **شرح دليل الطالب** (Turath book 803), a 14-item enumeration spanning
   pp.293–320: p.293 (dpid 291, 1,217 chars) "وأركان الصلاة أربعة عشر، لا
   تسقط عمدا، ولا سهوا، ولا جهلا: أحدها: القيام في الفرض…"; p.305 items
   الخامس–السابع; p.310 items الثامن–التاسع; p.320 "الرابع عشر: ترتيب
   الأركان، كما ذكرنا". Same list in Shamela as دليل الطالب لنيل المطالب
   (book 11196, pp.33–36).
3. **شرح رسالة محمد بن عبد الوهاب في شروط الصلاة وأركانها وواجباتها**
   (Turath book 37416, p.14): "وأركان الصلاة أربعة عشر: القيام مع القدرة،
   وتكبيرة الإحرام، وقراءة الفاتحة، والركوع، والرفع منه، وال…" (also
   العقد المفرد في الفقه على مذهب الإمام أحمد, Turath book 1202, p.175,
   same 14-list form).

**Maliki complete enumeration, verified at full-page level:** الفقه الإسلامي
وأدلته للزحيلي (book 384, p.813, dpid 770, both providers, full page
1,137 chars):
> "قال المالكية كما ذكر العلامة خليل وشرّاح متنه: فرائض الصلاة أربع عشرة
> فريضة وهي: النية، وتكبيرة الإحرام، والقيام لها في الفرض، وقراءة الفاتحة
> للإمام والمنفرد، والقيام لها أي (الفاتحة) بفرض، والركوع، والرفع منه،
> والسجود، والجلوس بين السجدتين، والسلام، والجلوس له، والطمأنينة في جميع
> الأركان. والاعتدال بعد الركوع والسجود، وترتيب الأركان…"

**Counts are not lists:** فتاوى الشبكة الإسلامية p.6136 (book 27107,
dpid 39308, 1,356 chars) gives only per-school COUNTS (Hanbali 14 per
كشاف القناع، Maliki 15 per شرح الدردير، Shafiʿi 18/17/13, Hanafi 6 per
بدائع الصنائع) — it must never satisfy list coverage (§1, rule L6).

**Still unconfirmed (E2E must check, not assume):** a complete *Hanafi*
pillar-list passage (only the count "ستة" is in evidence so far) and a
complete *Shafiʿi* list beyond فتح المعين p.91 ("أركان الصلاة أي فروضها:
أربعة عشر بجعل الطمأنينة…", snippet-level, full page not yet read).

### 0.3 Scoped-search interfaces — verified live, exact shapes

**Shamela `shamela_find_scoped` (MCP `tools/list`, 2026-12-09).**
No required parameters. The query goes in **`query`** (one intact phrase,
≤1000 chars) or **`queries`** (1–64 distinct phrases) — **NOT `keywords`:
`keywords` belongs to `shamela_find` only; sending it returns
`{ok, error: "invalid_arguments", details: [{path: ["keywords"], message:
"Extra inputs are not permitted"}]}`** (all four of my first variants failed
exactly this way). Scope parameters, all optional and combinable:

- `book_ids`: int array, max 20 — book IDs from a prior `shamela_find`.
- `book_names`: string array, max 5 — name fragments, server-normalised,
  strict source filtering, all matching editions.
- `author_ids` (max 20) / `author_names` (max 5).
- `category_ids`: int array, max 20. Fixture-relevant IDs: 14 الفقه الحنفي،
  15 الفقه المالكي، 16 الفقه الشافعي، 17 الفقه الحنبلي، 18 الفقه العام،
  22 الفتاوى. (Full 1–40 list in `/tmp/shamela_scoped_schema.json`.)
- `within_pages`: `[{book_id, page_id}]`, max 20 — search within given pages.
- `difficulty`: `easy` (default) / `medium` / `hard`; `limit` default 10,
  max 20; `cursor` for pagination; `field`: `body` / `footnotes`;
  `sort`: `relevance` / `date_asc` / `date_desc`; `exclude_phrases` (max 5);
  `date_from` / `date_to`.
- Tool description: **"Follow-up search after shamela_find, never the first
  call"** — scoped search is a second stage by contract.

Live examples (all returned `{notice, results, next_cursor, evidence}` with
`evidence.sources[]` in the same shape as `shamela_find`):
- `{"book_ids":[21743],"query":"أركان الصلاة","difficulty":"easy"}` → 8
  sources; first = شرح الزركشي vol 2 p.3 (the Hanbali 8-list, §0.2.1).
- `{"book_ids":[21743],"queries":["أركان الصلاة","أركان الصلاة أربعة عشر"],
  "difficulty":"easy"}` → 8 sources, same head.
- `{"category_ids":[17],"query":"أركان الصلاة","difficulty":"easy"}` → only
  2 sources (شرح زاد المستقنع – الشنقيطي; التسهيل في فقه الإمام أحمد
  p.103 "أركان الصلاة أولاً: تعريف أركان الصلاة…"). Category scoping is
  much narrower than book scoping — use it only as a fallback.
- `{"book_ids":[30064],"query":"أركان الصلاة","difficulty":"easy"}` → 8
  sources, all موسوعة أحكام الصلوات الخمس (pp.390/150/421/344/114…).

**Repo gap the probe exposed:** `problem1_rag/libraries/shamela.py`
does **NOT implement `shamela_find_scoped` at all** — it only calls
`shamela_find` and `shamela_open`, and its `search(book_id=…)` is a
**client-side filter** over unscoped results (documented in the file, but
it is not server-side scoping). Stage 2 must add a real scoped method
(see §6). The docstring's "follow-up only — never used first" is accurate
and must be honoured: scoped calls always follow a stage-1 search that
produced the book IDs.

**Turath scoped search — EXISTS and is already implemented.**
`GET https://api.turath.io/search?q=…&book=<int id>&ver=3`, 20 rows/page,
`count` total; implemented as `TurathProvider.search(book_id=…)` →
`params["book"]`. Verified live:
- `?q=أركان الصلاة&book=803` (شرح دليل الطالب) → count 23; hits p.293
  (14-list head), p.305, p.310, p.320 (item 14).
- `?q=أركان الصلاة&book=13785` (الفوائد المنتخبات) → count 14.
- `?q=أركان الصلاة&book=30064` (موسوعة أحكام الصلوات الخمس) → count 414.
- `?q=أركان الصلاة&book=96454` (كتاب "أركان الصلاة") → count 6.
Book IDs come from stage-1 `LibraryResult.book_id`. No new endpoint needed.

**Useful but unimplemented:** `shamela_open_many` (MCP, up to 8 pages, up to
3 neighbouring pages each, `scope: page | section`, `max_total_chars`
≤ 64,000) — the right tool for multi-page enumerations (§1, rule L5).
Stage 2 may add it as an optional continuation-page reader; `get_page` in a
loop is the acceptable fallback.

### 0.4 Measurements the design relies on

- Passage lengths (full pages, live): 613–2,165 chars; typical 900–1,400;
  mean ≈ 1,350. **15 passages ≈ 20,000–22,500 chars at the mean; worst
  case (all long fatwas) ≈ 32,000.**
- Keyword experiment (parent, 2026-12-09): wider limit 20 + evidence 8
  alone does NOT surface list passages; 6-query multi-query merge (118
  unique candidates) pulled p.246 into the top-5 with no pollution; ONE
  bloated query surfaced p.7375 at #1–2 but polluted hajj results.
- `rank_candidates` caps at `settings.rank_top_k = 10` — **with evidence
  15, the ranked list itself must grow (§5.4) or passages 11–15 are
  unreachable by construction.**
- Existing fusion (ranking.py): `0.70·base + 0.15·focus + 0.05·phrase +
  0.04·title + 0.03·author + 0.03·metadata` (sums to 1.00).

---

## 1. List detection — `problem1_rag/libraries/lists.py` (new)

General for ANY "list per X" question (pillars per school, conditions of a
sale, nullifiers of ablution, …). Nothing here names a madhhab, a topic, or
a book. Detection runs on normalised text (`normalize_arabic` /
`normalize_words` from `normalize.py`) but returns character offsets into
the ORIGINAL text so the evidence keeps verbatim wording.

### 1.1 What counts as an enumeration

A passage contains an enumeration iff it matches **one** of these shapes,
with the list head matching the search topic (§1.3):

- **L1 — ordinal sequence (inline or line-based):** ≥3 sequential ordinal
  markers from the set {الأول، الثاني، الثالث، …، السادس عشر} /
  {أولها، ثانيها، ثالثها، …} / {أحدها، ثانيها، …} (the دليل الطالب form) /
  {الأولى، الثانية، …}. Markers may be followed by `:` / `،` / `.` / `-` /
  nothing, and may appear mid-sentence (the p.246 prose form:
  "الأول: النية … الثاني: تكبيرة الإحرام…") or at line starts. Western and
  Arabic-Indic ordinals are normalised to the same tokens before matching.
- **L2 — numbered sequence:** ≥2 numbered markers from {`١-` … `٢٠-`,
  `1.` … `20.`, `(١)` …} in ascending order (the p.92 shape — which is
  then excluded by §1.3, not by shape).
- **L3 — count declaration + items:** a count phrase ("أربعة عشر"، "أربع
  عشرة فريضة"، "عدها ثمانية"، "أركانها ستة"، "خمسة عشر") followed within
  200 chars by "وهي:" / "فهي:" / ":" and ≥2 comma-/و-separated items, or
  followed by an L1/L2 sequence. This is the الزحيلي p.813 form
  ("فرائض الصلاة أربع عشرة فريضة وهي: النية، وتكبيرة الإحرام، …") and the
  Zarqashi p.3 form ("عدها ثمانية: تكبيرة الإحرام، …"). The declared count
  is recorded as `declared_count`.
- **L4 — headed colon list without a count:** list head + ":" + ≥3
  comma-separated items ("أركان الصلاة: النية، وتكبيرة الإحرام، والقيام…").
  Weakest shape; requires all items to be short noun phrases (< 8 words
  each) to avoid matching ordinary prose.

### 1.2 Attribution — which facet a list belongs to

Attribution is decided per enumeration, in this order, first match wins:

- **A1 — explicit in-passage attribution (confirmed):** within the passage,
  or within 300 chars before the list head, a position pattern naming the
  facet: "عند <facet>"، "قال <facet>"، "مذهب <facet>"، "<facet> يقولون" /
  "يشترطون" (reuse the `_POSITION_MARKERS` / `_VARIANT_TO_MADHHAB`
  machinery from `rag.py`, generalised to arbitrary facet names — see §6).
  Zuhayli p.813 is A1 ("قال المالكية … فرائض الصلاة أربع عشرة فريضة وهي:").
- **A2 — list-head attribution (confirmed):** the list head itself names
  the facet ("فرائض الصلاة عند المالكية: …").
- **A3 — provisional (facet-query provenance):** the passage contains an
  enumeration, was returned by facet F's own search (§2), and contains NO
  attribution to a *different* facet. It is attributed to F **provisionally**
  and the payload marks it `attribution: "provisional"`. Zarqashi p.3 is A3
  (no school named in the passage; the book is a Hanbali matn commentary,
  but the design must NOT know that — the attribution comes only from the
  fact that the Hanbali facet search returned it and nothing in it names
  another school). Provisional attribution satisfies coverage (§3) but the
  answer must present it as "ورد في سياق البحث عن مذهب X" and the coverage
  note must distinguish confirmed vs provisional (see §3.3). **Open decision
  D4 (§7): confirm this rule with Mahmoud; the safe fallback is "provisional
  does NOT satisfy coverage", which would leave Zarqashi p.3 unusable and
  force reliance on the دليل الطالب 14-list only.**
- **A0 — unattributed:** an enumeration with no A1/A2/A3 attribution (e.g.
  the موسوعة pp.246–249 general list, which attributes *individual items*
  to schools but is a general enumeration, not a per-school list). It is
  usable as general evidence, counts for NO facet's coverage, and the LLM
  prompt must forbid presenting it as any one school's list.

### 1.3 Topic-head gate — the p.92 rule

A list counts for a question only if its head matches the question's topic:
the list head (the 1–2 lines / 150 chars before the first item) OR the
passage's title line must share ≥1 normalised content token with the search
topic (same token-overlap gate as `research._shares_topic_token`), OR the
list items themselves must contain topic vocabulary (e.g. pillar names for
an أركان question). **p.92 fails this gate:** its list head is "ويمكن تلخيص
معظم الفروق بينهما في الأقوال والأفعال في غير الأركان فيما يلي" — a list of
*differences in non-pillar rulings*, not a list of pillars. Its agreement
sentence also fails: it names three items but has no L1/L2/L3 markers, so
it is not an enumeration at all.

### 1.4 Exclusions (must NOT count)

- **L5 — declining sources:** a passage matching a decline pattern
  ("يحتاج إلى بحث لا يتسع"، "فليرجع إلى كتب"، "لا يتسع مجال الفتوى") is
  marked `declines: True` and can never satisfy coverage, even if it
  contains a number ("المذاهب الأربعة"). p.7375 is the reference case.
  If a facet's only evidence is a declining passage, the answer says the
  source declined — it never invents the list.
- **L6 — counts without items:** a passage stating only a count ("أركان
  الصلاة أربعة عشر" with no items following, or the p.6136 fatwa's
  per-school counts) is not an enumeration. `declared_count` with 0 items
  = no list.
- **L7 — quoted / embedded lists:** a list inside a quotation of another
  book ("قال في بدائع الصنائع: …") keeps the *quoted* book's attribution,
  not the quoting passage's. Detection records the nearest attribution
  *before* the list head; if a "قال في <book>:" intervenes, attribution is
  the quoted book (reported as such, never silently re-attributed).

### 1.5 Completeness and multi-page lists

`Enumeration` dataclass: `{items: list[str], declared_count: int | None,
markers: str, head: str, attribution, completeness, page_range}`.

- **complete** ⟺ `declared_count` is None and ≥3 items found, OR
  `len(items) >= declared_count`.
- **partial** ⟺ 1–2 items, or `len(items) < declared_count`.
- **Cut-at-page-end rule:** if a list is partial AND the passage ends
  mid-list (last item has no terminator, or items < declared count), the
  stage-2 assembler fetches continuation page(s) — `get_page` with
  `digital_page_id + 1`, or `shamela_open_many(context=1)` where available
  — up to 2 extra pages, and merges them into ONE evidence unit with
  `page_range` (e.g. "pp.246–249") and a single citation line per page.
  This is how the موسوعة 16-item list becomes usable as one unit instead
  of four fragments. If continuation fails, the unit stays **partial** and
  the answer says so; the list is never silently presented as complete.

### 1.6 API

```python
detect_enumerations(text: str, *, topic: str) -> list[Enumeration]
# topic = search topic; the topic-head gate (§1.3) is applied inside.
attribute_enumeration(enum, *, facet_names: list[str],
                      retrieved_by_facet: str | None) -> Enumeration
# applies A1/A2/A3/A0; facet_names are the decomposed facets (§2), never hardcoded.
```

Pure functions, no I/O, no LLM — fully unit-testable, including on
unlisted forms (§6.4).

---

## 2. Core pipeline — decompose → per-facet search → structured evidence

This section is Mahmoud's proposal, adopted as the pipeline shape. It
**replaces** the earlier "list-seeking second stage" (enumeration queries +
scoped search inside stage-1 top books) as the primary mechanism; scoped
search becomes a fallback inside per-facet searches (§2.4), not the main path.

### 2.1 Stage 0 — decompose the question (before any search)

`decompose_question(question, *, search_topic) -> Decomposition`:

- **Universality / grouping cue:** generalise `asks_all_madhhabs`
  (rag.py) into `detect_grouping(question)`. It returns
  `(group_kind, facets)` where `group_kind` is a label such as
  `"madhhab"` and `facets` the facet names.
  - **Madhhab case — deterministic, no LLM:** when the question carries
    the universality cue (كل / جميع + مذهب / المذاهب, or "المذاهب الأربعة"),
    facets are exactly the four canonical schools from the existing
    `_MADHHAB_NAMES` (الشافعية، الأحناف، المالكية، الحنابلة). This is a
    closed set of *schools*, not a topic list — it applies to any topic
    (pillars, hajj pillars, sale conditions, …).
  - **Other groupings — from the question / LLM expansion, never hardcoded:**
    when the question names its own groups ("عند الشافعية والمالكية"،
    "في كتب الحديث الستة"، "عند ابن تيمية وابن القيم"), the facets are the
    named groups extracted from the question text (normalised noun phrases
    after عند / في / بين). When the question implies groups without naming
    them ("قارن بين أقوال العلماء"، "ما هي أقوال الفقهاء"), facets are
    proposed by ONE bounded LLM call reusing `research.expand_queries`
    (same token-overlap gate: a proposed facet must share a token with the
    question) and capped at 4; failure degrades to "no facets" (see below).
  - **No grouping:** a question with no universality cue and no named
    groups decomposes to a single facet `None` — the pipeline collapses
    exactly to today's behaviour (base search + multi-query expansion,
    §4) with zero extra cost. Decomposition must never *invent* facets
    for a plain question.
- The search topic (`extract_search_topic`, topic.py) is computed once and
  shared by all facet queries. The decomposition (group kind + facets) is
  returned in the payload (`decomposition` field) for observability.

### 2.2 Stage 1 — per-facet search (parallel, bounded)

For each facet F, one query: `facet_search_query(search_topic, [F])` —
the existing "عند" form from rag.py ("اركان الصلاه عند المالكيه"), which
the live evidence shows surfaces list-bearing passages. All facet queries
run **in parallel** (`asyncio.gather` over `service.search`, which is
itself parallel across the two providers), plus the base topic search in
the same batch. Total query budget: **≤6 queries or one per facet,
whichever is smaller** (4 facets + base = 5; the 6th slot is reserved for
the multi-query expansion, §4 — see the budget table in §2.5).

Why this is the structural fix: today's single global ranking lets the
strongest facet crowd out the weaker ones — one fatwa naming all four
schools fills the top-5 and Maliki/Hanbali never get a slot. Per-facet
retrieval guarantees every facet its own candidate pool *before* any
ranking happens. The measured proof that the pools exist: the Hanbali
facet query surfaces Zarqashi p.3 / دليل الطالب pp.293–320, which the
global query never returned.

- **Deadline-aware:** the facet batch runs only if enough deadline remains
  (keep the existing rule: remaining > 25 s, retunable — open decision D6).
  On timeout or provider error, the facet search for that facet is dropped
  and the pipeline continues with whatever facets succeeded (fail-open, as
  today). A facet whose search fails is reported `facet_status: "error"`,
  never silently treated as "no evidence".
- **No new secrets, no new endpoints.** Same providers, same `service.search`.

### 2.3 Stage 2 — per-facet evidence assembly (reserved slots in the 15-window)

`assemble_facet_evidence(ranked_by_facet, *, max_evidence=15)`:

- Each facet's candidates are ranked **within the facet** (same
  `rank_candidates`, with the list boost of §5 — the boost is computed
  against the topic + the facet, so a list attributed to F scores higher
  *inside F's pool*).
- The 15-window is filled by **reserved slots per facet + flex slots**:
  `reserved = max(2, 15 // n_facets)` per facet, remainder flex.
  | n_facets | reserved each | flex |
  |---:|---:|---:|
  | 2 | 7 | 1 |
  | 3 | 5 | 0 |
  | 4 | 3 | 3 |
  | 5 | 3 | 0 |
  (n=1 collapses to today's top-15.) Reserved slots are filled with the
  facet's best **list-bearing** passages first (complete enumerations
  before partial, §1.5), then its best other passages. Flex slots go to
  the globally best remaining passages (any facet), so a facet with an
  unusually rich pool is not capped at its reservation.
- This **generalises and replaces** `inject_missing_school_evidence`
  (rag.py) and `_extend_evidence_for_missing_schools` (research.py):
  the same "one passage can cover several facets / never evict a sole
  carrier" rules apply, but the trigger is now list-aware (§3), and the
  injection happens at assembly time from per-facet pools rather than by
  swapping inside a global ranking. Keep the sole-carrier protection:
  a passage that is the only list carrier for facet F is never evicted
  by a flex fill.
- **Continuation pages (§1.5)** are fetched here, only for partial lists
  that are cut at page end, bounded to 2 extra pages per list, in
  parallel, inside the deadline. A merged multi-page unit occupies ONE
  slot and carries `page_range`.
- The assembled evidence is **labelled by facet**: each evidence item
  carries `facet: <name> | null` and `attribution: confirmed |
  provisional | none`. The evidence context handed to the LLM is grouped
  by facet (reuse the grouped-context shape from
  `research._grouped_evidence_context`, extended with a facet header),
  so the LLM writes **one section per facet** instead of merging
  everything into a single list. The system prompts (rag.py
  `LIBRARY_GROUNDING_SYSTEM_PROMPT`, research.py `COMPARE_SYSTEM_PROMPT` /
  `RESEARCH_SYSTEM_PROMPT`) gain one rule: "present one section per facet
  as labelled in the evidence; never merge items from different facets
  into one list; a provisional attribution is reported as such".
- The payload reports per-facet retrieval: `facets: [{name,
  status, passages, list_status}]` — this is the acceptance evidence
  (§6.5): a reviewer can see, per facet, whether a complete enumeration
  was retrieved, without reading the answer.

### 2.4 Scoped search — fallback / optional refinement (NOT the main path)

Scoped search (§0.3) is invoked only when, after the per-facet batch, a
facet is still **not complete** (§3) AND stage-1 results surfaced ≥1 book
ID for that facet's pool. Bounded: **1 scoped call per needing facet**,
book IDs taken from that facet's own results only (never a fixed list),
`query` = the facet's enumeration-seeking form (topic + facet + a list
marker, e.g. "أركان الصلاة عند الحنابلة الأول الثاني" — one phrase, not
keywords). Shamela: `shamela_find_scoped` with `book_ids` (preferred) or
`category_ids` as a last resort (it returned only 2 sources live — note
the weakness in the code comment). Turath: `service.search(…, book_id=…)`
(already server-side). If the scoped call returns a complete enumeration,
it enters that facet's pool and the assembly re-runs for that facet. If it
returns nothing, the facet stays incomplete and the answer says so —
scoped search is a refinement, never a guarantee and never a reason to
block the answer.

### 2.5 Query budget (hard caps)

| Stage | Queries | Notes |
|---|---:|---|
| Base topic search | 1 | as today |
| Per-facet searches | ≤4 | one per facet (madhhab case) |
| Multi-query expansion (§4) | ≤1 extra | the single best expansion query, if any |
| Scoped fallbacks (§2.4) | ≤1 per needing facet | only when a facet is incomplete |
| **Total live searches per request** | **≤6 + scoped** | scoped bounded by needing facets (≤4); absolute cap 10, mirroring `_MAX_SEARCHES_HARD = 10` in research.py |

Every search is 2 provider calls in parallel; the wall-clock cost is
~1 round of provider latency when parallelised, but Vercel CPU time sums
across calls — see trade-offs (§5.5).

---

## 3. List-aware coverage — the redefined semantics

**A facet counts as covered ONLY when an enumeration attributed to it
(confirmed A1/A2, or provisional A3) is in the assembled evidence.**
Mentioning the facet's name, attributing a single position to it, or
having two passing mentions — none of these is coverage any more.

### 3.1 What changes, function by function

- `covered_madhhabs_by_position` (rag.py) — **kept, but demoted**: it now
  feeds only the human-readable coverage *note* ("the evidence mentions X
  but retrieves no list for it"). It no longer drives any trigger.
- `schools_needing_evidence` (rag.py, min_passages=2) — **replaced by**
  `facets_needing_lists(evidence_by_facet, *, facets) -> list[str]` in the
  new `facets.py`: a facet needs a list iff its assembled evidence holds
  no **complete** enumeration attributed to it. A partial enumeration
  counts as needing (it triggers continuation fetch, §1.5, then the scoped
  fallback, §2.4). The min-passages rule is deleted: one complete
  enumeration is coverage; two passing mentions are not.
- `madhhab_coverage_note` (rag.py) — **rewritten** as
  `facet_coverage_note(question, evidence_by_facet)`: per facet it states
  one of `complete` ("قائمة كاملة: N بندًا [L<n>]") / `partial`
  ("قائمة جزئية: k من N بندًا") / `mentioned_only` ("ذُكر المذهب ولم
  تُسترجع له قائمة") / `absent` ("لم يرد"). The old note's wording
  ("الأدلة تذكر X ولا تذكر Y") is retired: it is exactly the
  mention-for-coverage confusion.
- `inject_missing_school_evidence` (rag.py) and
  `_extend_evidence_for_missing_schools` (research.py) — **replaced by**
  the assembly in §2.3 (same sole-carrier rule, list-aware trigger).
  Delete both after the cutover; do not keep two injection paths.
- `asks_all_madhhabs` (rag.py) — **generalised, not deleted**: it becomes
  the madhhab branch of `detect_grouping` (§2.1). Its punctuation fix
  (`normalize_words`) stays.
- Compare single-source guard (research.py) — unchanged in shape, but its
  input is now per-facet evidence: a comparison is single-source only if
  the assembled evidence holds one distinct source *across all facets*.

### 3.2 Where the check runs (all three paths, shared code)

One shared function in `facets.py`, called identically from General
(`answer_from_libraries`), Compare (`compare_from_libraries`) and Research
(`research_from_libraries`): decompose → per-facet batch → assemble →
`facets_needing_lists` → continuation fetch → scoped fallback (bounded) →
re-assemble → coverage note. No path re-implements the trigger.

### 3.3 Honest incompleteness (the measured fallback)

If after the genuine per-facet + scoped search a facet still has no
complete enumeration — the measured outcome for Hanafi in the current
probe — the system must **say so and present the best available
enumeration + an explicit incompleteness note**, never fake a list:
the answer gives the facet's partial list (if any) or its count (e.g.
"ستة عند الحنفية" from بدائع الصنائع via p.6136, labelled as a count,
not a list), plus the sentence "لم تُسترجع قائمة كاملة لـ X في هذا
الطلب". The coverage note carries the same statement machine-readably
(`list_status: "absent" | "partial"`). This is a designed outcome, not a
failure mode.

---

## 4. Multi-query expansion in General + Compare

Reuse `research.expand_queries` (research.py) — the bounded LLM expansion
with the token-overlap gate — in `rag.answer_from_libraries` and
`research.compare_from_libraries`. Research already uses it.

- **Hook points:** immediately after the base topic search, in parallel
  with the per-facet batch (§2.2): `queries = expand_queries(search_topic,
  max_queries=6, chat=chat, chat_available=chat_available)`; the topic
  itself + the facet queries are already in the batch, so expansion
  contributes **at most 1 additional query** (the first expansion query
  not already in the batch) to respect the ≤6 budget (§2.5). All queries
  run in one `asyncio.gather`; results merge + dedupe (`ranking._dedupe`)
  + re-rank (`rank_candidates` + `apply_reranker`) exactly as Research does
  today.
- **The bloated query is ONE parallel query, never the sole query:** the
  many-keyword form (topic + all facet names + list markers in one string)
  may be included as the single expansion query, because the keyword
  experiment showed it surfaces p.7375-class passages — but the same
  experiment showed it pollutes other topics, so it must never replace the
  precise per-facet queries. The per-facet pools (§2.3) are unaffected by
  pollution in the global pool, which is the structural reason the bloated
  query is safe here and was not safe before.
- **Fail-open:** no LLM / bad JSON / empty proposals → topic + facet
  queries only (the deterministic queries never depend on the LLM).
  The expansion LLM call is bounded (one call, 15 s timeout, as in
  research.py) and skipped when the deadline is short.

---

## 5. Evidence number 15, ranking boost, and costs

### 5.1 Evidence: 15 in ALL THREE paths (Mahmoud's instruction, overrides the earlier 8)

| Path | Before | After | Config field |
|---|---:|---:|---|
| General `max_evidence` | 5 | **15** | `LIBRARY_MAX_EVIDENCE` |
| Compare `compare_max_evidence` | 8 | **15** | `LIBRARY_COMPARE_MAX_EVIDENCE` |
| Research `research_max_evidence` | 10 | **15** | `LIBRARY_RESEARCH_MAX_EVIDENCE` |

### 5.2 Char budgets — raised proportionally so 15 passages actually fit

Measured passage lengths are 613–2,165 chars (mean ≈ 1,350). 15 × 1,600
= 24,000 covers the mean with headroom; 15 × 2,165 = 32,500 is the
worst case and is **not** budgeted — the budget is enforced by dropping
whole lowest-priority passages, never by truncating inside an enumeration
(§5.3).

| Path | Before | After | Config field |
|---|---:|---:|---|
| General `max_evidence_chars` | 12,000 | **24,000** | `LIBRARY_MAX_EVIDENCE_CHARS` |
| Compare `compare_max_evidence_chars` | 16,000 | **24,000** | `LIBRARY_COMPARE_MAX_EVIDENCE_CHARS` |
| Research `research_max_evidence_chars` | 16,000 | **24,000** | `LIBRARY_RESEARCH_MAX_EVIDENCE_CHARS` |

Per-passage cap stays 2,500 chars (the existing cap in
`_grouped_evidence_context`); a passage longer than that is cut only at a
sentence boundary *after* its list items, and if the cut would remove list
items the passage is instead replaced by its continuation-merged unit
(§1.5) or dropped whole. **The implementation stage must measure the real
evidence text length in the live E2E and confirm no truncation** (log
`evidence_chars` vs budget per request; acceptance fails if any list-bearing
passage was truncated or dropped for budget reasons). If E2E shows regular
overflow, the implementer raises the budget to 30,000 rather than silently
shrinking the window — see open decision D5.

### 5.3 The count is NOT the fix (stated explicitly, as instructed)

Fifteen passages of mentions would reproduce the old failure at larger
scale: the acceptance criterion is unchanged (§6.5) — **complete Maliki +
Hanbali enumerations in the evidence**, not 15 passages. The count exists
only so the per-facet reservations (§2.3) have room to hold four facets'
lists plus general evidence. If the E2E shows 15 passages without complete
lists, the design says so with measurements (per-facet `list_status`) and
the count is not presented as progress.

### 5.4 Ranked-list capacity (a trap the implementer must not miss)

`rank_candidates` caps at `settings.rank_top_k = 10`. With evidence 15,
passages ranked 11–15 are unreachable. Raise `rank_top_k` 10 → **20**
(`LIBRARY_RANK_TOP_K`), so the full per-facet pools survive ranking;
`research_max_candidates = 20` stays. Compare's `_rank_search_results`
uses the same setting — no separate change.

### 5.5 List-aware ranking boost — concrete rule (ranking.py)

New component on `RankedResult`: `list_score: float` (0..1), computed by
`detect_enumerations` against the search topic (and the facet, when the
passage is scored inside a facet pool):

- 1.0 — complete enumeration attributed to the facet (A1/A2) or, in the
  global pool, a complete enumeration whose head matches the topic.
- 0.7 — complete enumeration, unattributed (A0) or provisional (A3).
- 0.4 — partial enumeration (topic-matching head).
- 0.0 — no enumeration, or an enumeration failing the topic-head gate
  (p.92 scores 0.0 here — its list is real but off-topic), or a declining
  passage.

Fusion rebalanced (weights must still sum to 1.00):

```
fusion = 0.60*base + 0.15*focus + 0.05*phrase + 0.04*title
       + 0.03*author + 0.03*metadata + 0.10*list
```

i.e. the base weight drops 0.70 → 0.60 and the new `_LIST_WEIGHT = 0.10`
takes its share; all other legs unchanged. A complete list passage gains
+0.10 over an otherwise identical non-list passage — enough to crack the
top-15 given the measured rank gaps (facet passages previously sat just
below the cut), but not enough to outrank a genuinely more relevant
passage on base+focus alone. **0.10 is a starting value, not a constant:**
the implementer validates it against the measured pre/post rank of the
known list passages (Zarqashi p.3, Zuhayli p.813, Dalil p.293, موسوعة
pp.246–249) and tunes it in 0.05 steps, recording the measurement — see
open decision D2. The boost never promotes an off-topic list: the
topic-head gate (§1.3) is a precondition for any non-zero `list_score`,
so a hajj-pillars list cannot be boosted into a prayer answer (the exact
pollution mode the bloated-query experiment exposed).

`is_answerable` is unchanged (list score is a ranking signal, not an
answerability signal — a list of the wrong topic must not trigger
generation).

### 5.6 Trade-offs (not silently absorbed)

- **Latency:** per-request provider calls rise from 2 (1 query × 2
  providers) to up to ~10–12 (5–6 queries × 2 providers) plus ≤4 scoped
  calls and ≤8 continuation reads. Wall-clock stays ~1–2 provider
  round-trips because everything parallelises, but **Vercel Fluid Active
  CPU sums across calls** and the account is at 75% — this design spends
  more of it per request. Mitigations, in order: parallelise everything;
  skip the facet batch when the deadline is short; skip scoped/continuation
  calls when all facets are already complete; cache identical facet queries
  inside the existing 300 s in-memory cache (the service cache key already
  includes the query string, so repeated facet queries are free within a
  request burst). If CPU pressure forces a cut, cut scoped calls first,
  then expansion, never the per-facet batch.
- **Groq TPM / output-token pressure:** 24,000 chars of Arabic evidence ≈
  6,000 input tokens, plus system prompt and a long structured answer,
  against the live Groq limits (8K TPM; hidden 1,000 output-tokens/min
  cap — the known live bottleneck). One libraries request can consume most
  of a minute's TPM budget, and a 4-section answer can hit the output cap.
  Mitigations: keep the per-facet sections terse (list + one line each,
  no repetition — the prompt already forbids re-listing); if TPM errors
  appear, degrade by dropping flex slots (keep reserved list slots), not
  by failing the request. Report the observed TPM behaviour in the E2E.
- **LLM noise:** 15 passages contain the same list in several books
  (Zarqashi 8-list vs دليل الطالب 14-list for Hanbali — genuinely
  different counts, not duplicates). The prompt must instruct: one section
  per facet, cite the best source per facet, present differing counts as a
  documented difference (with citations), never merge counts from two
  sources into one sentence (the existing prompt rule already forbids
  this — keep it, and extend it to "never present two facets' lists as one
  list").

---

## 6. File / function plan

### 6.1 New modules

**`problem1_rag/libraries/lists.py`** — pure list detection (§1):
`Enumeration` dataclass; `detect_enumerations(text, *, topic)`;
`attribute_enumeration(enum, *, facet_names, retrieved_by_facet)`;
`enumeration_completeness(enum)`; decline-pattern and count-pattern tables
(as data, not per-topic code). No I/O, no imports from rag/research
(only `normalize.py`).

**`problem1_rag/libraries/facets.py`** — decomposition + orchestration (§2–§3):
`Facet`, `Decomposition` dataclasses; `detect_grouping(question)` (with the
madhhab branch reusing `_MADHHAB_NAMES` + `asks_all_madhhabs` moved here);
`facet_search_queries(search_topic, facets)` (the "عند" form);
`assemble_facet_evidence(ranked_by_facet, *, max_evidence=15)` (reserved
slots + sole-carrier rule + continuation merge);
`facets_needing_lists(evidence_by_facet, *, facets)`;
`facet_coverage_note(question, evidence_by_facet)`;
`run_facet_batch(service, queries, *, deadline, ...)` (parallel search +
merge + per-facet ranking). Imports `lists.py`, `ranking.py`, `topic.py`;
rag.py/research.py import from here — never the reverse.

### 6.2 Changed files

| File | Change |
|---|---|
| `problem1_rag/libraries/rag.py` | `answer_from_libraries`: replace the facet-expansion block with the shared decompose → per-facet batch → assemble flow (§2); use `facets_needing_lists` + `facet_coverage_note`; delete `inject_missing_school_evidence`, `schools_needing_evidence` (move the latter's callers to §3.1); move `_MADHHAB_NAMES`/`asks_all_madhhabs` to `facets.py` and re-export for compat; evidence context built from facet-grouped evidence (§2.3); grounding prompt +1 rule (one section per facet; provisional attribution wording). |
| `problem1_rag/libraries/research.py` | `compare_from_libraries` + `research_from_libraries`: same shared flow; `expand_queries` gains the ≤1-extra-query hook (§4); delete `_extend_evidence_for_missing_schools` after cutover; grouped context extended with facet headers; research's multi-query path merges with the facet batch instead of running separately. |
| `problem1_rag/libraries/ranking.py` | `RankedResult.list_score`; `rank_candidates` computes it (needs topic + optional facet — add `facet: str \| None = None` param); fusion rebalance §5.5 (`_LIST_WEIGHT = 0.10`, `_BASE_WEIGHT 0.70 → 0.60`); `to_dict` exposes `list_score` in `rank_scores`. |
| `problem1_rag/libraries/shamela.py` | **Add** `search_scoped(*, book_ids=None, book_names=None, category_ids=None, query, limit=10, difficulty="easy", cursor=None) -> ProviderSearchResult` via `_tool_call("shamela_find_scoped", …)` with the exact shapes of §0.3 (`query`/`queries`, never `keywords`); optionally add `open_many(pages, *, context=0)` for continuation pages. Document the follow-up-only contract in the docstring. |
| `problem1_rag/libraries/turath.py` | No new endpoint. `search(book_id=…)` already server-side scoped; add a thin `search_scoped` alias for the shared interface (same params shape as Shamela's, mapping to `book=`). |
| `problem1_rag/libraries/providers.py` | Add `search_scoped` to the `LibraryProvider` interface (default implementation raises `UnsupportedOperation`, as `get_page` does) so the service can call it uniformly. |
| `problem1_rag/libraries/service.py` | Add `search_in_book(query, *, source_library, book_id, limit)` passthrough to the provider's `search_scoped` (used only by the §2.4 fallback); keep `search(book_id=…)` semantics unchanged (Shamela's stays client-side filtered — the comment must say the scoped path is `search_in_book`). |
| `problem1_rag/libraries/config.py` | `max_evidence 5 → 15`; `compare_max_evidence 8 → 15`; `research_max_evidence 10 → 15`; `max_evidence_chars 12,000 → 24,000`; `compare/research_max_evidence_chars 16,000 → 24,000`; `rank_top_k 10 → 20`; new `max_facet_queries: int = 6` (`LIBRARY_MAX_FACET_QUERIES`), `list_boost_weight: float = 0.10` (`LIBRARY_LIST_BOOST_WEIGHT`), `facet_deadline_reserve_s: float = 25.0` (`LIBRARY_FACET_DEADLINE_RESERVE_S`). |
| `problem1_rag/libraries/citations.py` | `build_evidence_context`: enforce the char budget by dropping whole lowest-priority passages (never mid-enumeration truncation); support facet-grouped input + `page_range` citation lines; return the dropped count so the payload can report it. |

### 6.3 What is deliberately NOT changed

- No new endpoints (the API surface is unchanged; `decomposition` and
  `facets` are new *response fields*, not endpoints).
- No new secrets (both providers remain keyless).
- No hardcoded book lists anywhere (books enter only via stage-1 results).
- No change to the grounding rules in §7 of rag.py except the one added
  per-facet rule (§2.3); no change to `is_answerable`.

### 6.4 Test plan

**New file `problem1_rag/tests/test_libraries_lists_facets.py`** (alongside
the existing `test_libraries_*.py`):

- *Unit — list detection:* p.246 text (inline ordinals, 6 items, partial,
  declared_count None); Zuhayli p.813 (L3 count+items, 14 items, complete,
  A1 Maliki); Zarqashi p.3 (L3, 8 items, complete, unattributed → A3 only
  via provenance); Dalil p.293 (أحدها form); p.92 (L2 differences-list →
  detected as a list but `list_score` 0.0 via the topic-head gate);
  p.7375 (declines=True, no list); p.6136 (counts only → no list);
  **unlisted forms** (the preference: smart, not hardcoded): a numbered
  list with Western digits ("1. النية 2. تكبيرة الإحرام…"); a verse-style
  enumeration ("أولها الطهارة وثانيها ستر العورة…"); a colon list with no
  count ("شروط البيع: العقل، والبلوغ، والرضا"); a list inside a quotation
  (attribution = quoted book); a two-item list (partial, never complete).
- *Unit — coverage:* mention-only evidence → facet needing; one complete
  enumeration → covered; partial → needing; provisional A3 → covered with
  `attribution: provisional` (and the alternate assertion if D4 goes the
  other way — the test must encode the decided rule, see §7).
- *Unit — query building:* madhhab decomposition (with/without trailing
  "؟"); named-group extraction ("عند الشافعية والمالكية"); no-grouping
  question → single facet None; facet query form ("اركان الصلاه عند
  المالكيه").
- *Unit — assembly:* 4 facets × reserved slots in a 15-window (3 each +
  3 flex); sole-carrier protection; flex fill by global rank; continuation
  merge (p.246+p.247 → one unit, page_range "246–247").
- *Unit — ranking boost:* identical passages with/without a list differ
  by exactly the list weight; p.92-style list scores 0.0; off-topic list
  scores 0.0.
- *Mocked integration (all three paths):* fake service returning canned
  per-facet pools (including a facet whose pool is empty and one whose
  pool holds only a declining passage); assert the payload's `facets`
  array, the coverage note wording, the 15-window, and that the LLM
  prompt context is facet-grouped. Stub chat throughout — no live calls.
- *Regression:* full suite + branch harness + shared harness green
  (existing gates); the old mention-based tests that assert the retired
  behaviour are updated, not deleted silently — each changed assertion is
  listed in the implementation report.

### 6.5 Live E2E acceptance (stage 2 must run and report, with measurements)

Against live providers, stub-free except the real LLM path, exact
questions first:

1. **"ما هي أركان الصلاة حسب كل مذهب؟"** — acceptance: evidence contains
   a complete Maliki enumeration (Zuhayli p.813, 14 items) AND a complete
   Hanbali enumeration (Zarqashi p.3, 8 items, and/or دليل الطالب
   pp.293–320, 14 items) AND the موسوعة pp.246–249 general list as ONE
   merged unit; per-facet `list_status`: Maliki complete, Hanbali
   complete; Shafiʿi/Hanafi reported honestly (complete if found, else
   partial/absent with the note — **not** assumed complete). Also record:
   evidence chars vs the 24,000 budget (no truncation), per-facet query
   latencies, total request time vs the 45 s deadline.
2. **Unlisted list-questions (same shape, different topics):**
   "ما هي أركان الحج عند المذاهب الأربعة؟", "ما هي شروط صحة البيع؟",
   and "ما هي فرائض الوضوء عند المذاهب الأربعة؟" — acceptance: per-facet
   lists improve vs the pre-rebuild baseline (measured by
   `list_status` per facet, not by answer prose); at least two of the
   three show a complete enumeration for ≥2 facets.
3. **Non-list regression question** (e.g. a plain fiqh question with no
   grouping cue) — acceptance: pipeline collapses to base behaviour, no
   facet searches fired, answer quality unchanged.
4. **Vercel usage check FIRST** (75% Fluid Active CPU): one focused pass
   before the E2E, not repeated full runs; report CPU delta per request.

---

## 7. Open design decisions (the implementer must NOT guess)

- **D1 — Reserved-slot formula (§2.3):** proposed `max(2, 15 // n)` per
  facet + flex remainder. Confirm, or pick floor+flex with a different
  minimum (e.g. 2 per facet). The choice changes the 4-facet table.
- **D2 — List-boost weight (§5.5):** 0.10 is a starting value. Validate
  against the measured pre/post ranks of the four known list passages and
  tune in 0.05 steps; record the measurement in the implementation report.
- **D3 — Continuation pages (§1.5):** `shamela_open_many(context=1)` vs a
  `get_page` loop. Recommend open_many (one call); confirm the MCP
  `scope: section` behaviour live before relying on it.
- **D4 — Provisional attribution (§1.2, A3):** does it satisfy coverage?
  Recommended: yes, marked provisional. The fallback (no) leaves Zarqashi
  p.3 unusable for coverage. **Needs Mahmoud's confirmation** — do not
  guess; if unconfirmed at implementation time, implement the recommended
  rule and flag it in the report as the single assumption to verify.
- **D5 — Char budget (§5.2):** 24,000, or 30,000 if the E2E measures
  regular overflow. The E2E measurement decides; the implementer reports
  the measured evidence chars.
- **D6 — Facet-batch deadline reserve (§2.2):** keep the existing 25 s
  rule, or retune given parallel calls (e.g. 20 s, since the batch is one
  round-trip). Measure and report.
- **D7 — Scoped fallback trigger (§2.4):** exactly as specified (facet
  incomplete AND ≥1 book ID from that facet's pool). Confirm the 1-call
  bound per facet; category_ids (17/15/16/14) only as a last resort given
  the live 2-source result.
- **D8 — `expand_queries` in General (§4):** one extra LLM call per
  libraries request. If Groq TPM pressure (§5.6) bites, gate it behind
  "deadline remains > 30 s" — measure first, then decide.
- **D9 — Hanafi/Shafiʿi lists:** no complete Hanafi list passage was
  verified in probing (only the count "ستة"). If the E2E still finds none,
  the honest-incompleteness path (§3.3) applies — do NOT lower the
  completeness bar to make the acceptance pass.

---

## 8. Hard constraints (restated, non-negotiable)

- **Live retrieval ONLY** — no download, scrape, mirror, or permanent
  index of either library. In-memory per-request candidates only (the
  existing ranking boundary); the 300 s service cache holds search
  responses only.
- **No new secrets.** Both providers stay keyless.
- **No new endpoints** unless the design needs one — it does not (new
  response fields only).
- **No hardcoded book lists.** Books enter only as stage-1 results; facet
  names come from the question or the closed school set (§2.1), never from
  a topic list.
- **Nothing pushed without approval** (standing rule). Stage 2 builds on a
  branch; stage 3 verifies live before any push.

---

## Appendix — probe log (for the implementer)

- `/tmp/stage1_probe.py` — tools/list, diagnosis re-verification
  (p.92/p.7375/p.246 full pages), first scoped attempts (failed on
  `keywords` — the finding that produced §0.3), Turath scoped book=30064.
- `/tmp/stage1_probe2.py` — full `shamela_find_scoped` schema (saved to
  `/tmp/shamela_scoped_schema.json`), scoped variants A–D, p.247
  continuation, Hanbali hunt queries, book discovery.
- `/tmp/stage1_probe3.py` — scoped with correct `query`/`queries` params
  (all four variants succeed), full pages: Zarqashi p.3, موسوعة p.248,
  fatwa p.6136; Turath scoped book=803/13785/96454.
- `/tmp/stage1_probe4.py` — full pages: Zuhayli p.813, Dalil al-Talib
  p.293, موسوعة p.249.
- Note: probes ran with `NO_PROXY=localhost,127.0.0.1` because the sandbox
  `no_proxy` value containing `[::1]` breaks httpx URL parsing
  (`Invalid port: ':1]'`); the service code path is unaffected in
  production, but local probe scripts need the override.
