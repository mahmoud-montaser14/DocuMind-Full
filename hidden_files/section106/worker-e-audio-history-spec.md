# §106 worker E — audio-summary hallucination + "history space full" note

- **Worker:** E. **Base:** commit `c1734b2` (?v=105 live). **Date:** 2026-12-08.
- **Reading only** in the main working tree
  (`~/workspace/goals/aspirant-league-generative-ai-intern-assessment/files/aspirant-genai-assessment/`,
  WT). No tree file edited. No live SQL. Libraries branch untouched.
- **Deliverables:** this spec + the new (currently RED) test file
  `problem1_rag/tests/test_fix106_audio_summary.py` (14 tests).
- **Sources read:** `docs/decisions.md` §97 (audio-overview items 3e/4/10)
  + §105 (streamed audio), `problem1_rag/audio_overview.py`,
  `problem1_rag/notebooks.py` (§98 F-07 machinery),
  `problem1_rag/tests/test_audio_overview.py`,
  `problem1_rag/tests/test_fix100_f07.py`, `web/index.html` (§91/§96/§98
  history + quota paths), `~/workspace/custom-skills/documind-workflow/SKILL.md`.

---

## (1) Audio summary hallucinated model versions

### Live failure

The ?v=105 live-verify audio-overview script mentioned **GPT-5.4,
Gemini 3.1 Pro, Claude Sonnet 5** — versions that do not exist (as of
the live-verify date). The exact topic/documents behind that generation
are not in the code or in `docs/decisions.md` (the live-verify report
does not record them), so the trace below is about the *mechanism*,
which is fully established from code; see "What still needs a live
check".

### Trace — where the script comes from

There is exactly **one** script-generation path, used by all three
overview endpoints:

- `POST /notebooks/{notebook_id}/audio-overview`
  (`problem1_rag/audio_overview.py`, notebook endpoint, line 629)
- `POST /notebooks/audio-overview` (topic endpoint, line 548)
- `POST /notebooks/audio-overview/stream` (§105, line 882)

all call `_script(text, lang, topic)` (`audio_overview.py:216-243`),
one `bounded_llm_call` (15 s, 1 attempt, temp 0.3,
`SCRIPT_MAX_TOKENS = 800`), with the system prompt `_SCRIPT_SYSTEM`
(`audio_overview.py:195-204`). No other file generates an overview
script (`problem3_agent/deep_research.py` has no audio-script path;
the Studio tab and the chat "اسمع الملخص" both call the endpoints
above). The context is the notebook/library text capped at
`MAX_CONTEXT_CHARS = 12000` (`notebooks.py:61`, `_notebook_context`
`:249`, `_library_context_for_topic` `:384`) — and the overview's own
8,000-char cap (`_OVERVIEW_MAX_CONTEXT_CHARS`, `notebooks.py:105`).

### Why it invents versions — three compounding causes

1. **The grounding instruction is generic.** `_SCRIPT_SYSTEM`
   (`audio_overview.py:195-204`) says only *"Use ONLY the documents
   below; do not add facts from outside them, and if the documents
   disagree, say so."* That sentence was already in place when the
   live hallucination happened. A model asked to survey "the latest
   AI models" (or any topic whose documents name model *families* —
   GPT, Gemini, Claude — without versions) treats a plausible-looking
   version number as fluent completion, not as "a fact from outside".
   Temperature 0.3 does not prevent this; it only makes the invented
   version *consistent-sounding*.
2. **No post-generation check exists on this path.** The notebook
   summary path runs `_mark_unsourced_numbers(reply, text)`
   (`notebooks.py:544-548`). The audio path returns `_script()`'s
   reply verbatim (`_overview_response`, `audio_overview.py:260`;
   stream `done` event carries the same `script`). Nothing ever
   compares the script's claims against the context it was given.
3. **Even the existing check would not have caught it.**
   `_mark_unsourced_numbers` (`notebooks.py:1220-1271`) *explicitly
   exempts version-like tokens*: `"1.2.3" is version-like` and is
   returned unmarked (`notebooks.py:1255-1260`). And its number
   matcher `_number_sourced` (`notebooks.py:1178-1200`) checks the
   bare number only — it would call `"5"` sourced when the context
   says `"5.4"`. So reusing that helper for audio would be wrong
   twice over: versions are exactly what it skips, and its match is
   too loose for a name+version pair.

A fourth contributor, unprovable from code: the 12,000/8,000-char
truncation can cut the passage that *does* state a version, so even
a faithful model can only guess. The fix below checks the version
against the context **as sent to the model**, which is the honest
scope: a version true in the full document but truncated out of the
prompt is dropped, not asserted.

### Fix design — ground it or drop it (no version list)

His preference rules out the obvious wrong fix: **no hardcoded list
of "real" model versions** — it rots the day a new model ships, and
it is a pattern list of exactly the kind he rejects. The fix is a
grounding rule, in two layers (prompt + deterministic guard, so a
prompt the model ignores is still caught):

1. **Prompt layer:** one sentence in `_SCRIPT_SYSTEM` — a version
   number may be stated only when it appears verbatim in the
   documents; otherwise name the model/product with no version.
2. **Deterministic guard layer:** new helper
   `_drop_unsourced_versions(script, context_text)` in
   `audio_overview.py`, applied inside `_script()` — the single
   choke point shared by all three endpoints (and the cache, which
   stores the already-cleaned script). Rule: a *version mention* is
   a name+number pair; it is sourced iff that exact pair appears in
   the context (case-insensitive, hyphen/space-insensitive, so
   docs `Atlas-7.3` source script `Atlas 7.3`). If unsourced, drop
   the number (and an attached `v`), keep the bare name.
   A spoken script must **not** carry the `(غير موثّق)` mark — the
   TTS would read it aloud — so unsourced versions are *dropped*,
   not marked. That is the deliberate difference from §100 F-07.

Version-mention definition (intent-based, no model names):

- **Dotted** `\d+(\.\d+)+` (e.g. `7.3`, `7.3.1`) attached to a
  capitalised Latin name (`GPT-5.4`, `Gemini 3.1`, `Atlas v9.1`) or
  to the word `version` / `الإصدار` — matched at any position
  (a dotted number is never a count or a year).
- **Bare integer** (1–3 digits, e.g. `Sonnet 5`, `Beacon 2`)
  immediately after a capitalised Latin name — matched only
  mid-sentence, never sentence-initial (at a sentence start the
  capital is positional, not a proper noun: `In 99 cases` is not
  a version claim). The word `version` itself is exempt from the
  sentence-initial skip (`Version 9.1 …` is a version claim
  wherever it stands). 4+-digit bare integers are never versions
  (years, counts).
- **Not** version mentions, and never touched: a bare integer
  after a lowercase word (`waited 21 days`), a bare integer with
  no name, a year (`in 2024`).
- **Empty context → return the script unchanged** (same fail-open
  convention as `_mark_unsourced_numbers`; the endpoints never
  call the guard with empty context — an empty notebook 400s
  first).
- **Idempotent** (applying twice changes nothing).

Known limitations (honest, not hidden):

- A bare-integer version at the very start of a sentence
  (`Sonnet 5 leads the field.`) survives the guard — the prompt
  rule is the only defence there. (Dotted versions at sentence
  start are still caught.)
- Arabic-Indic digits (`٧٫٣`) and a standalone `v9.1` with no
  name are not matched; the model emits Latin digits for
  versions in practice.
- A capitalised name + small integer in ordinary prose
  (`Atlas 3 reports`) is read as a version claim; if the pair
  is absent from the context the number is dropped, leaving
  `Atlas reports` — less specific, never false.
- Do **not** "fix" this by reusing `_number_sourced` from
  `notebooks.py`: it matches `"5"` inside `"5.4"` and therefore
  cannot judge a name+version pair.

### Exact edit specs (audio)

**Edit A-1 — prompt rule.** File `problem1_rag/audio_overview.py`,
anchor `_SCRIPT_SYSTEM` (lines 195-204).

Old:

```python
_SCRIPT_SYSTEM = (
    "You write spoken audio overviews of a set of documents. "
    "Write in {lang}, in a warm spoken style, as if you are "
    "talking the listener through the documents — no headings, "
    "no bullet lists, no markdown, no stage directions.{terms} "
    "Cover the main ideas in the order a listener would follow "
    "them, about 300-450 words (2-4 minutes spoken). Use ONLY "
    "the documents below; do not add facts from outside them, "
    "and if the documents disagree, say so."
)
```

New (only the last sentence changes; everything else byte-identical):

```python
_SCRIPT_SYSTEM = (
    "You write spoken audio overviews of a set of documents. "
    "Write in {lang}, in a warm spoken style, as if you are "
    "talking the listener through the documents — no headings, "
    "no bullet lists, no markdown, no stage directions.{terms} "
    "Cover the main ideas in the order a listener would follow "
    "them, about 300-450 words (2-4 minutes spoken). Use ONLY "
    "the documents below; do not add facts from outside them, "
    "and if the documents disagree, say so. State a model, "
    "product or software version number only when it appears "
    "verbatim in the documents below; otherwise name the model "
    "or product without any version number — never guess, "
    "complete or update a version."
)
```

**Edit A-2 — the guard (new code).** File
`problem1_rag/audio_overview.py`, insert immediately after
`_SCRIPT_SYSTEM` (before the `SCRIPT_MAX_TOKENS` comment block).
`re` is already imported at module top; no new import needed.

```python
# §106 (worker E): versions are the one claim the generic
# "only the documents" rule never held — live, the script
# asserted GPT-5.4 / Gemini 3.1 Pro / Claude Sonnet 5, none of
# which exists. A spoken script cannot carry the
# "(غير موثّق)" mark (the TTS would read it aloud), so an
# unsourced version is DROPPED, not marked: the bare name
# stays, the number goes. The check is the name+number PAIR
# against the context the model actually saw — never a list of
# real versions (that list rots), never the bare number alone
# (_number_sourced in notebooks.py would call "5" sourced
# when the context says "5.4", and it exempts multi-dot
# versions outright).
_VERSION_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?P<name>(?:[A-Z][A-Za-z0-9]*(?:[ -][A-Z][A-Za-z0-9]*)?)"
    r"|version|الإصدار)"
    r"[ -]*v?"
    r"(?P<num>\d+(?:\.\d+)+|[0-9]{1,3})"
    r"(?!\d)(?!\.\d)")


def _norm_version_text(text: str) -> str:
    """Lowercase, hyphens to spaces, single spaces — so docs
    "Atlas-7.3" and script "Atlas 7.3" are the same pair."""
    return re.sub(r"\s+", " ",
                  (text or "").replace("-", " ").lower()).strip()


def _drop_unsourced_versions(script: str,
                             context_text: str | None) -> str:
    """Return `script` with every version number the context
    never states (as a name+number pair) removed; the bare
    name stays. A dotted number (7.3, 7.3.1) after a name is
    always a version claim; a bare integer (Sonnet 5) only
    mid-sentence — at a sentence start the capital is
    positional ("In 99 cases" is not a version), except the
    word "version" itself, which is a version claim anywhere.
    4+-digit bare integers (years, counts) are never versions.
    No context means no check: the script returns unchanged
    (the _mark_unsourced_numbers convention — the endpoints
    never call this with empty context). Idempotent."""
    if not script or not context_text:
        return script
    flat = _norm_version_text(context_text)

    def _replace(m: re.Match) -> str:
        name, num = m.group("name"), m.group("num")
        if "." not in num and name.lower() not in (
                "version", "الإصدار"):
            before = script[:m.start()]
            if before.strip() == "" or re.search(
                    r"[.!?؟]\s*$", before):
                return m.group(0)
        pair = _norm_version_text(name + " " + num)
        if re.search(r"(?<!\w)" + re.escape(pair)
                     + r"(?!\w)(?!\.\d)", flat):
            return m.group(0)
        return name

    return _VERSION_RE.sub(_replace, script)
```

**Edit A-3 — apply the guard.** File `problem1_rag/audio_overview.py`,
anchor `_script()` return (line 243). This is the only call-site
change needed: both non-stream endpoints go through
`_overview_response` → `_script()`, and the stream endpoint calls
`_script()` directly, so all three are covered; the cache stores
the cleaned script.

Old:

```python
        budget_s=15.0, temperature=0.3, max_tokens=SCRIPT_MAX_TOKENS)
    return (reply or "").strip()
```

New:

```python
        budget_s=15.0, temperature=0.3, max_tokens=SCRIPT_MAX_TOKENS)
    script = (reply or "").strip()
    # §106 (worker E): ground it or drop it — a version the
    # documents never state (as a name+number pair) loses its
    # number; the bare name stays. The prompt rule alone did
    # not hold live.
    return _drop_unsourced_versions(script, text)
```

No change to `_overview_response`, `_stream_audio_events`, the cache,
or any client code. No migration, no new endpoint, no new dependency.

### Tests

New file `problem1_rag/tests/test_fix106_audio_summary.py`
(14 tests, LLM + synthesis stubbed, zero live calls; fixtures copied
from `test_audio_overview.py` — FakeSupabase + stubbed `ao.llm.chat`).
Test content is invented models (Atlas / Beacon / Meridian / Kestrel)
plus one test in the shape of the live failure, so the suite proves
generalisation, not memorisation of the live strings:

- Unit (10): live-shape versions dropped/names kept; invented-model
  dotted + bare + absent-product versions dropped; sourced dotted
  and bare versions kept; hyphen/space spelling counts as sourced;
  multi-dot `7.3.1` dropped (the case `_mark_unsourced_numbers`
  exempts); `version 9.1` keeps the word, drops the number;
  `v9.1` drops with the number; ordinary numbers/years untouched;
  empty context returns unchanged; idempotent.
- Prompt (1): the system prompt contains the version + verbatim rule.
- End-to-end (3): notebook endpoint, topic endpoint and stream
  endpoint all return the cleaned script (sourced `Beacon 2` intact,
  `21 days` / `2024` intact).

**Verification run (pre-fix, expected RED):**
`HF_HUB_OFFLINE=1 ~/aspirant-venv/bin/python -m pytest problem1_rag/tests/test_fix106_audio_summary.py -q -p no:cacheprovider`
→ **14 failed in 1.40 s.** Failure reasons checked individually and
all as designed: 10 unit tests `AttributeError: module
'problem1_rag.audio_overview' has no attribute
'_drop_unsourced_versions'`; prompt test asserts `"version"` is in
the system prompt (it is not — the prompt printed in the failure is
the old one verbatim); endpoint tests return the stubbed script
verbatim with the hallucinated versions. No fixture errors. The
coordinator implements edits A-1–A-3 and re-runs; the suite must go
14/14 green, plus the neighbouring `test_audio_overview.py` file
must stay green (the guard must not change any existing script —
existing fixtures use no version numbers).

---

## (2) "History space full" note

### What appeared

Arabic note in the recent-chats box:
`مساحة سجل المحادثات ممتلئة — تم حذف أقدم المحادثات لإفساح المجال.`
— "History storage is full — the oldest chats were removed to make
room." English twin at `web/index.html:1796`, Arabic at `:2281`
(i18n key `storage_quota`). Counts afterwards matched exactly
(88 → 94 with 6 test chats → 88 after deleting exactly those 6), so
**no net loss was observed live**.

### Evidence — the string, the trigger, and what it can delete

The note is shown only by `showQuotaWarningOnce()`
(`web/index.html:4079-4085` — once per page load, via
`showRecentError(t("storage_quota"))` into the `#recent-chats`
error box). It has exactly **two** call sites:

| Call site | What actually happens there | Does the message tell the truth? |
|---|---|---|
| `storeChats()` quota catch, `web/index.html:4047-4058` | A `localStorage.setItem` throws (quota error, or any set error). Retry writes only the first 20 threads with messages trimmed to the last 50 (`chats.slice(0, 20)`, `:4052`); the index is rewritten to those 20 ids (`:4054`). Threads past 20 drop out of the index — `loadStoredChats()` (`:4016-4040`) reads the index only, so they vanish from the local view. | **Yes, in this path** — oldest local threads are removed from the index. But note two mitigations: (a) their per-thread keys are **never** `removeItem`d — the catch only removes the legacy single key (`chatsKey()`) — so the bytes stay in localStorage, orphaned but recoverable by re-adding their ids to the index; (b) the retry usually succeeds because of the *message trimming*, not the eviction — evicting ids from the index barely frees space while the per-thread records stay. |
| `storeChatThread()` catch, `web/index.html:4073` — `try { localStorage.setItem(chatThreadKey(id), JSON.stringify(rec)); } catch (e) { showQuotaWarningOnce(); return; }` | The single-thread write fails; the function returns. **Nothing is deleted, nothing is evicted, nothing is retried.** This is the per-turn save path (`saveCurrentChat`, `:4149`), i.e. the path that fires on ordinary chatting. | **No — the message is false here.** It claims the oldest chats were deleted when nothing was deleted at all; the current thread simply was not saved locally. |

`storeChats()` itself is called from open/pull/delete/restore paths
(`:4342`, `:4370`, `:4385`, `:4529`, `:4583`, `:4853`, `:5321`,
`:5346`, `:6053`, `:6230`); the quota catch fires only on a real
`setItem` throw. `CHATS_MAX = 100` (`:3969`) is, since §98 (F-27/F-30),
*only* the server page size — the comment at `:3962-3968` says so
explicitly, and the pull merge stores the merged list whole with
"no slice" (`:4852-4853`). The §91 tombstone prune (`:3988-3992`)
deletes only *tombstone entries* older than 90 days, never chats.

### Verdict — server safe; local auto-delete real but bounded; message lies on one path

- **No server auto-delete exists.** No code path in the quota
  handling calls any DELETE endpoint. The only server DELETEs are
  user-initiated: `deleteChat()` (`:4376`, after a confirm dialog),
  bulk delete (`:5328`), notebook-thread delete on notebook delete
  (`:6053`). `syncChatToServer()` (`:4674-4702`) only PUTs the one
  open thread; `pullChatsFromServer()` (`:4705+`) only PUTs unsynced
  local chats *up* and merges the server list *down* — it never
  deletes server rows, and a local trim is repaired by the next pull
  for every chat that is synced (the server list drives the merge).
- **Local auto-delete is real, but only in the `storeChats` path,
  only from the local index, and only on a genuine quota error.**
  The at-risk set is narrow: *unsynced* local-only threads past
  the newest 20 — a synced thread is recoverable from the server;
  an unsynced one exists only in localStorage, and after eviction
  its only trace is an orphaned per-thread key. The live counts
  matching exactly is consistent with the warning having fired on
  the `storeChatThread` path (nothing deleted), or with a transient
  quota error later repaired by a pull — code alone cannot tell
  which; see "live check still owed".
- **The message is therefore wrong in the common case:** it
  asserts a deletion on a path that deletes nothing, and it never
  says *how many* were deleted on the path that does. Given the
  2026-12-07 bulk-delete incident, a storage message that cries
  deletion when none happened (or hides the count when it did) is
  exactly the wrong failure mode. **A fix spec is warranted**
  (this is the "real auto-delete risk" branch of the task) — spec
  below, not implemented by this worker (my authorised code write
  is the audio test file only).

### Exact edit specs (history) — for the coordinator, not applied here

**Edit H-1 — honest message for the no-deletion path.**
File `web/index.html`, line 4073. New i18n keys `storage_save_failed`
(EN + AR, next to `storage_quota` at `:1796` / `:2281`).

Old:

```js
  try { localStorage.setItem(chatThreadKey(id), JSON.stringify(rec)); } catch (e) { showQuotaWarningOnce(); return; }
```

New:

```js
  try { localStorage.setItem(chatThreadKey(id), JSON.stringify(rec)); } catch (e) { showQuotaSaveFailedOnce(); return; }
```

with a new function beside `showQuotaWarningOnce()` (`:4079`):

```js
let _quotaSaveFailedWarned = false;
function showQuotaSaveFailedOnce() {
  if (_quotaSaveFailedWarned) return;
  _quotaSaveFailedWarned = true;
  try { showRecentError(t("storage_save_failed")); } catch (e) {}
}
```

and i18n (EN `:1796`, AR `:2281`):

- EN `storage_save_failed`: `"History storage is full — this chat was not saved on this device. Nothing was deleted; your chats on the server are unaffected."`
- AR `storage_save_failed`: `"مساحة تخزين السجل ممتلئة — لم تُحفظ هذه المحادثة على هذا الجهاز. لم يُحذف شيء، ومحادثاتك على الخادم لم تتأثر."`

**Edit H-2 — stop the blind newest-20 eviction in `storeChats()`.**
File `web/index.html`, lines 4047-4058 (the `catch (e)` block of
`storeChats`). Replace it with, in order: (1) retry trimming message
bodies only, keeping **every** id; (2) only if that still fails,
evict the **oldest SYNCED** threads one at a time until the write
succeeds — a synced thread is recoverable from the server on the
next pull, an unsynced one is not, so unsynced threads are **never**
evicted; (3) report the exact number evicted. `showQuotaWarningOnce`
gains a count parameter; when the count is 0 it uses a new key
`storage_quota_none` ("History storage is full — nothing was
deleted. Free up space on this device; your chats are safe on the
server." / "مساحة سجل المحادثات ممتلئة — لم يُحذف شيء. حرّر مساحة على
هذا الجهاز؛ محادثاتك آمنة على الخادم."), and the existing
`storage_quota` string gains a `{n}` count
("… — {n} oldest synced chats were removed from this device… They
are still on the server." / "… — تم حذف {n} من أقدم المحادثات
المتزامنة من هذا الجهاز… وما زالت موجودة على الخادم.").

Old (verbatim, `:4047-4058`):

```js
  } catch (e) {
    // §96 (P2-15): a quota error used to swallow history
    // silently. Evict the oldest threads, then trim messages,
    // and retry; if even that fails, warn once honestly.
    try {
      const trimmed = chats.slice(0, 20).map((c) => Object.assign({}, c, { msgs: (c.msgs || []).slice(-50) }));
      for (const c of trimmed) { if (c && c.id) localStorage.setItem(chatThreadKey(c.id), JSON.stringify(c)); }
      localStorage.setItem(chatIndexKey(), JSON.stringify({ activeId: (data && data.activeId) || null, ids: trimmed.map((c) => c.id).filter(Boolean) }));
      try { localStorage.removeItem(chatsKey()); } catch (e2) {}
      showQuotaWarningOnce();
    } catch (e2) { showQuotaWarningOnce(); }
  }
```

New:

```js
  } catch (e) {
    // §106 (worker E): a quota error used to drop every local
    // thread but the newest 20 from the index — including
    // UNSYNCED threads, whose only copy is local — while the
    // message claimed it even when nothing was deleted. New
    // order: (1) trim message bodies only, keep every id;
    // (2) only if that still fails, evict the OLDEST SYNCED
    // threads one at a time until the write succeeds — a
    // synced thread is recoverable from the server on the
    // next pull, an unsynced one is not, so unsynced threads
    // are NEVER evicted; (3) report the exact number evicted.
    // Evicted threads' per-thread keys are left in place
    // (orphaned but recoverable), as before.
    try {
      const trimmed = chats.map((c) => Object.assign({}, c, { msgs: (c.msgs || []).slice(-50) }));
      for (const c of trimmed) { if (c && c.id) localStorage.setItem(chatThreadKey(c.id), JSON.stringify(c)); }
      localStorage.setItem(chatIndexKey(), JSON.stringify({ activeId: (data && data.activeId) || null, ids: trimmed.map((c) => c.id).filter(Boolean) }));
      try { localStorage.removeItem(chatsKey()); } catch (e2) {}
      showQuotaWarningOnce(0);
    } catch (e2) {
      try {
        const sorted = [...chats].sort((a, b) => (a.updated || 0) - (b.updated || 0));
        let kept = [...chats];
        let evicted = 0;
        for (const victim of sorted) {
          if (kept.length === 0) break;
          if (!victim.synced) continue;
          kept = kept.filter((c) => c.id !== victim.id);
          evicted++;
          try {
            for (const c of kept) { if (c && c.id) localStorage.setItem(chatThreadKey(c.id), JSON.stringify(c)); }
            localStorage.setItem(chatIndexKey(), JSON.stringify({ activeId: (data && data.activeId) || null, ids: kept.map((c) => c.id).filter(Boolean) }));
            try { localStorage.removeItem(chatsKey()); } catch (e3) {}
            break;
          } catch (e3) { /* still over quota: evict the next oldest synced thread */ }
        }
        showQuotaWarningOnce(evicted);
      } catch (e3) { showQuotaWarningOnce(0); }
    }
  }
```

And `showQuotaWarningOnce()` (`:4079-4085`) becomes:

```js
let _quotaWarned = false;
function showQuotaWarningOnce(evicted) {
  if (_quotaWarned) return;
  _quotaWarned = true;
  try { showRecentError(evicted > 0 ? t("storage_quota", { n: evicted }) : t("storage_quota_none")); } catch (e) {}
}
```

Tests the coordinator should add with H-1/H-2 (harness, jsdom —
no harness check covers `storage_quota` today): quota error on a
single-thread save shows `storage_save_failed` and deletes nothing;
quota error on a whole-store save keeps all ids when message-trimming
suffices; when eviction is unavoidable it evicts oldest *synced*
first and never an unsynced thread; the shown message states the
exact evicted count. The `t()` interpolation `{n}` already exists
(e.g. `t("recent_delete_q", { title: … })`).

**No code change is proposed for the server side** — there is no
server auto-delete to fix, and the pull merge already repairs a
local trim from the server list for synced chats.

---

## What still needs the parent's live check

1. **Audio, live (after the §106 push):** a real audio overview on a
   topic whose documents *do* state a version (e.g. a doc saying
   "Beacon 2" — or any real doc with a real version) must keep that
   version in the script, and a topic whose docs name families
   without versions must produce bare names with no invented
   numbers. Also confirm the spoken audio contains no mark text
   (nothing to hear — the guard drops, it does not annotate).
   Code cannot prove the live model obeys the new prompt sentence;
   the guard is the part that is provable, and it is covered by the
   14 tests.
2. **History, live (before any H-1/H-2 push, on his phone or the
   cloud browser):** which path fired at ?v=105 is not decidable
   from code. Check DevTools → Application → Local Storage size
   and any `QuotaExceededError` in the console; compare the local
   index count against the server total (`GET /chat/sessions/meta`
   `total`); and specifically check whether any *unsynced*
   local-only chat is missing from the server. If a local-only
   thread ever does go missing from the index, its per-thread key
   (`documind-thread:<id>`) is still in localStorage — recoverable
   by re-adding the id to the index key; do **not** clear app data
   until that check is done (the 6-chats question is still open).
3. **Coordinator:** implement edits A-1–A-3, run the new test file
   (must be 14/14) + neighbouring `test_audio_overview.py` green;
   decide H-1/H-2 (spec above, unimplemented) and add the harness
   checks named there. No live SQL is needed for either item.
