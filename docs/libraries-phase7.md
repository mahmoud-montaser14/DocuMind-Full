# DocuMind — Live Multi-Library Arabic RAG: Phase 7

**Date:** 2026-12-08 · **Branch:** `libraries-shamela-turath` ·
**Base:** Phase 6 (`c3df720`, on `3d5a502` → `d6ece7d` → `973356c` → `c1734b2`) ·
**Status:** frontend integration implemented and tested in a
branch-local jsdom harness; no push (per task).
**Spec:** `~/workspace/user/files/Docu-mind-to-hero.md` (§12
frontend integration, §6 citation display).

Live-only, as before: the UI drives the phase 2–6 endpoints
and renders exactly what the server returns. No URL is ever
constructed, no citation metadata is ever invented, and no
provider status is ever faked.

---

## 1. Files created / modified

| File | What |
|---|---|
| `web/index.html` | **Modified.** Libraries pill + bar, scope/mode selectors, provider indicators, routing, message rendering, CSS, i18n keys (§2–§5). +551/−6, no existing key or behaviour changed. |
| `test-libraries-ui.js` | **New.** Branch-local jsdom harness, 41 checks (§6). |
| `docs/libraries-phase7.md` | This file. |

No Python touched, no existing test deleted or weakened, no
new dependency. No live SQL, no secrets, no deletions of real
data. Main branch untouched; no push (per task).

---

## 2. UI inventory — where each control lives

All inside the existing chat tool (`#tool-chat`), reusing the
existing design system (`.composer-pill`, `.source-selector`
segmented control, theme variables, `t()` i18n, `esc()`/`md()`
rendering, `api()` fetch helper, `addChatMsg`/`addChatTyping`).

| Control | Location |
|---|---|
| Libraries toggle pill `#pill-libraries` (`aria-pressed`, book icon) | `#chat-pills`, after the DeepThink pill, before the source selector. |
| Libraries bar `#libraries-bar` | Direct child of `.composer-main`, after `#chat-pills` (same placement rule as the effort picker — never clipped by the scrolling pills row). |
| Library scope selector `#lib-scope-selector` | Bar, row 1. Segmented radiogroup reusing `.source-selector` / `.source-seg`: all / shamela / turath. Default `all`. |
| Search-mode selector `#lib-mode-selector` | Bar, row 2. Same component: question / compare / research. Default `question`. |
| Book filter `#lib-book-id` | Bar, row 2, after the mode selector. Plain text input, `book_id`, optional, not persisted. |
| Provider indicators `#lib-provider-status` | Bar, row 3. One dot + name + status per library. |
| Partial-failure warning `.lib-warning` | Inside the bot message, above the citations. |
| Citation / scholar cards `.lib-cite` | Inside the bot message (`libMessageHtml`, via `buildMessageNode`). |
| Comparison sections `.lib-section` | Inside the bot message, spec §8 canonical heading order. |
| Research themes / bibliography | Inside the bot message (themes, then group cards, then `.lib-subhead` bibliography, then `coverage_note`). |

**Five modes / three-way selector preserved.** Libraries is a
routing override for the *next message only*, not a sixth mode
and not a fourth source segment. While the toggle is ON the
source selector is hidden (the same precedent as Documents
mode §100 Fix 2 and deep_research) and the DeepThink pill is
hidden too (the libraries endpoints take no deepthink flag —
a visible pill that changes nothing would be an inert
control). The stored source pick is kept, not lost: switching
Libraries off restores the selector with its previous pick
(harness checks 36–37). The mode slider, the five modes, and
all existing routing are untouched — a normal send with
Libraries off still goes to `/agent/chat` (check 38).

**State (localStorage, same pattern as the source selector):**
`documind-libraries` (`on`/`off`), `documind-lib-scope`,
`documind-lib-mode`. The book filter is a one-off per question
and is deliberately NOT persisted.

**Accessibility:** both new radiogroups are `role=radiogroup`
with `aria-checked` segments and the §96 (P2-7) RTL-aware
arrow-key navigation; `aria-label`s are translated in
`applyLangText` (same `setAria` pattern as the source
selector); the provider line is `aria-live="polite"`.

---

## 3. Endpoint wiring

`routeText` checks `libActive` first (same detour pattern as
the Documents pill) and calls `sendLibraries(text, …)`. The
thread's mode is stamped on the reply; the mode itself is
never rewritten. The typing indicator is the existing
`addChatTyping` — no fabricated loading progress.

| Bar mode | Request | Response handling |
|---|---|---|
| question | `POST /qa/ask` `{question, scope: {type: "libraries", source_scope, book_id}}` | Answer text + `citations` + `retrieved` + `libraries.providers` / `partial_failure` → `lib: {kind: "question", …}` |
| compare | `POST /libraries/compare` `{question, source_scope, book_id?, limit: 10}` | `comparison` + `sections` + `groups` + `citations` + `retrieved` + `disagreement_found` → `lib: {kind: "compare", …}` |
| research | `POST /libraries/research` `{topic, source_scope, book_id?, max_searches: 5, max_candidates: 20}` | `summary` + `themes` + `groups` + `bibliography` + `coverage_note` → `lib: {kind: "research", …}` |

The structured payload rides on the message as `m.lib`
(JSON-serialisable, so it survives the stored-thread reload
and re-renders on a language switch). Library citations are
deliberately NOT passed as `m.citations` — the existing
`.cite` line runs `formatCitation`, which expects `doc_id` /
`chunk_id` and would render library citations as empty names.

**Provider indicators:** fetched once when the bar opens —
`GET /libraries/providers` (enabled flags) + `GET /libraries/health`
(`ok` / `error` / `disabled` per provider). A failed check
shows `lib_providers_error` ("Could not check provider
status.") — never fake dots. After every libraries answer,
the response's `providers` map refreshes the dots without
another round trip (`success` → ok, any other reported status
→ error).

**Partial failure:** when `partial_failure` is true, the
message carries a `.lib-warning` naming the provider(s) whose
status is not `success`. No names → no warning (a provider is
never named down without the response saying so). Both down →
the `lib_partial_all` text (there is no "other library" then).

**Citations (spec §6, §10):** each card shows evidence ID
(`L<n>`), book title, author, volume (`lib_volume` / the
provider's `volume_label`), page (printed page preferred),
edition — or the server's `edition_note`, or the
`lib_edition_missing` fallback ("Edition data unavailable" /
"بيانات الطبعة غير متاحة") — publisher, editor (groups),
library name, and a status badge: **Verified** (green edge) /
**Incomplete citation** (amber) / **Citation unavailable**
(red). The passage excerpt under a citation comes from
`retrieved[n-1]` — the backend assigns evidence IDs
positionally (`citations.py`: index 0 → `L1`) and all three
endpoints return the same evidence order in `retrieved`.
Excerpts are the provider's verbatim text, truncated to 600
chars for display only (with "…"), never presented as the
full page. Compare group cards show each passage with its own
`[L<n>]`, volume, page and link; editions are never merged
(the grouping key already carries the edition — phase 6).

**Source links:** rendered ONLY when the server returned a
well-formed `http(s)` URL for that exact result
(`libSafeUrl`). Nothing is ever constructed from a book id,
page or title — a citation with no `source_url` renders no
link at all (harness checks 23, 27, 39).

**Empty / error states:** no citations and no generated text
→ the `lib_empty` note ("No passages were found in the
selected libraries…"); a failed request → a bot message with
`lib_error` + the server's safe message. The server's own
abstention / no-results answer text is rendered as-is when
present.

**i18n:** 30 new `lib_*` keys added to both the `en` and `ar`
dicts (before `mode_scope_label`); no existing key was
changed. `chatSourceLabel` gains `libraries: t("lib_pill")`
so libraries answers wear the "Libraries" / "المكتبات" badge.

---

## 4. Tests

### Branch-local harness — `test-libraries-ui.js` (new)

Run from the clone root: `node test-libraries-ui.js`
(default path is the clone's `web/index.html`). jsdom from
`~/workspace/test-harness/node_modules/jsdom`, fake `fetch`
stubbing the libraries endpoints + `/agent/chat` + `/config` +
`/agent/modes` (modeled on the shared
`~/workspace/test-notebooks-ui.js` approach, which targets the
main working tree and was NOT modified — it would fail on
main, which lacks this feature).

| Result |
|---|
| **41 passed, 0 failed** |

Coverage: pill renders + opens the bar (1–6), providers
fetched on open + down provider shown honestly (7–10), scope
selector renders/switches/persists (11–13), mode selector
renders/switches/persists (14–15), book filter present (16),
compare POST body + per-scholar cards + sections +
disagreement note + edition note + verified-only links
(17–23), question POST scope + verified/partial distinction +
link rules + excerpt + partial warning (24–29), research POST
+ themes + bibliography + coverage note (30–33), empty state
(34), error state (35), toggle-off restores the source
selector (36), three-way selector still switches (37),
libraries-off send goes to `/agent/chat` (38), no fake URLs
anywhere in the log (39), provider-check failure shows an
honest error on a fresh DOM (40). Check 26b pins the edition
fallback when a citation has neither edition nor edition note.

One harness-caught issue (fixed during this phase, not after):
the first run was 39/40 — check 22 expected the English
fallback in a compare card, but the server's `edition_note`
(Arabic "بيانات الطبعة غير متاحة") is the correct rendering
there; the check was corrected to assert the server note, and
the English fallback is now pinned on a question citation
(check 26b), which has no `edition_note` field.

### Other verification

- Inline script parses: `node --check` on the extracted
  `<script>` block — OK.
- Shared main harness (`~/workspace/test-notebooks-ui.js`)
  run read-only against the branch file — **477 passed, 6
  failed** (482, 484, 485, 486, 487, 488). The same harness
  against the main working tree gives 479 passed, 4 failed
  (485–488). The pristine branch file (my change stashed,
  `git stash` round-trip) gives the identical 477/6 — so this
  phase introduces **zero regressions**. The 6 failures are
  pre-existing base divergence, not this change: 482/484 are
  §106 SSE checks for streaming code that exists on main but
  not on this branch's base (`c1734b2` predates §106), and
  485–488 (history-quota §106) fail on main too.
- No Python touched → no Python tests run. Full suite NOT run
  here — the final phase runs it (per task).

---

## 5. Deferred items (NOT decided here)

* **`/qa/ask` streaming for libraries turns** — phase 5
  already notes the answer rides in `done` only (no token
  streaming). The libraries send uses the non-stream
  `/qa/ask` (like the file+question fallback path), so there
  is no streaming regression — but also no token-by-token
  display for libraries answers. A streaming libraries turn
  is a phase-8 follow-up if wanted.
* **`/libraries/read` in the UI** — the endpoint exists
  (phase 2–3) but no UI calls it: citations link out to the
  provider instead. A "read full passage" action on a
  citation card would be the natural next step.
* **`/libraries/search` raw-results view** — the UI only
  exposes the grounded question / compare / research flows.
  A bare passage browser (no LLM answer) was not built; the
  endpoint is available for it.
* **Inline `[L<n>]` markers are not clickable** — they render
  as plain text in the answer (same as the existing
  `[doc#…]` markers); the structured list below maps each ID
  to its card. Click-to-scroll to the card is a small
  follow-up.
* **Provider status is fetched once per bar-open** (plus
  per-answer refresh from the response map). There is no
  background polling — a provider going down mid-session
  only surfaces on the next answer's warning, which is the
  honest behaviour, not a staleness bug.

---

## 6. Open questions (owed — not decided here)

1. **Turath sub-library question** (from phases 2–3, still
   open): all three sub-libraries are searched; OCR results
   still cannot be flagged. Unchanged by this phase.
2. **Turath per-page deep link** — unverified; book-level URL
   still used for every Turath citation (phase 2–3). The UI
   renders exactly the URL the server returns, so a future
   per-page link needs no UI change.
3. **`/qa/ask` libraries scope + DeepThink** — DeepThink is
   hidden while Libraries is on (the endpoints take no
   deepthink flag). If the backend later accepts a reasoning
   flag for libraries turns, the pill hiding in `applyModeUI`
   is the one line to revisit.
4. **Libraries + tutor/writing modes** — the toggle is a
   routing override in every mode (including tutor). That
   matches the §100 rule that search works in tutor/writing,
   but whether a libraries answer inside a tutor thread
   should carry tutor constraints is a product decision, not
   taken here.
