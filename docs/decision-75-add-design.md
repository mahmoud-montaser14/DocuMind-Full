# Decision 75-add — Notebook quick-add: file / audio / link

Requested by the user 2026-12-05 ~18:03 EET (WhatsApp, screenshot of
the LLM notebook on his phone): in the notebook view itself, add the
option to add a file, an audio file, or a link — instead of only
adding documents that are already in the library. Extension of
decision 75; the feature program (76 Audio Overview → 77 Deep
Research → 78 Flashcards → 79 imports → 80 export/share) is
unchanged. No new SQL (no new tables/RPCs): a quick-added item
becomes a normal library document and is added to the notebook
through the existing add path.

## What the user sees (notebook view, `#nb-docs` area, above the
picker list, mobile-friendly — he uses his phone)

A quick-add row with three controls:

1. **Upload file** — a button opening a file picker
   (`accept=".pdf,.txt,.wav,.mp3"`, `multiple`). A picked document
   (.pdf/.txt, max 10 MB each, same as the RAG tab) is uploaded via
   POST /qa/upload and then auto-added to this notebook. A picked
   audio file (.wav/.mp3, max 4.5 MB, same guard as the RAG tab) is
   transcribed with the existing `transcribeAudioFile` + `ragSegmentText`
   flow, the transcript is uploaded as a .txt via /qa/upload, then
   auto-added. Per-file status line in the nb-docs area; any failure
   shows a visible `.error` line (same pattern as 75-fix-2, never
   silent). If the upload succeeds but the add fails, the document
   stays in the library and the error names that.
2. **Link** — a URL text input + an "Add link" button. POST
   /notebooks/{id}/links {url}. The server fetches the page's
   readable text, saves it as a normal .txt document, and adds it to
   the notebook. Invalid URL or fetch failure → visible `.error`
   line; nothing is added.
3. The existing picker list (Add/Remove per library document) is
   unchanged.

Scope notes (state these in the reply, do not ask):
- Audio means an audio FILE (transcribed automatically). In-notebook
  mic recording is a later follow-up if he wants it.
- A link is any http(s) web page (article/docs). YouTube transcript
  import stays in decision 79 (imports).
- Quick-added documents are library documents too (they show in the
  Document Q&A tab as well as in the notebook).

## Server — new route in `problem1_rag/notebooks.py`

POST /notebooks/{notebook_id}/links, body {"url": str}:
- Auth: same `require_account_user` as the other notebook routes;
  anonymous/no-token → 503 "Notebooks are not configured." (the
  same as every other notebook write), unknown notebook → 404.
- Validate: url is a string, http(s) scheme only, length ≤ 2048;
  anything else → 400.
- Fetch the page text with a small LOCAL helper in problem1_rag
  (`_fetch_link_text`, httpx, Jina Reader `https://r.jina.ai/<url>`,
  timeout 20 s, cap the text at 4,000 chars — the same shape as the
  fetch in problem3_agent/search.py). Do NOT import problem3_agent:
  each problem stays self-contained (decision 33). Fetch failure /
  empty text / non-200 → 502 with a clear detail.
- Ingest: reuse the upload handler's ingest path in
  `problem1_rag/app.py` (`upload()` at :528, helpers
  `_read_upload_bounded`, `_save_upload_unique`). If the ingest
  logic is inline in the handler, factor a shared helper
  (e.g. `ingest_text_document(user, filename, text)`) and use it
  from both paths — do not duplicate the chunk/index/store code.
  Filename: `link_<sanitized-host>_<8-hex>.txt` (collision-checked
  like other uploads). Stored text starts with a first line
  `Source: <url>` so the origin is visible and citable.
- Add the new document to the notebook through the existing store
  add path (same as POST /notebooks/{id}/documents, including the
  50-document cap and the 409 on duplicates). Return
  {"doc_id": ...} on success.
- Errors: 400 bad URL, 404 unknown notebook, 502 fetch/ingest
  failure, 409 already in notebook / notebook full (pass the store
  message through).

## Client — `web/index.html`

- Quick-add row in the notebook view, rendered by
  `renderNotebookDocs` (or just above it), with the file input
  hidden behind the upload button and the link input + button.
- Reuse `transcribeAudioFile`, `ragSegmentText`, the /qa/upload
  multipart POST (field `files`, same as the RAG tab upload loop
  ~line 1624), and the existing add call. After each successful
  add, re-render the picker and the notebook counts
  (`renderNotebooks`).
- i18n EN+AR keys (follow the existing `nb_*` pattern): upload
  button, link placeholder, add-link button, uploading /
  transcribing status, link added, invalid link, link failed.
- Keep the layout usable on a phone (stacked, full-width buttons
  on narrow screens).

## Tests

- Server tests in `problem1_rag/tests/test_notebooks.py` (FakeSupabase
  + httpx fake for the fetch): link success ingests + adds + returns
  doc_id; bad URL → 400; unknown notebook → 404; fetch failure →
  502; cross-user → 404; duplicate link → 409.
- jsdom harness `~/workspace/test-notebooks-ui.js`: quick-add row
  renders; file upload posts + adds; link posts + adds; link
  failure shows the error and adds nothing.
- Full suite must stay green (run before push; the builder runs the
  P1 suite + jsdom and reports).

## Verification (live, after push — by the main agent)

On the Physics notebook (device 1, signed in): upload a .txt via
quick-add → count 3; upload an audio file
(`problem2_audio/sample_audio/meeting-clear.wav`) → transcript
added → count 4; paste `https://example.com` as a link → fetched
+ added → count 5; hard refresh → still 5 + thread intact. The
Physics notebook is the test bed — do NOT clean it up until this
verification is done. Keep the user's "LLM" notebook untouched.

## 75-redesign — NotebookLM-style 3-tab notebook view (added
2026-12-05 ~18:11 EET, user request with 3 NotebookLM
screenshots: "عايزه كدا")

The notebook view is restructured into three tabs, like
NotebookLM's mobile UI (RTL, Arabic first). The quick-add work
above is NOT a separate row any more — it lives inside the
Sources tab (the blue "+ إضافة مصدر" button). The server work
(/links route, ingest helper) is unchanged.

Layout (notebook view, `web/index.html`):
- Header: back arrow, notebook title, doc count. (The ⋮ menu /
  share icon in the screenshots are NOT built — no share
  feature exists yet; the mic + camera round buttons in
  screenshot 1 are NOT built either: in-notebook mic recording
  is a later follow-up, camera/OCR was excluded by the user
  earlier — Arabic OCR for scanned PDFs is out of scope.)
- Segmented tab bar (RTL order): المصادر | المحادثة | الاستوديو.
  Switching shows the matching panel; the choice is kept while
  the notebook is open. Default tab: المصادر when the notebook
  has 0 documents, المحادثة otherwise (NotebookLM behaviour).
- **Sources tab**: the doc picker list (Add/Remove per library
  document, unchanged) + the quick-add controls from above:
  a prominent blue "+ إضافة مصدر" button (opens the file
  picker: .pdf/.txt/.wav/.mp3) and the link input + "أضف لينك"
  button. When the notebook has 0 documents, show the
  NotebookLM-style empty state above the picker: "إضافة مصدر
  للبدء" + a short line ("أضف مستنداتك أو روابطك أو ملفاتك
  الصوتية، واسأل عنها أو حوّلها إلى ملخص واختبار.").
- **Chat tab**: the notebook Q&A log (unchanged) + the composer
  ("اسأل عن هذا الدفتر…", unchanged). When the thread is empty,
  show the welcome block: "👋 لنبدأ إنشاء دفتر الملاحظات…"
  + "هذه مساحتك الخاصة لفهم أشياء جديدة أو ابتكارها أو إحراز
  تقدّم فيها. أضف مصادرك، ثم اسأل عنها أو أنشئ منها محتوى
  جديداً." + 3 suggestion chips (مزيد من المعلومات حول موضوع
  جديد / إنشاء محتوى جديد / إحراز تقدّم في مشروع) — clicking a
  chip fills the composer with its text and focuses it (the
  user sends). The chips are disabled while the notebook has
  0 documents (a hint says to add a source first).
- **Studio tab**: a 2-column grid of cards. Working NOW
  (clicking runs the action; the result is appended to the
  thread and the view switches to the Chat tab to show it):
  ملخص، خطة مذاكرة، اختبار. Coming soon (disabled card with a
  "قريباً" badge — do NOT build these now): ملف صوتي
  (decision 76, next in the program), البطاقات التعليمية
  (decision 78), خريطة ذهنية، مجموعة الشرائح، التقارير،
  الفيديو، المخطط البياني. Below the grid, the line "سيتم حفظ
  نواتج الاستوديو هنا." (Outputs live in the chat thread; the
  Studio tab is the launcher.)
- The old action buttons above the composer are removed — the
  actions live only as Studio cards now. `runNotebookAction`
  and `nbBusy` stay as-is.
- i18n EN+AR keys for every new string (tabs, empty states,
  welcome, chips, studio cards, "قريباً").
- jsdom harness: tab switching (default tab by doc count),
  Sources empty state, quick-add inside Sources, chips fill
  the composer (and are disabled with 0 docs), Studio card
  click runs the action and switches to Chat, coming-soon
  cards are disabled and run nothing.
