# DocuMind tiny-voca web assets — orphan branch `tts-assets`

This branch holds the large binary assets for the DocuMind website's
in-browser Egyptian TTS (tiny-voca), served via jsDelivr:

    https://cdn.jsdelivr.net/gh/mahmoud-montaser14/DocuMind-Full@tts-assets/<path>

Contents (same layout the loader expects):

- `assets/` — ONNX model (`tiny-voca-neural-egyptian.onnx`, sha256
  `f3099dc042bfb9c66d0f61802c23e11c0f601102c618a751deb3dee4e8716a64`),
  espeak fork voice data (`espeak/arz_dict`, `phondata`, …), Dart
  frontend tables (`frontend/arz/*`, `frontend/dizione/*`).
- `ort/` — ONNX Runtime Web 1.31.1 (`ort.min.js` + wasm binaries).

Why an orphan branch (2026-12-08): the assets lived on `main` under
`web/tts/` and pushed the Vercel Python function bundle to 573.48 MB
(limit 500 MB, `[LAMBDA_SIZE_EXCEEDED]`), failing the deploy of
commit 6b60655. Files on this branch never enter `main`'s working
tree, so they never enter the function bundle — while jsDelivr serves
them from this branch's git tree (it serves tree files only, NOT
GitHub Release assets — verified: release assets 404, tree files 200).

Rules:
- Do NOT merge this branch into `main` (that would re-add ~124 MB to
  the function bundle and break deploys again).
- To update an asset: replace the file on THIS branch and push; the
  loader on `main` reads from `@tts-assets`, no `main` change needed
  unless a path changes.
- Total size: 48 files, 124,639,592 B. Largest file `arz_dict`
  (40,952,486 B) is under jsDelivr's 50 MB per-file cap.
