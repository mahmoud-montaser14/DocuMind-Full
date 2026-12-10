# Problem 2 — Real-Time Audio Intelligence

I built this problem to be self-contained: everything it needs lives in this
folder. It does not import Problem 1 or Problem 5 or any shared package.

## What it does

Upload a WAV or MP3 recording, get timestamped transcript segments plus
structured notes in one response: key points, a concise summary, action
items (with owner and due date when stated), decisions, and follow-up
questions. The transcription is real: **faster-whisper** (open-source
Whisper, `small` model, CPU, int8, greedy decoding, word timestamps) reads
the audio and returns recognised speech with a real start/end and a real
confidence per segment. Silence is a normal 200 with empty notes and a
reason, not an error. Corrupt, truncated, empty, unsupported, oversized,
and over-long files are rejected and never saved.

## How it works

1. **Validate and save** — type (`.wav`/`.mp3` only), size (25 MB),
   content (empty / corrupt / truncated / over 10 minutes) — then save
   to the shared `uploads/` folder at the repo root as
   `<8-digit-random>_<original-name>`. A file that passes validation
   but cannot be decoded is removed again, so a broken file never
   lingers in `uploads/`.
2. **Transcribe** — faster-whisper `small` on the saved file. The model
   downloads once (~500 MB from Hugging Face) and then works offline
   from the cache, and it is warmed at server startup so the first
   upload does not pay the load. `WHISPER_MODEL` switches the model
   (`tiny` is faster, `base` is a faster first run, `medium` more
   accurate) without a code change — the unclear threshold is
   measured for the model at load time instead of hardcoded (see
   step 3).
3. **Flag the unreliable parts** — a segment is `unclear` when its
   average log-probability is below the threshold for the model in
   use. The threshold is auto-calibrated at startup: the model
   transcribes a 30 s calibration clip (`calibration.wav`) and a
   muffled copy of it, and the threshold is the midpoint between
   the two median log-probabilities (`small` calibrates to −0.238,
   reproducing the hand-measured −0.24; `base` to −0.406; `medium`
   is refused — its clear and muffled distributions overlap, so
   no threshold exists for it and the hardcoded table stays in
   force). Sentences are rebuilt from the word timestamps (Whisper
   segments split mid-sentence, so splitting segment text gives
   fragments) and a sentence is unclear when its mean word
   probability is below 0.75 or its segment is flagged. The
   thresholds come from the data: with the `small` model, clear
   segments sit at −0.18…−0.09, noisy at −0.22…−0.17,
   muffled at −0.34…−0.26; mean word probability is ~0.95 clear,
   ~0.95 noisy, ~0.80 muffled.
3b. **Optional separation for overlapped speech**
   (`SEPARATE_OVERLAP=1`) — SepFormer (speechbrain
   `sepformer-libri2mix`) first splits the audio into two
   single-speaker tracks, then each track is transcribed on its
   own. On the overlap sample the merged transcript scores WER
   0.0 (was 0.612 unseparated). Separation is slow (~5x
   real-time on this machine — 45 s for 10.7 s of audio) and
   needs CPU torch + SpeechBrain and the ~113 MB weights (see
   `separate.py`); when any of that is missing the upload falls
   back to plain transcription instead of failing.
4. **Notes** — an LLM call (temperature 0, JSON schema, one repair
   retry) when a key is present, or a labelled rule-based fallback
   otherwise. Both paths only ever use the clear sentences: unclear
   segments are replaced by `[unclear]` in the notes input, so no
   garbled word can become a key point or an action item. When every
   segment is unclear, the notes are withheld with a reason — nothing
   is guessed.

## Run it alone

```bash
cd src/problem2_audio
python -m venv .venv
```

Linux:

```bash
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Then, on either platform:

```bash
# Optional: a real LLM for summarisation (OpenAI-compatible).
# Without a key it still runs end-to-end in labelled fallback mode
# (rule-based notes).
# Easiest way: copy .env.example to .env in this folder (or the repo
# root) and put your real key in it — the app loads .env on startup.
# Three ways to configure it (first match wins):
#   1. Gemini (default): LLM_API_KEY=<your key> — endpoint and model
#      default to Gemini's OpenAI-compatible endpoint and
#      gemini-3.5-flash-lite.
#   2. OpenAI: OPENAI_API_KEY=<your key> — endpoint defaults to
#      https://api.openai.com/v1, model to gpt-4o-mini (or LLM_MODEL).
#   3. Custom endpoint: LLM_BASE_URL=<url> + LLM_MODEL=<model> +
#      LLM_API_KEY or OPENAI_API_KEY.
# Or set the variables directly:
#   LLM_API_KEY=<your key>
#   LLM_MODEL=gemini-3.5-flash-lite
#   LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/

python run.py
# Docs: http://127.0.0.1:8000/docs
```

The first transcription downloads the Whisper `small` model (~500 MB)
from Hugging Face and needs internet; later runs work offline. If
faster-whisper is not installed, uploads still validate and save, but
transcription answers 503 with a plain message instead of inventing
words.

## Endpoints

| Endpoint | What it does |
|---|---|
| `POST /audio/upload` | Upload one WAV/MP3 file (field `file`), get transcript segments + notes in the same response — the file is saved to the shared `uploads/` folder at the repo root as `<8-digit-random>_<original-name>` (response: `saved_as`). Optional form fields (JSON strings): `participants`, the people in the meeting (e.g. `'["Sara", "Omar"]'`) — misheard owner names are corrected to the roster spelling; `speaker_names`, mapping diarization labels to names (e.g. `'{"SPEAKER_01": "Sara"}'`) when DIARIZE=1 |
| `POST /audio/jobs` | Same upload, processed in a background thread — returns 202 with a `job_id` immediately. Same optional `participants` / `speaker_names` fields. Jobs are persisted to disk (`job_store/`), so they survive a server restart |
| `GET /audio/jobs/{job_id}` | Job status (queued / processing / done / failed) and the same result body as `/audio/upload` when done; 404 for an unknown id |
| `POST /audio/voices` | Enroll one speaker: form fields `name` + `file` (one short clip of that single person speaking, same validation as an upload). The voiceprint is stored in `voiceprints/`; later uploads with DIARIZE=1 label that voice with this name when the cluster matches. Silence is rejected (400). Re-enrolling a name replaces its voiceprint |
| `GET /audio/voices` | Enrolled voice names, sorted |
| `DELETE /audio/voices/{name}` | Remove one enrolled voiceprint; 404 for an unknown name |
| `GET /health` | Health check |

Upload limits: only `.wav` and `.mp3` files, max 25 MB per file, max
10 minutes duration (anything else: HTTP `400`; oversized: HTTP `413`).
I run the checks in order — type (from the filename, before any bytes
are read), then size (bounded 1 MB streaming read), then content
(empty / corrupt / truncated / too long WAV, non-MP3 bytes with an
`.mp3` name) — so a rejected file is never saved. If the generated
name already exists in the shared `uploads/` folder, I draw a new
random number (up to 10 attempts); an existing file is never
overwritten. The shared `uploads/` folder is local-only and gitignored
— delete a file from that folder to remove it. Processing happens in
the same request as the upload: there is no separate `/audio/process`
endpoint and no `/audio/status` endpoint.

## Response shape

```json
{
  "trace_id": "...",
  "filename": "meeting-clear.wav",
  "saved_as": "64023065_meeting-clear.wav",
  "mode": "faster-whisper-small + rule-based-fallback",
  "asr_model": "faster-whisper-small",
  "audio_format": "wav",
  "duration_s": 93.37,
  "duration_source": "wav-header",
  "file_size_bytes": 4117548,
  "transcription_time_s": 26.6,
  "processing_time_s": 0.005,
  "total_time_s": 31.6,
  "transcript": "Good morning everyone, ...",
  "segments": [
    {"start_s": 0.0, "end_s": 4.2, "text": "...", "confidence": 0.84, "unclear": false,
     "words": [{"word": " Good", "start_s": 0.0, "end_s": 0.4, "confidence": 0.98}]}
  ],
  "notes": {
    "key_points": ["..."],
    "summary": "...",
    "action_items": [{"text": "...", "owner": "Sara", "due": "by Friday"}],
    "decisions": ["..."],
    "follow_up_questions": ["..."],
    "confidence_note": "",
    "reason": ""
  },
  "message": "Real ASR transcript (faster-whisper-small) with timestamped segments; ..."
}
```

Segment confidence is `exp(average log-probability)` (0–1); `unclear`
is true below −0.24 average log-probability (recalibrated for the
`small` model — see `evaluation.md`). With `DIARIZE=1` each segment
also carries a `speaker` label (SPEAKER_01, SPEAKER_02, …) and the
response has a `diarization` object; without it, `diarization` is
null. `notes.reason` is only set when the notes are empty (silence,
no speech recognised, or every segment unclear). MP3 duration comes
from ffprobe when it is installed (`duration_source: "ffprobe"`),
otherwise it is reported as **unknown** (`duration_s: null`) — I do
not guess from bitrate.

## Files in this folder

| File | What it is |
|---|---|
| `app.py` | `/audio` router: validation order, saving, timings, failed-decode cleanup |
| `audio.py` | WAV header parsing + silence detection (stdlib `wave`), MP3 sanity check |
| `asr.py` | Real ASR: faster-whisper `small`, word timestamps, confidence, `wer()`; auto-calibration of the unclear threshold at model load |
| `separate.py` | Overlapped-speech separation (opt-in SEPARATE_OVERLAP=1): SepFormer splits the audio into two single-speaker tracks, each transcribed on its own |
| `calibration.wav` | 30 s calibration clip (opening of the clear meeting) for the auto-calibrated unclear threshold |
| `diarize.py` | Speaker diarization (opt-in DIARIZE=1): WeSpeaker ONNX embeddings + clustering; also `embed_file()` for one-clip voiceprints |
| `voices.py` | Voice enrollment: store/match/delete voiceprints in `voiceprints/` (cosine similarity ≥ 0.35) |
| `voiceprints/` | Enrolled voiceprints, one JSON per name — local-only, gitignored |
| `notes.py` | Sentence rebuilding from word timestamps, LLM notes + rule-based fallback |
| `llm.py` | OpenAI-compatible LLM client (temp 0, timeouts, retries, 7 s throttle) |
| `logging_config.py` | Trace id, per-stage latency logging |
| `run.py` | Standalone server (this problem only) |
| `sample_audio/` | Meeting WAVs spoken by Piper TTS (Atlas clear/noisy/unclear/2-minute + sprint clear/noisy), the two-voice `dialogue.wav` for diarization, real-human LibriSpeech clips (`real-human-*`) and the joined three-speaker `real-meeting.wav` (`generate_real_meeting.py` builds it), robustness samples `meeting-reverb.wav` / `meeting-gb.wav` / `overlap.wav` (`generate_robustness.py` builds them), enrollment clips `enroll-sara.wav` / `enroll-omar.wav` (`generate_enrollment.py` builds them), ground-truth scripts, `silence.wav`, `corrupted.wav`, `generate_samples.py` (regenerates the Atlas samples; needs `piper-tts` + the `en_US-lessac-medium` voice) |
| `job_store/` | Persisted async jobs, one JSON file per job — local-only, gitignored |
| `../uploads/` | Shared uploads folder at the repo root, `<8-digit-random>_<name>` — local-only, gitignored |
| `evaluation.md` | Measured results per condition + failure cases |
| `tests/problem2_audio/test_problem2.py` | Tests — run from the repo root: `pytest tests/problem2_audio/ -q` |

## Results (verified 2026-12-01, `evaluation.md`)

Fallback mode (no key), local run, faster-whisper `small`:

- **Clear (93.4 s):** WER **0.046** (14/303 words), key points 6/6
  (8 sentences), action items 3/3, decisions 3 sentences covering
  all 4, follow-up questions 2/2.
- **Noisy (10 dB SNR):** WER **0.046** (14/303), key points 6/6
  (8 sentences), action items 3/3 (Layla heard as "Naila", owner
  canonicalised), decisions 3 sentences covering all 4,
  questions 2/2.
- **Unclear (muffled + 0 dB noise):** WER **0.211** (64/303), all 18
  segments flagged unclear, notes **withheld** with a reason —
  nothing guessed.
- **2-minute recording (118.9 s):** total time **43.8 s** in a
  loaded back-to-back pass, **~28 s warm** in isolation — under
  the 60 s aim. The model is warmed at server startup, so the
  first upload does not pay the ~14 s load.
- **Sprint meeting (second script, Ryan voice):** clear WER 0.078,
  noisy 0.073, key points 8 sentences covering battery / offline /
  app store, actions 3/3, questions 2/2; Karim heard correctly.
- **Real human voices (LibriSpeech, 3 speakers):** overall WER
  **0.059** (7/119 words); the three clips joined as a 47 s
  multi-speaker "meeting": WER **0.059**, diarization exactly 3
  speakers, 10/10 segments on the right voice.
- **Room echo:** WER **0.043**, notes complete (3/3 actions) —
  echo barely matters.
- **British accent:** WER **0.178**, 0/3 action items; the launch
  price comes back as 40, not 49 — the fallback notes do not
  verify numbers, so the wrong price lands in the decisions.
- **Overlapping speech:** WER **0.612**, all segments unclear,
  notes withheld with a reason; diarization collapses to one
  speaker.
- **Overlapping speech, separated (`SEPARATE_OVERLAP=1`):**
  SepFormer splits the two voices first — per-track WER 0.065 /
  0.000, merged transcript WER **0.000** (0/67), 5 key points
  covering both speakers, 2/2 decisions, 200 in 72.9 s (45.9 s
  separation + ASR). Separation is ~5x real-time and needs the
  weights on disk; without them the upload falls back to plain
  transcription.
- **Unclear threshold auto-calibration:** measured at model load
  from a 30 s calibration clip, clear vs muffled — `small`
  calibrates to −0.238 (hand-measured −0.24), `base` to −0.406,
  `medium` is refused (no separable threshold exists for it).
  Verified live: clear 0/29 unclear, muffled 18/18 unclear.
- **`medium` re-measured and rejected again (2026-12-02):**
  identical WERs (clear 0.053, noisy 0.056, 2-minute 0.059),
  2-minute transcription 103.4 s (breaks the 60 s aim),
  muffled mean log-prob −0.18 vs clear −0.14 — no threshold.
  `small` stays default.
- **`medium` tried and rejected:** worse WER than `small` on
  clear (0.053), noisy (0.056) and the 2-minute file (0.059),
  78.5 s on the 2-minute file (breaks the 60 s aim), and its
  log-probabilities cannot separate muffled from clear speech,
  so no unclear threshold exists for it. `small` stays default.
- **Diarization (DIARIZE=1, two-voice dialogue):** exactly 2
  speakers, all 7 segments labelled with the right voice.
  **Voice enrollment** (`POST /audio/voices`) labels the same
  dialogue 7/7 with the enrolled NAMES (Sara / Omar) instead
  of SPEAKER_xx; an unmatched voice keeps SPEAKER_xx.
- **Decoding options tried and rejected (2026-12-01):** beam
  search (beam 5) is worse and slower, VAD filtering changes
  nothing, an initial prompt is slightly worse — greedy
  decoding stays.
- **`large-v3-turbo` tried and rejected (2026-12-02):** worse
  than `small` on every condition, worst on the British accent
  it was meant to fix (WER 0.274 vs 0.178), and 155.6 s on the
  2-minute file — far over the 60 s aim. The accent problem is
  not a model-size problem.
- **Demucs tried and rejected (2026-12-02):** it separates music
  stems, not speakers — both voices land in the one vocals stem
  (WER 0.774 vs one speaker, 0.556 vs the other). Overlapping
  speech would need a speech-separation model (SepFormer /
  Conv-TasNet), untried.
- **LLM on the hard samples (gemini-3.5-flash-lite, live):**
  British accent — 7 concise key points covering all 6 ideas,
  but the wrong price 40 still lands in the notes and only 2
  actions, both owner None; reverb — clean (4 key points, 8
  actions, 5 decisions); sprint — clean; overlap — the LLM is
  never called, the notes stay withheld. The LLM improves the
  wording of what was recognised; it does not repair it.
- **Names:** a `participants` roster corrects a misheard owner to
  the roster spelling ("Naila" → "Laila" when the roster says so);
  `speaker_names` maps diarization labels to names; team nouns
  (design, engineering, …) are never owners — the action is
  kept with owner None.
- **Silence:** 200, empty transcript and notes, reason "Silence / no
  speech detected".
- Failure cases: corrupted 400, truncated 400, `.exe` 400, empty 400,
  oversized 413, over 10 minutes 400, undecodable MP3 400 — nothing
  saved in any of them.

## Re-running the evaluation

`pytest tests/problem2_audio/ -q` from the repo root covers the same conditions and failure
cases (50 passed, 1 skipped — the LLM test is skipped without a key).
The numbers in `evaluation.md` come from a TestClient run of the live
app in fallback mode over the four meeting samples plus silence and
the failure cases, scoring the generated notes against the ground
truth lists in that run; re-run it the same way after any change and
paste the fresh numbers in. The second meeting (sprint, Ryan voice)
is a generalisation check: same code, a script and people it was
never tuned for.

## Limitations

- The meetings are two synthetic Piper voices reading two scripts.
  Real-voice recognition is measured on LibriSpeech audiobook
  sentences (overall WER 0.059, 3 speakers; the joined
  multi-speaker "meeting" scores 0.059 with diarization 10/10),
  but real meeting audio with accents, overlapping speakers, and
  room acoustics is still untested for notes. Measured instead:
  room echo barely matters (WER 0.043), a British accent costs a
  lot (WER 0.178, 0/3 actions, wrong price in the decisions), and
  overlapped speech fails outright (WER 0.612, notes withheld)
  unless separation is enabled — `SEPARATE_OVERLAP=1` fixes the
  measured overlap sample (WER 0.000, full notes) at ~5x
  real-time, needing CPU torch + SpeechBrain and the SepFormer
  weights on disk (see `separate.py`); it was measured on one
  10.7 s two-voice sample only.
  Diarization (DIARIZE=1) labels voices, not names — unless a
  voice is enrolled (`POST /audio/voices`): a matching cluster
  is then labelled with the enrolled name (dialogue 7/7).
  Otherwise the `speaker_names` form field maps labels to
  names when the caller knows who spoke.
- Names are the fragile part: Sara/Layla are heard as Sarah/Laila/
  Zera/Nala/Naila depending on condition, Karim as "Karin" in noise.
  Action-item owners are canonicalised to the known participants,
  near-identical spellings of the same name are clustered
  dynamically (Jon/John), and a `participants` roster corrects a
  misheard owner to the roster spelling; the transcript itself
  keeps the ASR spelling. A name heard once with no roster and no
  similar spelling elsewhere still cannot be corrected from the
  audio alone.
- The rule-based fallback is extractive (8 key points on the clear
  meeting) where the LLM path is concise (5 points, same content).
  The LLM path was run live on 2026-12-01 with the `small` model
  (clear + noisy + British accent + reverb + sprint-clear,
  gemini-3.5-flash-lite; overlap never reaches the LLM, by
  design); the repair-retry path is still untested live.
  Decoding does not help either: beam search, VAD filtering,
  and an initial prompt were all measured and rejected (see
  `evaluation.md`).
- The `small` model is a trade-off: it beats `base` on every
  measured condition and hears names better, but it is ~2x slower
  (2-minute recording ~28 s warm, ~44 s in a loaded pass, under
  the 60 s aim) and the first run downloads ~500 MB.
  `WHISPER_MODEL` switches it — the unclear threshold now follows
  the model automatically (small −0.24, base −0.5, see
  `evaluation.md`). `medium` was tried and rejected: worse WER on
  clear/noisy/2-minute, 78.5 s on the 2-minute file, and its
  log-probabilities cannot separate muffled from clear speech.
- MP3 duration comes from ffprobe when it is installed; without
  ffprobe it stays unknown. Long files can be processed
  asynchronously: POST /audio/jobs returns 202 with a job_id, and
  GET /audio/jobs/{job_id} polls for the result (jobs are
  persisted to disk in `job_store/`, so they survive a restart).
  A production system would queue longer files and return a job id.

*AI assistance disclosure: I used AI assistance tools as a helper for scaffolding code and drafting documentation; I reviewed and edited everything myself, ran the code and evaluations myself, and rewrote the docs in my own words.*
