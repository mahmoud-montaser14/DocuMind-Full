# Input Contract — tiny-voca-neural-egyptian ONNX frontend

What the Flutter app must feed the ONNX graph, and how the Dart frontend in
this directory produces it. Derived from the Python reference code in
`app/frontend-reference/code/` (the model card's `code/` tree) and from the
shipped ONNX file's exporter. **Phase B's report does not exist yet** — the
assumptions flagged below must be reconciled by Phase E against the verified
graph.

## The ONNX graph (neural model)

Exporter: `code/export_neural_onnx.py` (opset 17). **Four inputs** — this is
the deployed graph. (The base `code/tiny_voca/export.py` has SIX inputs,
adding `pitch_shift` and `pitch_range` — that is the older source-filter
model, NOT the neural one. Do not use its contract.)

| Input | dtype | shape | Meaning |
|---|---|---|---|
| `tokens` | int64 | `[1, N]` | Phoneme IDs (see inventory below), BOS…EOS |
| `stress` | int64 | `[1, N]` | Per-token stress, parallel to `tokens` |
| `voice` | int64 | `[1]` | Speaker index |
| `speed` | float32 | `[1]` | Speaking-rate multiplier (1.0 = normal) |

| Output | dtype | shape | Meaning |
|---|---|---|---|
| `audio` | float32 | `[1, T*hop]` | Waveform, sample rate 24000, hop 256 |
| `durations` | int64 | `[1, N]` | Predicted per-token durations (frames) |

- `max_tokens = 512` — a sentence longer than 512 tokens must be split
  before inference (`infer.py::speak_text` splits at sentence boundaries and
  caps each wave at `max_tokens - 12`).
- Sample rate 24000 Hz, hop length 256.
- **Assumption (verify in Phase B/E):** the `voice` index mapping. The base
  config lists `speakers = ("a000",)`; the neural `speak()` takes names such
  as `"arzcs_female"`. The checkpoint's speaker list was not read from the
  `.pt` file during this phase — Phase E must confirm which index is which
  voice (the demo needs two voices: Egyptian female/male or the two
  code-switching voices).

## The 84-symbol inventory

One shared inventory: Egyptian Arabic phonemes + English phonemes, shared IPA
symbols counted once. `vocab_size = 84`. From `code/tiny_voca/text.py`
(`symbols.py` in the repo root of the model card) — IDs are positional:

| IDs | Symbols |
|---|---|
| 0–4 | `<pad>`, `<bos>`, `<eos>`, `<sp>`, `<unk>` |
| 5–11 | `,`, `.`, `?`, `!`, `;`, `:`, `…` |
| 12–43 | Consonants (32): `b t d k ɡ q ʔ f v p s z ʃ ʒ x ɣ ħ ʕ h m n l r w j θ ð ŋ ɹ tʃ dʒ ɾ` |
| 44–83 | Vowels (40): `a aː i iː u uː e eː o oː ɑ ɑː ə ɐ ɚ ᵻ ɪ ɛ æ ʌ ɔ ɔː ʊ ɜː eɪ aɪ ɔɪ oʊ aʊ iə ɑːɹ ɔːɹ oːɹ ɪɹ ɛɹ ʊɹ aɪɚ aɪə əl n̩` |

See `symbols.dart` (`symbolToId`, `phoneSet`, `vowelSet`) for the exact
authoritative table as ported. Punctuation tokens (IDs 5–11) are emitted for
pause punctuation; `<sp>` (3) separates words; `<bos>` (1) / `<eos>` (2)
wrap the sequence.

### Stress

- One stress value per token, same length as `tokens`.
- Egyptian: `1` (primary `ˈ`) / `2` (secondary `ˌ`) from the `arz` voice,
  placed by `postprocess.caireneStress` (Watson's rule, same as espeak
  stress rule 16). Unstressed tokens are `0`.
- English: `0` / `1` / `2` from the dizione lexicon (CMUdict stress) or the
  G2P guesser.
- Stress marks live on the vowel token in the IPA string; `tokenize_ipa`
  maps them onto the token stream.

### `Phonemized.optional`

Marks the article vowel / hamzat al-wasl (`ʔi` in `ʔil…`): the aligner keeps
it only when the recording has it; **inference always says it**. The Dart
frontend carries the flag for parity but the ONNX input does not use it.

## How mixed text is split (Python `text.py`, ported to `text_frontend.dart`)

1. `normalize()` — NFC, tatweel removal, `++` → "plus plus", `&` handling,
   hyphens, `Node.js` → "dot", digit/Arabic-letter splits.
2. `split_phrases()` — split at pause punctuation (`،,.؟?!:;؛…`); number
   separators (`,`/`.` inside numbers) are protected via private-use chars.
3. `runs()` — each phrase is split into `'ar'` / `'en'` runs. A word is
   English when it is Latin script; the Arabic article on an English word is
   written `الـ` with tatweel (`الـ meeting`, `بالـ email`) and is detected by
   the `_ARTICLE` regex, including proclitic prefixes (و/ف/ب/ك/ع/لل) and the
   bare prefix. Numbers are English only right after an English word, else
   Arabic.
4. `_article()` — the Egyptian article is `il`, with sun-letter assimilation
   via `SUN_EN`; phrase-initial `ʔi` is optional.
5. `_english()` — English runs go through dizione `pieces()`.
6. `tokenize_ipa()` — `ː` after a consonant is a geminate (double consonant
   token).
7. `phonemize()` — BOS … EOS, `<sp>` between words, punctuation tokens;
   raises `NothingToPronounce` when there are no phones.

## Egyptian pipeline (port of `arz_frontend`)

`EgyptianG2P` (`arz/pipeline.dart`):

```
raw text
  │  ArzNormalize.analyse  numbers, times, dates, Latin, abbreviations,
  │                         symbols, elongation, particles -> clauses of units
  ▼
units ──► display text
  │  EspeakBridge          espeak-ng -v arz, one record per word (cached)
  ▼
raw IPA per word
  │  postprocess.prepareWord   markup, ˤ, Cː->CC, glide, ɑɑ
  │  gender.apply              -ak/-ik, -t/-ti/-it, ʔinta/ʔinti from context
  │  postprocess.finishWord    one long vowel, VːCC, CCC, initial ʔ, ʔʔ
  │  sandhi                    ة construct -it, article elision, (CC#C)
  │  postprocess.caireneStress
  ▼
phonemes (strict: only TTS tokens, else an exception)
```

- **Only `latin="translit"` is ported.** Latin words inside Arabic text are
  transliterated into Egyptian phones (`arz/latin.dart`). The `drop` and
  `espeak` modes are not ported.
- The espeak call goes through the `EspeakBridge` interface
  (`espeak_bridge.dart`); `ProcessEspeakBridge` shells out to the built fork
  binary (tests / desktop). Phase C's FFI binding must implement the same
  interface for the app.
- Batch protocol: records joined with a blank line; one empty line echoed
  per separator (filtered); records > 350 chars go one subprocess each;
  a line-count mismatch bisects to the offending record.
- `verifyArzVoice()` must reject stock espeak-ng: the fork's `arz` voice is
  required (it adds vowels, gemination, stress).

## English pipeline (port of `dizione`)

`Phonemizer` (`dizione/engine.dart`): inline pronunciation → overrides →
exceptions → function words/phrases → CMUdict lexicon → morphology.derive →
from_parts → possessive plural → guess (G2P model) → spell. CMUdict data is
bundled under `app/assets/frontend/dizione/` (see `docs/PHASE_D_REPORT.md`
for sizes and the license note).

## Addressee, gender, homographs

- `addressee`: `"auto"` (default — detected from the sentence's cues,
  masculine when there is none), `"m"`, `"f"` (document-level setting).
- `elision`: article elision after a vowel-final word: `"host"` (default),
  `"previous"`, `"off"`.
- `construct`: ة construct state `-it` before a definite noun / name
  (default on). `epenthesis`: cross-word CC#C epenthesis (default off).
- `strict`: raise unless the output is TTS tokens only (default on).
- Homograph senses (`arz/homographs.dart`) are resolved from neighbouring
  words before the gender plan runs; a homograph read from its cues is never
  overridden by a later form switch.

## What Phase E must still verify

1. The shipped ONNX file's actual input names/shapes/dtypes (vs this
   4-input contract) and the `voice` index → speaker-name mapping.
2. Whether the ONNX runtime on the target device accepts `[1, N]` with
   `N` up to 512, and the real-time factor on the phone.
3. `latin="drop"` / `"espeak"` behaviour, if the app ever needs it.
4. The two demo voices: which `voice` indices they are, and whether both
   are in the shipped checkpoint.
