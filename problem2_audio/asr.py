"""Real ASR for Problem 2: faster-whisper (open-source Whisper).

The model is `small` by default (env `WHISPER_MODEL` overrides it:
`tiny` is faster but scored WER 0.167 on a test sentence, `base` is
a faster first run, `medium` is more accurate). It runs on CPU with
int8 weights, greedy decoding (beam_size=1) and word timestamps.

- First use downloads the model (~500 MB for `small`) from Hugging
  Face into the normal cache, so the first transcription needs
  internet; later runs are offline. `WHISPER_MODEL` can also point
  at a local model directory.
- No transcript is ever invented: the text below is what the model
  recognised, with a real start/end per segment and a real
  per-segment confidence. Segments whose average log-probability is
  below the unclear threshold are flagged `unclear` and the notes step
  must not turn them into key points or action items.
- The unclear threshold is AUTO-CALIBRATED at model load
  (see calibrate_threshold()): the model transcribes a 30 s
  calibration clip (calibration.wav, the opening of the clear
  meeting) and a muffled copy of it made with the same recipe as
  the evaluation's muffled condition (moving-average lowpass +
  halved volume + white noise at ~0 dB SNR), and the threshold is
  the midpoint between the two median segment log-probabilities.
  The median is used, not the mean: faster-whisper's segment
  log-probabilities are stepwise (a handful of distinct values per
  file) and a cut-off segment at a clip boundary can score -0.88,
  which drags the mean but not the median. Measured 2026-12-02:
  `small` clear median -0.157 / muffled -0.318 -> -0.238 (the
  hardcoded -0.24, reproduced); `base` -0.183 / -0.629 -> -0.406
  (inside the true gap, clear <= -0.16, muffled >= -0.67);
  `medium` -0.140 / -0.205, gap 0.066 -> REFUSED, no threshold
  exists for it (its clear and muffled distributions overlap
  completely on the full files too). When the gap is under
  CALIBRATION_MIN_GAP (0.10) calibration refuses and the hardcoded
  per-model table below is used instead, so a model that cannot
  separate clear from muffled speech never gets a fake threshold.
- If faster-whisper is not installed, transcription raises
  ASRUnavailableError (the endpoint answers 503 with a plain
  message) instead of returning invented words.
- Groq audio (see transcribe()): when the LLM endpoint IS Groq
  (LLM_BASE_URL points at api.groq.com) with a usable key,
  transcription goes to Groq's /audio/transcriptions with
  whisper-large-v3-turbo — the same Groq key drives text and voice
  — and falls back to the local model on any failure. Without the
  Groq API the local model (WHISPER_MODEL, default small) is the
  default, unchanged.
"""
from __future__ import annotations

import io
import math
import os
import re
import statistics
import tempfile
import time
import wave
from pathlib import Path

import httpx

# Unclear thresholds, one per model — the threshold is model-specific
# and must follow the model, not stay a single constant. Measured on
# the sample set (2026-12-01): with `small`, clear segments sit at
# -0.18..-0.09, noisy at -0.22..-0.17, muffled + heavy noise at
# -0.34..-0.26, so -0.24 separates usable speech from unreliable
# speech; with `base`, clear was -0.21..-0.16 and muffled -0.81..-0.67,
# so -0.5 was right there. The gap is narrower with `small` because
# it is more confident overall — even on audio it gets wrong. Models
# without a measured value fall back to the `small` threshold (-0.24)
# and say so in the docstring of unclear_logprob().
UNCLEAR_LOGPROB_BY_MODEL = {"small": -0.24, "base": -0.5}
UNCLEAR_LOGPROB = UNCLEAR_LOGPROB_BY_MODEL["small"]
# A word is low-confidence below this probability; low-confidence
# words are shown as [unclear] in the notes input, never guessed.
UNCLEAR_WORD_PROB = 0.5


def unclear_logprob(model: str | None = None) -> float:
    """The unclear threshold for a model name. `small` -> -0.24,
    `base` -> -0.5 (both measured on the sample set); any other
    model or a local path falls back to -0.24, which is documented
    as unmeasured for that model — switching models no longer
    silently breaks the unclear test."""
    name = (model or model_name()).lower()
    if name in UNCLEAR_LOGPROB_BY_MODEL:
        return UNCLEAR_LOGPROB_BY_MODEL[name]
    for key, value in UNCLEAR_LOGPROB_BY_MODEL.items():
        if key in name:
            return value
    return UNCLEAR_LOGPROB_BY_MODEL["small"]


# --- STT language hint (§97, task 2) --------------------------------
# The live failure: the user spoke Arabic ("السلام عليكم، كيف
# شخبارك...") and the app heard Latin transliteration ("Salaamu
# alaikum, kíf shagbarak..."). Root cause: no language ever
# reached the transcriber — the client sent only the file, the
# endpoints accepted no language, and both providers ran
# auto-detect. Whisper's auto-detect can misread Arabic speech
# as transliterated Latin when the audio is short or noisy, and
# nothing downstream can repair the script (the transcript is
# never relabelled or post-edited — the language hint only
# steers the recogniser). The hint is optional and fail-open:
# absent or invalid -> None -> auto-detect, exactly today's
# behaviour.
_LANGUAGE_RE = re.compile(r"^[a-z]{2}$")


def validate_language(value: str | None) -> str | None:
    """A 2-letter ISO-639-1 code ("ar", "en"), lowercased, or
    None when absent / blank / not a 2-letter code — the caller
    then transcribes with auto-detect, as before. Never raises:
    a bad hint must not fail an upload."""
    if value is None:
        return None
    code = (value or "").strip().lower()
    return code if _LANGUAGE_RE.match(code) else None
# Calibration clip: the first 30 s of the clear meeting, shipped
# in this folder. 30 s, not 10 s: faster-whisper decodes in ~30 s
# windows, and a 10 s clip scores differently from the same audio
# inside a full file (clear median -0.287 at 10 s vs -0.157 at
# 30 s, vs about -0.15 in the full 93 s file) — the median at
# 30 s is the one that transfers.
CALIBRATION_WAV = Path(__file__).resolve().parent / "calibration.wav"
# The two median log-probabilities must be at least this far apart
# for a midpoint to mean anything: below it the clear and muffled
# distributions overlap and no threshold separates them (`medium`
# measures 0.066 and is refused). The calibrated threshold is
# clamped to this range so a pathological calibration can never
# flag everything or nothing.
CALIBRATION_MIN_GAP = 0.10
CALIBRATION_CLAMP = (-0.6, -0.05)
_calibration: dict | None = None


def _derive_threshold(clear_median: float, muffled_median: float) -> float | None:
    """Midpoint between the clear and muffled median log-probs,
    or None when they are too close to separate (gap under
    CALIBRATION_MIN_GAP). Pure function, unit-tested."""
    gap = clear_median - muffled_median
    if gap < CALIBRATION_MIN_GAP:
        return None
    mid = (clear_median + muffled_median) / 2.0
    lo, hi = CALIBRATION_CLAMP
    return round(max(lo, min(hi, mid)), 3)


def _muffled_wav_bytes(path: str) -> bytes:
    """The evaluation's muffled condition, byte for byte the recipe
    in sample_audio/generate_samples.py: moving-average lowpass
    (window 8) + halve the volume, then Gaussian white noise at
    ~0 dB SNR (seed 11). Returns a WAV file as bytes."""
    import numpy as np

    with wave.open(path, "rb") as w:
        n, sr = w.getnframes(), w.getframerate()
        pcm = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float64)
    kernel = np.ones(8) / 8.0
    low = np.convolve(pcm, kernel, mode="same") * 0.5
    rng = np.random.default_rng(11)
    noise = rng.standard_normal(low.shape)
    noise *= np.sqrt(np.mean(low ** 2) / np.mean(noise ** 2))
    out = np.clip(low + noise, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as o:
        o.setnchannels(1)
        o.setsampwidth(2)
        o.setframerate(sr)
        o.writeframes(out.tobytes())
    return buf.getvalue()


def _median_logprob(path: str) -> float:
    """Median segment average log-probability of one file, from the
    loaded model. The median, not the mean: one boundary segment
    can score -0.88 and drag the mean without moving the median."""
    model = _load_model()
    segments, _info = model.transcribe(path, beam_size=1,
                                       word_timestamps=False)
    logprobs = [seg.avg_logprob for seg in segments]
    if not logprobs:
        raise ASRDecodeError(f"No speech recognised in '{path}'.")
    return statistics.median(logprobs)


def calibrate_threshold() -> dict | None:
    """Measure the unclear threshold for the loaded model instead
    of trusting the hardcoded table: transcribe the calibration
    clip clear and muffled (see _muffled_wav_bytes) and take the
    midpoint of the two median log-probabilities. Returns the
    calibration record and caches it for active_threshold(), or
    None (and leaves the hardcoded table in force) when the clip
    is missing, the model cannot separate the two conditions, or
    anything else fails. Never raises: a failed calibration must
    not fail a server startup."""
    global _calibration
    if _calibration is not None:
        return _calibration
    try:
        if not CALIBRATION_WAV.is_file():
            return None
        clear_median = _median_logprob(str(CALIBRATION_WAV))
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav",
                                            delete=False) as fh:
                fh.write(_muffled_wav_bytes(str(CALIBRATION_WAV)))
                tmp = fh.name
            muffled_median = _median_logprob(tmp)
        finally:
            if tmp:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        threshold = _derive_threshold(clear_median, muffled_median)
        if threshold is None:
            return None
        _calibration = {
            "model": model_name(),
            "threshold": threshold,
            "clear_median": round(clear_median, 3),
            "muffled_median": round(muffled_median, 3),
            "gap": round(clear_median - muffled_median, 3),
        }
        return _calibration
    except Exception:
        return None


def active_threshold() -> float:
    """The threshold transcribe_file actually uses: the calibrated
    one when calibration ran and separated the conditions, else
    the hardcoded per-model table."""
    if _calibration is not None:
        return _calibration["threshold"]
    return unclear_logprob()

_model = None


class ASRUnavailableError(RuntimeError):
    """faster-whisper is not installed or the model cannot load."""


class ASRDecodeError(ValueError):
    """The file passed validation but the audio cannot be decoded."""


def model_name() -> str:
    """Default is `small`: it beats `base` on every measured
    condition (clear WER 0.046 vs 0.050, noisy 0.046 vs 0.073,
    sprint clear 0.078 vs 0.090, sprint noisy 0.073 vs 0.086) and
    hears the sprint names right (Karim, not "Cara"), at ~2x the
    transcription time — still ~0.27x real-time, well under the
    60 s aim for a 2-minute recording. `WHISPER_MODEL` overrides
    it (`base` for a faster first run, `medium` for more accuracy).
    The first run downloads ~500 MB from Hugging Face."""
    return os.environ.get("WHISPER_MODEL", "small")


# Groq audio: when the LLM endpoint IS Groq (LLM_BASE_URL points at
# api.groq.com) with a usable key, transcription goes to Groq's
# /audio/transcriptions with whisper-large-v3-turbo — the same Groq
# key drives text and voice, and the call needs no local RAM (the
# turbo model needs ~1.4 GB peak locally, which neither Vercel Hobby
# nor the 2 GB server has). Any other endpoint — Gemini, OpenAI,
# OmniRoute — or no key at all leaves ASR on the local faster-whisper
# model (WHISPER_MODEL, default small). A Groq failure (rate limit,
# outage, bad audio) falls back to local, so the upload never fails
# just because the API is down. The model id is overridable with
# GROQ_ASR_MODEL (e.g. whisper-large-v3 for max accuracy).
GROQ_ASR_MODEL_DEFAULT = "whisper-large-v3-turbo"


def groq_asr_model() -> str:
    return os.environ.get("GROQ_ASR_MODEL",
                          GROQ_ASR_MODEL_DEFAULT).strip() \
        or GROQ_ASR_MODEL_DEFAULT


def groq_asr_config() -> dict | None:
    """{"base_url", "api_key", "model"} when Groq audio is usable,
    else None. The check is the LLM config itself: the endpoint must
    be Groq and the key usable (placeholders do not count)."""
    from .llm import resolve_llm_config
    config = resolve_llm_config()
    if config is None:
        return None
    if "api.groq.com" not in config["base_url"]:
        return None
    return {"base_url": config["base_url"],
            "api_key": config["api_key"],
            "model": groq_asr_model()}


# MIME types Groq's multipart upload accepts, by file suffix.
_GROQ_AUDIO_MIME = {
    ".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4",
    ".ogg": "audio/ogg", ".flac": "audio/flac", ".webm": "audio/webm",
    ".mp4": "audio/mp4", ".mpeg": "audio/mpeg", ".mpga": "audio/mpeg",
}


# Fallback model cache for read-only filesystems (e.g. Vercel
# serverless, where only /tmp is writable). The first run downloads
# the weights; when the default Hugging Face cache cannot be
# written, the download needs somewhere else to go.
_TMP_MODEL_CACHE_DIR = Path(tempfile.gettempdir()) / "documind-whisper"


def _default_hf_cache_dir() -> Path:
    """The Hugging Face cache dir faster-whisper would use by
    default: $HF_HUB_CACHE when set, else ~/.cache/huggingface."""
    override = os.environ.get("HF_HUB_CACHE", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "huggingface"


def _is_writable_dir(path: Path) -> bool:
    """True when `path` can be created/written: walk up to the
    nearest existing ancestor and actually try to write a probe
    file there. os.access(W_OK) is NOT enough: a directory can
    carry write permission bits while its filesystem is mounted
    read-only (Vercel's /home), so the permission check says
    "writable" and the first real write fails with EROFS. Only
    a real write proves it."""
    probe_dir = path
    while not probe_dir.exists():
        parent = probe_dir.parent
        if parent == probe_dir:  # reached the filesystem root
            return False
        probe_dir = parent
    if not probe_dir.is_dir():
        return False
    try:
        fd, probe_path = tempfile.mkstemp(prefix=".write-probe-", dir=probe_dir)
        try:
            os.write(fd, b"x")
        finally:
            os.close(fd)
        os.unlink(probe_path)
        return True
    except OSError:
        return False


def _download_root() -> str | None:
    """download_root for WhisperModel, or None for the HF default.

    - HF_HOME set (the operator's choice, e.g. HF_HOME=/tmp on
      Vercel) -> use it as the download root.
    - Otherwise, when the default HF cache dir is not writable
      (read-only serverless filesystem) -> /tmp/documind-whisper.
    - Otherwise None: the normal local cache is used, unchanged.
    """
    hf_home = os.environ.get("HF_HOME", "").strip()
    if hf_home:
        return hf_home
    if _is_writable_dir(_default_hf_cache_dir()):
        return None
    return str(_TMP_MODEL_CACHE_DIR)


def available() -> bool:
    """True when faster-whisper can be imported (model load is lazy)."""
    try:
        import faster_whisper  # noqa: F401
    except ImportError:
        return False
    return True


def _load_model():
    global _model
    if _model is not None:
        return _model
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ASRUnavailableError(
            "faster-whisper is not installed; install the requirements "
            "in requirements.txt to enable transcription.") from exc
    try:
        _model = WhisperModel(model_name(), device="cpu",
                              compute_type="int8",
                              download_root=_download_root())
    except Exception as exc:
        raise ASRUnavailableError(
            f"Could not load the Whisper model '{model_name()}': {exc}. "
            "The first run downloads ~500 MB from Hugging Face and "
            "needs internet.") from exc
    return _model


def warmup() -> None:
    """Load the model now, at server startup, so the first upload
    does not pay the ~14 s download-from-cache load inside its own
    request. A warm 2-minute file transcribes in ~28 s (0.23x
    real-time); the ~46 s measured before was cold-start load plus
    transcription under CPU load. Raises ASRUnavailableError when
    the model cannot load — the caller decides whether that is
    fatal (startup) or a 503 (upload). Also calibrates the unclear
    threshold for this model (see calibrate_threshold): two extra
    transcriptions of the 30 s calibration clip, ~15 s with
    `small`. A failed calibration never fails startup — the
    hardcoded per-model table stays in force."""
    _load_model()
    calibrate_threshold()


def _word_confidence(probability: float | None) -> float:
    if probability is None:
        return 0.0
    return round(max(0.0, min(1.0, float(probability))), 2)


# §98 (F-08): a hint-language decode that comes back
# low-confidence is probably the WRONG language (the UI
# language is not the spoken language) — retry with
# auto-detect and keep the better result. The cutoff is on
# the mean segment confidence; a result with no confidence
# to report at all (Groq's plain transcript) is never
# retried, because there is nothing to judge it by.
_LOW_CONFIDENCE_FALLBACK = 0.5


def _mean_confidence(segments) -> float | None:
    """Mean segment confidence, or None when no segment
    carries a real confidence (0.0 means "not reported",
    not "certainly wrong")."""
    confs = [s.get("confidence") for s in segments or []]
    confs = [c for c in confs
             if isinstance(c, (int, float)) and c > 0.0]
    if not confs:
        return None
    return sum(confs) / len(confs)


def _with_fallback(run, language):
    """Run `run(language)`; when a hint was given and the
    hint decode is low-confidence, retry with auto-detect
    (language=None) and keep the better (higher mean
    confidence) result. `run` is a one-argument callable
    returning a result dict (a local or Groq pass).
    The returned dict gains "language_used" (the hint code,
    or "auto") and "language_fallback" (True only when the
    kept result came from the auto retry). A failed retry
    keeps the first result — a usable transcript is never
    thrown away for a failed second opinion."""
    language = validate_language(language)
    result = run(language)
    if language is None:
        result["language_used"] = "auto"
        result["language_fallback"] = False
        return result
    mean = _mean_confidence(result.get("segments"))
    if mean is None or mean >= _LOW_CONFIDENCE_FALLBACK:
        result["language_used"] = language
        result["language_fallback"] = False
        return result
    try:
        retry = run(None)
    except Exception:  # noqa: BLE001 - keep the first result
        result["language_used"] = language
        result["language_fallback"] = False
        return result
    retry_mean = _mean_confidence(retry.get("segments"))
    if retry_mean is not None and retry_mean > mean:
        retry["language_used"] = "auto"
        retry["language_fallback"] = True
        return retry
    result["language_used"] = language
    result["language_fallback"] = False
    return result


def transcribe_file(path: str, threshold: float | None = None,
                    language: str | None = None) -> dict:
    """Transcribe an audio file with the real ASR model.

    Returns {"transcript": str, "segments": [...],
    "transcription_time_s": float, "model": str,
    "language_used": str, "language_fallback": bool}. Each
    segment has start_s, end_s, text, confidence (0..1, from
    the segment's average log-probability), unclear (bool)
    and words (per-word start/end/confidence). Raises
    ASRUnavailableError when the model cannot run,
    ASRDecodeError when the audio cannot be decoded.
    `threshold` overrides the unclear threshold for this call
    (separated audio uses its own measured threshold — see
    separate.py); None means the active threshold
    (auto-calibrated, else the per-model table).
    `language` is the optional 2-letter ISO-639-1 hint (§97):
    it is passed to faster-whisper's `language` parameter, so
    the recogniser decodes in that language instead of
    auto-detecting; None (absent/invalid) keeps auto-detect.
    The hint only steers recognition — the transcript's script
    is never relabelled or post-edited.
    §98 (F-08): when the hint decode comes back
    low-confidence (mean segment confidence < 0.5), the file
    is retried with auto-detect and the better result is
    kept — a wrong hint no longer forces a wrong-language
    decode. "language_used" names the language of the kept
    result ("auto" for the retry); "language_fallback" is
    True only when the retry won.
    """
    return _with_fallback(
        lambda lang: _transcribe_file_once(path, threshold, lang),
        language)


def _transcribe_file_once(path: str, threshold: float | None = None,
                         language: str | None = None) -> dict:
    """One local-model pass (no fallback): transcribe an
    audio file with the real ASR model.

    Returns {"transcript": str, "segments": [...],
    "transcription_time_s": float, "model": str}. Each segment has
    start_s, end_s, text, confidence (0..1, from the segment's
    average log-probability), unclear (bool) and words (per-word
    start/end/confidence). Raises ASRUnavailableError when the model
    cannot run, ASRDecodeError when the audio cannot be decoded.
    `threshold` overrides the unclear threshold for this call
    (separated audio uses its own measured threshold — see
    separate.py); None means the active threshold
    (auto-calibrated, else the per-model table).
    `language` is the optional 2-letter ISO-639-1 hint (§97):
    it is passed to faster-whisper's `language` parameter, so
    the recogniser decodes in that language instead of
    auto-detecting; None (absent/invalid) keeps auto-detect.
    The hint only steers recognition — the transcript's script
    is never relabelled or post-edited.
    """
    model = _load_model()
    threshold = active_threshold() if threshold is None else threshold
    language = validate_language(language)
    t0 = time.monotonic()
    try:
        segments_iter, _info = model.transcribe(
            path, beam_size=1, word_timestamps=True,
            language=language)
        segments = []
        parts = []
        for seg in segments_iter:
            confidence = round(math.exp(max(-10.0, seg.avg_logprob)), 2)
            words = []
            for w in (seg.words or []):
                words.append({
                    "word": w.word,
                    "start_s": round(w.start, 2),
                    "end_s": round(w.end, 2),
                    "confidence": _word_confidence(w.probability),
                })
            text = seg.text.strip()
            segments.append({
                "start_s": round(seg.start, 2),
                "end_s": round(seg.end, 2),
                "text": text,
                "confidence": confidence,
                "unclear": seg.avg_logprob < threshold,
                "words": words,
            })
            parts.append(text)
    except (ASRUnavailableError, ASRDecodeError):
        raise
    except Exception as exc:
        raise ASRDecodeError(
            f"Could not decode or transcribe this audio file: {exc}"
        ) from exc
    return {"transcript": " ".join(p for p in parts if p),
            "segments": segments,
            "transcription_time_s": round(time.monotonic() - t0, 4),
            "model": f"faster-whisper-{model_name()}"}


def transcribe_via_groq(path: str, config: dict | None = None,
                        threshold: float | None = None,
                        language: str | None = None) -> dict:
    """Transcribe one file with Groq's /audio/transcriptions
    (OpenAI-compatible). Returns the same shape as transcribe_file:
    {"transcript", "segments", "transcription_time_s", "model",
    "language_used", "language_fallback"} with model
    "groq-<model id>".

    response_format=verbose_json returns real segments with start/end
    times (and avg_logprob when the provider sends it), so the notes
    step, the unclear flags and diarization work exactly as with the
    local model. When a segment carries no avg_logprob its confidence
    is 0.0 and it is not flagged unclear — Groq's plain transcript
    has no confidence to report, so nothing is invented. Raises
    RuntimeError on any failure; the caller (transcribe) falls back
    to the local model.
    `language` is the optional 2-letter ISO-639-1 hint (§97):
    it rides as the `language` form field, so Groq decodes in
    that language instead of auto-detecting; None (absent or
    invalid) omits the field and keeps auto-detect.
    §98 (F-08): same hint fallback as the local path — a
    low-confidence hint decode is retried with auto-detect
    and the better result kept. When Groq reports no
    confidence at all, no retry is attempted (nothing to
    judge by), so a plain transcript costs exactly one call.
    """
    if config is None:
        config = groq_asr_config()
    if config is None:
        raise RuntimeError("Groq ASR is not configured.")
    return _with_fallback(
        lambda lang: _transcribe_via_groq_once(path, config, threshold,
                                               lang),
        language)


def _transcribe_via_groq_once(path: str, config: dict,
                              threshold: float | None = None,
                              language: str | None = None) -> dict:
    """One Groq pass (no fallback). `config` is already
    resolved by transcribe_via_groq."""
    threshold = active_threshold() if threshold is None else threshold
    language = validate_language(language)
    mime = _GROQ_AUDIO_MIME.get(Path(path).suffix.lower(),
                                "application/octet-stream")
    t0 = time.monotonic()
    data = {"model": config["model"],
            "response_format": "verbose_json"}
    if language is not None:
        data["language"] = language
    with open(path, "rb") as fh:
        resp = httpx.post(
            f"{config['base_url']}/audio/transcriptions",
            headers={"Authorization": f"Bearer {config['api_key']}"},
            files={"file": (Path(path).name, fh, mime)},
            data=data,
            timeout=120.0)
    try:
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        raise RuntimeError(f"Groq transcription failed ({exc}).") from exc
    text = (data.get("text") or "").strip()
    segments = []
    for seg in data.get("segments") or []:
        avg = seg.get("avg_logprob")
        has_avg = isinstance(avg, (int, float))
        confidence = round(math.exp(max(-10.0, avg)), 2) \
            if has_avg else 0.0
        segments.append({
            "start_s": round(float(seg.get("start", 0.0)), 2),
            "end_s": round(float(seg.get("end", 0.0)), 2),
            "text": (seg.get("text") or "").strip(),
            "confidence": confidence,
            "unclear": (avg < threshold) if has_avg else False,
            "words": [],
        })
    if not segments and text:
        segments = [{"start_s": 0.0, "end_s": 0.0, "text": text,
                     "confidence": 0.0, "unclear": False, "words": []}]
    return {"transcript": text,
            "segments": segments,
            "transcription_time_s": round(time.monotonic() - t0, 4),
            "model": f"groq-{config['model']}"}


def transcribe(path: str, threshold: float | None = None,
               language: str | None = None) -> dict:
    """Transcribe one file, preferring Groq's whisper-large-v3-turbo
    when the Groq API is configured, else the local faster-whisper
    model (WHISPER_MODEL, default small). A Groq failure falls back
    to local — the upload never fails just because the API is down.
    `language` is the optional 2-letter ISO-639-1 hint (§97):
    it is passed to whichever provider runs, so Arabic speech is
    decoded as Arabic instead of auto-detected (which misread it
    as Latin transliteration live); None keeps auto-detect.
    """
    config = groq_asr_config()
    if config is not None:
        try:
            return transcribe_via_groq(path, config, threshold,
                                       language)
        except Exception:
            pass
    return transcribe_file(path, threshold, language)


def _normalise(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).split()


def wer(reference: str, hypothesis: str) -> dict:
    """Word error rate of a hypothesis against a reference script.

    Returns {"wer": float, "edits": int, "ref_words": int}.
    Used by the evaluation and by tests, never by the endpoint.
    """
    ref = _normalise(reference)
    hyp = _normalise(hypothesis)
    if not ref:
        return {"wer": 0.0 if not hyp else 1.0, "edits": len(hyp),
                "ref_words": 0}
    prev = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, 1):
        cur = [i]
        for j, hw in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (rw != hw)))
        prev = cur
    edits = prev[-1]
    return {"wer": round(edits / len(ref), 4), "edits": edits,
            "ref_words": len(ref)}
