"""Overlapped-speech separation for Problem 2 (opt-in, SEPARATE_OVERLAP=1).

Two voices speaking at once defeat plain ASR (overlap.wav: WER 0.612,
notes withheld). Demucs was tried and rejected — it separates music
stems, not speakers; both voices land in its one vocals stem
(WER 0.774 / 0.556, worse than unseparated). SepFormer
(speechbrain/sepformer-libri2mix, trained on two-speaker mixtures)
does separate speakers: on the same overlap.wav its two tracks
score WER 0.065 vs speaker A and 0.000 vs speaker B (measured
2026-12-02, faster-whisper `small` on each track).

Design, in the same spirit as diarization (opt-in, never fails an
upload):

- Off by default. SEPARATE_OVERLAP=1 enables it for an upload.
- The separator runs first (8 kHz — that is what the Libri2Mix
  model was trained on; the upload is resampled down and each
  track back up to 16 kHz for ASR), then each track is transcribed
  on its own. The response keeps one stream per separated speaker
  (track 0, then track 1), each segment labelled SPEAKER_01 /
  SPEAKER_02 by track — the tracks ARE the speakers, so diarization
  is skipped when separation ran. The transcript is the two
  streams concatenated in track order, not interleaved by time:
  interleaving by start time would scramble the word order (both
  speakers talk through the whole clip) and inflate WER even when
  every word is right.
- It is SLOW on this machine: ~55 s to separate 10.7 s of audio
  (about 5x real-time on 1.5 shared CPUs), plus one ASR pass per
  track. Use it for short overlapped clips, not whole meetings,
  and prefer the async /audio/jobs route for anything long.
- Optional dependencies: CPU torch + SpeechBrain + scipy. When
  they are not installed, or the weights are not present,
  available() is False and the upload falls back to plain
  transcription — separation never fails an upload.
- Weights: SepFormer is ~113 MB and is NOT shipped in the repo.
  Download it once with curl (resume works) into the model dir —
  SEPFORMER_DIR, or ~/.cache/sepformer-libri2mix by default:
      mkdir -p ~/.cache/sepformer-libri2mix
      cd ~/.cache/sepformer-libri2mix
      for f in encoder.ckpt decoder.ckpt masknet.ckpt hyperparams.yaml; do
        curl -sL -C - -o "$f" \
          "https://huggingface.co/speechbrain/sepformer-libri2mix/resolve/main/$f"
      done
  (Do not let the app download from the Hub at runtime: the Hub API
  drops connections through this proxy and the load hangs — the
  weights must already be on disk. The model is loaded from that
  local directory only.)
"""
from __future__ import annotations

import os
import tempfile
import time
import wave
from pathlib import Path

_MODEL = None
_MODEL_DIR: Path | None = None

# The unclear threshold for SEPARATED audio (small model only).
# Separation costs Whisper confidence systematically: the
# separator is band-limited to 8 kHz, so even perfectly recognised
# separated speech scores lower (clear-separated segments
# -0.248..-0.174, median -0.211) than the same words unseparated
# (clear -0.18..-0.09), and the plain -0.24 threshold flags the
# good track unclear. But muffled speech collapses much further
# through the separator (muffled-separated median -0.739,
# segments -1.31..-0.63, transcript garbled — "39th month",
# "free display site", one hallucinated non-English segment),
# so a threshold measured on the separated pair separates them
# cleanly: midpoint (-0.211 + -0.739) / 2 = -0.475, gap 0.528.
# Measured 2026-12-02 with `small` by separating overlap.wav
# clear and muffled (exact evaluation muffle recipe). A word-
# probability rule was tried and rejected for this: one
# muffled-separated segment scores mean word probability 0.82
# while being confidently wrong, so word probabilities cannot
# be the discriminator here — the segment log-probability can.
# Other models use the plain active threshold (unmeasured for
# separated audio, documented, not pretended).
SEPARATED_UNCLEAR_LOGPROB = -0.475

# Files the local model directory must contain.
_REQUIRED_FILES = ("hyperparams.yaml", "encoder.ckpt", "decoder.ckpt",
                   "masknet.ckpt")
_REQUIRED_FILES = ("hyperparams.yaml", "encoder.ckpt", "decoder.ckpt",
                   "masknet.ckpt")


class SeparationUnavailableError(RuntimeError):
    """SepFormer cannot run here (deps or weights missing)."""


def enabled() -> bool:
    """Separation is opt-in: SEPARATE_OVERLAP=1."""
    return os.environ.get("SEPARATE_OVERLAP", "").strip() == "1"


def model_dir() -> Path:
    """SEPFORMER_DIR, or ~/.cache/sepformer-libri2mix by default."""
    override = os.environ.get("SEPFORMER_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".cache" / "sepformer-libri2mix"


def available() -> bool:
    """True when the separator can run: torch + SpeechBrain +
    scipy importable and the weights on disk."""
    try:
        import scipy.signal  # noqa: F401
        import speechbrain  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    d = model_dir()
    return all((d / f).is_file() for f in _REQUIRED_FILES)


def _load_model():
    global _MODEL, _MODEL_DIR
    d = model_dir()
    if _MODEL is not None and _MODEL_DIR == d:
        return _MODEL
    try:
        from speechbrain.inference.separation import SepformerSeparation
    except ImportError as exc:
        raise SeparationUnavailableError(
            "speechbrain is not installed; separation needs CPU torch "
            "+ SpeechBrain (see separate.py).") from exc
    if not all((d / f).is_file() for f in _REQUIRED_FILES):
        missing = [f for f in _REQUIRED_FILES if not (d / f).is_file()]
        raise SeparationUnavailableError(
            f"SepFormer weights missing from '{d}': {', '.join(missing)}. "
            "Download them with curl as described in separate.py.")
    try:
        _MODEL = SepformerSeparation.from_hparams(source=str(d),
                                                  savedir=str(d))
    except Exception as exc:
        raise SeparationUnavailableError(
            f"Could not load SepFormer from '{d}': {exc}.") from exc
    _MODEL_DIR = d
    return _MODEL


def _decode_mono_8k(path: str):
    """Decode an audio file (wav or mp3) to mono float32 at 8 kHz
    using av (a faster-whisper dependency, so always present when
    ASR is). Returns a torch tensor of shape [1, samples]."""
    import numpy as np
    import torch
    from scipy.signal import resample_poly

    import av

    container = av.open(path)
    stream = next(s for s in container.streams if s.type == "audio")
    resampler = av.audio.resampler.AudioResampler(
        format="flt", layout="mono", rate=stream.rate)
    chunks = []
    for frame in container.decode(stream):
        # av 13 resample() returns a list of frames (possibly empty).
        resampled = resampler.resample(frame)
        if not resampled:
            continue
        frames = resampled if isinstance(resampled, list) else [resampled]
        for out in frames:
            chunks.append(out.to_ndarray()[0])
    if not chunks:
        raise SeparationUnavailableError(
            f"No audio frames could be decoded from '{path}'.")
    pcm = np.concatenate(chunks).astype(np.float32)
    if stream.rate != 8000:
        from math import gcd
        g = gcd(stream.rate, 8000)
        pcm = resample_poly(pcm, 8000 // g, stream.rate // g).astype(np.float32)
    return torch.from_numpy(pcm).unsqueeze(0)


def _write_wav_16k(path: str, samples) -> None:
    """Write float32 mono samples at 16 kHz as 16-bit PCM WAV."""
    import numpy as np

    pcm = np.clip(np.asarray(samples, dtype=np.float64),
                  -1.0, 1.0)
    pcm = (pcm * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())


def separate_file(path: str, out_dir: str | None = None) -> list[str]:
    """Separate one file into two single-speaker tracks (16 kHz
    WAV). Returns the two track paths. Raises
    SeparationUnavailableError when separation cannot run. The
    caller owns the returned files (they live in a fresh temp
    dir unless out_dir is given)."""
    import torch
    from scipy.signal import resample_poly

    model = _load_model()
    wav8k = _decode_mono_8k(path)
    with torch.no_grad():
        estimated = model.separate_batch(wav8k)
    n_tracks = estimated.shape[2]
    dest = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(
        prefix="p2-sep-"))
    dest.mkdir(parents=True, exist_ok=True)
    tracks = []
    for i in range(n_tracks):
        track16k = resample_poly(estimated[0, :, i].numpy(), 2, 1)
        track_path = dest / f"track{i}.wav"
        _write_wav_16k(str(track_path), track16k)
        tracks.append(str(track_path))
    return tracks


def transcribe_separated(path: str, language: str | None = None) -> dict:
    """Separate one file and transcribe each track with the real
    ASR model. Returns an asr-shaped dict (transcript, segments,
    transcription_time_s, model) plus separation_time_s and
    tracks. Segments are track-major (all of track 0, then track
    1) and carry a speaker label per track (SPEAKER_01 /
    SPEAKER_02) — the tracks are the speakers. The transcript is
    the two streams concatenated in track order (see the module
    docstring for why it is not interleaved by time).
    `language` is the optional 2-letter ISO-639-1 hint (§97):
    it rides into each track's local transcription, like the
    plain path — the separated path uses the local model only,
    so the Groq hint does not apply here."""
    from . import asr

    # Separated tracks are scored against the separated-audio
    # threshold (measured with `small`); any other model uses the
    # plain active threshold.
    threshold = (SEPARATED_UNCLEAR_LOGPROB
                 if "small" in asr.model_name().lower() else None)
    t0 = time.monotonic()
    tracks = separate_file(path)
    separation_time_s = round(time.monotonic() - t0, 4)
    segments: list[dict] = []
    parts: list[str] = []
    transcription_time_s = 0.0
    model_label = ""
    try:
        for i, track in enumerate(tracks):
            result = asr.transcribe_file(track, threshold=threshold,
                                         language=language)
            transcription_time_s += result["transcription_time_s"]
            model_label = result["model"]
            speaker = f"SPEAKER_{i + 1:02d}"
            for seg in result["segments"]:
                seg = dict(seg)
                seg["speaker"] = speaker
                segments.append(seg)
            if result["transcript"]:
                parts.append(result["transcript"])
    finally:
        for track in tracks:
            try:
                os.unlink(track)
            except OSError:
                pass
        try:
            parent = Path(tracks[0]).parent if tracks else None
            if parent is not None and parent.name.startswith("p2-sep-"):
                parent.rmdir()
        except OSError:
            pass
    return {"transcript": " ".join(parts), "segments": segments,
            "transcription_time_s": round(transcription_time_s, 4),
            "model": model_label,
            "separation_time_s": separation_time_s,
            "tracks": len(tracks)}
