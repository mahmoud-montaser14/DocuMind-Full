"""Speaker diarization for Problem 2 (opt-in, DIARIZE=1).

Why this exists: Whisper transcribes what was said, never who
said it, and the notes can only guess an action's owner from the
sentence text ("Sara will send ..."). Diarization adds a real
`speaker` label (SPEAKER_01, SPEAKER_02, ...) to every transcript
segment, from the voice itself.

How it works (all open source, no access token, no pyannote):
- Voice embeddings from a WeSpeaker ResNet34 model trained on
  VoxCeleb, run as ONNX (26 MB, downloaded once from Hugging Face
  on first use — same pattern as the Whisper model download).
- Each ASR segment is embedded as one unit (segments follow
  pauses, so a segment is normally one speaker; short fragments
  under 1 s take the label of the neighbouring segment instead).
  Segment-level embeddings separate cleanly on the test dialogue
  (same-speaker pairs ≤ 0.47 cosine distance, cross-speaker pairs
  ≥ 0.84), where 1.5 s sliding windows did not — windows straddle
  turn boundaries and mix both voices, so windows were tried and
  rejected.
- Segments are clustered with agglomerative clustering on cosine
  distance (scikit-learn); the number of speakers is estimated
  from the data, not assumed.

This is real diarization, with honest limits: it clusters voices,
it does not know names (SPEAKER_01 is not "Sara" — matching a
voice to a name needs an enrolled sample, which voices.py provides:
enroll a short clip per person and the cluster is labelled with
their name when it matches); short turns (< 1.5 s) and overlapping
speech are unreliable; and it needs the ONNX model + onnxruntime +
scikit-learn, so it is off by default and enabled with DIARIZE=1.
When it is off, or when it fails for any reason, the upload still
succeeds — the segments simply carry no speaker label.
"""
from __future__ import annotations

import hashlib
import math
import os
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

MODEL_URL = ("https://huggingface.co/csukuangfj/"
             "speaker-embedding-models/resolve/main/"
             "wespeaker_en_voxceleb_resnet34_LM.onnx")
MODEL_SHA256 = None  # pinned by download size check, not hash (see below)
CACHE_DIR = Path.home() / ".cache" / "aspirant-p2" / "diarization"
MODEL_PATH = CACHE_DIR / "wespeaker_en_voxceleb_resnet34_LM.onnx"
EXPECTED_BYTES = 26_530_550

SAMPLE_RATE = 16000
N_MELS = 80

_session = None


def enabled() -> bool:
    """Diarization is opt-in: DIARIZE=1."""
    return os.environ.get("DIARIZE", "").strip() == "1"


def available() -> bool:
    """True when the ONNX runtime and the model file are usable.
    The model is downloaded on first use (see _ensure_model)."""
    try:
        import onnxruntime  # noqa: F401
        import sklearn  # noqa: F401
    except ImportError:
        return False
    return _ensure_model() is not None


def _ensure_model() -> Path | None:
    """Download the embedding model once into the cache dir.
    Returns the path, or None when the download is unavailable."""
    if MODEL_PATH.is_file() and MODEL_PATH.stat().st_size == EXPECTED_BYTES:
        return MODEL_PATH
    try:
        import urllib.request
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_DIR / "model.onnx.tmp"
        urllib.request.urlretrieve(MODEL_URL, tmp)
        if tmp.stat().st_size != EXPECTED_BYTES:
            tmp.unlink(missing_ok=True)
            return None
        tmp.rename(MODEL_PATH)
        return MODEL_PATH
    except Exception:
        return None


def _load_session():
    global _session
    if _session is not None:
        return _session
    import onnxruntime as ort
    path = _ensure_model()
    if path is None:
        return None
    _session = ort.InferenceSession(str(path),
                                    providers=["CPUExecutionProvider"])
    return _session


def _read_audio_16k(path: str) -> np.ndarray:
    """Decode any .wav/.mp3 the app accepts to 16 kHz mono float32
    in [-1, 1], via ffmpeg (already required for MP3 duration).
    Falls back to stdlib `wave` for plain WAV files."""
    try:
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar",
             str(SAMPLE_RATE), "-f", "f32le", "-"],
            capture_output=True, timeout=120)
        if out.returncode == 0 and out.stdout:
            return np.frombuffer(out.stdout, dtype=np.float32)
    except (OSError, subprocess.SubprocessError):
        pass
    with wave.open(path, "rb") as wav:
        nchannels = wav.getnchannels()
        sampwidth = wav.getsampwidth()
        framerate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())
    if sampwidth == 2:
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        audio = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth}")
    if nchannels > 1:
        audio = audio.reshape(-1, nchannels).mean(axis=1)
    if framerate != SAMPLE_RATE:
        # Linear resample (good enough for embeddings; the model
        # itself is the sensitive part, not the resampler).
        n_out = int(len(audio) * SAMPLE_RATE / framerate)
        idx = np.linspace(0, len(audio) - 1, n_out)
        audio = np.interp(idx, np.arange(len(audio)), audio).astype(np.float32)
    return audio


def _fbank(audio: np.ndarray) -> np.ndarray:
    """80-dim log-Mel filterbank, 25 ms window / 10 ms shift —
    the features the WeSpeaker model was trained on. Implemented
    in numpy (no librosa/scipy dependency)."""
    frame_len = int(0.025 * SAMPLE_RATE)
    frame_step = int(0.010 * SAMPLE_RATE)
    n_frames = 1 + max(0, (len(audio) - frame_len) // frame_step)
    if n_frames <= 0:
        return np.zeros((1, N_MELS), dtype=np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(
        audio, frame_len)[::frame_step][:n_frames]
    frames = frames * np.hanning(frame_len)
    nfft = 512
    spec = np.abs(np.fft.rfft(frames, n=nfft, axis=1)) ** 2
    # Mel filterbank, 80 filters, 0–8 kHz.
    low, high = 0.0, 8000.0

    def _hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def _mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mel_points = np.linspace(_hz_to_mel(low), _hz_to_mel(high), N_MELS + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((nfft + 1) * hz_points / SAMPLE_RATE).astype(int)
    fbank = np.zeros((N_MELS, nfft // 2 + 1))
    for m in range(1, N_MELS + 1):
        f_m_minus, f_m, f_m_plus = bins[m - 1], bins[m], bins[m + 1]
        for k in range(f_m_minus, f_m):
            fbank[m - 1, k] = (k - f_m_minus) / max(1, f_m - f_m_minus)
        for k in range(f_m, f_m_plus):
            fbank[m - 1, k] = (f_m_plus - k) / max(1, f_m_plus - f_m)
    feats = np.dot(spec, fbank.T)
    feats = np.where(feats == 0, np.finfo(float).eps, feats)
    feats = np.log(feats)
    # Per-utterance mean normalisation, as in WeSpeaker training.
    feats = feats - feats.mean(axis=0, keepdims=True)
    return feats.astype(np.float32)


def _embed(session, audio: np.ndarray) -> np.ndarray:
    """One L2-normalised 256-dim embedding for a window of audio."""
    feats = _fbank(audio)
    name = session.get_inputs()[0].name
    out = session.run(None, {name: feats[np.newaxis, :, :]})[0]
    emb = np.asarray(out, dtype=np.float64).reshape(-1)
    norm = np.linalg.norm(emb)
    return emb / norm if norm > 0 else emb


def embed_file(path: str, max_seconds: float = 30.0) -> np.ndarray | None:
    """One embedding for a whole audio file — the voiceprint of the
    person speaking in it. Used by voice enrollment (see
    voices.py): the caller is expected to upload a short clip of a
    single speaker. Only the first `max_seconds` are embedded, so
    a long file cannot cost unbounded compute. Returns None when
    the embedding model is unavailable or the file has no audio."""
    session = _load_session()
    if session is None:
        return None
    try:
        audio = _read_audio_16k(path)
    except Exception:
        return None
    if len(audio) == 0:
        return None
    audio = audio[:int(max_seconds * SAMPLE_RATE)]
    if len(audio) < SAMPLE_RATE // 2:
        return None
    return _embed(session, audio)


def diarize(audio_path: str, segments: list[dict]) -> dict | None:
    """Label each ASR segment with a speaker. Returns
    {"speakers": [...], "segments": [...]} with a "speaker" key
    added to each segment, plus "embeddings": the mean embedding
    of each speaker label (for voiceprint matching in voices.py),
    or None when diarization is unavailable (model missing, no
    speech, or fewer than 2 segments)."""
    session = _load_session()
    if session is None or len(segments) < 2:
        return None
    try:
        audio = _read_audio_16k(audio_path)
    except Exception:
        return None
    # One embedding per segment. Segments under 1 s are too short
    # for a reliable embedding ("Wednesday." is 0.4 s) — they take
    # the label of the nearest embedded neighbour instead.
    embs: list[np.ndarray | None] = []
    for seg in segments:
        s0 = int(float(seg.get("start_s", 0)) * SAMPLE_RATE)
        s1 = int(float(seg.get("end_s", 0)) * SAMPLE_RATE)
        chunk = audio[s0:s1]
        if len(chunk) < SAMPLE_RATE:
            embs.append(None)
            continue
        embs.append(_embed(session, chunk))
    idx = [i for i, e in enumerate(embs) if e is not None]
    if len(idx) < 2:
        return None
    mat = np.stack([embs[i] for i in idx])
    # Cosine distance clustering; the threshold sets how different
    # two voices must be to count as two speakers. Measured on the
    # two-voice dialogue sample: same-speaker pairs <= 0.47,
    # cross-speaker pairs >= 0.84 — 0.65 sits in the empty space
    # between them.
    from sklearn.cluster import AgglomerativeClustering
    labels = AgglomerativeClustering(
        n_clusters=None, distance_threshold=0.65,
        metric="cosine", linkage="average").fit_predict(mat)
    by_index = dict(zip(idx, (int(l) for l in labels)))
    n_speakers = int(labels.max()) + 1
    speakers = [f"SPEAKER_{i + 1:02d}" for i in range(n_speakers)]

    def _label_for(i: int) -> int:
        if i in by_index:
            return by_index[i]
        # Short fragment: nearest embedded neighbour (previous
        # first — a fragment normally continues the speaker before
        # it), else the next one.
        for j in range(i - 1, -1, -1):
            if j in by_index:
                return by_index[j]
        for j in range(i + 1, len(segments)):
            if j in by_index:
                return by_index[j]
        return 0

    labelled = []
    for i, seg in enumerate(segments):
        seg = dict(seg)
        seg["speaker"] = speakers[_label_for(i)]
        labelled.append(seg)
    # Mean embedding per speaker label, for voiceprint matching:
    # a cluster's mean is the voice of that speaker in this file.
    embeddings: dict[str, list[float]] = {}
    for label in range(n_speakers):
        member_embs = [embs[i] for i in idx if by_index[i] == label]
        if member_embs:
            mean = np.stack(member_embs).mean(axis=0)
            mean = mean / np.linalg.norm(mean)
            embeddings[speakers[label]] = [float(x) for x in mean]
    return {"speakers": speakers, "segments": labelled,
            "embeddings": embeddings}
