"""Audio validation for Problem 2: WAV header parsing (stdlib `wave`),
MP3 duration via ffprobe when it is installed, silence detection.

This module only answers "is this a readable audio file, how long
is it, and is it silent?". The transcript comes from the real ASR
model (see asr.py), never from these bytes.
"""
from __future__ import annotations

import io
import shutil
import struct
import subprocess
import tempfile
import wave

MAX_DURATION_S = 10 * 60  # 10 minutes per file


class AudioValidationError(ValueError):
    """Raised for empty / corrupt / unsupported / truncated audio."""


def _max_abs_sample(frames: bytes, sampwidth: int, nchannels: int) -> int:
    """Largest absolute sample value in the frame bytes.

    8-bit WAV samples are unsigned around 128; wider samples are
    signed little-endian. Only used to tell silence (all samples at
    the silent level) from speech-like audio.
    """
    if not frames:
        return 0
    if sampwidth == 1:
        return max(abs(b - 128) for b in frames)
    fmt = {2: "h", 3: None, 4: "i"}[sampwidth]
    if fmt is None:  # 24-bit: take the top 16 bits of each sample
        peak = 0
        for i in range(0, len(frames) - 2, 3):
            v = int.from_bytes(frames[i:i + 3], "little", signed=True)
            peak = max(peak, abs(v))
        return peak
    count = len(frames) // struct.calcsize(fmt)
    return max((abs(v) for v in struct.unpack(f"<{count}{fmt}", frames)), default=0)


def validate_wav(data: bytes) -> tuple[float, bool]:
    """Validate WAV bytes; return (duration_s, is_silent).

    Raises AudioValidationError on empty / corrupt / truncated WAV,
    or on a header-only file with zero frames. Duration comes from
    the header: frames / rate. Truncation is caught by reading all
    frames and comparing against the frame count the header claims.
    §98 (N-17): the RIFF/WAVE magic is checked explicitly
    before wave.open (which used to be the only check) — a
    renamed non-WAV now fails with a clear message.
    """
    if not data:
        raise AudioValidationError("Empty file: no audio data was uploaded.")
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise AudioValidationError(
            "Corrupt or unsupported WAV: no RIFF/WAVE header found.")
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            nchannels = wav.getnchannels()
            sampwidth = wav.getsampwidth()
            framerate = wav.getframerate()
            nframes = wav.getnframes()
            if framerate <= 0:
                raise AudioValidationError("Corrupt WAV: sample rate is zero.")
            if nchannels < 1 or sampwidth not in (1, 2, 3, 4):
                raise AudioValidationError("Corrupt WAV: unsupported channels or sample width.")
            if nframes == 0:
                raise AudioValidationError("Empty WAV: the header declares zero frames of audio.")
            frames = wav.readframes(nframes)
    except AudioValidationError:
        raise
    except (wave.Error, EOFError, ValueError) as exc:
        raise AudioValidationError(f"Corrupt or unreadable WAV file: {exc}") from exc
    expected_bytes = nframes * nchannels * sampwidth
    if len(frames) < expected_bytes:
        raise AudioValidationError(
            "Truncated WAV: the file ends before the frame count in its header.")
    duration = nframes / framerate
    return duration, _max_abs_sample(frames, sampwidth, nchannels) == 0


def _mp3_duration_ffprobe(data: bytes) -> float | None:
    """MP3 duration from ffprobe, when ffprobe is installed. The
    bytes are written to a temporary file (deleted afterwards) and
    ffprobe reads the container duration — no bitrate guess, no
    invented number. Returns None when ffprobe is not installed,
    fails, or reports no duration; the caller then reports the
    duration as unknown instead of guessing."""
    if shutil.which("ffprobe") is None:
        return None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp3",
                                         delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries",
                 "format=duration", "-of", "csv=p=0", tmp_path],
                capture_output=True, text=True, timeout=10)
        finally:
            import os
            os.unlink(tmp_path)
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        duration = float(out.stdout.strip())
    except ValueError:
        return None
    return duration if duration > 0 else None


def validate_mp3(data: bytes) -> float | None:
    """Minimal MP3 sanity check: non-empty, and starting with an ID3
    tag or an MPEG frame sync. Anything else is rejected as not an
    MP3. Returns the duration from ffprobe when available, else
    None — the duration stays unknown rather than guessed."""
    if not data:
        raise AudioValidationError("Empty file: no audio data was uploaded.")
    if data[:3] == b"ID3":
        return _mp3_duration_ffprobe(data)
    if len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0:
        return _mp3_duration_ffprobe(data)
    raise AudioValidationError(
        "Corrupt or unsupported MP3: no ID3 tag or MPEG frame sync found.")


def validate_audio(filename: str, data: bytes) -> tuple[str, float | None, bool]:
    """Validate by extension, then content. Returns
    (audio_format, duration_s or None, is_silent).

    Raises AudioValidationError for anything unusable, and
    ValueError (via the caller, as HTTP 400) when the WAV is longer
    than MAX_DURATION_S.
    """
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext == ".wav":
        duration, is_silent = validate_wav(data)
        if duration > MAX_DURATION_S:
            raise AudioValidationError(
                f"Audio is {duration:.1f}s long; the limit is 10 minutes.")
        return "wav", duration, is_silent
    if ext == ".mp3":
        duration = validate_mp3(data)
        if duration is not None and duration > MAX_DURATION_S:
            raise AudioValidationError(
                f"Audio is {duration:.1f}s long; the limit is 10 minutes.")
        # Silence is not detected for MP3 (no frame decoding here);
        # duration is the ffprobe value when available, else None.
        return "mp3", duration, False
    raise AudioValidationError(
        f"Unsupported file type '{ext}'; only .wav and .mp3 are accepted.")
