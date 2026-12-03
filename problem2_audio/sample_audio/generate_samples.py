"""Regenerate the Problem 2 sample audio with Piper TTS (open source).

Run from anywhere: python sample_audio/generate_samples.py

The same meeting script is spoken three times, in three acoustic
conditions, so WER differences measure real robustness to noise —
not a different script per condition:

- meeting-clear.wav   — clean Piper speech (en_US-lessac-medium)
- meeting-noisy.wav   — the same speech + white noise at ~10 dB SNR
- meeting-unclear.wav — the same speech, muffled (moving-average
  lowpass, halved volume) + heavy noise at ~0 dB SNR
- meeting-2min.wav    — the same script spoken slower
  (length_scale 1.4, ~120 s) for the 2-minute latency check

`meeting-clear.txt` holds the script: it is the ground truth for
WER scoring (evaluation.md), NOT a transcript source — the app
never reads it. Silence and corrupted samples are stdlib-only.

Needs: pip install piper-tts, and the voice model
en_US-lessac-medium.onnx (+ .onnx.json) from
https://huggingface.co/rhasspy/piper-voices — set PIPER_VOICE to
its path, or put it in sample_audio/piper-voices/.
"""
from __future__ import annotations

import math
import os
import random
import struct
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
VOICE = Path(os.environ.get(
    "PIPER_VOICE",
    str(HERE / "piper-voices" / "en_US-lessac-medium.onnx")))
SAMPLE_RATE = 22050  # Hz, mono, 16-bit (Piper's native rate)

CLEAR_SCRIPT = """Good morning everyone, and welcome to our weekly project Atlas status meeting. Today we will review the launch plan, the beta feedback, and the remaining risks before launch. The goal for this meeting is to leave with a final launch date, a final price, and a clear owner for every remaining task.

First, the beta feedback was very positive. Testers liked the new dashboard, and they found the setup flow easy to follow. The main complaint was the slow loading time on the reports page, and the team is already working on a fix for that. Overall, nine out of ten testers said they would recommend Atlas to a colleague.

We decided to launch on 15 December, and we agreed the launch price will be 49 per month. We also decided to offer a two week free trial for early users. The launch will cover the web app first, and the mobile app will follow in January.

Sara will send the final launch checklist to the team by Friday. Omar must confirm the supplier delivery date by Wednesday. Layla will prepare the launch announcement draft by Thursday. Everyone should review the checklist before our next meeting on Monday.

Marketing will start the teaser campaign next Monday, and support will prepare answers for the most common questions. The help centre articles are ready, and the launch email is drafted. What about the refund policy for early buyers? How will we handle support tickets during launch week?

Finally, the main risk is the supplier delay, and we agreed to order the backup stock this week so the launch is not blocked. The second risk is the reports page loading time, and the team will test the fix on staging before Friday. If either risk gets worse, we will move the launch by one week rather than ship a broken product."""


def _synth(text: str, length_scale: float = 1.0) -> list[int]:
    from piper import PiperVoice
    from piper.config import SynthesisConfig
    if not VOICE.is_file():
        raise SystemExit(
            f"Piper voice model not found at {VOICE}. Download "
            "en_US-lessac-medium.onnx (+ .onnx.json) from "
            "https://huggingface.co/rhasspy/piper-voices and set "
            "PIPER_VOICE to its path.")
    voice = PiperVoice.load(str(VOICE))
    samples: list[int] = []
    for chunk in voice.synthesize(
            text, SynthesisConfig(length_scale=length_scale)):
        samples.extend(struct.unpack(
            f"<{len(chunk.audio_int16_bytes) // 2}h",
            chunk.audio_int16_bytes))
    return samples


def _write_wav(path: Path, samples: list[int], sr: int = SAMPLE_RATE) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sr)
        wav.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def _rms(samples: list[int]) -> float:
    return math.sqrt(sum(s * s for s in samples) / max(1, len(samples)))


def _add_noise(samples: list[int], snr_db: float, seed: int) -> list[int]:
    rng = random.Random(seed)
    target = _rms(samples) / (10 ** (snr_db / 20))
    return [max(-32768, min(32767, int(s + rng.gauss(0, target))))
            for s in samples]


def _muffle(samples: list[int]) -> list[int]:
    # Moving-average lowpass (window 8) + halve the volume.
    out, window, buf, idx, total = [], 8, [0] * 8, 0, 0
    for s in samples:
        total += s - buf[idx]
        buf[idx] = s
        idx = (idx + 1) % window
        out.append(max(-32768, min(32767, int(total / window * 0.5))))
    return out


SECOND_SCRIPT = """Good afternoon everyone, and welcome to our sprint planning for the Beacon mobile app. Today we will plan the next sprint, review the crash reports, and agree on what ships on Friday.

First, the crash reports are down by half since the last release, and users say the new search is much faster. The main complaint is the battery drain when the app runs in the background, and the team is already testing a fix for that. Overall, four out of five users rated the new version four stars or higher.

We decided to ship the offline mode on Friday, and we agreed the dark mode will follow in the next sprint. We also decided to raise the free storage limit from two to five gigabytes for all users.

Maya will finish the offline mode tests by Wednesday. Karim must fix the battery drain by Thursday. Jon will write the release notes by Friday. Everyone should update the sprint board before our next meeting on Tuesday.

Support will publish the new help articles on Monday, and design will share the new icons by Wednesday. What about the users on older phones? How will we handle the app store review delay?

Finally, the main risk is the app store review taking longer than expected, and we agreed to submit the build on Monday so the release is not blocked. The second risk is the battery fix breaking the background sync, and the team will test it on real phones before Thursday."""

SECOND_VOICE = Path(os.environ.get(
    "PIPER_VOICE_2",
    str(Path.home() / "p2-tools" / "piper-voices" / "en_US-ryan-medium.onnx")))


def _synth_with_voice(text: str, voice_path: Path,
                      length_scale: float = 1.0) -> list[int]:
    from piper import PiperVoice
    from piper.config import SynthesisConfig
    if not voice_path.is_file():
        raise SystemExit(f"Piper voice model not found at {voice_path}.")
    voice = PiperVoice.load(str(voice_path))
    samples: list[int] = []
    for chunk in voice.synthesize(
            text, SynthesisConfig(length_scale=length_scale)):
        samples.extend(struct.unpack(
            f"<{len(chunk.audio_int16_bytes) // 2}h",
            chunk.audio_int16_bytes))
    return samples


def main() -> None:
    script = " ".join(CLEAR_SCRIPT.split())
    print("synthesising with Piper (this takes ~1 minute)...", flush=True)
    clean = _synth(script)
    print(f"clean: {len(clean) / SAMPLE_RATE:.1f}s", flush=True)
    _write_wav(HERE / "meeting-clear.wav", clean)
    _write_wav(HERE / "meeting-noisy.wav", _add_noise(clean, 10.0, seed=7))
    _write_wav(HERE / "meeting-unclear.wav",
               _add_noise(_muffle(clean), 0.0, seed=11))
    slow = _synth(script, length_scale=1.4)
    _write_wav(HERE / "meeting-2min.wav", slow)
    print(f"2-minute sample: {len(slow) / SAMPLE_RATE:.1f}s", flush=True)
    (HERE / "meeting-clear.txt").write_text(CLEAR_SCRIPT.strip(),
                                            encoding="utf-8")
    for stem in ("meeting-noisy", "meeting-unclear"):
        old = HERE / f"{stem}.txt"
        if old.exists():
            old.unlink()  # ground truth is the one script, not per file
    # Second meeting: a different script, a different voice, different
    # people — this is the generalisation check: the notes code must
    # work on a meeting it was not tuned for, with names it has never
    # seen (Maya / Karim / Jon), not just on the Atlas script.
    script2 = " ".join(SECOND_SCRIPT.split())
    print("synthesising second meeting (Ryan voice)...", flush=True)
    clean2 = _synth_with_voice(script2, SECOND_VOICE)
    print(f"sprint-clear: {len(clean2) / SAMPLE_RATE:.1f}s", flush=True)
    _write_wav(HERE / "sprint-clear.wav", clean2)
    _write_wav(HERE / "sprint-noisy.wav", _add_noise(clean2, 10.0, seed=21))
    (HERE / "sprint-clear.txt").write_text(SECOND_SCRIPT.strip(),
                                           encoding="utf-8")
    old = HERE / "sprint-noisy.txt"
    if old.exists():
        old.unlink()
    # Silence (2 s, stdlib only) and a corrupted file for the
    # failure cases.
    _write_wav(HERE / "silence.wav", [0] * (2 * 8000), sr=8000)
    (HERE / "silence.txt").write_text("", encoding="utf-8")
    (HERE / "corrupted.wav").write_bytes(
        b"This is not a WAV file at all, just garbage bytes.\n" * 20)
    print("done: meeting-clear/noisy/unclear/2min, silence, corrupted",
          flush=True)


if __name__ == "__main__":
    main()
