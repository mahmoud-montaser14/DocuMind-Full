"""Generate harder Problem 2 robustness samples (round 5).

Three conditions the earlier samples never covered, so the numbers
in evaluation.md are honest about them instead of silent:

- meeting-reverb.wav — the Atlas clear meeting with room echo
  (ffmpeg aecho: two delayed repeats), ground truth is the same
  meeting-clear.txt.
- meeting-gb.wav — the same Atlas script spoken by a British voice
  (Piper en_GB-alan-medium), ground truth meeting-clear.txt again.
  Tests whether the ASR holds up on a different accent.
- overlap.wav — two voices speaking DIFFERENT sentences at the same
  time (Lessac + Ryan, second starts 1.0 s in). Ground truth is
  both sentences' words. This is the condition diarization and ASR
  are expected to fail on — the point is to measure how badly.

Run: ~/p2-venv/bin/python sample_audio/generate_robustness.py
Needs: piper-tts + en_GB-alan-medium.onnx in ~/p2-tools/piper-voices/
(and the two en_US voices already there), plus ffmpeg on PATH.
"""
from __future__ import annotations

import struct
import subprocess
import sys
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from generate_samples import CLEAR_SCRIPT, _synth_with_voice, _write_wav  # noqa: E402

SAMPLE_RATE = 22050
VOICES_DIR = Path.home() / "p2-tools" / "piper-voices"
GB_VOICE = VOICES_DIR / "en_GB-alan-medium.onnx"
LESSAC = VOICES_DIR / "en_US-lessac-medium.onnx"
RYAN = VOICES_DIR / "en_US-ryan-medium.onnx"

OVERLAP_A = ("We decided to launch on 15 December, and we agreed "
             "the launch price will be 49 per month. We also decided "
             "to offer a two week free trial for early users.")
OVERLAP_B = ("The main risk is the supplier delay, so we will order "
             "the backup stock this week. The second risk is the "
             "reports page loading time, and the team will test the "
             "fix on staging before Friday.")


def _reverb() -> None:
    src = HERE / "meeting-clear.wav"
    dst = HERE / "meeting-reverb.wav"
    if not src.is_file():
        raise SystemExit(f"missing {src} — run generate_samples.py first")
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-i", str(src),
        "-af", "aecho=0.8:0.7:60|120:0.4|0.25",
        str(dst),
    ], check=True)
    print(f"wrote {dst}")


def _british() -> None:
    if not GB_VOICE.is_file():
        raise SystemExit(f"Piper voice model not found at {GB_VOICE}.")
    samples = _synth_with_voice(CLEAR_SCRIPT, GB_VOICE)
    _write_wav(HERE / "meeting-gb.wav", samples)
    (HERE / "meeting-gb.txt").write_text(CLEAR_SCRIPT)
    print(f"wrote {HERE / 'meeting-gb.wav'} "
          f"({len(samples) / SAMPLE_RATE:.1f} s)")


def _overlap() -> None:
    a = _synth_with_voice(OVERLAP_A, LESSAC)
    b = _synth_with_voice(OVERLAP_B, RYAN)
    _write_wav(HERE / "_overlap-a.wav", a)
    _write_wav(HERE / "_overlap-b.wav", b)
    # Second voice starts 1.0 s into the first; amix normalises.
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-i", str(HERE / "_overlap-a.wav"),
        "-i", str(HERE / "_overlap-b.wav"),
        "-filter_complex",
        "[1:a]adelay=1000|1000[b];[0:a][b]amix=inputs=2:normalize=0",
        str(HERE / "overlap.wav"),
    ], check=True)
    (HERE / "_overlap-a.wav").unlink()
    (HERE / "_overlap-b.wav").unlink()
    (HERE / "overlap.txt").write_text(OVERLAP_A + " " + OVERLAP_B)
    with wave.open(str(HERE / "overlap.wav"), "rb") as wav:
        dur = wav.getnframes() / wav.getframerate()
    print(f"wrote {HERE / 'overlap.wav'} ({dur:.1f} s)")


def main() -> None:
    _reverb()
    _british()
    _overlap()


if __name__ == "__main__":
    main()
