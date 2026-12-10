"""Generate voice enrollment samples for Problem 2.

One short clip per person, a single speaker each — the clips
`POST /audio/voices` enrols so diarization can label a voice
with a name instead of SPEAKER_xx:

- enroll-sara.wav — Piper en_US-lessac-medium (the voice Sara's
  dialogue turns use), one sentence.
- enroll-omar.wav — Piper en_US-ryan-medium (Omar's voice), one
  sentence.

The sentences differ from the dialogue lines, so the test
measures voice matching, not text matching. The app never reads
these files except through the enrollment endpoint.

Run: ~/p2-venv/bin/python sample_audio/generate_enrollment.py
Needs: piper-tts + the two en_US voices in ~/p2-tools/piper-voices/
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from generate_samples import _synth_with_voice, _write_wav  # noqa: E402

SAMPLE_RATE = 22050
VOICES_DIR = Path.home() / "p2-tools" / "piper-voices"

CLIPS = [
    ("enroll-sara.wav", "en_US-lessac-medium.onnx",
     "Good morning, I will send the final launch checklist to the "
     "team by Friday, and I will review the beta feedback first."),
    ("enroll-omar.wav", "en_US-ryan-medium.onnx",
     "The beta feedback was positive, and I will confirm the "
     "supplier date by Wednesday before our next meeting."),
]


def main() -> None:
    for filename, voice_file, text in CLIPS:
        samples = _synth_with_voice(text, VOICES_DIR / voice_file)
        _write_wav(HERE / filename, samples)
        print(f"wrote {HERE / filename} "
              f"({len(samples) / SAMPLE_RATE:.1f} s)")


if __name__ == "__main__":
    main()
