"""Generate a two-voice dialogue sample for the diarization test.

Two Piper voices alternate sentences, so the speaker of every
sentence is known: Lessac speaks Sara's lines, Ryan speaks Omar's.
`dialogue.wav` is the audio, `dialogue.txt` is the ground truth
(one line per sentence: "SPEAKER: text"). The app never reads the
.txt — it is only for scoring.

Run: ~/p2-venv/bin/python sample_audio/generate_dialogue.py
"""
from __future__ import annotations

import struct
import wave
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLE_RATE = 22050

# (speaker, voice model file, sentence)
LINES = [
    ("Sara", "en_US-lessac-medium.onnx",
     "Good morning, let's start the review of the Atlas launch plan."),
    ("Omar", "en_US-ryan-medium.onnx",
     "The beta feedback was positive, and nine out of ten testers "
     "would recommend Atlas."),
    ("Sara", "en_US-lessac-medium.onnx",
     "We decided to launch on 15 December at 49 per month."),
    ("Omar", "en_US-ryan-medium.onnx",
     "Sara will send the final checklist by Friday, and I will "
     "confirm the supplier date by Wednesday."),
    ("Sara", "en_US-lessac-medium.onnx",
     "Marketing will start the teaser campaign next Monday."),
    ("Omar", "en_US-ryan-medium.onnx",
     "The main risk is the supplier delay, so we will order the "
     "backup stock this week."),
]

VOICES_DIR = Path.home() / "p2-tools" / "piper-voices"
GAP_S = 0.4  # silence between turns


def _synth(text: str, voice_path: Path) -> list[int]:
    from piper import PiperVoice
    from piper.config import SynthesisConfig
    voice = PiperVoice.load(str(voice_path))
    samples: list[int] = []
    for chunk in voice.synthesize(text, SynthesisConfig()):
        samples.extend(struct.unpack(
            f"<{len(chunk.audio_int16_bytes) // 2}h",
            chunk.audio_int16_bytes))
    return samples


def main() -> None:
    audio: list[int] = []
    truth_lines: list[str] = []
    for speaker, voice_file, sentence in LINES:
        print(f"synthesising {speaker}: {sentence[:40]}...", flush=True)
        audio.extend(_synth(sentence, VOICES_DIR / voice_file))
        audio.extend([0] * int(GAP_S * SAMPLE_RATE))
        truth_lines.append(f"{speaker}: {sentence}")
    with wave.open(str(HERE / "dialogue.wav"), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(struct.pack(f"<{len(audio)}h", *audio))
    (HERE / "dialogue.txt").write_text("\n".join(truth_lines) + "\n",
                                        encoding="utf-8")
    print(f"done: dialogue.wav ({len(audio) / SAMPLE_RATE:.1f}s), "
          f"{len(LINES)} turns", flush=True)


if __name__ == "__main__":
    main()
