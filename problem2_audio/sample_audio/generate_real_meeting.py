"""Regenerate real-meeting.wav: three LibriSpeech test-clean clips
from three different speakers, joined with 0.5 s of silence, as a
multi-speaker real-human test — the closest thing to a real meeting
in this folder without recording one. The clips are read-aloud
audiobook sentences, so they test recognition and diarization on
real voices, not meeting-note extraction.

Inputs (already in this folder): real-human-1089.wav/.txt (10.4 s),
real-human-1188.wav/.txt (10.7 s), real-human-1221.wav/.txt (24.9 s).
Output: real-meeting.wav (~47.0 s) + real-meeting.txt (the three
transcripts joined) + real-meeting-README.txt (speaker boundaries).

Run: python generate_real_meeting.py  (needs ffmpeg)
"""
from __future__ import annotations

import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLIPS = ["real-human-1089", "real-human-1188", "real-human-1221"]
GAP_S = 0.5


def main() -> None:
    # One ffmpeg call: the three clips + generated silence between
    # them, all 16 kHz mono already, concatenated as-is.
    inputs: list[str] = []
    filt: list[str] = []
    for clip in CLIPS:
        inputs += ["-i", str(HERE / f"{clip}.wav")]
    filt.append(f"aevalsrc=0:d={GAP_S}:s=16000 [gap1];")
    filt.append(f"aevalsrc=0:d={GAP_S}:s=16000 [gap2];")
    filt.append("[0:a][gap1][1:a][gap2][2:a]concat=n=5:v=0:a=1[out]")
    subprocess.run(["ffmpeg", "-y", "-v", "error", *inputs,
                    "-filter_complex", "".join(filt),
                    "-map", "[out]",
                    str(HERE / "real-meeting.wav")], check=True)
    # Reference transcript: the three clip transcripts joined.
    texts = [(HERE / f"{c}.txt").read_text(encoding="utf-8").strip()
             for c in CLIPS]
    (HERE / "real-meeting.txt").write_text(
        " ".join(texts) + "\n", encoding="utf-8")
    # Boundaries, from the clip durations (ffprobe).
    import json
    bounds, t = [], 0.0
    for clip, text in zip(CLIPS, texts):
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "json", str(HERE / f"{clip}.wav")],
            capture_output=True, text=True, check=True)
        dur = float(json.loads(probe.stdout)["format"]["duration"])
        bounds.append(f"{clip}: {t:.2f}–{t + dur:.2f} s")
        t += dur + GAP_S
    (HERE / "real-meeting-README.txt").write_text(
        "Real multi-speaker meeting built from three LibriSpeech\n"
        "test-clean clips (CC-BY-4.0), joined with 0.5 s of silence.\n"
        "Read-aloud audiobook sentences — tests recognition and\n"
        "diarization on real human voices, not meeting-note extraction.\n"
        f"Total duration: {t - GAP_S:.2f} s.\n"
        "Speaker boundaries:\n" + "\n".join(bounds) + "\n",
        encoding="utf-8")
    print(f"real-meeting.wav: {t - GAP_S:.2f} s")
    print("\n".join(bounds))


if __name__ == "__main__":
    main()
