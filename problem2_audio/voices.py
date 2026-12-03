"""Voice enrollment for Problem 2: give diarization names.

Diarization (see diarize.py) clusters voices but cannot know a
name — SPEAKER_01 is a voice, not "Sara". Enrollment closes that
gap: the caller uploads one short clip of a single speaker per
person (`POST /audio/voices`, name + audio file), and the clip's
voiceprint (a 256-dim WeSpeaker embedding, the same model
diarization uses) is stored on disk in `voiceprints/`. On a later
upload with DIARIZE=1, each diarization cluster's mean embedding
is compared to the enrolled voiceprints by cosine similarity, and
a cluster is labelled with the enrolled name when it matches.

Matching is conservative by design: same-speaker pairs measured
<= 0.47 cosine distance (similarity >= 0.53) and cross-speaker
pairs >= 0.84 (similarity <= 0.16) on the dialogue sample, so the
match threshold is 0.35 cosine similarity — in the empty space
between them, with margin on both sides. A cluster that matches
nothing keeps its SPEAKER_xx label, and when two clusters would
match the same name, only the closer one takes it. A wrong name
is worse than no name: the enrollment clip must be one speaker
only, and a clip of mixed voices enrols a meaningless average.
Voiceprints are local-only (gitignored, like `job_store/`), and
enrollment never fails an upload — when the embedding model is
unavailable, enrollment itself answers 503 and diarization falls
back to SPEAKER_xx labels.
"""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import numpy as np

from . import diarize

VOICES_DIR = Path(__file__).resolve().parent / "voiceprints"
# Fallback for read-only filesystems (e.g. Vercel serverless, where
# only /tmp is writable).
_TMP_VOICES_DIR = Path(tempfile.gettempdir()) / "documind-voiceprints"
# Cosine similarity at or above this counts as the same voice.
# Measured on the dialogue sample (see module docstring).
MATCH_SIMILARITY = 0.35
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_ \-]{0,63}$")


def valid_name(name: str | None) -> bool:
    """A voice name is 1–64 chars, starting with a letter, no path
    separators or dots — it becomes a filename in voiceprints/."""
    return bool(name) and bool(_NAME_RE.match(name))


def _voiceprint_path(name: str, directory: Path | None = None) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_\-]", "_", name)
    return (directory or VOICES_DIR) / f"{safe}.json"


def enroll(audio_path: str, name: str) -> str:
    """Embed one speaker's clip and store the voiceprint on disk.
    Returns the name. Raises ValueError when the clip has no usable
    audio, RuntimeError when the embedding model is unavailable."""
    if not valid_name(name):
        raise ValueError(
            "Invalid voice name: 1-64 characters, starting with a "
            "letter, letters/digits/spaces/_/- only.")
    if not diarize.available():
        raise RuntimeError(
            "Speaker embedding model is unavailable; voice enrollment "
            "needs the diarization model (see diarize.py).")
    emb = diarize.embed_file(audio_path)
    if emb is None or float(np.linalg.norm(emb)) == 0:
        raise ValueError(
            "Could not embed this audio: no usable speech in the clip.")
    payload = json.dumps({
        "name": name,
        "embedding": [float(x) for x in emb],
    })
    last_exc: Exception | None = None
    for directory in (VOICES_DIR, _TMP_VOICES_DIR):
        try:
            directory.mkdir(parents=True, exist_ok=True)
            _voiceprint_path(name, directory).write_text(payload, encoding="utf-8")
            return name
        except OSError as exc:
            last_exc = exc
            continue
    raise OSError(f"Could not store voiceprint for '{name}': {last_exc}")


def list_voices() -> list[str]:
    """Enrolled names, sorted."""
    names: set[str] = set()
    for directory in (VOICES_DIR, _TMP_VOICES_DIR):
        if not directory.is_dir():
            continue
        for path in directory.glob("*.json"):
            try:
                names.add(json.loads(path.read_text(encoding="utf-8"))["name"])
            except (ValueError, KeyError, OSError):
                continue
    return sorted(names)


def load_voiceprints() -> dict[str, np.ndarray]:
    """{name: L2-normalised embedding} for every enrolled voice."""
    prints: dict[str, np.ndarray] = {}
    for directory in (VOICES_DIR, _TMP_VOICES_DIR):
        if not directory.is_dir():
            continue
        for path in directory.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                emb = np.asarray(data["embedding"], dtype=np.float64)
                norm = np.linalg.norm(emb)
                if emb.shape == (256,) and norm > 0:
                    prints[data["name"]] = emb / norm
            except (ValueError, KeyError, OSError):
                continue
    return prints


def delete_voice(name: str) -> bool:
    """Remove one enrolled voiceprint. True when one existed.
    Only the voiceprint stored under that exact name is removed —
    a different name that sanitises to the same filename does not
    delete it (a corrupt file with no stored name is removed by
    its filename instead)."""
    path: Path | None = None
    for directory in (VOICES_DIR, _TMP_VOICES_DIR):
        candidate = _voiceprint_path(name, directory)
        if candidate.is_file():
            path = candidate
            break
    if path is None:
        return False
    try:
        stored = json.loads(path.read_text(encoding="utf-8")).get("name")
    except (ValueError, OSError):
        stored = None
    if stored is not None and stored != name:
        return False
    if stored is None and path.stem != name:
        return False
    path.unlink(missing_ok=True)
    return True


def match_names(cluster_embeddings: dict[str, list[float]],
                voiceprints: dict[str, np.ndarray]) -> dict[str, str]:
    """Match diarization clusters to enrolled voices.

    `cluster_embeddings` maps SPEAKER_xx to its mean embedding
    (from diarize.diarize); returns {SPEAKER_xx: enrolled name}
    for clusters whose best cosine similarity is >=
    MATCH_SIMILARITY. Greedy best-first, so two clusters can never
    take the same name — the closer cluster wins, the other keeps
    its SPEAKER_xx label."""
    candidates: list[tuple[float, str, str]] = []
    for label, emb_list in cluster_embeddings.items():
        emb = np.asarray(emb_list, dtype=np.float64)
        norm = np.linalg.norm(emb)
        if norm == 0:
            continue
        emb = emb / norm
        for name, print_emb in voiceprints.items():
            sim = float(np.dot(emb, print_emb))
            if sim >= MATCH_SIMILARITY:
                candidates.append((sim, label, name))
    candidates.sort(reverse=True)
    rename: dict[str, str] = {}
    used_labels: set[str] = set()
    used_names: set[str] = set()
    for _sim, label, name in candidates:
        if label in used_labels or name in used_names:
            continue
        rename[label] = name
        used_labels.add(label)
        used_names.add(name)
    return rename
