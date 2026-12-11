"""Problem 2 — Real-Time Audio Intelligence router: upload audio, get
transcript segments + notes.

Upload persistence: every accepted file is saved to disk in the ONE
shared uploads/ folder at the repo root (see decision 9 in
docs/decisions.md), as <8-digit-random>_<original-filename>.
Limits: .wav / .mp3 only, 25 MB per file, 10 minutes duration.
Order of checks: file type (from the filename, before any bytes are
read) -> size (bounded streaming read, never an unbounded load) ->
content validation (empty / corrupted / truncated / too long) -> save
-> process. A rejected file is never saved. Processing happens in the
same request: POST /audio/upload returns the full result. For long
files there is also an asynchronous route (POST /audio/jobs returns
202 with a job_id; GET /audio/jobs/{job_id} polls for the result),
so a 10-minute file never holds a request open. With AUDIO_SYNC=1
the jobs route transcribes in the request instead (200 with the
finished job) — for serverless hosts where the background thread
never runs because the function is frozen after the response.

Transcription is real: faster-whisper (open-source Whisper, `small`
model, CPU, greedy decoding, word timestamps — see asr.py) reads the
saved audio file and returns recognised speech with real segment
timestamps and a real confidence per segment. Low-confidence
segments are flagged `unclear` and are never turned into notes.
Nothing is ever invented from audio the model could not recognise.
"""
from __future__ import annotations

import json
import os
import secrets
import tempfile
import threading
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from . import asr, diarize, separate, voices
from .audio import AudioValidationError, validate_audio
from problem1_rag.logging_config import Timer, new_trace_id
from .notes import summarise

router = APIRouter(prefix="/audio", tags=["problem2-audio"])

ALLOWED_UPLOAD_EXTENSIONS = {".wav", ".mp3"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB per file
MAX_FILENAME_ATTEMPTS = 10
# Shared uploads folder at the repo root (parents[2] of this file's
# folder), used by all problems — not one folder per problem.
UPLOADS_DIR = Path(__file__).resolve().parents[2] / "uploads"
# Async jobs are persisted here as one JSON file per job, so a
# server restart no longer loses them (see _save_job).
JOBS_DIR = Path(__file__).resolve().parent / "job_store"
# Fallbacks for read-only filesystems (e.g. Vercel serverless, where
# only /tmp is writable). Same-container upload -> poll works; the
# records do not survive cold starts.
_TMP_UPLOADS_DIR = Path(tempfile.gettempdir()) / "documind-uploads"
_TMP_JOBS_DIR = Path(tempfile.gettempdir()) / "documind-job-store"

# In-memory async jobs: {job_id: job record}. A cache over the
# on-disk job_store — get_job loads from disk when a job is not in
# memory, so jobs survive a restart.
_JOBS: dict[str, dict] = {}
_JOBS_LOCK = threading.Lock()


def _audio_sync_enabled() -> bool:
    """True when AUDIO_SYNC=1: POST /audio/jobs transcribes in the
    request instead of queueing a background thread. Serverless
    hosts (Vercel) freeze the function after the response, so the
    thread never runs there — the sync path is the only way an
    audio job completes on such a host. Unset (or anything but
    1/true/yes) keeps the async behaviour exactly as before."""
    return os.environ.get("AUDIO_SYNC", "").strip().lower() in {
        "1", "true", "yes"}


def _saved_upload_path(saved_name: str) -> Path:
    """Where an uploaded file actually lives: the shared uploads/
    folder first, then the /tmp fallback (read-only filesystems).
    _save_upload_unique can save to either and only returns the
    name, so the job worker must look in both — otherwise a job
    on a read-only filesystem would transcribe a path that does
    not exist."""
    for directory in (UPLOADS_DIR, _TMP_UPLOADS_DIR):
        path = directory / saved_name
        if path.is_file():
            return path
    return UPLOADS_DIR / saved_name


def _save_job(job: dict) -> None:
    """Persist one job record to job_store/<job_id>.json. Best
    effort: a failed write never fails the upload, it only means
    that job will not survive a restart. On a read-only filesystem
    the record goes to the /tmp fallback instead."""
    for directory in (JOBS_DIR, _TMP_JOBS_DIR):
        try:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"{job['job_id']}.json").write_text(
                json.dumps(job), encoding="utf-8")
            return
        except (OSError, TypeError, ValueError):
            continue


def _load_job(job_id: str) -> dict | None:
    """Load a job record from disk (and cache it in memory). Checks
    the project job_store first, then the /tmp fallback."""
    for directory in (JOBS_DIR, _TMP_JOBS_DIR):
        path = directory / f"{job_id}.json"
        if not path.is_file():
            continue
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(job, dict) or job.get("job_id") != job_id:
            return None
        return job
    return None


def _safe_filename(filename: str | None) -> str:
    """Basename only (no directories), non-empty, or HTTP 400."""
    name = Path(filename or "").name.strip()
    if not name:
        raise HTTPException(status_code=400, detail="Empty filename: a file must have a name.")
    stem, ext = name.rsplit(".", 1) if "." in name else (name, "")
    if not stem:
        name = f"file.{ext}" if ext else "file"
    return name


def _validate_extension(filename: str) -> None:
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'; only .wav and .mp3 are accepted.",
        )


async def _read_upload_bounded(f: UploadFile) -> bytes:
    """Read an upload in 1 MB chunks; HTTP 413 as soon as it exceeds
    MAX_UPLOAD_BYTES, without loading an unbounded file into memory."""
    data = bytearray()
    while True:
        chunk = await f.read(1024 * 1024)
        if not chunk:
            return bytes(data)
        data += chunk
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"File '{f.filename}' is too large; limit is 25 MB per file.",
            )


def _save_upload_unique(filename: str, data: bytes) -> str:
    """Save to the shared uploads/ folder at the repo root as
    <8-digit-random>_<original-filename>.

    The random number is drawn with secrets; after merging, the name is
    checked against the disk, and on a collision a new number is drawn
    (up to MAX_FILENAME_ATTEMPTS tries). The file is opened with "xb"
    so an existing file can never be overwritten, even in a race.
    Returns the saved filename. Raises HTTP 500 if no unique name
    could be allocated. When the project directory is not writable
    (read-only serverless filesystems), saves to the /tmp fallback
    instead (see _TMP_UPLOADS_DIR).
    """
    last_exc: Exception | None = None
    for directory in (UPLOADS_DIR, _TMP_UPLOADS_DIR):
        try:
            directory.mkdir(parents=True, exist_ok=True)
            for _ in range(MAX_FILENAME_ATTEMPTS):
                random_number = secrets.randbelow(90_000_000) + 10_000_000  # 8 digits
                saved_name = f"{random_number}_{filename}"
                path = directory / saved_name
                try:
                    with open(path, "xb") as fh:
                        fh.write(data)
                    return saved_name
                except FileExistsError:
                    continue
        except OSError as exc:
            last_exc = exc
            continue
    if last_exc is None:
        raise HTTPException(
            status_code=500,
            detail=f"Could not allocate a unique filename for '{filename}' after "
                   f"{MAX_FILENAME_ATTEMPTS} attempts.",
        )
    raise HTTPException(
        status_code=500,
        detail=f"Could not save '{filename}': {last_exc}",
    )


def _parse_json_field(raw: str | None, field: str,
                      want: str) -> list[str] | dict[str, str] | None:
    """Parse an optional JSON form field. `participants` must be a
    list of names, `speaker_names` an object mapping SPEAKER_xx to a
    name. Anything else is HTTP 400 — a bad roster must not
    silently become no roster."""
    if raw is None or not raw.strip():
        return None
    try:
        value = json.loads(raw)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Field '{field}' is not valid JSON: {exc}.") from exc
    if want == "list":
        if not isinstance(value, list) or not all(
                isinstance(x, str) and x.strip() for x in value):
            raise HTTPException(
                status_code=400,
                detail=f"Field '{field}' must be a JSON list of names, "
                       f"e.g. '[\"Sara\", \"Omar\"]'.")
        return [x.strip() for x in value]
    if not isinstance(value, dict) or not all(
            isinstance(k, str) and isinstance(v, str) and v.strip()
            for k, v in value.items()):
        raise HTTPException(
            status_code=400,
            detail=f"Field '{field}' must be a JSON object mapping "
                   f"speaker labels to names, e.g. '{{\"SPEAKER_01\": "
                   f"\"Sara\"}}'.")
    return {k.strip(): v.strip() for k, v in value.items()}


def _process_saved(saved_path: Path, name: str, saved_name: str,
                   audio_format: str, duration_s: float | None,
                   is_silent: bool, file_size_bytes: int,
                   participants: list[str] | None = None,
                   speaker_names: dict[str, str] | None = None,
                   language: str | None = None) -> dict:
    """Transcribe + summarise an already-saved, already-validated
    file and build the response body. Shared by the synchronous
    /audio/upload endpoint and the async /audio/jobs worker, so
    both return the same shape. Raises HTTPException (503/400) when
    the file cannot be transcribed; the caller drops the saved file
    in that case (sync path) or records the failure (job path).
    `participants` is the optional roster of people in the meeting
    (canonicalises misheard owner names); `speaker_names` maps
    diarization labels (SPEAKER_01, ...) to real names when the
    caller knows who spoke — diarization itself only ever knows
    voices, not names. `language` is the optional 2-letter
    ISO-639-1 hint (§97): it rides into the transcription call
    (Groq or local — see asr.transcribe), so speech in that
    language is decoded as that language instead of
    auto-detected; None keeps auto-detect, and the response
    echoes the effective hint (None = auto-detected)."""
    trace_id = new_trace_id()
    total_start = time.monotonic()

    def _drop_saved() -> None:
        try:
            saved_path.unlink(missing_ok=True)
        except OSError:
            pass

    # (1) Transcription step, timed separately: real ASR on the saved
    # file. Silence skips the model entirely (nothing to recognise).
    # With SEPARATE_OVERLAP=1 the file is first split into
    # single-speaker tracks by SepFormer (see separate.py) and each
    # track is transcribed on its own — overlapped speech is the
    # one condition plain ASR fails outright (WER 0.612). Separation
    # never fails an upload: when it is off, unavailable, or errors,
    # the file is transcribed plainly instead.
    separation: dict | None = None
    separated = False
    with Timer("transcribe", trace_id):
        t0 = time.monotonic()
        if is_silent:
            transcript, segments = "", []
            transcription_time_s = 0.0
            asr_model = f"faster-whisper-{asr.model_name()}"
            source = asr_model
        else:
            if separate.enabled():
                if separate.available():
                    try:
                        sresult = separate.transcribe_separated(
                            str(saved_path), language=language)
                    except Exception as exc:
                        separation = {
                            "enabled": True, "available": True,
                            "error": "Separation failed; fell back to "
                                     f"plain transcription: {exc}"}
                    else:
                        transcript = sresult["transcript"]
                        segments = sresult["segments"]
                        transcription_time_s = sresult[
                            "transcription_time_s"]
                        asr_model = sresult["model"]
                        source = f"{asr_model} + sepformer-separated"
                        separation = {
                            "enabled": True, "available": True,
                            "tracks": sresult["tracks"],
                            "separation_time_s": sresult[
                                "separation_time_s"]}
                        separated = True
                        if speaker_names:
                            for seg in segments:
                                if seg.get("speaker") in speaker_names:
                                    seg["speaker"] = speaker_names[
                                        seg["speaker"]]
                else:
                    separation = {
                        "enabled": True, "available": False,
                        "reason": "SepFormer unavailable (CPU torch / "
                                  "SpeechBrain or the weights are missing); "
                                  "plain transcription used."}
            if not separated:
                try:
                    result = asr.transcribe(str(saved_path),
                                            language=language)
                except asr.ASRUnavailableError as exc:
                    _drop_saved()
                    raise HTTPException(status_code=503, detail=str(exc)) from exc
                except asr.ASRDecodeError as exc:
                    _drop_saved()
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                transcript = result["transcript"]
                segments = result["segments"]
                transcription_time_s = result["transcription_time_s"]
                asr_model = result["model"]
                source = asr_model

    # (1b) Speaker diarization, opt-in only (DIARIZE=1): label each
    # segment with the voice that spoke it. It never fails the
    # upload — when it is off or unavailable, segments simply carry
    # no speaker label. Enrolled voices (POST /audio/voices) rename
    # a cluster to the enrolled name when its mean embedding
    # matches; when the caller supplied speaker_names, that explicit
    # mapping wins over enrollment — diarization clusters voices,
    # it cannot know a name on its own, so both mappings are the
    # caller's, not a guess.
    diarization: dict | None = None
    if segments and diarize.enabled() and not separated:
        try:
            out = diarize.diarize(str(saved_path), segments)
        except Exception:
            out = None
        if out is not None:
            segments = out["segments"]
            speakers = out["speakers"]
            try:
                prints = voices.load_voiceprints()
            except Exception:
                prints = {}
            if prints and out.get("embeddings"):
                try:
                    rename = voices.match_names(out["embeddings"], prints)
                except Exception:
                    rename = {}
                if rename:
                    speakers = [rename.get(s, s) for s in speakers]
                    for seg in segments:
                        if seg.get("speaker") in rename:
                            seg["speaker"] = rename[seg["speaker"]]
            if speaker_names:
                renamed = [speaker_names.get(s, s) for s in speakers]
                for seg in segments:
                    if seg.get("speaker") in speaker_names:
                        seg["speaker"] = speaker_names[seg["speaker"]]
                speakers = renamed
            diarization = {"enabled": True, "speakers": speakers}

    # (2) Summarisation / extraction step, timed separately.
    with Timer("notes", trace_id):
        t1 = time.monotonic()
        notes, mode = summarise(transcript, segments,
                                source=source, is_silent=is_silent,
                                participants=participants)
        processing_time_s = time.monotonic() - t1

    total_time_s = time.monotonic() - total_start
    if duration_s is not None:
        duration_source = ("wav-header" if audio_format == "wav"
                           else "ffprobe")
    else:
        duration_source = ("unknown (mp3 duration not parsed — "
                           "ffprobe not available)")
    unclear = sum(1 for s in segments if s.get("unclear"))
    if is_silent:
        message = "Silence / no speech detected: no transcript and no notes."
    elif not transcript.strip():
        message = ("No speech was recognised in this audio: the transcript "
                   "is empty, so no notes were produced.")
    elif unclear:
        message = (f"Real ASR transcript ({asr_model}); {unclear} of "
                   f"{len(segments)} segment(s) are low-confidence "
                   "[unclear] and were not used for notes.")
    else:
        message = (f"Real ASR transcript ({asr_model}) with "
                   "timestamped segments; notes use only the recognised "
                   "speech, nothing was invented.")
    return {"trace_id": trace_id, "filename": name, "saved_as": saved_name,
            "mode": mode, "asr_model": asr_model,
            "language": language,
            "audio_format": audio_format,
            "duration_s": duration_s, "duration_source": duration_source,
            "file_size_bytes": file_size_bytes,
            "transcription_time_s": round(transcription_time_s, 4),
            "processing_time_s": round(processing_time_s, 4),
            "total_time_s": round(total_time_s, 4),
            "transcript": transcript, "segments": segments,
            "notes": notes, "message": message,
            "diarization": diarization,
            "separation": separation,
            "participants": participants}


def _run_job(job_id: str) -> None:
    """Background worker for one async job: transcribe + summarise,
    then record done/failed in _JOBS and on disk. Runs in a daemon
    thread so a long file never holds a request open."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        job = _load_job(job_id)
        if job is None:
            return
        with _JOBS_LOCK:
            _JOBS[job_id] = job
    with _JOBS_LOCK:
        job["status"] = "processing"
    _save_job(job)
    saved_path = _saved_upload_path(job["saved_as"])
    try:
        result = _process_saved(
            saved_path, job["filename"], job["saved_as"],
            job["audio_format"], job["duration_s"], job["is_silent"],
            job["file_size_bytes"], job.get("participants"),
            job.get("speaker_names"), job.get("language"))
    except HTTPException as exc:
        with _JOBS_LOCK:
            job["status"] = "failed"
            job["error"] = str(exc.detail)
        _save_job(job)
        return
    except Exception as exc:  # never leave a job stuck in "processing"
        with _JOBS_LOCK:
            job["status"] = "failed"
            job["error"] = f"Unexpected error: {exc}"
        _save_job(job)
        return
    with _JOBS_LOCK:
        job["status"] = "done"
        job["result"] = result
    _save_job(job)


async def _accept_upload(file: UploadFile) -> tuple[str, str, str, float | None, bool, bytes]:
    """Shared upload intake for /audio/upload and /audio/jobs:
    type (filename) -> size (bounded read) -> content validation ->
    save. Returns (name, saved_name, audio_format, duration_s,
    is_silent, data). A rejected file is never saved."""
    name = _safe_filename(file.filename)
    _validate_extension(name)
    data = await _read_upload_bounded(file)
    try:
        with Timer("validate", new_trace_id()):
            audio_format, duration_s, is_silent = validate_audio(name, data)
    except AudioValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    saved_name = _save_upload_unique(name, data)
    return name, saved_name, audio_format, duration_s, is_silent, data


@router.post("/upload")
async def upload(file: UploadFile = File(...),
                 participants: str | None = Form(None),
                 speaker_names: str | None = Form(None),
                 language: str | None = Form(None)):
    """Upload one audio file and get transcript + notes back.
    Optional form fields (JSON strings): `participants`, a list of
    the people in the meeting (e.g. '["Sara", "Omar"]') — misheard
    owner names are corrected to the roster spelling; and
    `speaker_names`, an object mapping diarization labels to names
    (e.g. '{"SPEAKER_01": "Sara"}') — diarization only knows
    voices, so the name mapping is the caller's, applied when
    DIARIZE=1. `language` is the optional 2-letter ISO-639-1
    hint (§97, e.g. 'ar'): it steers the recogniser to decode
    in that language instead of auto-detecting — the live fix
    for Arabic speech heard as Latin transliteration. Absent
    or invalid keeps auto-detect (fail-open, never a 400)."""
    roster = _parse_json_field(participants, "participants", "list")
    names = _parse_json_field(speaker_names, "speaker_names", "dict")
    lang = asr.validate_language(language)
    name, saved_name, audio_format, duration_s, is_silent, data = \
        await _accept_upload(file)
    saved_path = _saved_upload_path(saved_name)
    # A file that passes validation but cannot be decoded or
    # transcribed is a failed upload: _process_saved removes it
    # again so a broken file never lingers in uploads/ pretending
    # to be a document.
    return _process_saved(saved_path, name, saved_name, audio_format,
                          duration_s, is_silent, len(data),
                          roster, names, lang)


@router.post("/jobs", status_code=202)
async def create_job(file: UploadFile = File(...),
                     participants: str | None = Form(None),
                     speaker_names: str | None = Form(None),
                     language: str | None = Form(None)):
    """Asynchronous upload: same validation and saving as
    /audio/upload, but returns 202 with a job_id immediately and
    processes in the background. Poll GET /audio/jobs/{job_id} for
    the result. Use this for long files (up to 10 minutes) instead
    of holding the /audio/upload request open. Jobs are persisted
    to disk (job_store/), so they survive a server restart.
    Accepts the same optional `participants` and `speaker_names`
    form fields as /audio/upload, plus the optional `language`
    2-letter ISO-639-1 hint (§97, e.g. 'ar'): it steers the
    recogniser to decode in that language instead of
    auto-detecting — the live fix for Arabic speech heard as
    Latin transliteration. Absent or invalid keeps auto-detect
    (fail-open, never a 400). With AUDIO_SYNC=1 the job is
    transcribed in this request instead (serverless hosts freeze
    the function after the response, so the background thread
    would never run there) and the finished job is returned with
    200 — the same record polling would return, including a
    "failed" status with an error when transcription fails."""
    roster = _parse_json_field(participants, "participants", "list")
    names = _parse_json_field(speaker_names, "speaker_names", "dict")
    lang = asr.validate_language(language)
    name, saved_name, audio_format, duration_s, is_silent, data = \
        await _accept_upload(file)
    job_id = uuid.uuid4().hex
    job = {"job_id": job_id, "status": "queued", "filename": name,
           "saved_as": saved_name, "audio_format": audio_format,
           "duration_s": duration_s, "is_silent": is_silent,
           "file_size_bytes": len(data), "result": None, "error": None,
           "participants": roster, "speaker_names": names,
           "language": lang}
    with _JOBS_LOCK:
        _JOBS[job_id] = job
    _save_job(job)
    if _audio_sync_enabled():
        _run_job(job_id)
        with _JOBS_LOCK:
            job = _JOBS[job_id]
        return JSONResponse(status_code=200, content=job)
    thread = threading.Thread(target=_run_job, args=(job_id,),
                              daemon=True)
    thread.start()
    return {"job_id": job_id, "status": "queued", "filename": name,
            "saved_as": saved_name,
            "message": "Job queued; poll GET /audio/jobs/{job_id}."}


@router.get("/jobs/{job_id}")
async def get_job(job_id: str):
    """Job status: queued / processing / done / failed. When done,
    `result` is the same body /audio/upload returns. 404 for an
    unknown job_id. Jobs are loaded from disk when they are not in
    memory, so a job survives a server restart."""
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        job = _load_job(job_id)
        if job is not None:
            with _JOBS_LOCK:
                _JOBS[job_id] = job
    if job is None:
        raise HTTPException(status_code=404,
                            detail=f"No job with id '{job_id}'.")
    return job


@router.post("/voices", status_code=201)
async def enroll_voice(name: str | None = Form(None),
                       file: UploadFile = File(...)):
    """Enroll one speaker: upload a short clip of a single person
    speaking (same .wav/.mp3 validation as /audio/upload) and their
    name. The clip's voiceprint is stored on disk in voiceprints/,
    and later uploads with DIARIZE=1 label that voice with this
    name instead of SPEAKER_xx when the cluster matches. A clip of
    mixed voices enrols a meaningless average — enroll one speaker
    per clip. Re-enrolling the same name replaces the voiceprint."""
    if not voices.valid_name(name):
        raise HTTPException(
            status_code=400,
            detail="Invalid voice name: 1-64 characters, starting "
                   "with a letter, letters/digits/spaces/_/- only.")
    _name, saved_name, _fmt, _dur, is_silent, _data = \
        await _accept_upload(file)
    saved_path = UPLOADS_DIR / saved_name
    if is_silent:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=400,
            detail="No speech in this clip: silence has no voice "
                   "to enrol.")
    try:
        voices.enroll(str(saved_path), name)
    except ValueError as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"name": name, "voiceprint": "saved", "saved_as": saved_name,
            "message": f"Voiceprint enrolled for '{name}'. Uploads "
                       "with DIARIZE=1 now label this voice by name."}


@router.get("/voices")
async def list_enrolled_voices():
    """Enrolled voice names, sorted. Empty when nobody enrolled."""
    return {"voices": voices.list_voices()}


@router.delete("/voices/{name}")
async def delete_enrolled_voice(name: str):
    """Remove one enrolled voiceprint. 404 for an unknown name."""
    if not voices.delete_voice(name):
        raise HTTPException(status_code=404,
                            detail=f"No enrolled voice named '{name}'.")
    return {"deleted": name}

