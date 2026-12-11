"""Website tiny-voca TTS — diacritization endpoint (DocuMind website only).

POST /agent/diacritize -> {"diacritized", "cached", "provider",
  "timings_ms": {"llm", "total"}, "chars_in", "chars_out"}

One chunk per call, one LLM call per chunk: Mahmoud's
diacritization prompt (his exact text, replaced by his new
prompt on 2026-12-11 — see the comment above PROMPT),
temperature 0, deadline-bounded (overall ~20 s), no agent
chain, no tools, no reasoning, no prompt-guard — this is a
text transform, not a chat answer, so the chat wrapper is
called directly. No auth: /agent/* stays open (decision
N-14). Max input 800 chars — over that is a 400 and the
client chunks (never silently truncated).

Latency is the #1 requirement here (Mahmoud 2026-12-07,
F15 2026-12-11 — "الصوت بيوصل متاخر قوي"): direct single
call, temperature 0, output = diacritized text only, plus
an in-memory cache (keyed by sha256(text), cap 200 entries,
oldest evicted) so repeated texts (same notebook overview)
cost no LLM call at all. F15 routing: the Gemini chain
entry is tried FIRST when configured (best Arabic tashkeel
quality and 0.9-1.4 s/call measured live 2026-12-11; Groq
Qwen was both slower under its TPM caps and worse at
tashkeel), the rest of the chain follows in normal order
as fallback, and a plain 429 fails over immediately —
never the §88 10 s wait inside a voice turn
(max_429_wait_s=0). A reply that is clearly incomplete
(diacritic density near zero, or drastically shorter than
the input) is retried ONCE on the next provider inside
the same deadline; the better of the two replies is
served rather than erroring.

Chunking contract (THE contract the client mirrors in JS —
keep the two implementations in lockstep):
  split_diacritize_chunks(text, max_chars=600) -> list[str]
  * Default max chunk 600 chars; the endpoint accepts up to
    800 chars per call, so a 600-char chunk always fits.
  * Split FIRST on sentence boundaries: a sentence-ending
    mark (. ! ؟ ?) followed by whitespace (or end of text).
    The ending mark stays attached to its sentence.
  * A single sentence longer than max_chars splits on "،"
    (Arabic comma) clauses, the comma staying attached to
    the clause before it.
  * A clause still longer than max_chars splits on word
    boundaries (spaces) — NEVER mid-word.
  * Chunks are stripped of leading/trailing whitespace.
  * Empty / whitespace-only input -> [].
  * Every returned chunk is <= max_chars (unless a single
    word alone exceeds it — words are never split, so one
    over-long word stays whole in its own chunk).
"""
from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from . import llm

router = APIRouter(prefix="/agent", tags=["diacritize"])

# Mahmoud's diacritization prompt. Original 2026-12-07 (from
# ~/workspace/flutter-tiny-voca/docs/WEBSITE_TTS_PLAN.md);
# replaced 2026-12-11 (F14) by a new prompt Mahmoud wrote
# himself and approved adopting instead of the old one
# ("اعتمد البرومبت الجديد ده بدل القديم"), after he reported
# the spoken diacritization was very bad — the old example
# taught fusha case endings and mentioned tanween. This is
# his exact text: do NOT paraphrase, reorder, or "improve"
# any of it, and do not edit it without his approval.
# test_website_tts_diacritize.py asserts it byte-for-byte.
PROMPT = """أنت خبير لغوي متخصص في التشكيل الكامل والدقيق للنصوص المكتوبة باللهجة العامية المصرية، بما يعكس النطق الفعلي اليومي للمصريين، لا قواعد الفصحى.

مهمتك: إضافة التشكيل (فتحة، ضمة، كسرة، سكون، شدة) لكل حرف في النص المُدخل بحيث يعكس نطق الكلمة كما يقولها متحدث مصري عادي.

قواعد التشكيل:

1. شكّل كل حرف يحتاج حركة، بما في ذلك آخر حرف في كل كلمة. لا تترك أي حرف بلا تشكيل إلا الحروف الصامتة أصلاً (كألف التفريق).

2. اعتمد النطق العامي المصري حصرًا:
   - لا تضع حركات إعرابية نحوية في أواخر الكلمات كما في الفصحى. نهاية الكلمة تُشكَّل غالبًا بالسكون، إلا إذا كانت متبوعة بضمير متصل أو حرف يغيّر نطقها فعلاً.
   - استثناء: الكلمات والتعبيرات الفصيحة الشائعة في الحديث العامي (مثل: طبعًا، فعلًا، أساسًا، نهائيًا) تُكتب بتنوين الفتح لأنها تُنطق كذلك فعلاً في العامية.
   - لا تستخدم تنوين الضم أو الكسر إطلاقًا.

3. حافظ على الكلمة كما هي تمامًا: لا تصحّح إملاءها، ولا تستبدلها بمرادفها الفصيح، ولا تغيّر ترتيب الكلمات.

4. لا تضف ولا تحذف ولا تُبدّل أي علامة ترقيم أو مسافة أو فاصل سطر. شكل النص (بخلاف التشكيل) يجب أن يطابق الأصل حرفيًا 100%.

5. اترك الأرقام والحروف اللاتينية والرموز بلا أي تشكيل.

6. عند تكرار نفس الكلمة بنفس الحروف، شكّلها بنفس الطريقة في كل مرة ما لم يفرض السياق نطقًا مختلفًا فعلاً (كلمات متشابهة الرسم مختلفة المعنى والنطق).

7. التزم بقاعدة "ال" الشمسية والقمرية: سكون على اللام مع تشديد الحرف الشمسي التالي، وفتح/سكون اللام مع الحروف القمرية حسب موقعها في الكلام.

8. قبل تسليم الناتج، راجع التشكيل داخليًا: تأكد أنه لو قُرئ بصوت عالٍ هيطلع نطق عامي مصري طبيعي، مش نطق فصيح.

9. أخرج النص المُشكَّل فقط، بدون أي شرح أو مقدمة أو تعليق أو تكرار لكلمة "الناتج" أو ما شابه.

مثال:
النص: ازيك يا زعيم اخبارك ايه؟
الناتج: إِزَّيَّكْ يَا زَعِيمْ أَخْبَارَكْ إِيه؟"""

# One chunk per call; the client chunks longer texts and calls
# once per chunk (see split_diacritize_chunks below).
MAX_INPUT_CHARS = 800
# Whole provider walk bounded to ~20 s (deadline, not per-call
# timeout — see llm.chat's deadline parameter, §100 N-13).
DEADLINE_S = 20.0
# Diacritized output is ~1-1.5x the input in tokens; 1024 caps
# an 800-char input with room to spare.
MAX_OUTPUT_TOKENS = 1024

# In-memory cache: sha256(text) -> diacritized text. Cap 200
# entries, oldest evicted first (FIFO); no persistence — a
# restart just re-diacritizes, correctness never depends on it.
_CACHE_CAP = 200
_cache: "OrderedDict[str, str]" = OrderedDict()


class DiacritizeRequest(BaseModel):
    """{"text": str} — one chunk, at most 800 chars."""
    text: str


class DiacritizeResponse(BaseModel):
    """{"diacritized", "cached", "provider",
    "timings_ms": {"llm", "total"}, "chars_in", "chars_out"}."""
    diacritized: str
    cached: bool
    provider: str
    timings_ms: dict[str, float]
    chars_in: int
    chars_out: int


_SENTENCE_END = re.compile(r"(?<=[.!؟?])\s+")
_ARABIC_COMMA = re.compile(r"(?<=،)\s*")


def _split_words(text: str, max_chars: int) -> list[str]:
    """Pack words into chunks <= max_chars, never splitting a
    word. A single word longer than max_chars stays whole in
    its own chunk (words are never split — see module docstring)."""
    chunks: list[str] = []
    current = ""
    for word in text.split():
        piece = word if not current else current + " " + word
        if len(piece) <= max_chars:
            current = piece
        else:
            if current:
                chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    return chunks


def _split_long_sentence(sentence: str, max_chars: int) -> list[str]:
    """Split one over-long sentence: "،" clauses first, then
    word boundaries. Punctuation stays attached to the text
    before it."""
    chunks: list[str] = []
    current = ""
    for clause in _ARABIC_COMMA.split(sentence):
        clause = clause.strip()
        if not clause:
            continue
        if len(clause) > max_chars:
            # Clause still too long: flush current, split words.
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_words(clause, max_chars))
            continue
        piece = clause if not current else current + " " + clause
        if len(piece) <= max_chars:
            current = piece
        else:
            if current:
                chunks.append(current)
            current = clause
    if current:
        chunks.append(current)
    return chunks


def split_diacritize_chunks(text: str, max_chars: int = 600) -> list[str]:
    """Split text into chunks <= max_chars for diacritization.

    Sentence boundaries first (. ! ؟ ?), then "،" clauses,
    then word boundaries — never mid-word, punctuation always
    attached to the text before it. See the module docstring
    for the full contract the client mirrors in JS.
    """
    if not text or not text.strip():
        return []
    chunks: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text.strip()):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_long_sentence(sentence, max_chars))
            continue
        piece = sentence if not current else current + " " + sentence
        if len(piece) <= max_chars:
            current = piece
        else:
            if current:
                chunks.append(current)
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def _cache_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# F15 completeness validation. A good reply carries a
# diacritic on nearly every Arabic letter (measured on the
# F14 live outputs, ~/workspace/stageF14_live/: density
# 0.72-0.92 diacritics per Arabic letter); an undiacritized
# or barely-touched reply sits near 0, and a truncated one
# loses base letters. The thresholds sit far below every
# good output measured, so a good reply never triggers the
# retry — only a clearly incomplete one does.
_DIACRITIC_RE = re.compile(r"[\u064b-\u0652\u0670]")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064a\u066e-\u06d3]")
_MIN_DENSITY = 0.30
_MIN_LETTERS_FOR_DENSITY = 8
_MIN_LENGTH_RATIO = 0.6


def _diacritic_density(text: str) -> float:
    """Diacritics per Arabic letter (0.0 when no Arabic)."""
    letters = len(_ARABIC_LETTER_RE.findall(text or ""))
    if not letters:
        return 0.0
    return len(_DIACRITIC_RE.findall(text)) / letters


def _looks_complete(source: str, reply: str) -> bool:
    """True unless the reply is CLEARLY incomplete: near-zero
    diacritic density on Arabic text, or base letters
    drastically fewer than the input's (truncation). Short
    or non-Arabic inputs skip the density check (nothing to
    judge); the length check still applies."""
    if not reply or not reply.strip():
        return False
    src_letters = len(_ARABIC_LETTER_RE.findall(source))
    out_letters = len(_ARABIC_LETTER_RE.findall(reply))
    if src_letters >= _MIN_LETTERS_FOR_DENSITY:
        if _diacritic_density(reply) < _MIN_DENSITY:
            return False
        if out_letters < _MIN_LENGTH_RATIO * src_letters:
            return False
    return True


def _diacritize_once(text: str, deadline: float,
                     exclude: set[str] | None = None,
                     prefer_gemini: bool = True) -> str:
    """One diacritization walk: Gemini first when configured
    (F15), plain-429 fail-fast, one attempt per provider,
    bounded by the caller's overall deadline."""
    return llm.chat(
        [{"role": "system", "content": PROMPT},
         {"role": "user", "content": f"النص: {text}"}],
        temperature=0.0, max_tokens=MAX_OUTPUT_TOKENS,
        timeout_s=DEADLINE_S, max_attempts=1, min_interval=0.0,
        deadline=deadline,
        prefer_provider="gemini" if prefer_gemini else None,
        max_429_wait_s=0.0,
        exclude=exclude)


@router.post("/diacritize", response_model=DiacritizeResponse)
def diacritize(req: DiacritizeRequest):
    """Diacritize one chunk of Egyptian Arabic text.

    400 on empty/whitespace input or input over 800 chars
    (the client chunks; nothing is silently truncated). 503
    when no LLM is configured, 502 when the model returns
    nothing usable. The reply is returned byte-identical —
    no post-processing that could strip diacritics.
    """
    total_start = time.monotonic()
    text = (req.text or "").strip()
    if not text:
        raise HTTPException(status_code=400,
                            detail="text must not be empty.")
    if len(text) > MAX_INPUT_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"text is {len(text)} characters, over the "
                   f"{MAX_INPUT_CHARS}-character limit for one "
                   f"call — split it into chunks of at most "
                   f"{MAX_INPUT_CHARS} characters and call once "
                   f"per chunk.")
    key = _cache_key(text)
    cached = _cache.get(key)
    if cached is not None:
        # Cache hit: move to the end (most-recently-used order
        # for eviction) and answer without touching the LLM.
        _cache.move_to_end(key)
        total_ms = (time.monotonic() - total_start) * 1000.0
        return DiacritizeResponse(
            diacritized=cached, cached=True,
            provider="cache",
            timings_ms={"llm": 0.0, "total": total_ms},
            chars_in=len(text), chars_out=len(cached))
    if not llm.available():
        raise HTTPException(
            status_code=503,
            detail="No LLM API key is set "
                   "(LLM_API_KEY or OPENAI_API_KEY).")
    llm_start = time.monotonic()
    deadline = llm_start + DEADLINE_S
    try:
        reply = _diacritize_once(text, deadline)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    provider = llm.last_provider_name() or "unknown"
    if reply and reply.strip() and not _looks_complete(text, reply):
        # F15: clearly incomplete (near-zero tashkeel or
        # truncated) — ONE retry on the NEXT provider (the
        # one that just answered is excluded; normal chain
        # order), inside the same overall deadline. The
        # better of the two replies is served; a retry that
        # errors or runs out of deadline keeps the first.
        if deadline - time.monotonic() >= 3.0:
            try:
                retry = _diacritize_once(
                    text, deadline,
                    exclude={provider} if provider != "unknown"
                    else None,
                    prefer_gemini=False)
            except RuntimeError:
                retry = None
            if retry and retry.strip() and (
                    _looks_complete(text, retry)
                    or _diacritic_density(retry)
                    > _diacritic_density(reply)):
                # A complete retry always wins; between two
                # incomplete replies the denser tashkeel wins.
                reply = retry
                provider = llm.last_provider_name() or provider
    llm_ms = (time.monotonic() - llm_start) * 1000.0
    if not reply or not reply.strip():
        raise HTTPException(
            status_code=502,
            detail="The model did not return usable diacritized text.")
    # Byte-identical pass-through: no strip, no normalisation —
    # any post-processing here could eat the diacritics.
    _cache[key] = reply
    if len(_cache) > _CACHE_CAP:
        _cache.popitem(last=False)
    total_ms = (time.monotonic() - total_start) * 1000.0
    return DiacritizeResponse(
        diacritized=reply, cached=False,
        provider=provider,
        timings_ms={"llm": llm_ms, "total": total_ms},
        chars_in=len(text), chars_out=len(reply))
