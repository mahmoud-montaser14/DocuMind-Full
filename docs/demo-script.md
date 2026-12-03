# Demo video outline (about 6–7 minutes for all five problems)

The original 3-minute outline below covered Problems 1 + 5, the two
the assessment asked for. I built Problems 2, 3 and 4 as well, so the
full demo is longer now. Two options: record the 3-minute version
(Problems 1 + 5 + the mandatory challenge) and show Problems 2–4
briefly at the end, or record the full version below.

## 3-minute version (Problems 1 + 5, as submitted first)

- 0:00–0:20 — what was built: two standalone problems, each running
  alone, plus the mandatory challenge.
- 0:20–1:10 — Problem 1 live: upload docs, ask a factual question
  (show citations), ask an unanswerable question (show abstention).
  Real numbers from `problem1_rag/evaluation.md`: **LLM 10/10 correct,
  citation precision 9/9, abstention 2/2** (fallback was recall@5 100%
  but abstention 1/2 — the Q7 miss, fixed by the LLM).
- 1:10–2:00 — Problem 5 live: upload an invoice, show structured JSON,
  upload one with a missing field (show `null` + reason). Real numbers
  from `problem5_extraction/evaluation.md`: **LLM 48/48 = 100% of scalar
  fields, line items 13/13** (fallback was 85.4%, line items 0/8).
- 2:00–2:40 — evaluation: the 10-query / 10-document results, one failure
  case, limitations.
- 2:40–3:00 — architecture in one diagram + where to find the code and docs.

## Full version (all five problems, about 6–7 minutes)

- 0:00–0:20 — what was built: five standalone problems, each running
  alone, plus the mandatory challenge.
- 0:20–1:10 — Problem 1 live (as above): **LLM 10/10, citation
  precision 9/9, abstention 2/2**.
- 1:10–2:00 — Problem 5 live (as above): **LLM 48/48 = 100%, line
  items 13/13**.
- 2:00–3:00 — Problem 2 live: upload `meeting-clear.wav`, show the
  timestamped transcript, key points and 3 action items; then upload
  `meeting-unclear.wav` and show all 18 segments flagged unclear
  with the notes withheld. Real numbers from
  `problem2_audio/evaluation.md`: clear meeting WER 0.046, key
  points 6/6, 3/3 action items, 2-minute recording in ~28 s warm. Say
  plainly that the transcript is real faster-whisper ASR, and that
  the samples are Piper TTS voices reading two scripts, plus real
  human LibriSpeech clips.
- 3:00–4:00 — Problem 3 live: ask for a 3-day photosynthesis plan,
  then "Now give me a quiz on it" — show the quiz is on
  photosynthesis, not on "it". Then "help me study" in a new session
  and show the clarifying question. Real numbers from
  `problem3_agent/evaluation.md`: routing 16/16, all three scenarios
  correct.
- 4:00–5:00 — Problem 4 live: paste the water-cycle passage into
  `POST /learn/simplify`, show the short sentences, key words and
  read-aloud script. Real numbers from
  `problem4_inclusive/evaluation.md`: 26.50 → 6.31 words per sentence,
  long sentences 14/14 → 0/56, numbers 12/12 and names 23/23 kept.
- 5:00–5:40 — evaluation: the golden-set results across all five
  problems, one failure case per problem, limitations (one synthetic
  voice for the audio samples; keyword router; small synonym list).
- 5:40–6:30 — architecture in one diagram + where to find the code and docs.
