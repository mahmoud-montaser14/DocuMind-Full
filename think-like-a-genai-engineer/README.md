# Think Like a GenAI Engineer — mandatory challenge

This folder holds the mandatory common challenge of the Aspirant League
Generative AI Intern assessment. No code, no prototype required — the
document is the deliverable.

`think-like-a-genai-engineer.md` analyses the five failure symptoms
(confidently wrong answers, irrelevant retrieval, unexpected output
format, API failures/slowness, non-deterministic results), proposes a
layered architecture (hybrid retrieval + rerank + threshold, grounded
generation at temperature 0, Pydantic validation + one repair retry,
abstention policy, resilience, observability), and weighs the
accuracy/latency/cost trade-offs. It is written around the Problem 1 +
Problem 5 pipeline, so every proposal maps to a concrete component in
those two systems.

**Review before submitting** — this draft must be in the candidate's
own words and reflect his own judgement.
