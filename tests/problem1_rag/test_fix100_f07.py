"""§100 (F-07) — derived numbers in free-text answers carry
the "غير موثّق" mark.

§98 tagged only Studio tables/charts (cell_sourced /
value_sourced) and the saved .txt — the CHAT answer path
(/qa/ask free-text reply) had no tagging at all, so live the
LLM computed 49.38% from a 120/85/200 table and the answer
showed it with no mark anywhere, while sourced numbers
carried [doc#c0] only. The chat path is marked client-side
(markUnsourcedNumbers, against d.retrieved); this file pins
the same verbatim rule server-side (_mark_unsourced_numbers,
used by the notebook summary action, whose context never
leaves the server) and the live case itself.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from problem1_rag import app as qa_app
from problem1_rag import notebooks as nb
from tests.problem1_rag.test_notebooks import (
    A, _seed_notebook, nb_env)

app = FastAPI()
app.include_router(qa_app.router)
app.include_router(nb.router)
client = TestClient(app)

FRUIT_TEXT = "apple 120\nbanana 85\norange 200"
# The live answer, verbatim in shape: 200/120/85 are in the
# table; 405 (the total) and 49.38% (orange's share) are
# computed, never stated.
LIVE_REPLY = ("Orange is 200 of 405 total, a 49.38% share "
              "[doc#c0]. Apple is 120 and banana is 85.")


def test_live_case_derived_percent_marked():
    """The exact live failure: 49.38% and the derived total
    405 are marked; the verbatim table numbers are not; the
    digit inside the [doc#c0] citation is never marked."""
    marked = nb._mark_unsourced_numbers(LIVE_REPLY, FRUIT_TEXT)
    assert "49.38% (غير موثّق)" in marked
    assert "405 (غير موثّق)" in marked
    assert "200 (غير موثّق)" not in marked
    assert "120 (غير موثّق)" not in marked
    assert "85 (غير موثّق)" not in marked
    assert "c0 (غير موثّق)" not in marked


def test_digit_boundary_match():
    """49 matches "49" and "49.0" but not "490" or "149" —
    the same digit-boundary rule as _number_sourced."""
    assert "(غير موثّق)" not in nb._mark_unsourced_numbers(
        "49 patients", "The trial enrolled 49 patients.")
    assert "(غير موثّق)" not in nb._mark_unsourced_numbers(
        "49.0 patients", "The trial enrolled 49 patients.")
    assert "49 (غير موثّق)" in nb._mark_unsourced_numbers(
        "49 patients", "The trial enrolled 490 patients.")
    assert "49 (غير موثّق)" in nb._mark_unsourced_numbers(
        "49 patients", "The trial enrolled 149 patients.")


def test_comma_and_decimal_variants():
    """A comma-grouped number matches its plain form in the
    context, and vice versa."""
    assert "(غير موثّق)" not in nb._mark_unsourced_numbers(
        "1200 units", "Stock: 1,200 units.")
    assert "(غير موثّق)" not in nb._mark_unsourced_numbers(
        "1,200 units", "Stock: 1200 units.")


def test_code_and_citations_never_marked():
    """Numbers in fenced/inline code and in [doc#...]
    citations are not values — never marked."""
    text = ("Run `code 99` first [doc#c7].\n"
            "```\nvalue = 42\n```\nTotal 7.")
    marked = nb._mark_unsourced_numbers(text, "Nothing here.")
    assert "99 (غير موثّق)" not in marked
    assert "c7 (غير موثّق)" not in marked
    assert "42 (غير موثّق)" not in marked
    assert "7 (غير موثّق)" in marked


def test_list_ordinals_not_marked():
    """A "1." / "1)" list ordinal is structure, not a value
    — even when the context never states it."""
    text = "1. First point\n2) Second point\n3. Third point"
    marked = nb._mark_unsourced_numbers(text, "No numbers here.")
    assert "(غير موثّق)" not in marked


def test_sentence_final_number_is_marked():
    """A mid-line sentence-final number ("Total 7.") IS a
    value — marked when the context never states it — while
    a version-like "1.2.3" is never marked."""
    marked = nb._mark_unsourced_numbers(
        "The total is 7. Version 1.2.3 shipped.",
        "No numbers here.")
    assert "7 (غير موثّق)." in marked
    assert "1.2.3 (غير موثّق)" not in marked
    assert "2.3 (غير موثّق)" not in marked


def test_no_context_returns_unchanged():
    """Without context nothing can be checked, so the text
    returns unchanged — never a mark on every number (a free
    answer is labelled model knowledge elsewhere)."""
    assert nb._mark_unsourced_numbers(LIVE_REPLY, "") == LIVE_REPLY
    assert nb._mark_unsourced_numbers(LIVE_REPLY, None) == LIVE_REPLY


def test_marking_is_idempotent():
    """Marking an already-marked answer changes nothing."""
    once = nb._mark_unsourced_numbers(LIVE_REPLY, FRUIT_TEXT)
    assert nb._mark_unsourced_numbers(once, FRUIT_TEXT) == once


@pytest.fixture
def fruit_env(nb_env, monkeypatch):
    """nb_env + a fake LLM that answers with the live-case
    reply (derived 49.38% included)."""
    fake, sb = nb_env
    monkeypatch.setattr(nb.llm, "available", lambda: True)
    monkeypatch.setattr(nb.llm, "chat", lambda *a, **k: LIVE_REPLY)
    yield fake, sb


def test_summary_endpoint_marks_derived_number(fruit_env):
    """The notebook summary action — free-text factual prose
    rendered into the chat log — marks the derived number
    against the notebook context, server-side."""
    nb_id = _seed_notebook(A, "fruit.txt", FRUIT_TEXT)
    r = client.post(f"/notebooks/{nb_id}/summary", headers=A,
                    json={"lang": "en"})
    assert r.status_code == 200, r.text
    text = r.json()["text"]
    assert "49.38% (غير موثّق)" in text
    assert "405 (غير موثّق)" in text
    assert "200 (غير موثّق)" not in text
    assert "120 (غير موثّق)" not in text


def test_plan_endpoint_not_marked(fruit_env):
    """Plan numbers are schedule allocations, not document
    claims — the plan reply is returned unmarked (the fake
    reply is not plan JSON, so it falls back to raw text)."""
    nb_id = _seed_notebook(A, "fruit.txt", FRUIT_TEXT)
    r = client.post(f"/notebooks/{nb_id}/plan", headers=A,
                    json={"lang": "en"})
    assert r.status_code == 200, r.text
    assert r.json()["text"] == LIVE_REPLY
