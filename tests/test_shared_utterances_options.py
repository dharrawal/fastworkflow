"""The options of the shared utterance generator that used to be constants (bd fix-0iuo.12): each has today's value as its
default, so a call that does not pass it gives what it always gave, and an override takes effect. No model call.

    pytest tests/test_shared_utterances_options.py -q
"""
import datetime
import random


import pytest
from pydantic import BaseModel, Field

from fastworkflow.train.shared_utterances import dataset as D, fields as F, fill as FL
from fastworkflow.train.shared_utterances import phrasings as PH, value_pool as V
from tests.test_shared_utterances import cancel_setup


# ---- 1. phrasings: max_attempts (default 1)

def test_attempts_default_is_the_constant_and_the_override_takes_effect():
    _, fields, both, _ = cancel_setup()

    def asked(**kw):
        calls = []
        PH.phrase("c", "", fields, both, [], complete=lambda p: calls.append(p) or "", model="m", **kw)
        return len(calls)

    assert asked() == 1 == asked(max_attempts=1)                 # round 3: one attempt unless the caller asks for more
    assert asked(max_attempts=2) == 2 and asked(max_attempts=4) == 4
    failures = [{"text": "Cancel {order_id}", "reason": "missing_slot"}]
    for attempts, expected in ((None, 1), (3, 3)):
        calls = []
        kw = {} if attempts is None else {"max_attempts": attempts}
        PH.regenerate("c", "", fields, both, [], failures, complete=lambda p: calls.append(p) or "", model="m", count=1,
                      **kw)
        assert len(calls) == expected
    with pytest.raises(ValueError):
        asked(max_attempts=0)


# ---- 2. dataset: distractor rows keep their share of the rows

def _corpus_rows():
    rows = []
    for kind, n in (("plain", 60), ("distractor", 40)):
        rows += [{"text": f"t {kind} {i}", "command": "a", "pattern_key": f"x:slot|k{i % 3}", "phrasing_id": f"a:{i}",
                  "kind": kind, "arguments": {}} for i in range(n)]
    return rows


def test_distractor_share_default_and_override():
    rows = _corpus_rows()
    # no share of its own (distractor_share is gone): distractors keep their share of the rows (40 of 100)
    base = D.sample_per_command(rows, 50, 0)
    assert sum(r["kind"] == "distractor" for r in base) == 20 and len(base) == 50


# ---- 5. value_pool: the date window and the one-sided number span

class Dated(BaseModel):
    when: datetime.date
    amount: int = Field(default=0, ge=5)
    size: float = Field(default=1.0, le=2.0)


def _field(name):
    return next(f for f in F.read_fields(Dated) if f.name == name)


def test_date_window_and_open_bound_span_default_and_override():
    # no fixed window or span: a date with nothing declared gets no constraint value, a one-sided bound with no example
    # gets the bound alone (the caller's window and span are gone)
    assert not hasattr(V, "DATE_START") and not hasattr(V, "OPEN_BOUND_SPAN")
    when, amount = _field("when"), _field("amount")
    assert V.from_constraints(when, random.Random(3), 12) == []
    assert V.from_constraints(amount, random.Random(3), 12) == [5]


def test_build_pool_passes_the_window_through():
    fields = F.read_fields(Dated)
    base = V.build_pool(fields, constraint_values=12, seed=1)
    assert base.values["when"] == [] and base.notes["when"]                     # nothing declared: reported, not invented


# ---- 6. fill: the distractor placement split

def test_distractor_back_share_default_and_override():
    side = FL.SideValue("Maple361", "unit", "text", "other.unit")
    clauses = ["(not {v})"]
    run = lambda **kw: [FL.distractor("move the printer", random.Random(i), side, clauses, **kw)[0] for i in range(60)]
    base = run(back_share=0.5)                                  # no side preferred
    assert any(t.startswith("move the printer ") for t in base) and any(t.endswith("move the printer") for t in base)
    assert all(t.startswith("move the printer (not") for t in run(back_share=1.0))   # no "." before a trailing clause
    assert all(t.endswith(" move the printer") for t in run(back_share=0.0))


# ---- 7. dataset.Decontaminator: containment both ways, no floor

HELD = ["show the alpha report", "close ticket nine"]


def test_the_floor_reaches_both_row_filters_and_the_default_changes_nothing():
    rows = [{"text": t, "command": "c", "arguments": {}, "pattern_key": "x:absent", "phrasing_id": f"c:{i}", "persona": "p",
             "value_sources": {}, "kind": "plain", "rewritten": False, "rewrites": {}, "blind_check": None}
            for i, t in enumerate(["alpha", "alpha report", "something else entirely"])]
    kept, counts = D.usable_for_extraction(rows, test_inputs=HELD)
    assert [r["text"] for r in kept] == ["something else entirely"] and counts["decontaminated"] == 1
    kept, counts = D.usable_for_intent(rows, held_out=HELD)
    assert len(kept) == 1 and "held_out_removed_by_rule" not in counts
