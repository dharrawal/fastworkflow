"""The shared set's row reader and sampler (fastworkflow/train/shared_utterances/dataset.py).
Plain in-memory rows; nothing to mock."""
from __future__ import annotations

import collections

import pytest

from fastworkflow.train.shared_utterances import dataset as D, fields as F, patterns as P


def _row(command, pattern, n=0, *, kind="plain", rewritten=False, phrasing=0, text=None):
    return {"text": text or f"{command} {pattern} {phrasing} {n} {kind}", "command": command, "arguments": {},
            "pattern_key": pattern, "phrasing_id": f"{command}:{pattern}:{phrasing}", "persona": "p",
            "value_sources": {}, "kind": kind, "rewritten": rewritten, "rewrites": {}, "blind_check": None}


def _corpus():
    rows = []
    for command in ("a", "b"):
        for pattern in ("x:absent|y:slot", "x:slot|y:absent", "x:slot|y:slot"):
            for phrasing in range(4):
                rows += [_row(command, pattern, n, phrasing=phrasing) for n in range(5)]
                rows += [_row(command, pattern, n, phrasing=phrasing, kind="distractor") for n in range(2)]
    rows.append(_row("a", "x:slot|y:slot", 99, rewritten=True))
    return rows


def test_pattern_key_reads_back_for_every_enumerated_pattern():
    from typing import Literal, Optional

    from pydantic import BaseModel

    class Wide(BaseModel):
        name: str
        kind: Literal["group", "right|x=1", "it's"] = "group"
        logins: bool = False
        person: Optional[str] = None
        want: Optional[bool] = None
        count: int = 3

    for pattern in P.enumerate_patterns(F.read_fields(Wide)):
        again = P.Pattern.from_key(pattern.key())
        assert again == pattern and again.stated() == pattern.stated()
    with pytest.raises(ValueError):
        P.Pattern.from_key("not a key")
    with pytest.raises(ValueError):
        P.Pattern.from_key("x=oops(")


def test_for_extraction_drops_rewritten_and_rows_that_state_a_classifier_flag():
    rows = [_row("c", "name:slot|leave_out_risk=False"), _row("c", "name:slot|leave_out_risk=True"),
            _row("c", "name:slot|leave_out_risk:absent"), _row("c", "name:slot|leave_out_risk=False", rewritten=True),
            _row("d", "leave_out_risk=True")]
    assert len(D.for_extraction(rows)) == 4                       # only the rewritten row goes
    # unstated is absent only: a flag stated False is stated
    assert [r["pattern_key"] for r in D.for_extraction(rows, unstated_flags=("leave_out_risk",))] == \
        ["name:slot|leave_out_risk:absent"]
    per_command = D.for_extraction(rows, unstated_flags={"c": ["leave_out_risk"]})
    assert len(per_command) == 2 and rows[4] in per_command       # the command that has no such flag is untouched
    assert len(D.for_extraction(rows, unstated_flags=("nothing_here",))) == 4


def test_sample_caps_each_command_and_is_seeded():
    rows = D.for_extraction(_corpus())
    one = D.sample_per_command(rows, 30, 0)
    assert D.sample_per_command(rows, 30, 0) == one
    assert D.sample_per_command(list(reversed(rows)), 30, 0) == one      # input order does not matter
    assert D.sample_per_command(rows, 30, 1) != one
    assert collections.Counter(r["command"] for r in one) == {"a": 30, "b": 30}
    assert not any(r["rewritten"] for r in one)
    assert len({r["text"] for r in one}) == len(one)


def test_sample_spreads_over_patterns_then_phrasings_and_limits_distractors():
    sample = [r for r in D.sample_per_command(D.for_extraction(_corpus()), 30, 0)
              if r["command"] == "a"]
    distractors = [r for r in sample if r["kind"] == "distractor"]
    assert len(distractors) == round(30 * 24 / 84)          # distractor rows take their share of the command's rows
    plain = [r for r in sample if r["kind"] == "plain"]
    per_pattern = collections.Counter(r["pattern_key"] for r in plain)
    assert max(per_pattern.values()) - min(per_pattern.values()) <= 1 and len(per_pattern) == 3
    for pattern in per_pattern:       # 8 or 9 rows from 4 phrasings: each phrasing gets 2 or 3
        got = collections.Counter(r["phrasing_id"] for r in plain if r["pattern_key"] == pattern)
        assert len(got) == 4 and max(got.values()) - min(got.values()) <= 1


def test_distractors_stay_within_a_fifth_when_plain_rows_run_out():
    # bd fix-0iuo.23: the "a fifth" and "p // 4" rules had no basis; by default the sample mirrors the rows (8 of 16
    # here), and a caller's share caps the distractors at that share of the cap
    rows = [_row("c", "x:slot", n, phrasing=n) for n in range(8)] + \
           [_row("c", "x:slot", n, kind="distractor", phrasing=n) for n in range(8)]
    sample = D.sample_per_command(rows, 100, 0)
    assert sum(r["kind"] == "distractor" for r in sample) == 8 and len(sample) == 16
    only_distractors = [r for r in rows if r["kind"] == "distractor"]
    assert len(D.sample_per_command(only_distractors, 100, 0)) == 8
    assert len(D.sample_per_command(rows, 5, 0)) == 5


# ---- which arguments a row states (row_stated)

def test_row_stated_counts_a_flag_only_when_true():
    # bd fix-0iuo.23: a flag is stated when it departs from its default (whichever that is), no longer "when true"
    assert D.row_stated(_row("c", "x:slot|y:absent|f=True"), {"f": False}) == {"x", "f"}
    assert D.row_stated(_row("c", "x:slot|y:absent|f=False"), {"f": False}) == {"x"}
    assert D.row_stated(_row("c", "x:slot|y:absent|f=False"), {"f": True}) == {"x", "f"}
    assert D.row_stated(_row("c", "x:slot|y:absent|f=True"), {"f": True}) == {"x"}
    assert D.row_stated(_row("c", "kind='a|b'|y:slot")) == {"kind", "y"}


# ---- defaults are "not stated"

def test_a_choice_at_its_default_is_not_stated():
    defaults = {"c": {"connected": "none"}}
    row = _row("c", "kind='a'|name:slot|connected='none'")
    assert D.row_stated(row) == {"kind", "name", "connected"}                       # no defaults known: as before
    assert D.row_stated(row, defaults["c"]) == {"kind", "name"}
    assert D.row_stated(_row("c", "kind='a'|name:slot|connected='x'"), defaults["c"]) == {"kind", "name", "connected"}
    assert D.row_stated(_row("c", "kind='a'|name:slot|connected:absent"), defaults["c"]) == {"kind", "name"}
    # one reading for both sides: a pattern level and a recorded answer
    assert not D.value_is_stated("none", "none") and D.value_is_stated("x", "none")
    # bd fix-0iuo.23: a flag against its default, both ways; with no default known both values are stated
    assert not D.value_is_stated(False, False) and D.value_is_stated(True, False) and D.value_is_stated(False, True)
    assert D.value_is_stated(False, None) and D.value_is_stated(True, None)
    fields = [F.FieldSpec(name="connected", kind="choice", required=False, default="none", has_default=True, choices=("none", "x")),
              F.FieldSpec(name="f", kind="flag", required=False, default=False, has_default=True),
              F.FieldSpec(name="kind", kind="choice", required=True, default=None, has_default=False, choices=("a", "b"))]
    assert D.choice_defaults({"c": fields, "d": []}) == {"c": {"connected": "none", "f": False}}
    # "says nothing" and "says nothing connected" fall into the same stated set, spread over their patterns
    rows = [_row("c", "kind='a'|name:slot|connected:absent", n) for n in range(10)] + \
           [_row("c", "kind='a'|name:slot|connected='none'", n) for n in range(10)]
    assert {D.row_stated(r, defaults["c"]) for r in rows} == {frozenset({"kind", "name"})}


# ---- set v3d (bd fix-0iuo.16): how many rows with a constructed implied choice a set keeps

def _implied_corpus():
    rows = []
    for value in ("person", "group"):
        for p in range(3):
            for n in range(4):                       # rows whose text writes the kind (12 + 12 ... per value)
                r = _row("c", f"name:slot|kind={value!r}", n, phrasing=p)
                r["arguments"] = {"name": "x", "kind": value}
                rows.append(r)
    for p in range(5):
        for n in range(6):                           # constructed implied rows: 30 per value
            for value in ("person", "group"):
                r = _row("c", f"name:slot|kind={value!r}", 100 + n, phrasing=10 + p, text=f"implied {value} {p} {n}")
                r.update(arguments={"name": "x", "kind": value}, implied=["kind"], phrased_as="name:slot|kind:absent")
                rows.append(r)
    other = _row("d", "q:slot", 1)
    return rows + [other]


def test_the_sample_holds_exactly_the_implied_share_asked_and_the_prior_cannot_move_it():
    rows = _implied_corpus()
    plain = [r for r in rows if not r.get("phrased_as")]
    assert D.constructed_choice(rows[-2]) == "kind" and D.constructed_choice(plain[0]) is None
    # share 0: no constructed row in the sample, the other rows sampled as without them
    zero = D.sample_per_command(rows, 200, 3, implied_share=0.0)
    assert not any(r.get("phrased_as") for r in zero)
    assert zero == D.sample_per_command(plain, 200, 3)
    for share in (0.1, 0.25, 0.5):
        report = {}
        sample = D.sample_per_command(rows, 30, 3, implied_share=share, report=report)
        holding = [r for r in sample if r["command"] == "c" and D.holds_value(r, "kind")]
        constructed = sum(D.constructed_choice(r) == "kind" for r in holding)
        assert abs(constructed / len(holding) - share) <= 1 / len(holding), (share, constructed, len(holding))
        assert sum(r["command"] == "c" for r in sample) <= 30
        assert report["c"]["kind"]["kept"] == constructed
        assert sample == D.sample_per_command(rows, 30, 3, implied_share=share)      # seeded
    # fewer constructed rows than the share asks: all are kept, and the report says so
    report = {}
    D.sample_per_command(rows, 200, 3, implied_share=0.9, report=report)
    assert report["c"]["kind"]["kept"] == 60 < report["c"]["kind"]["asked"]
    assert D.IMPLIED_SHARE == 0.0


# ---- set v3e (bd fix-0iuo.19): implied rows count as stated

def test_the_prior_cannot_move_a_command_whose_pool_fits_under_the_cap_and_counts_implied_rows_as_stated():
    # a flag at its default and a choice at its default are not stated; an implied choice is
    assert D.row_stated(_row("c", "x:slot|f=False"), {"f": False}) == {"x"}
    assert D.row_stated(_row("c", "x:slot|k='none'"), {"k": "none"}) == {"x"}
    implied = {**_row("c", "x:slot|k='a'"), "implied": ["k"]}
    assert D.row_stated(implied) == {"x", "k"}
