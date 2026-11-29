"""The shared synthetic set's first two stages (bd fix-0iuo.1, fix-0iuo.2): the value patterns of
a command and the pool its slots are filled from. No model call: everything here is code over
the real ``Signature.Input`` models of the retail example workflow.

    pytest tests/test_shared_utterances.py -q
"""
import importlib
import hashlib
import itertools
import math
import random
import re
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import value_pool as V
from fastworkflow.train.shared_utterances.instructions import ENGLISH

RETAIL = "fastworkflow.examples.retail_workflow._commands."


def _product_size(fields, *, held_absent=(), drop_null_required=False):
    """The size of the whole product of the fields' levels (``patterns.product_size`` was removed in round 3)."""
    return math.prod(len(P.levels_of(f, held_absent=f.name in held_absent, drop_null_required=drop_null_required))
                     for f in fields)


def signature(command):
    return importlib.import_module(RETAIL + command).Signature


class CancelSignature:
    """Cancel pending orders"""
    # the retail example's cancel_pending_order as the current framework loads it (bd fix-0iuo.23): its allowed reasons
    # are a Literal (the removed json_schema_extra "enum" is not read any more), and the hand-written available_from is
    # left out (the framework's resolver writes it)
    class Input(BaseModel):
        order_id: str = Field(default="NOT_FOUND", description="The order ID to cancel",
                              pattern=r"^(#?[\w\d]+|NOT_FOUND)$", examples=["123", "#abc123", "order456"])
        reason: Literal["no longer needed", "ordered by mistake"] = Field(
            default="ordered by mistake",
            description="Reason for cancellation. If reason is invalid, use the default reason value",
            examples=["no longer needed", "ordered by mistake"])


def test_fields_of_a_real_command():
    order_id, reason = F.read_fields(CancelSignature.Input)
    assert (order_id.kind, order_id.default, order_id.examples) == (F.TEXT, "NOT_FOUND", ("123", "#abc123", "order456"))
    assert order_id.pattern == r"^(#?[\w\d]+|NOT_FOUND)$"
    # allowed values declared on a str field make it a choice, carried by wording
    assert (reason.kind, reason.choices) == (F.CHOICE, ("no longer needed", "ordered by mistake"))
    assert F.read_fields(None) == []


def test_small_command_gets_its_whole_product():
    fields = F.read_fields(CancelSignature.Input)
    found = P.enumerate_patterns(fields)
    # order_id: absent or a slot; reason: absent or one of two values
    assert len(found) == _product_size(fields) == 6
    assert len({p.key() for p in found}) == 6
    absent = next(p for p in found if not p.stated())
    assert P.expected_arguments(fields, absent, {}) == {"order_id": "NOT_FOUND", "reason": "ordered by mistake"}
    both = next(p for p in found if p["order_id"].state == P.SLOT and p["reason"].value == "no longer needed")
    assert P.expected_arguments(fields, both, {"order_id": "#W1"}) == {"order_id": "#W1", "reason": "no longer needed"}


class Wide(BaseModel):
    """Nine arguments: too many patterns to generate in full."""
    name: str
    kind: Literal["person", "login", "right", "group"] = "person"
    other: Optional[str] = None
    level: Literal["low", "mid", "high"] = "low"
    a: bool = False
    b: bool = False
    c: bool = False
    d: bool = False
    count: int = Field(default=10, ge=1, le=50)


def test_large_command_is_cut_to_pairwise_coverage_and_is_reproducible():
    fields = F.read_fields(Wide)
    assert _product_size(fields) > 59                          # round 11: only a caller's budget cuts the product
    found = P.enumerate_patterns(fields, seed=3, max_patterns=59)
    assert len(found) <= 59
    levels = [P.levels_of(f) for f in fields]
    needed = {(i, a, j, b) for i, j in itertools.combinations(range(len(fields)), 2)
              for a in levels[i] for b in levels[j]}
    covered = {(i, p.levels[i][1], j, p.levels[j][1]) for p in found
               for i, j in itertools.combinations(range(len(fields)), 2)}
    assert needed <= covered
    assert [p.key() for p in found] == [p.key() for p in P.enumerate_patterns(fields, seed=3, max_patterns=59)]


def test_a_flag_with_a_default_has_three_levels_like_any_flag():
    flag = next(f for f in F.read_fields(Wide) if f.name == "a")
    assert [repr(level) for level in P.levels_of(flag)] == ["absent", "=True", "=False"]


def test_day_zero_pool_uses_declared_examples_and_the_pattern():
    fields = F.read_fields(CancelSignature.Input)
    pool = V.build_pool(fields, constraint_values=12)
    assert set(pool.values) == {"order_id"}          # the choice is not a slot
    values = pool.values["order_id"]
    assert [v.value for v in values if v.tier == V.DECLARED] == ["123", "#abc123", "order456"]
    # bd fix-0iuo.23: a text pattern is a shape, not a source of values: nothing is sampled from it by default
    assert [v.value for v in values if v.tier == V.CONSTRAINT] == []
    assert "NOT_FOUND" not in [v.value for v in values]     # the default ("not given") is never a value to write
    assert pool.thin() == {}


def test_tiers_keep_their_order_and_refuse_values_the_field_would_not_take():
    fields = F.read_fields(Wide)
    pool = V.build_pool(fields, constraint_values=12, proposed={"name": ["Ada Lovelace", "  ", "n/a"], "count": [7, 99, "many"]},
                        harvested={"name": ["Ada Lovelace", "Grace Hopper"]})
    names = {v.value: v.tier for v in pool.values["name"]}
    # the harvested tier is first: a real value wins over the same value proposed, and is listed first
    assert names == {"Ada Lovelace": V.HARVESTED, "n/a": V.PROPOSED, "Grace Hopper": V.HARVESTED}
    assert [v.value for v in pool.values["name"]][:2] == ["Ada Lovelace", "Grace Hopper"]
    assert V.TIERS[0] == V.HARVESTED
    counts = {v.value: v.tier for v in pool.values["count"]}
    assert counts[7] == V.CONSTRAINT or counts[7] == V.PROPOSED
    assert 99 not in counts and "many" not in counts
    assert all(1 <= value <= 50 for value in counts) and 10 not in counts    # the default is "absent"
    # a text argument with nothing declared has no value until a model or use supplies one
    assert V.build_pool(fields, constraint_values=12).thin() == {"name": 0, "other": 0}


class Producer(BaseModel):
    order_ids: list[str] = Field(default_factory=list, examples=[["#W100", "#W200"]])


class Consumer(BaseModel):
    order_id: str = Field(json_schema_extra={"from_command_output": "Orders/list_orders.order_ids"})
    item_id: str


def test_output_examples_feed_the_input_that_names_them():
    pool = V.build_pool(F.read_fields(Consumer), constraint_values=12, outputs={"Orders/list_orders": Producer, "Other/x": Producer})
    assert [(v.value, v.tier) for v in pool.values["order_id"]] == [("#W100", V.OUTPUT), ("#W200", V.OUTPUT)]
    assert pool.values["item_id"] == []


def test_proposals_are_validated_cached_and_asked_once(tmp_path):
    from fastworkflow.train.shared_utterances import value_proposals as VP

    fields = F.read_fields(CancelSignature.Input)
    order_id = fields[0]
    asked = []

    def complete(prompt):
        asked.append(prompt)
        return "Here: " + json.dumps([{"order_id": v} for v in
                                      ("#W5550001", "order 77", "ORD9", "#W5550001", "NOT_FOUND", "#abc123")])

    cache = tmp_path / "proposals.json"
    settings = VP.ProposalSettings(count=6)
    values, record = VP.suggest_records("cancel_pending_order", "Cancel pending orders", [order_id], fields,
                                        complete=complete, model="m", settings=settings, cache_path=cache)
    # "order 77" has a space the field's pattern refuses; the duplicate, "not given" and a declared example are dropped
    assert values == [{"order_id": "#W5550001"}, {"order_id": "ORD9"}] and record["asked"]
    assert record["refused"] == {"not_a_record": 0, "duplicate": 1, "refused_by_field": 1, "is_the_default": 1,
                                 "repeats_declared_example": 1, "values_repeating_declared_example": 0,
                                 "values_left_at_default": 0}
    again, record = VP.suggest_records("cancel_pending_order", "Cancel pending orders", [order_id], fields,
                                       complete=complete, model="m", settings=settings, cache_path=cache)
    assert again == values and not record["asked"] and len(asked) == 1
    assert "order_id" in asked[0] and order_id.pattern in asked[0]


def test_a_number_with_no_bounds_needs_no_model_and_is_stored_as_a_number():
    class Paged(BaseModel):
        start: Optional[int] = None

    fields = F.read_fields(Paged)
    pool = V.build_pool(fields, constraint_values=12, proposed={"start": ["40", "start=20", "1_000"]})
    values = {v.value: v.tier for v in pool.values["start"]}
    assert pool.thin() == {} and all(isinstance(value, int) for value in values)
    assert values[40] == V.PROPOSED and "start=20" not in values


# --- stages 3 and 4: phrasings, fill, validation, blind check (bd fix-0iuo.3, fix-0iuo.4) ---------

import json

from fastworkflow.train.shared_utterances import blind_check as B
from fastworkflow.train.shared_utterances import fill as FL
from fastworkflow.train.shared_utterances import phrasings as PH

CANCEL_SEEDS = ["cancel my order", "I want to cancel order 123 because I ordered it by mistake"]


def cancel_setup():
    sig = CancelSignature
    fields = F.read_fields(sig.Input)
    both = next(p for p in P.enumerate_patterns(fields)
                if p["order_id"].state == P.SLOT and p["reason"].value == "no longer needed")
    absent = next(p for p in P.enumerate_patterns(fields) if not p.stated())
    return sig, fields, both, absent


def test_phrasing_prompt_carries_seeds_pattern_and_the_rules_of_each_argument():
    sig, fields, both, absent = cancel_setup()
    prompt = PH.prompt_for("cancel_pending_order", sig.__doc__, fields, both, PH.Example(CANCEL_SEEDS[0]), count=6)
    assert CANCEL_SEEDS[0] in prompt and not any(s in prompt for s in CANCEL_SEEDS[1:])    # round 11: ONE example
    assert "{order_id}" in prompt and "'no longer needed'" in prompt
    assert sum(l[:1].isdigit() and ". form: " in l for l in prompt.splitlines()) == 6 and "voice:" not in prompt \
        and ENGLISH.typed_form not in prompt                                # no default persona (fix-0iuo.23)
    # the typed form is asked only for a workflow whose own seeds write `name: value`
    assert ENGLISH.typed_form in PH.prompt_for("cancel_pending_order", sig.__doc__, fields, both, PH.Example(CANCEL_SEEDS[0]), count=6, typed=True)
    quiet = PH.prompt_for("cancel_pending_order", sig.__doc__, fields, absent, PH.Example(CANCEL_SEEDS[0]))
    assert "No request contains braces" in quiet
    # bd fix-0iuo.23 round 6: an argument the pattern holds absent is not shown at all (no rule about leaving it out)
    assert "IN THIS REQUEST" not in quiet and "`order_id`" not in quiet and "`reason`" not in quiet
    assert ENGLISH.no_arguments in quiet


def test_parser_refuses_each_kind_of_bad_phrasing_with_a_reason():
    _, fields, both, absent = cancel_setup()
    raw = json.dumps(["Cancel {order_id} please, no longer needed", "Cancel my order, no longer needed",
                      "Cancel {order_id} and {order_id}", "Cancel {order_id} for {nope}", "",
                      "cancel {order_id} - no longer needed ", "CANCEL {order_id} - no longer needed",
                      "Cancel {order_id} {", 7])
    kept, refused = PH.parse_phrasings(raw, both, 9)
    assert [t for _, t in kept] == ["Cancel {order_id} please, no longer needed", "cancel {order_id} - no longer needed"]
    assert {r["reason"] for r in refused} == {"missing_slot", "repeated_slot", "unknown_slot", "empty", "duplicate",
                                              "braces_left_over", "not_a_string"}
    # a slot for an argument the pattern leaves absent is refused as such
    kept, refused = PH.parse_phrasings('["Cancel {order_id}"]', absent, 6)
    assert not kept and refused[0]["reason"] == "slot_for_absent_argument"
    assert PH.parse_phrasings("sorry", both, 6)[1][0]["reason"] == "no_json_array"


def test_phrasings_are_cached_and_a_new_pattern_asks_only_for_itself(tmp_path):
    sig, fields, both, absent = cancel_setup()
    asked = []

    def complete(prompt):
        asked.append(prompt)
        return '["Cancel {order_id}, no longer needed", "{order_id}: drop it, I do not need it"]'

    cache = PH.JsonCache(tmp_path / "p.json")
    kwargs = dict(complete=complete, model="m", cache=cache)
    found, record = PH.phrase("cancel_pending_order", sig.__doc__, fields, both, CANCEL_SEEDS, **kwargs)
    assert [p.text for p in found] == ["Cancel {order_id}, no longer needed", "{order_id}: drop it, I do not need it"]
    assert record["asked"] and found[0].persona == "" and found[0].id.startswith("cancel_pending_order:")
    cache.flush()
    again, record = PH.phrase("cancel_pending_order", sig.__doc__, fields, both, CANCEL_SEEDS, **{**kwargs, "cache": PH.JsonCache(tmp_path / "p.json")})
    assert again == found and not record["asked"] and len(asked) == 1
    PH.phrase("cancel_pending_order", sig.__doc__, fields, absent, CANCEL_SEEDS, **kwargs)
    assert len(asked) == 2
    # an unreadable answer is never cached (one attempt by default: max_attempts=1)
    calls = []
    none, record = PH.phrase("c", "", fields, both, [], complete=lambda p: calls.append(p) or "", model="m", cache=cache)
    assert not none and len(calls) == 1 and PH.phrase("c", "", fields, both, [], complete=lambda p: '["{order_id}"]', model="m", cache=cache)[0]


def pool_of(*values):
    return V.Pool({"order_id": [V.PoolValue(v, V.DECLARED) for v in values]})


def test_fill_is_deterministic_and_labels_equal_the_filled_values():
    sig, fields, both, _ = cancel_setup()
    phrasing = PH.Phrasing("c:1", "Cancel {order_id}, no longer needed", "p", "s")
    pool = pool_of("#W100", "#W200", "#W300", "#W400")
    run = lambda **kw: FL.fill_phrasing("cancel_pending_order", sig.Input, fields, both, phrasing, pool, seed=5, distractor_rate=0, **kw)
    rows, counts = run()
    assert [r.text for r in rows] == [r.text for r in run()[0]] and len(rows) == 3 and len({r.text for r in rows}) == 3
    for row in rows:
        assert row.text == f"Cancel {row.arguments['order_id']}, no longer needed"
        assert row.arguments["reason"] == "no longer needed" and row.value_sources == {"order_id": V.DECLARED}
    assert [r.text for r in run()[0]] != [r.text for r in FL.fill_phrasing(
        "cancel_pending_order", sig.Input, fields, both, phrasing, pool, seed=6, distractor_rate=0)[0]]
    assert FL.fill_phrasing("cancel_pending_order", sig.Input, fields, both, phrasing, V.Pool({"order_id": []}), seed=1)[1]["empty pool: order_id"] == 1


def test_absence_rows_survive_and_carry_the_default_labels():
    sig, fields, _, absent = cancel_setup()
    phrasing = PH.Phrasing("c:2", "Please cancel my order", "p", "s")
    rows, counts = FL.fill_phrasing("cancel_pending_order", sig.Input, fields, absent, phrasing, pool_of("#W1"), seed=1, distractor_rate=0)
    assert [r.arguments for r in rows] == [{"order_id": "NOT_FOUND", "reason": "ordered by mistake"}]   # one row: no slot to refill


def test_distractor_rows_keep_the_label_and_add_an_unrelated_clause():
    sig, fields, both, _ = cancel_setup()
    phrasing = PH.Phrasing("c:3", "Cancel {order_id}, no longer needed", "p", "s")
    side = [FL.SideValue("Maple361", "unit", "text", "other.unit"), FL.SideValue("Payroll", "unit", "text", "other.unit")]
    # bd fix-0iuo.23: no clause is built in; the caller supplies the workflow's own distractor phrasings
    clauses = ["(not the one for {v}, that was last week)", "This is separate from {v}."]
    rows, counts = FL.fill_phrasing("cancel_pending_order", sig.Input, fields, both, phrasing, pool_of("#W100", "#W200", "#W300"),
                                    seed=2, distractor_rate=1.0, side_values=side, distractor_phrasings=clauses)
    assert not [r for r in FL.fill_phrasing("cancel_pending_order", sig.Input, fields, both, phrasing, pool_of("#W100"),
                                            seed=2, distractor_rate=1.0, side_values=side)[0] if r.kind == "distractor"]
    plain = {r.arguments["order_id"]: r for r in rows if r.kind == "plain"}
    extra = [r for r in rows if r.kind == "distractor"]
    assert extra and len(extra) == len(plain) == counts["distractor"]
    for row in extra:
        base = plain[row.arguments["order_id"]]
        assert row.arguments == base.arguments and base.text in row.text and row.text != base.text
        assert row.distractor["value"] in ("Maple361", "Payroll") and row.distractor["value"] in row.text
        assert row.text.startswith(base.text + " ") or row.text.endswith(base.text)      # no "." is added before a trailing clause


class Guarded(BaseModel):
    code: str
    mode: Literal["fast", "slow"] = "slow"
    loud: bool = False

    from pydantic import model_validator

    @model_validator(mode="after")
    def rules(self, info):
        text = info.context["command_text"]
        if self.code == "banned":
            raise ValueError("this code is not allowed")
        if re.search(r"loudly", text):
            self.loud = True        # a rewrite from the request's words
        return self


def test_validation_drops_refused_rows_and_records_rewritten_gold_labels():
    fields = F.read_fields(Guarded)
    pattern = P.Pattern((("code", P.Level(P.SLOT)), ("mode", P.Level(P.ABSENT)), ("loud", P.Level(P.VALUE, False))))
    phrasing = PH.Phrasing("g:1", "do {code} and say it loudly", "p", "s")
    pool = V.Pool({"code": [V.PoolValue("banned", V.PROPOSED), V.PoolValue("A1", V.PROPOSED), V.PoolValue("B2", V.PROPOSED)]})
    rows, counts = FL.fill_phrasing("g", Guarded, fields, pattern, phrasing, pool, fills=3, seed=0, distractor_rate=0)
    # bd fix-0iuo.23: a refused row stays (it is still a request for the command), unusable for extraction
    refused = [r for r in rows if r.extraction_unusable]
    rows = [r for r in rows if not r.extraction_unusable]
    assert [r.arguments["code"] for r in refused] == ["banned"] and refused[0].extraction_unusable[0].startswith("refused")
    assert sorted(r.arguments["code"] for r in rows) == ["A1", "B2"]
    assert sum(v for k, v in counts.items() if k.startswith("refused (intent only):")) == 1
    assert all(r.rewritten and r.arguments["loud"] is True for r in rows) and counts["rewritten"] == 2
    assert rows[0].rewrites == {"loud": {"from": False, "to": True}}
    quiet = PH.Phrasing("g:2", "do {code} quietly", "p", "s")
    rows, counts = FL.fill_phrasing("g", Guarded, fields, pattern, quiet, pool, fills=3, seed=0, distractor_rate=0)
    assert not any(r.rewritten for r in rows) and all(r.arguments["loud"] is False for r in rows)


def test_blind_check_keeps_agreeing_phrasings_and_drops_the_rest_from_cache(tmp_path):
    sig, fields, both, absent = cancel_setup()
    items = [B.BlindItem("a", "Cancel {order_id}, no longer needed", "Cancel #W1, no longer needed", both),
             B.BlindItem("b", "Cancel {order_id}, by mistake", "Cancel #W2, by mistake", both),
             B.BlindItem("c", "Cancel my order", "Cancel my order", absent),
             B.BlindItem("d", "Cancel {order_id}", "Cancel #W3", both)]
    given = {"words": "#W", "value": "#W"}                                         # the reader's own shape (value read)
    answers = {"1": {"order_id": given, "reason": "no longer needed"},
               "2": {"order_id": given, "reason": "ordered by mistake"},      # says the other value
               "3": {"order_id": None, "reason": None}}                        # "d" is left unanswered
    asked = []

    def complete(prompt):
        asked.append(prompt)
        return "```json\n" + json.dumps(answers) + "\n```"

    cache = PH.JsonCache(tmp_path / "b.json")
    got, stats = B.check("cancel_pending_order", sig.__doc__, fields, items, complete=complete, model="m", cache=cache,
                         max_attempts=1, batch_size=4)
    assert [got[i]["ok"] for i in "abcd"] == [True, False, True, False]
    assert got["b"]["mismatches"][0]["argument"] == "reason" and stats == {"calls": 1, "cached": 0, "parse_failures": 1,
                                                                             "unanswered": 1}
    assert "no longer needed" in asked[0] and "Intended" not in asked[0] and "pattern" not in asked[0].lower()
    # the second run needs no call: every result is cached per request, the unanswered one included (round 11J)
    got, stats = B.check("cancel_pending_order", sig.__doc__, fields, items, complete=lambda p: json.dumps({"1": answers["1"]}),
                         model="m", cache=cache)
    assert stats == {"calls": 0, "cached": 4, "parse_failures": 0, "unanswered": 0} and got["d"]["unanswered"]


def test_blind_check_accepts_not_stated_for_a_default_and_refuses_a_flag_the_text_contradicts():
    fields = F.read_fields(Guarded)
    pattern = next(p for p in P.enumerate_patterns(fields)
                   if p["code"].state == P.SLOT and p["mode"].value == "slow" and p["loud"].value is False)
    ok = {"code": "given", "mode": "not stated", "loud": "not stated"}
    assert B.verdict(fields, pattern, ok)["ok"]
    assert not B.verdict(fields, pattern, {**ok, "loud": "true"})["ok"]
    assert not B.verdict(fields, pattern, {**ok, "mode": "fast"})["ok"]
    assert B.verdict(fields, pattern, {**ok, "code": "not stated"})["ok"]      # round 11: a given value is the code check's
    assert B.verdict(fields, pattern, {**ok, "code": "A1"})["ok"]




# --- version 2: classifier-decided fields, probing, conditional pools, distractors, styles, regeneration ----------------

from fastworkflow.train.shared_utterances import dataset as D          # noqa: E402
from fastworkflow.train.shared_utterances import probe as PR           # noqa: E402
from fastworkflow.train.shared_utterances import value_proposals as VP  # noqa: E402


class Decided(BaseModel):
    """A command with a flag only a classifier decides, and a required choice."""
    name: str
    kind: Literal["person", "right"] = Field(description="what name is", json_schema_extra={
        "classifier_confirms": {"meanings": {"person": "a human", "right": "a permission"}}})
    leave_out_risk: bool = Field(default=False, description="leave the risk out", json_schema_extra={"classifier_decides": True})
    risk: bool = False


def test_classifier_decided_fields_are_read_and_held_absent():
    fields = {f.name: f for f in F.read_fields(Decided)}
    assert fields["leave_out_risk"].classifier_decides and not fields["risk"].classifier_decides
    assert dict(fields["kind"].meanings) == {"person": "a human", "right": "a permission"}
    assert fields["kind"].null_when_absent and not fields["risk"].null_when_absent
    assert F.null_required_choices(F.read_fields(Decided)) == ["kind"]
    held = P.enumerate_patterns(F.read_fields(Decided))
    assert held and all(p["leave_out_risk"].state == P.ABSENT for p in held)
    # the writer is never told about a held argument, and is told about one a pattern states (built by hand: round 3
    # removed hold_absent, a classifier-decided argument is always held absent by enumerate_patterns)
    prompt = PH.prompt_for("d", "", F.read_fields(Decided), held[0], None)
    assert "leave_out_risk" not in prompt
    stated = P.Pattern(tuple((n, P.Level(P.VALUE, True)) if n == "leave_out_risk" else (n, lv) for n, lv in held[0].levels))
    assert "leave_out_risk" in PH.prompt_for("d", "", F.read_fields(Decided), stated, None)


def test_required_choices_are_never_left_out_when_asked_and_the_product_counts_it():
    fields = F.read_fields(Decided)
    with_null = P.enumerate_patterns(fields)
    without = P.enumerate_patterns(fields, drop_null_required=True)
    assert any(p["kind"].state == P.ABSENT for p in with_null) and not any(p["kind"].state == P.ABSENT for p in without)
    assert len(without) == _product_size(fields, held_absent={"leave_out_risk"}, drop_null_required=True) < \
        _product_size(fields, held_absent={"leave_out_risk"})


class Probed(BaseModel):
    first: str = ""
    second: str = ""
    mode: Literal["a", "b"] = "a"
    loud: bool = False

    from pydantic import model_validator

    @model_validator(mode="after")
    def rules(self, info):
        if self.second and not self.first:
            self.second = ""                          # a second without a first is dropped: always rewritten
        if self.mode == "b" and self.first == "":
            raise ValueError("mode b needs a first")  # refused whatever the wording when first is absent
        text = info.context["command_text"]
        if text and self.loud and "loudly" not in text:
            self.loud = False                         # wording dependent: only a phrasing can say
        return self


def test_probe_prunes_patterns_the_validator_always_refuses_or_rewrites_and_keeps_wording_dependent_ones():
    fields = F.read_fields(Probed)
    pool = V.Pool({"first": [V.PoolValue(v, V.PROPOSED) for v in ("alpha", "beta", "gamma")],
                   "second": [V.PoolValue(v, V.PROPOSED) for v in ("delta", "eps", "zeta")]})
    patterns = P.enumerate_patterns(fields, max_patterns=_product_size(fields))      # the whole product, past the cap
    kept, probes, counts = PR.probe_all(Probed, "probed", fields, patterns, pool, fills=4)
    by_key = {p.key(): probes[p.key()] for p in patterns}
    first_absent_second = next(p for p in patterns if p["first"].state == P.ABSENT and p["second"].state == P.SLOT and p["mode"].state == P.ABSENT)
    # bd fix-0iuo.23: such a pattern is kept for intent (its texts are still requests), marked intent only
    assert by_key[first_absent_second.key()].intent_only and "always rewritten" in by_key[first_absent_second.key()].reason
    mode_b_no_first = next(p for p in patterns if p["first"].state == P.ABSENT and p["second"].state == P.ABSENT and p["mode"].value == "b")
    assert by_key[mode_b_no_first.key()].intent_only and "refused" in by_key[mode_b_no_first.key()].reason
    loud = next(p for p in patterns if p["first"].state == P.SLOT and p["second"].state == P.ABSENT and p["loud"].value is True)
    assert by_key[loud.key()].keep and by_key[loud.key()].text_sensitive == ("loud",)
    assert len(kept) == len(patterns) and any(k.startswith("intent only: always rewritten") for k in counts)
    assert counts["kept, text sensitive"] >= 1                  # round 3: nothing is pruned (prune_intent_only is gone)


def test_probe_keeps_nothing_when_a_pool_is_empty_and_says_which():
    fields = F.read_fields(Probed)
    pattern = next(p for p in P.enumerate_patterns(fields) if p["first"].state == P.SLOT)
    probe = PR.probe_pattern(Probed, "probed", fields, pattern, V.Pool({}), fills=4)
    assert not probe.keep and probe.reason == "empty pool: first"


def test_pool_values_are_validated_by_the_command_itself():
    class Typed(BaseModel):
        name: str
        kind: Literal["code", "title"] = "title"

        from pydantic import model_validator

        @model_validator(mode="after")
        def shape(self, info):
            if info.context["command_text"]:
                self.kind = "code" if self.name.startswith("ctrl_") else "title"
            return self
    fields = F.read_fields(Typed)
    name = next(f for f in fields if f.name == "name")
    values = [V.PoolValue(v, V.PROPOSED) for v in ("ctrl_1", "Access Review", "ctrl_2")]
    kept, refused = PR.valid_values(Typed, "typed", fields, name, values, given={"kind": "code"})
    assert [v.value for v in kept] == ["ctrl_1", "ctrl_2"] and [v for v, _ in refused] == ["Access Review"]


def test_conditional_pool_fills_by_the_choice_value_and_falls_back_when_it_is_absent(tmp_path):
    fields = F.read_fields(Decided)
    pool = V.Pool({"name": [V.PoolValue("Anything", V.PROPOSED)]},
                  {"name": ("kind", {"person": [V.PoolValue("Ada Lovelace", V.PROPOSED)],
                                     "right": [V.PoolValue("db.write", V.PROPOSED)]})})
    patterns = P.enumerate_patterns(fields)
    person = next(p for p in patterns if p["name"].state == P.SLOT and p["kind"].value == "person")
    right = next(p for p in patterns if p["name"].state == P.SLOT and p["kind"].value == "right")
    assert pool.values_for("name", person)[0].value == "Ada Lovelace" and pool.values_for("name", right)[0].value == "db.write"
    assert pool.values_for("name", None)[0].value == "Anything"
    absent = next(p for p in patterns if p["name"].state == P.SLOT and p["kind"].state == P.ABSENT)
    assert pool.values_for("name", absent) == [] and pool.condition_of("name", absent) is None    # no default: no list
    with_default = V.Pool(pool.values, pool.conditional, choice_defaults={"kind": "right"})
    assert [v.value for v in with_default.values_for("name", absent)] == ["db.write"]          # the default's list
    assert with_default.condition_of("name", absent) == "kind=right"
    ph = PH.Phrasing("d:1", "show {name} please", "p", "s")
    rows, _ = FL.fill_phrasing("d", Decided, fields, person, ph, pool, seed=1, distractor_rate=0)
    assert [r.arguments["name"] for r in rows] == ["Ada Lovelace"] and rows[0].conditioned_on == {"name": "kind=person"}
    rows, _ = FL.fill_phrasing("d", Decided, fields, right, ph, pool, seed=1, distractor_rate=0)
    assert rows[0].arguments["name"] == "db.write"
    # a choice value with no list of its own has no values: never the unconditional pool's, under a label they do not fit
    thin = V.Pool({"name": [V.PoolValue("Anything", V.PROPOSED)]}, {"name": ("kind", {"person": [V.PoolValue("Ada", V.PROPOSED)]})})
    assert thin.values_for("name", right) == [] and thin.condition_of("name", right) is None


def test_dependencies_are_validated_in_code_cached_and_may_be_none(tmp_path):
    fields = F.read_fields(Decided)
    good = '{"name": "kind"}'
    assert VP.parse_dependencies(good, fields) == {"name": "kind"}
    assert VP.parse_dependencies('{"name": {"on": "kind", "describes_the_written_value": true}}', fields) == {"name": "kind"}
    assert VP.parse_value_forms('{"name": {"on": "kind", "describes_the_written_value": true}}', fields) == {"name": "kind"}
    assert VP.parse_value_forms('{"name": {"on": "kind", "describes_the_written_value": false}}', fields) == {} and VP.parse_value_forms(good, fields) == {}
    assert VP.parse_dependencies('{"name": "name", "kind": "name", "nope": "kind"}', fields) == {}     # kinds and names checked
    assert VP.parse_dependencies('{"name": null}', fields) == {} and VP.parse_dependencies("sorry", fields) == {}
    asked = []
    cache = tmp_path / "d.json"
    deps, rec = VP.find_dependencies("d", "doc", fields, complete=lambda p: asked.append(p) or good, model="m", cache_path=cache)
    deps2, rec2 = VP.find_dependencies("d", "doc", fields, complete=lambda p: asked.append(p) or good, model="m", cache_path=cache)
    assert deps == deps2 == {"name": "kind"} and rec["asked"] and not rec2["asked"] and len(asked) == 1
    # a command with no choice argument asks nothing
    only_text = F.read_fields(Probed)[:2]
    assert VP.find_dependencies("p", "", only_text, complete=lambda p: 1 / 0, model="m")[0] == {}
    kind = next(f for f in fields if f.name == "kind")
    name = next(f for f in fields if f.name == "name")
    settings = VP.ProposalSettings(count=5)
    prompt = VP.conditional_prompt("d", "doc", name, kind, "right", fields, VP.WorkflowContext(), settings)
    assert "kind = right" in prompt and "a permission" in prompt
    values, rec = VP.suggest_conditional("d", "doc", name, kind, "right", fields, complete=lambda p: '["db.write", "db.write", ""]',
                                         model="m", settings=settings)
    assert values == ["db.write"] and rec["choice_value"] == "right"


def test_distractor_never_names_a_value_that_could_fill_an_absent_argument():
    class Pair(BaseModel):
        unit: str
        person: str = ""
        count: int = 0

    fields = F.read_fields(Pair)
    pattern = next(p for p in P.enumerate_patterns(fields)
                   if p["unit"].state == P.SLOT and p["person"].state == P.ABSENT and p["count"].state == P.ABSENT)
    used = ["Maple361"]
    text_other = FL.SideValue("Payroll", "unit", "text", "x.unit")      # a text, not a person: safe
    same_arg = FL.SideValue("Bob", "person", "text", "x.person")        # a value of the absent argument itself
    number = FL.SideValue("30", "other", "text", "x.other")             # would validly fill the absent int
    duplicate = FL.SideValue("Maple361", "unit", "text", "x.unit")       # already written in the row
    assert FL.safe_side_value(text_other, fields, pattern, used)
    assert not FL.safe_side_value(same_arg, fields, pattern, used)
    assert not FL.safe_side_value(number, fields, pattern, used)
    assert not FL.safe_side_value(duplicate, fields, pattern, used)
    ph = PH.Phrasing("pair:1", "Walk {unit}", "p", "s")
    rows, counts = FL.fill_phrasing("pair", Pair, fields, pattern, ph, V.Pool({"unit": [V.PoolValue("Maple361", V.PROPOSED)]}),
                                    seed=0, distractor_rate=1.0, side_values=[same_arg, number, duplicate],
                                    distractor_phrasings=["(not {v})"])
    assert all(r.kind == "plain" for r in rows) and counts["distractor skipped: no safe value"] >= 1


def test_regeneration_is_one_attempt_told_why_and_its_phrasings_are_marked(tmp_path):
    sig, fields, both, _ = cancel_setup()
    seen = []
    failures = [{"text": "Cancel #W1", "reason": "`reason`: a reader took it to be 'not stated', the pattern needs 'no longer needed'"}]
    cache = PH.JsonCache(tmp_path / "p.json")
    kw = dict(complete=lambda p: seen.append(p) or '["Cancel {order_id}: it is no longer needed"]', model="m", cache=cache,
              count=1)                                   # r11g: the caller's shortfall (one row)
    new, rec = PH.regenerate("c", sig.__doc__, fields, both, CANCEL_SEEDS, failures, **kw)
    assert len(seen) == 1 and "Cancel #W1" in seen[0] and "'not stated'" in seen[0] and "were rejected" in seen[0]
    assert new[0].regenerated and new[0].id.endswith(":sg0") and rec["regenerated"]
    again, rec = PH.regenerate("c", sig.__doc__, fields, both, CANCEL_SEEDS, failures, **kw)
    assert again == new and not rec["asked"] and len(seen) == 1       # cached: not a second attempt
    # the writer may say a pattern contradicts itself; that is counted, never kept
    kept, refused = PH.parse_phrasings('[{"impossible": "the code is required but absent"}, "Cancel {order_id}, no longer needed"]', both, 4)
    assert [t for _, t in kept] == ["Cancel {order_id}, no longer needed"]
    assert refused == [{"text": "", "reason": "impossible", "why": "the code is required but absent"}]


def test_blind_check_compares_slot_values_ignores_references_and_defaults():
    class Walk(BaseModel):
        unit: str
        person: str = ""
        person_2: str = ""
        people: int = 0

    fields = F.read_fields(Walk)                     # round 3: no symmetric families (no exchange of person and person_2)
    pattern = P.Pattern((("unit", P.Level(P.SLOT)), ("person", P.Level(P.SLOT)), ("person_2", P.Level(P.SLOT)),
                         ("people", P.Level(P.ABSENT))))          # round 9: the plan no longer holds every combination
    ok = {"unit": "Maple361", "person": "Ada", "person_2": "Bob", "people": "0"}      # the default echoed for an absent int
    assert B.verdict(fields, pattern, ok)["ok"]
    # round 11: the reader's reading of a GIVEN value is not compared; the code check judges it (written in the text)
    assert B.verdict(fields, pattern, {**ok, "unit": "Ada", "person": "Maple361"})["ok"]
    absent = next(p for p in P.enumerate_patterns(fields) if p["unit"].state == P.SLOT and p["person"].state == P.ABSENT
                  and p["person_2"].state == P.ABSENT and p["people"].state == P.ABSENT)
    only = {"unit": "Maple361", "person": "not stated", "person_2": "not stated", "people": "0"}
    assert B.verdict(fields, absent, only)["ok"]
    leaked = {**only, "person": "Ada"}
    assert not B.verdict(fields, absent, leaked)["ok"]
    # fix-0iuo.23: the reader says whether its words state a value ("this person" does not): no word list decides it
    raw = ('{"1": {"unit": {"words": "Maple361", "value": "Maple361"}, "person": {"words": "this person", "value": null}, '
           '"person_2": null, "people": {"words": "", "value": null}}}')
    parsed = B.parse_answers(raw, 1, fields)
    assert parsed[0] == {"unit": "Maple361", "person": "not stated", "person_2": "not stated", "people": "not stated"}
    # round 7: a bare value in place of the asked object is that value (its words are never compared): structurally safe
    assert B.parse_answers('{"1": {"unit": "Maple361", "person": null, "person_2": null, "people": null}}', 1, fields) \
        == {0: {"unit": "Maple361", "person": "not stated", "person_2": "not stated", "people": "not stated"}}
    assert "the exact words" in B.prompt_for("w", "doc", fields, [B.BlindItem("a", "t", "t", pattern)], confirm=True)
    assert B.item_key("m", "p", "b") != B.item_key("m", "p") == B.item_key("m", "p", "a")


def test_usable_rows_apply_every_training_filter_and_count_each_stage():
    def row(pattern_key, text, rewritten=False, command="d"):
        return {"command": command, "text": text, "pattern_key": pattern_key, "rewritten": rewritten, "style": "seeds",
                "phrasing_id": text, "kind": "plain"}
    ok = "name:slot|kind='person'|leave_out_risk:absent|risk=False"
    rows = [row(ok, "show Ada Lovelace"),
            row(ok, "show Bob", rewritten=True),
            row("name:slot|kind='person'|leave_out_risk=True|risk=False", "show Cy skipping risk"),
            row("name:slot|kind:absent|leave_out_risk:absent|risk=False", "show Di"),
            row(ok, "show Eve"),
            row(ok, "show Frank please and then more")]
    usable, counts = D.usable_for_extraction(rows, unstated_flags={"d": ["leave_out_risk"]}, required_choices={"d": ["kind"]},
                                             test_inputs=["show Eve", "show Frank"])
    assert [r["text"] for r in usable] == ["show Ada Lovelace"]
    assert counts == {"rows": 6, "no_intent_only": 6, "label_usable": 6, "validated": 6, "not_rewritten": 5, "classifier_flags_unstated": 4,
                      "no_null_required_choice": 3, "decontaminated": 1}
    deco = D.Decontaminator(["Show, Frank!"])
    assert deco.contaminated("please show frank now") and deco.contaminated("show frank") and not deco.contaminated("showfrank")
    assert D.Decontaminator(["a b c"]).contaminated("b") and not D.Decontaminator([]).contaminated("anything")


def test_a_reference_is_no_value_but_a_name_after_the_article_is():
    # the reader decides (the value it reads, null for none); no word list of the package does
    field = F.FieldSpec(name="target", kind=F.TEXT, required=True, default=None, has_default=False)
    assert B.read_entry(field, {"words": "the group we discussed", "value": None}) == B.NOT_STATED
    assert B.read_entry(field, {"words": "the Tundra165 group", "value": "Tundra165"}) == "Tundra165"
    assert B.read_entry(field, {"words": "", "value": ""}) == B.NOT_STATED and B.read_entry(field, None) == B.NOT_STATED


def test_proposed_values_that_start_with_an_article_are_values():
    # bd fix-0iuo.23: the English leading-article filter is deleted ("The Hobbit" is a title)
    field = F.read_fields(Decided)[0]
    pool = V.build_pool([field], constraint_values=12, proposed={"name": ["the thistle259 3", "Thistle259 3", "a login", "Ada"]})
    assert [v.value for v in pool.values["name"]] == ["the thistle259 3", "Thistle259 3", "a login", "Ada"]


def test_a_choice_that_describes_the_written_value_is_never_stated_while_the_value_is_absent():
    fields = F.read_fields(Decided)
    pool = V.Pool({"name": [V.PoolValue("Ada", V.PROPOSED)]})
    patterns = P.enumerate_patterns(fields, drop_null_required=True)
    stated_without = next(p for p in patterns if p["name"].state == P.ABSENT and p["kind"].state == P.VALUE)
    assert PR.probe_pattern(Decided, "d", fields, stated_without, pool, fills=4).keep      # a kind can be stated without a name
    probe = PR.probe_pattern(Decided, "d", fields, stated_without, pool, fills=4, value_forms={"name": "kind"})
    assert probe.intent_only and probe.reason == "kind describes the written value, but name is absent"
    fine = next(p for p in patterns if p["name"].state == P.SLOT and p["kind"].state == P.VALUE)
    assert PR.probe_pattern(Decided, "d", fields, fine, pool, fills=4, value_forms={"name": "kind"}).keep
    deps, rec = VP.find_dependencies("d", "doc", fields, model="m", complete=lambda p: json.dumps(
        {"name": {"on": "kind", "describes_the_written_value": True}}))
    assert deps == {"name": "kind"} and rec["value_forms"] == {"name": "kind"}


def test_cached_phrasings_are_checked_again_with_the_rules_of_today(tmp_path):
    sig, fields, both, _ = cancel_setup()
    cache = PH.JsonCache(tmp_path / "p.json")
    # round 6: "absent" is no state word of the writer's prompt any more (absent arguments are not shown), so the second
    # answer is refused by a rule that still applies to this prompt: the instruction label it copies
    old = '["Cancel {order_id}, no longer needed", "{order_id} - IN THIS REQUEST: no longer needed"]'
    kw = dict(model="m", cache=cache)
    PH.phrase("c", sig.__doc__, fields, both, CANCEL_SEEDS, complete=lambda p: old, **kw)
    # the same answer, cached before a rule existed: simulate by writing it straight into the cache
    key = next(iter(cache.data))
    cache.data[key]["phrasings"].append({"id": "c:x:s9", "text": "Drop {order_id}; reason: not stated", "persona": "", "style": "",
                                         "variant": "seeds", "regenerated": False})
    again, record = PH.phrase("c", sig.__doc__, fields, both, CANCEL_SEEDS, complete=lambda p: 1 / 0, **kw)
    assert [p.text for p in again] == ["Cancel {order_id}, no longer needed"] and not record["asked"]
    assert any(r["text"] == "Drop {order_id}; reason: not stated" and r["reason"] == "scaffolding:argument_label"
               for r in record["refused"])


def test_a_text_argument_that_lists_its_values_is_filled_from_them_and_a_refusal_in_words_names_its_field():
    # bd fix-0iuo.23: the English "One of:" description reader is deleted; a description is prose (as the framework reads
    # it), and the values come from a declaration or a proposal
    assert not hasattr(F, "described_values")

    class Listing(BaseModel):
        entity_type: str = Field(description="The family to list. One of: account, group")
        start: Optional[int] = None

        from pydantic import model_validator

        @model_validator(mode="after")
        def one_of(self, info):
            import fastworkflow
            if self.entity_type not in ("account", "group"):
                raise fastworkflow.Refused("entity_type must be one of: account, group")
            if info.context["command_text"] and self.entity_type not in info.context["command_text"]:
                raise fastworkflow.Refused(f"entity_type {self.entity_type!r} does not appear in the command")
            return self

    fields = F.read_fields(Listing)
    assert V.build_pool(fields, constraint_values=12).values["entity_type"] == []
    pool = V.build_pool(fields, constraint_values=12, proposed={"entity_type": ["account", "group"]})
    assert [v.value for v in pool.values["entity_type"]] == ["account", "group"] and pool.values["entity_type"][0].tier == V.PROPOSED
    patterns = P.enumerate_patterns(fields)
    absent = next(p for p in patterns if p["entity_type"].state == P.ABSENT and p["start"].state == P.ABSENT)
    # the refusal names no field in its data, only in its words: an absent required argument's refusal is not held against the row
    assert PR.probe_pattern(Listing, "l", fields, absent, pool, fills=4).keep
    slot = next(p for p in patterns if p["entity_type"].state == P.SLOT and p["start"].state == P.ABSENT)
    probe = PR.probe_pattern(Listing, "l", fields, slot, pool, fills=4)
    assert probe.keep      # refused only with an empty text (the value must appear in the request): text sensitive, not pruned


def test_an_absent_required_argument_cannot_hide_a_refusal_of_a_stated_one():
    class First(BaseModel):
        resource_id: str
        resource_type: str

        from pydantic import model_validator

        @model_validator(mode="after")
        def checks(self):
            import fastworkflow
            if self.resource_id == "NOT_FOUND":
                raise fastworkflow.Refused("resource_id is needed", field="resource_id")   # raised first
            if self.resource_type not in ("group", "application"):
                raise fastworkflow.Refused("resource_type must be one of: group, application", field="resource_type")
            return self

    fields = F.read_fields(First)
    gold = {"resource_id": "NOT_FOUND", "resource_type": "repo_2024"}
    # without a stand-in the refusal of resource_id (absent, named in the refusal's data) is all that is seen
    assert FL.check_row(First, "f", "access to repo_2024", gold, {"resource_id"})[0] == "ok_absent_ignored"
    # with one, the stated value is validated too
    assert FL.check_row(First, "f", "access to repo_2024", gold, {"resource_id"}, {"resource_id": "r-1"})[0] == "dropped"
    good = {"resource_id": "NOT_FOUND", "resource_type": "group"}
    assert FL.check_row(First, "f", "access to group", good, {"resource_id"}, {"resource_id": "r-1"})[0] == "ok_absent_ignored"
    assert PR.stand_ins_for(fields, V.Pool({"resource_id": [V.PoolValue("r-9", V.DECLARED)]})) == {"resource_id": "r-9"}
    values = [V.PoolValue("group", V.PROPOSED), V.PoolValue("repo_2024", V.PROPOSED)]
    kept, refused = PR.valid_values(First, "f", fields, fields[1], values, stand_ins={"resource_id": "r-1"})
    assert [v.value for v in kept] == ["group"] and [v for v, _ in refused] == ["repo_2024"]


# ---- bd fix-0iuo.12 part A (data-loss defects) and fix-0iuo.13 (declared examples in the prompts) -----------------------

from fastworkflow.train.shared_utterances import jsonfiles as J   # noqa: E402


class Nested(BaseModel):
    x: int = 0


class Unsupported(BaseModel):
    """A command with arguments no value can be written for."""
    name: str = ""
    tags: list[str] = Field(default_factory=list)
    extra: Optional[dict] = None
    inner: Optional[Nested] = None
    either: Optional[int | str] = None


def test_unsupported_arguments_are_held_absent_and_named():
    fields = F.read_fields(Unsupported)
    by = {f.name: f for f in fields}
    assert {n for n, f in by.items() if f.kind == F.OTHER} == {"tags", "extra", "inner", "either"}
    assert "list" in by["tags"].unsupported_reason and "nested model" in by["inner"].unsupported_reason
    assert "union" in by["either"].unsupported_reason and "mapping" in by["extra"].unsupported_reason
    assert by["name"].unsupported_reason is None
    assert P.levels_of(by["tags"]) == [P.Level(P.ABSENT)]
    report: dict = {}
    patterns = P.enumerate_patterns(fields, report=report)
    assert set(report["held_absent"]) == {"tags", "extra", "inner", "either"}
    assert patterns and all(p[n].state == P.ABSENT for p in patterns for n in report["held_absent"])
    assert set(V.build_pool(fields, constraint_values=12).values) == {"name"}          # no pool for an argument that is never stated


def test_a_required_unsupported_argument_makes_the_command_ungeneratable():
    # bd fix-0iuo.23: its patterns are still made (intent rows); the plan says they are unusable for extraction
    class Needs(BaseModel):
        name: str
        items: list[str]

    fields = F.read_fields(Needs)
    report: dict = {}
    patterns = P.enumerate_patterns(fields, report=report)
    assert list(report["held_absent"]) == ["items"] and patterns
    assert all(p["items"].state == P.ABSENT for p in patterns)


def test_float_bounds_stay_exclusive_and_ints_keep_their_rule():
    class Num(BaseModel):
        share: float = Field(gt=0, lt=1)
        tiny: float = Field(gt=0, lt=0.001)
        closed: float = Field(ge=0, le=1)
        count: int = Field(gt=0, lt=10)

    by = {f.name: f for f in F.read_fields(Num)}
    assert (by["share"].low, by["share"].high, by["share"].low_exclusive, by["share"].high_exclusive) == (0, 1, True, True)
    assert (by["count"].low, by["count"].high, by["count"].low_exclusive) == (1, 9, False)     # as before: gt+1, lt-1
    assert not by["closed"].low_exclusive and by["share"].bounds_problem is None
    pool = V.build_pool(list(by.values()), constraint_values=12)
    for name in ("share", "tiny"):
        values = [v.value for v in pool.values[name]]
        assert values and all(by[name].low < v < by[name].high for v in values), name
    assert {0.0, 1.0} <= {v.value for v in pool.values["closed"]}        # inclusive ends are still values
    assert all(1 <= v.value <= 9 for v in pool.values["count"]) and pool.problems == {}


def test_bounds_that_leave_no_value_are_reported_not_an_empty_pool_or_a_crash():
    class Empty(BaseModel):
        n: int = Field(default=5, gt=0, lt=1)
        x: float = Field(gt=1, lt=1)

    fields = F.read_fields(Empty)
    by = {f.name: f for f in fields}
    assert "leave no value" in by["n"].bounds_problem and "leave no value" in by["x"].bounds_problem
    pool = V.build_pool(fields, constraint_values=12)                  # an int range of nothing used to raise in random.randint
    assert set(pool.problems) == {"n", "x"} and pool.values["n"] == [] and "problems" not in pool.to_json()
    report: dict = {}
    P.enumerate_patterns(fields, report=report)
    assert "x" in report["held_absent"]                         # a required argument no value can be written for


def test_a_phrasing_whose_braces_do_not_fit_is_refused_and_counted_not_raised():
    sig, fields, both, absent = cancel_setup()
    pool = pool_of("#W1", "#W2")
    for text, reason in (("Cancel {order_id} for {x}", "unknown_slot"), ("Cancel {order_id} {", "braces_left_over"),
                         ("Cancel my order", "missing_slot"), ("Cancel {order_id} and {reason}", "slot_for_absent_argument")):
        pattern = both if "reason}" not in text else next(p for p in P.enumerate_patterns(fields)
                                                            if p["order_id"].state == P.SLOT and p["reason"].state == P.ABSENT)
        rows, counts = FL.fill_phrasing("c", sig.Input, fields, pattern, PH.Phrasing("c:b", text, "p", "s"), pool, seed=0)
        assert rows == [] and counts == {f"refused phrasing: {reason}": 1}, text
    with pytest.raises(FL.UnfillablePhrasing, match="x"):
        FL.render("Cancel {order_id} for {x}", {"order_id": "#W1"})
    assert PH.slot_problem("Cancel {order_id}", ["order_id"], []) is None


def test_unreadable_proposals_are_not_cached_and_empty_ones_are_marked(tmp_path):
    fields = F.read_fields(Wide)
    name = fields[0]
    cache = tmp_path / "proposals.json"
    asked = []

    settings = VP.ProposalSettings(count=2)

    def run(answer):
        return VP.suggest_records("w", "doc", [name], fields, complete=lambda p: asked.append(p) or answer, model="m",
                                  settings=settings, cache_path=cache)

    values, rec = run("sorry, I cannot")
    assert values == [] and rec["unreadable"] and rec["asked"] and not cache.exists()
    values, rec = run('Here: [{"name": "Ada Lovelace"}, {"name": "Bob"}] -- note [1] they are names')    # text after the array is ignored
    assert values == [{"name": "Ada Lovelace"}, {"name": "Bob"}] and rec["asked"] and len(asked) == 2
    values, rec = run("[]")
    assert values == [{"name": "Ada Lovelace"}, {"name": "Bob"}] and not rec["asked"] and len(asked) == 2     # now cached
    # the dependency and conditional answers follow the same rule
    dec = F.read_fields(Decided)
    deps, rec = VP.find_dependencies("d", "doc", dec, complete=lambda p: "no idea", model="m", cache_path=tmp_path / "d.json")
    assert deps == {} and rec["unreadable"] and not (tmp_path / "d.json").exists()
    kind = next(f for f in dec if f.name == "kind")
    vals, rec = VP.suggest_conditional("d", "doc", dec[0], kind, "right", dec, complete=lambda p: "nope", model="m",
                                       settings=settings, cache_path=tmp_path / "c.json")
    assert vals == [] and rec["unreadable"] and not (tmp_path / "c.json").exists()
    vals, rec = VP.suggest_conditional("d", "doc", dec[0], kind, "right", dec, complete=lambda p: "[]", model="m",
                                       settings=settings, cache_path=tmp_path / "c.json")
    assert rec["empty_answer"] and (tmp_path / "c.json").exists()          # an empty answer is cached and marked


def test_cache_writes_keep_other_writers_records_and_a_corrupted_file_names_itself(tmp_path):
    fields = F.read_fields(Wide)
    cache = tmp_path / "proposals.json"
    settings = VP.ProposalSettings(count=1)
    VP.suggest_records("w", "doc", [fields[0]], fields, complete=lambda p: '[{"name": "Ada"}]', model="m", settings=settings,
                       cache_path=cache)
    data = json.loads(cache.read_text())
    data["written-by-another-worker"] = {"values": ["x"]}
    cache.write_text(json.dumps(data))
    VP.suggest_records("w", "doc", [fields[2]], fields, complete=lambda p: '[{"other": "Bob"}]', model="m", settings=settings,
                       cache_path=cache)
    assert "written-by-another-worker" in json.loads(cache.read_text()) and len(json.loads(cache.read_text())) == 3
    assert [p.name for p in tmp_path.iterdir()] == ["proposals.json"]          # no temp file left behind
    cache.write_text('{"half": ')
    with pytest.raises(J.CacheFileError, match="proposals.json"):
        VP.suggest_records("w", "doc", [fields[0]], fields, complete=lambda p: '[{"name": "Ada"}]', model="m",
                           settings=settings, cache_path=cache)
    with pytest.raises(J.CacheFileError, match="proposals.json"):
        PH.JsonCache(cache)


def test_answers_are_read_from_the_first_complete_array():
    assert J.first_json('["a", "b"]\n\nNote: values like [x] are skipped', list) == ["a", "b"]
    assert J.first_json('[not json] then ["c"]', list) == ["c"] and J.first_json("[]", list) == []
    _, fields, both, _ = cancel_setup()
    kept, refused = PH.parse_phrasings('Here [2 of them]: ["Cancel {order_id}, no longer needed"] (and [more] later)', both, 4)
    assert [t for _, t in kept] == ["Cancel {order_id}, no longer needed"] and refused == []
    assert J.first_json('x {"a": 1} y {"b": 2}', dict) == {"a": 1}




# ---- fix-0iuo.13: declared examples. Digests of the prompts as they were BEFORE the change, for inputs that do not use
# the new information (a field without examples; an example field the pattern leaves absent): they must not move.

class Plain(BaseModel):
    """Look up a record by its name."""
    name: str = Field(description="the record's name as written")
    code: str = Field(default="", description="a short code", pattern=r"^[A-Z]{2}\d{3}$")
    kind: Literal["person", "group"] = Field(default="person", description="what the record is",
                                              json_schema_extra={"classifier_confirms": {"meanings": {"person": "a human", "group": "a set"}}})
    count: int = Field(default=10, ge=1, le=50, description="how many to show")
    loud: bool = Field(default=False, description="say it loudly")
    title: str = Field(default="", description="a title", examples=["A Very Long Title Of A Report", "Short"])


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _plain_setup():
    fields = F.read_fields(Plain)
    by = {f.name: f for f in fields}
    pats = P.enumerate_patterns(fields, seed=1, max_patterns=_product_size(fields))    # the whole product, past the cap
    slot_all = next(p for p in pats if p["name"].state == P.SLOT and p["code"].state == P.SLOT and p["count"].state == P.SLOT
                    and p["title"].state == P.ABSENT)
    return fields, by, pats, slot_all


def test_prompts_without_examples_are_byte_identical_to_before():
    fields, by, _, slot_all = _plain_setup()
    assert slot_all.key() == "name:slot|code:slot|kind:absent|count:slot|loud:absent|title:absent"
    # round 3: the proposer's prompts are value_proposals.records_prompt / conditional_prompt, their text in
    # instructions.ENGLISH (the digests of the removed prompt_for are gone)
    # the title field declares examples, but this pattern leaves it absent: nothing of them is shown (fix-0iuo.23: the
    # writer's prompts were rewritten, so their digests of before are gone)
    no_examples = [dataclasses_replace(f, examples=()) for f in fields]
    for kw in (dict(), dict(dependencies={"name": "kind"}, avoid=[{"text": "show x", "reason": "bad"}])):
        assert PH.prompt_for("look_up", Plain.__doc__, fields, slot_all, PH.Example("find it"), **kw) == \
            PH.prompt_for("look_up", Plain.__doc__, no_examples, slot_all, PH.Example("find it"), **kw)


def test_the_proposer_sees_the_declared_examples_and_their_shape():
    fields, by, _, _ = _plain_setup()
    title = by["title"]
    ctx = VP.WorkflowContext()

    def records(f, doc="", **kw):
        return VP.records_prompt("look_up", doc, [f], fields, ctx, VP.ProposalSettings(count=5, **kw))

    prompt = records(title, Plain.__doc__)
    assert '"A Very Long Title Of A Report"' in prompt and "evidence of SHAPE only" in prompt
    assert "Values not to repeat (already declared)" in prompt
    assert "one word and several words" not in prompt          # would contradict examples of one shape
    many = dataclasses_replace(title, examples=tuple(f"Title number {i}" for i in range(9)))
    shown = records(many).split("Values not to repeat")[0]
    assert "Title number 8" in shown                                         # round 3: every example by default
    assert "Title number 1" in records(many, examples_shown=2).split("Values not to repeat")[0] and \
        "Title number 2" not in records(many, examples_shown=2).split("Values not to repeat")[0]


def test_the_writer_sees_one_example_per_slot_and_may_not_copy_it():
    fields, by, pats, slot_all = _plain_setup()
    title_slot = next(p for p in pats if p["title"].state == P.SLOT)
    prompt = PH.prompt_for("look_up", Plain.__doc__, fields, title_slot, None)
    assert prompt.count("A Very Long Title Of A Report") == 1 and '"Short"' not in prompt      # ONE example: the longest
    assert "the request writes the slot `{title}`, never this value" in prompt
    shown = tuple(PH.shown_examples(fields, title_slot).values())
    slots = [n for n, lv in title_slot.levels if lv.state == P.SLOT]
    absent = [n for n, lv in title_slot.levels if lv.state == P.ABSENT]
    text = "show " + " ".join("{" + s + "}" for s in slots)
    assert PH.text_problem(text, slots, absent, shown=shown) is None
    assert PH.text_problem(text + " like A Very Long Title Of A Report", slots, absent, shown=shown) == \
        "example_value_copied"
    assert PH.text_problem(text.replace("{title}", "A Very Long Title Of A Report"), slots, absent, shown=shown) == "missing_slot"
    # the phrasing cache key moves only where an example is shown
    cfp = PH.command_fingerprint("look_up", "", fields, [])
    plain_key = PH.fingerprint("m", cfp, slot_all.key(), PH.prompt_for("look_up", "", fields, slot_all, None))
    assert plain_key == PH.fingerprint("m", cfp, slot_all.key(), PH.prompt_for("look_up", "", fields, slot_all, None))
    other = [dataclasses_replace(f, examples=("Another Example Title",)) if f.name == "title" else f for f in fields]
    assert PH.prompt_for("look_up", "", other, title_slot, None) != PH.prompt_for("look_up", "", fields, title_slot, None)
    assert PH.prompt_for("look_up", "", other, slot_all, None) == PH.prompt_for("look_up", "", fields, slot_all, None)


def test_harvested_values_never_reach_a_prompt():
    fields, by, pats, _ = _plain_setup()
    pool = V.build_pool(fields, constraint_values=12, harvested={"title": ["Recorded Private Value"], "name": ["Recorded Person"]})
    assert any(v.tier == V.HARVESTED for v in pool.values["title"])
    title_slot = next(p for p in pats if p["title"].state == P.SLOT and p["name"].state == P.SLOT)
    for prompt in (VP.records_prompt("look_up", "", [by["title"]], fields, VP.WorkflowContext(), VP.ProposalSettings(count=5)),
                   PH.prompt_for("look_up", "", fields, title_slot, None)):
        assert "Recorded" not in prompt


def dataclasses_replace(obj, **kw):
    import dataclasses
    return dataclasses.replace(obj, **kw)


# ---- fix-0iuo.17 / fix-0iuo.12: what the generator reads from a workflow instead of a built-in list ----------------


#: Words and phrases of one application domain that no package default may carry (the check of item 1, 2, 6), kept only
#: as salted digests (bd fix-0iuo.24 G27: the public repository never writes them; the guard never skips).
_DOMAIN_SALT = "fastworkflow.shared_utterances/vocabulary-guard/v1:"
_DOMAIN_DIGESTS = frozenset({
    "0ee91a2737f7ead1", "43b0a612b1f64878", "529e26dcae085330", "61074a43ffaa76bd", "64277123049689c7",
    "66f4869e1ec554bc", "6fc48709bfa7cb4d", "9628977c41056796", "b8bdfea31012308e", "c7399acc0b9d2778",
    "ca0e1778fd79e40a", "e7fece7867591fa0", "eb585d5f244169a3", "fc1be34289dc9093", "feb91a1863b623f3"})


def _domain_phrases(text) -> int:
    """How many 1- to 3-word runs of *text* (NFKC, case folded) have a digest in ``_DOMAIN_DIGESTS`` (a count only)."""
    import hashlib, re, unicodedata   # noqa: E401, PLC0415
    words = re.findall(r"\w+(?:'\w+)?", unicodedata.normalize("NFKC", str(text)).casefold())
    return sum(hashlib.sha256((_DOMAIN_SALT + " ".join(words[i:i + n])).encode()).hexdigest()[:16] in _DOMAIN_DIGESTS
               for n in (1, 2, 3) for i in range(len(words) - n + 1))


def test_the_writer_prompt_has_no_voice_and_no_domain_phrase():
    # round 11: no persona reaches the writer (personas are style variations of passed rows, ``variations``)
    fields, _, _, slot_all = _plain_setup()
    prompt = PH.prompt_for("look_up", Plain.__doc__, fields, slot_all, PH.Example("find it"), count=8)
    assert "voice:" not in prompt and not _domain_phrases(prompt)










class Ticketing(BaseModel):
    """Zephyr590 a ticket."""
    ticket: str = Field(description="the ticket's title",
                        json_schema_extra={"record_named_in_command_text": {"ignore": ["ticket", "issue"]}})
    assignee_name: str = Field(default="", description="who takes it", json_schema_extra={"copied_from_command_text": True})
    queue: Literal["billing", "on_call"] = Field(default="billing", description="the queue",
                                                 json_schema_extra={"classifier_confirms": {"meanings": {
                                                     "billing": "money questions", "on_call": "the night rota"}}})
    priority: int = Field(default=3, ge=0, le=30, description="how urgent",
                          json_schema_extra={"copied_from_command_text": True})
    retries: int = Field(default=1, ge=0, le=30, description="how often to retry")


def test_the_copy_marks_and_their_ignore_words_are_read():
    by = {f.name: f for f in F.read_fields(Ticketing)}
    assert (by["ticket"].mark, by["ticket"].ignore) == ("record", ("ticket", "issue"))
    assert (by["assignee_name"].mark, by["assignee_name"].ignore) == ("copied", ())
    assert (by["priority"].mark, by["retries"].mark, by["queue"].ignore) == ("copied", None, ())
    # the marks never enter the command fingerprint: a cache key of a workflow that declares them does not move
    plain = [dataclasses_replace(f, mark=None, ignore=()) for f in by.values()]
    assert PH.command_fingerprint("c", "", list(by.values()), []) == PH.command_fingerprint("c", "", plain, [])


def test_ignore_words_are_stripped_as_the_runtime_strips_them():
    # expected values: fastworkflow.planning.planning_commands.strip_words of the main framework, on these inputs
    cases = [("the Maple361 group", ["the", "group"], "Maple361"), ("Maple361 group", ["group"], "Maple361"),
             ("group", ["group"], "group"), ("the group", ["the", "group"], "group"), ("Ann's group", ["group"], "Ann"),
             ("Group of Ann", ["group"], "of Ann"), ("the Maple361 Group team", ["group", "team", "the"], "Maple361"),
             ("Maple361", ["group"], "Maple361"), ("groups of things", ["group"], "groups of things")]
    for text, words, want in cases:
        assert F.strip_ignore_words(text, words) == want, text
    try:
        from fastworkflow.planning.planning_commands import strip_words     # the framework's own, where this checkout has it
    except ImportError:
        strip_words = None
    if strip_words is not None:
        assert all(strip_words(t, w) == F.strip_ignore_words(t, w) for t, w, _ in cases)
    assert F.ignore_words_only("the group", ["the", "group"]) and F.ignore_words_only("Group", ["group"])
    assert not F.ignore_words_only("Maple361 group", ["group"]) and not F.ignore_words_only("x", [])


def _ticket_rows(fields, pool, **kw):
    pats = P.enumerate_patterns(fields, max_patterns=_product_size(fields))      # the whole product, past the cap
    pat = next(p for p in pats if p["ticket"].state == P.SLOT and p["priority"].state == P.SLOT
               and p["assignee_name"].state == P.ABSENT and p["retries"].state == P.SLOT)
    ph = PH.Phrasing("t:1", "move {ticket} at priority {priority}, retry {retries} times", "", "s")
    return FL.fill_phrasing("zephyr590", Ticketing, fields, pat, ph, pool, validate_rows=False, distractor_rate=0, **kw)


def test_a_filled_value_with_an_ignore_word_is_labelled_as_the_runtime_stores_it():
    fields = F.read_fields(Ticketing)
    pool = V.Pool({"ticket": [V.PoolValue("Printer down issue", V.PROPOSED)], "priority": [V.PoolValue(2, V.CONSTRAINT)],
                   "retries": [V.PoolValue(4, V.CONSTRAINT)]})
    rows, counts = _ticket_rows(fields, pool, fills=1)
    assert rows[0].text == "move Printer down issue at priority 2, retry 4 times"     # the request writes it as filled
    assert rows[0].arguments["ticket"] == "Printer down"                            # the label is what the runtime keeps
    assert counts["ignore words stripped from a label"] == 1
    only = V.Pool({**pool.values, "ticket": [V.PoolValue("issue", V.PROPOSED)]})
    rows, counts = _ticket_rows(fields, only, fills=1)
    # bd fix-0iuo.23: the row stays for intent; its label (no value at all) makes it unusable for extraction
    assert rows[0].extraction_unusable == ["value is only ignore words: ticket"]
    assert counts["value is only ignore words (intent only): ticket"] == 1
    # without ignore words nothing moves
    bare = [dataclasses_replace(f, ignore=()) for f in fields]
    rows, counts = _ticket_rows(bare, pool, fills=1)
    assert rows[0].arguments["ticket"] == "Printer down issue" and "ignore words stripped from a label" not in counts


def test_the_neutral_reference_words_carry_no_domain_and_a_workflow_passes_its_own():
    # fix-0iuo.23: no reference word list at all; the reader's "value" decides, read structurally
    assert not hasattr(B, "REFERENCE_WORDS") and not hasattr(B, "REFERENCE_EXAMPLE")
    fields = [F.FieldSpec(name="ticket", kind=F.TEXT, required=False, default="", has_default=True)]
    pat = P.Pattern((("ticket", P.Level(P.ABSENT)),))
    ref = B.parse_answers('{"1": {"ticket": {"words": "that ticket", "value": null}}}', 1, fields)[0]
    assert B.verdict(fields, pat, ref, {})["ok"]
    named = B.parse_answers('{"1": {"ticket": {"words": "the printer ticket", "value": "the printer ticket"}}}', 1, fields)[0]
    assert not B.verdict(fields, pat, named, {})["ok"]


def test_blind_prompts_name_a_neutral_reference_and_the_old_one_is_reproducible():
    fields, _, pats, slot_all = _plain_setup()
    items = [B.BlindItem("1", "show {name}", "show Ada", slot_all), B.BlindItem("2", "find it", "find it", pats[0])]
    for confirm in (False, True):
        prompt = B.prompt_for("look_up", Plain.__doc__, fields, items, confirm=confirm)
        assert "that control" not in prompt and "that record" not in prompt and '"value"' in prompt
    assert PH.command_fingerprint("look_up", Plain.__doc__, fields, ["x"]) == "d6d66b5a7663a9f2"


def test_the_dependency_prompt_example_is_neutral():
    fields, *_ = _plain_setup()
    prompt = VP.dependency_prompt("look_up", Plain.__doc__, fields, VP.WorkflowContext())
    # bd fix-0iuo.23: the default names no domain at all; a caller's own words (from its workflow) add the illustration
    assert not any(w in prompt for w in ("login", "a right", "a person", "a product", "a place"))


# ---- fix-0iuo.19 after set v3: A (examples as a shape guide in the per-choice prompt), B (which fields are asked for
# proposals), D (a style name copied into a request). Digests below were captured BEFORE A was made.

from fastworkflow.train.shared_utterances import phrasings as PH19       # noqa: E402
from fastworkflow.train.shared_utterances import value_proposals as VP19  # noqa: E402


def test_the_per_choice_prompt_shows_examples_as_shape_only_and_says_when_their_lengths_vary():
    fields, by, _, _ = _plain_setup()
    title = by["title"]          # examples of 7 words and 1 word
    # bd fix-0iuo.23: the length rule (one application's measurement) is deleted: the examples are always shown as a guide to
    # shape only, and the values are asked in the length and form of the kind asked for, whatever the examples' lengths
    ctx, settings = VP19.WorkflowContext(), VP19.ProposalSettings(count=5)
    mixed = VP19.conditional_prompt("look_up", "", title, by["kind"], "group", fields, ctx, settings)
    assert '"A Very Long Title Of A Report"' in mixed and '"Short"' in mixed
    assert "may be of a different kind than the one asked for here" in mixed and "do not reuse these" in mixed
    assert "fits that kind" in mixed and "vary widely" not in mixed
    assert "similar length" not in mixed and "one word and several words" not in mixed
    same = dataclasses_replace(title, examples=("Opal580 Access Review Report", "Annual Vendor Risk Summary", "Payroll Audit Notes"))
    even = VP19.conditional_prompt("look_up", "", same, by["kind"], "group", fields, ctx, settings)
    assert "fits that kind" in even and "similar length" not in even
    assert not hasattr(VP19, "lengths_vary_widely") and not hasattr(VP19, "HETEROGENEOUS_LENGTH_RATIO")
    many = dataclasses_replace(title, examples=tuple(f"Title number {i}" for i in range(9)))
    shown = VP19.conditional_prompt("look_up", "", many, by["kind"], "group", fields, ctx,
                                    VP19.ProposalSettings(count=5, examples_shown=5)).split("Values not to repeat")[0]
    assert "Title number 4" in shown and "Title number 5" not in shown        # at most examples_shown
    every = VP19.conditional_prompt("look_up", "", many, by["kind"], "group", fields, ctx, settings)
    assert "Title number 8" in every.split("Values not to repeat")[0]         # round 3: every example by default


def test_a_cached_per_choice_answer_is_not_asked_again(tmp_path):
    fields, by, _, _ = _plain_setup()
    calls = []

    def complete(prompt):
        calls.append(prompt)
        return '["Alpha Team Board", "Beta Steering Group"]'
    path = tmp_path / "cond.json"
    ask = lambda f: VP19.suggest_conditional("look_up", "", f, by["kind"], "group", fields, complete=complete,  # noqa: E731
                                             model="m", settings=VP19.ProposalSettings(count=5), cache_path=path)
    first, rec = ask(by["title"])
    again, rec2 = ask(by["title"])
    assert first == again and rec["asked"] and not rec2["asked"] and len(calls) == 1
    ask(dataclasses_replace(by["title"], examples=("Another Example",)))
    assert len(calls) == 2
    ask(by["title"])                 # the first prompt again: cached
    assert len(calls) == 2
    # harvested values are never in it: the function takes the field, never a pool
    assert "Recorded" not in calls[0]


def test_proposals_are_asked_for_a_field_whose_pool_is_only_its_declared_examples():
    class Five(BaseModel):
        title: str = Field(description="a title", examples=["Alpha Beta Gamma", "Delta Epsilon", "Zeta Eta Theta",
                                                              "Iota Kappa", "Lambda Mu Nu"])
        name: str = Field(description="a name")
        code: str = Field(default="", description="a code", pattern=r"^[A-Z]{2}\d{3}$")
    fields = F.read_fields(Five)
    pool = V.build_pool(fields, constraint_values=12)
    assert "title" not in pool.thin()                          # five values: not thin
    # bd fix-0iuo.23: the code field's pattern is no source of values any more, so it is asked for proposals too
    assert pool.needs_proposals(fields) == {"title": 0, "name": 0, "code": 0}
    # a field without declared examples is asked exactly as before (the old rule), whatever its tiers
    for f in fields:
        if not f.examples:
            assert (f.name in pool.needs_proposals(fields)) == (f.name in pool.thin())
    # harvested values count: a field with many recorded values needs no proposals
    many = V.build_pool(fields, constraint_values=12, harvested={"title": [f"Recorded Title {i}" for i in range(30)], "name": ["A", "B"]})
    assert "title" not in many.needs_proposals(fields)
    # the rule has no threshold (round 3): any harvested value counts, ask only when nothing but the author's own
    # examples is there
    assert "name" not in many.needs_proposals(fields)
    none = V.build_pool(fields, constraint_values=12, harvested={"title": []})
    assert none.needs_proposals(fields)["title"] == 0
    one = V.build_pool(fields, constraint_values=12, harvested={"title": ["Recorded Title 0"]})
    assert "title" not in one.needs_proposals(fields)
    # proposed values count too: once answered, the field is not asked again
    answered = V.build_pool(fields, constraint_values=12, proposed={"title": [f"Proposed Title {i}" for i in range(6)]})
    assert "title" not in answered.needs_proposals(fields)


def test_proposals_for_a_field_with_no_examples_are_asked_as_before_on_real_commands():
    for command in ("cancel_pending_order", "modify_pending_order_address", "exchange_delivered_order_items",
                    "modify_user_address", "find_user_id_by_email"):
        fields = F.read_fields(signature(command).Input)
        pool = V.build_pool(fields, constraint_values=12)
        plain = [f.name for f in fields if f.is_slot and not f.examples]
        assert {n: c for n, c in pool.needs_proposals(fields).items() if n in plain} == \
            {n: c for n, c in pool.thin().items() if n in plain}


# ---- fix-0iuo.16: two training-only author declarations, `words` (how users say a choice value) and `examples_by` (example
# values of a dependent argument per choice value). Digests marked "pre-change" were computed with the prompt builders as
# they were before this change (copied verbatim into a scratch module, which also reproduced every earlier digest above).


class Kinds(BaseModel):
    """Show a record by its name."""
    name: str = Field(description="the record's name as the request writes it", examples=["North Region Planning Board"],
                      json_schema_extra={"examples_by": {"kind": {"person": ["Maria Meadow527", "Tom Reyes"],
                                                                   "group": ["Payroll Meadow177 COMET321"]}}})
    kind: Literal["person", "group", "login"] = Field(description="what the record is", json_schema_extra={
        "classifier_confirms": {"meanings": {"person": "a human", "group": "a set of members", "login": "a sign-in"},
                                "words": {"person": ["employee", "cedar628 member"], "group": ["team", "role"]}}})
    note: str = Field(default="", description="a short note")


def _kinds():
    fields = F.read_fields(Kinds)
    return fields, {f.name: f for f in fields}, [dataclasses_replace(f, words=(), examples_by=()) for f in fields]


def _kind_pattern(pats, value, note=P.ABSENT):
    return next(p for p in pats if p["kind"].state == P.VALUE and p["kind"].value == value and p["name"].state == P.SLOT
                and p["note"].state == note)


def test_the_two_declarations_are_read_and_a_bad_entry_is_refused_and_named():
    fields, by, _ = _kinds()
    assert by["kind"].words == (("person", ("employee", "cedar628 member")), ("group", ("team", "role")))
    assert by["kind"].words_for("login") == () and by["kind"].words_for("person") == ("employee", "cedar628 member")
    assert by["name"].examples_by == ("kind", (("person", ("Maria Meadow527", "Tom Reyes")), ("group", ("Payroll Meadow177 COMET321",))))
    assert by["name"].examples_for("kind", "group") == ("Payroll Meadow177 COMET321",) and by["name"].examples_for("kind", "login") == ()
    assert by["name"].examples_for("other", "group") == () and by["note"].examples_by == () and by["note"].words == ()

    # the options are read through the framework's own checks: a bad entry refuses the declaration, naming it (never
    # left out silently)
    from pydantic import create_model

    bad = {"'note', which is not a choice field": {"examples_by": {"note": {"x": ["y"]}}},
           "'robot' is not a value of 'kind'": {"examples_by": {"kind": {"robot": ["R2"]}}},
           "must be a non-empty list": {"examples_by": {"kind": {"group": "not a list"}}},
           "examples_by must be a dict": {"examples_by": "garbage"}}
    for said, extra in bad.items():
        model = create_model("Bad", name=(str, Field(description="a name", json_schema_extra=extra)),
                             kind=(Literal["person", "group"], Field(description="k")), note=(str, Field(default="")))
        with pytest.raises(F.DeclarationRefused, match=said):
            F.read_fields(model)
    for said, words in (('"" is not a word', {"person": ["employee", ""]}), ("3 is not a word", {"person": [3]}),
                        ("the same word", {"person": ["employee", "Employee"]}), ("'robot' is not a value", {"robot": ["bot"]}),
                        ("must be a non-empty list of words", {"group": "team"})):
        model = create_model("Bad", kind=(Literal["person", "group"], Field(
            description="k", json_schema_extra={"classifier_confirms": {"words": words}})))
        with pytest.raises(F.DeclarationRefused, match=said):
            F.read_fields(model)


def test_the_command_fingerprint_moves_with_the_declarations_and_not_for_a_command_without_them():
    fields, by, bare = _kinds()
    plain = F.read_fields(Plain)
    assert PH.command_fingerprint("look_up", Plain.__doc__, plain, ["x"]) == "d6d66b5a7663a9f2"      # today's digest
    assert PH.command_fingerprint("show", "", fields, []) != PH.command_fingerprint("show", "", bare, [])
    more = [dataclasses_replace(f, words=(("person", ("employee",)),)) if f.name == "kind" else f for f in fields]
    assert PH.command_fingerprint("show", "", more, []) != PH.command_fingerprint("show", "", fields, [])
    other = [dataclasses_replace(f, examples_by=("kind", (("person", ("Ann Lee",)),))) if f.name == "name" else f for f in fields]
    assert PH.command_fingerprint("show", "", other, []) != PH.command_fingerprint("show", "", fields, [])


def test_the_per_choice_prompt_shows_the_examples_of_that_value_and_falls_back_for_a_value_without_them():
    fields, by, bare = _kinds()
    ctx, settings = VP.WorkflowContext(), VP.ProposalSettings(count=5)
    person = VP.conditional_prompt("show", Kinds.__doc__, by["name"], by["kind"], "person", fields, ctx, settings)
    shown = person.split("Values not to repeat")[0]
    assert '"Maria Meadow527"' in shown and '"Tom Reyes"' in shown and "North Region" not in shown
    assert "Payroll Meadow177" not in shown
    assert ("Its declared example values when `kind` is person, shown as evidence of SHAPE only: write others of the "
            "same shape and length that are DIFFERENT from all of them") in person
    assert "different kind" not in person and "vary widely" not in person and "Vary them only as much" in person
    # no entry for login: the prompt of the fields without the declarations
    login = VP.conditional_prompt("show", Kinds.__doc__, by["name"], by["kind"], "login", fields, ctx, settings)
    assert "Maria" not in login.split("Values not to repeat")[0]
    assert "Maria" not in VP.conditional_prompt("show", "", by["name"], by["kind"], "person", fields, ctx,
                                                VP.ProposalSettings(count=5, examples_shown=0)).split("Values not to repeat")[0]
    # round 3: the not-repeat list names EVERY declared value (another value's per-choice examples too), so a new
    # per-choice example of another value moves this prompt as well
    calls = []
    complete = lambda p: calls.append(p) or '["Ada Obi", "Lee Chan"]'       # noqa: E731
    ask = lambda f: VP.suggest_conditional("show", "", f, by["kind"], "person", fields, complete=complete, model="m",  # noqa: E731
                                           settings=settings)
    ask(by["name"])
    ask(dataclasses_replace(by["name"], examples_by=("kind", (("person", ("Maria Meadow527", "Tom Reyes")), ("group", ("Other",))))))
    assert len(calls) == 2 and '"Other"' in calls[1] and '"Other"' not in calls[0]


def test_per_choice_examples_enter_the_pool_as_declared_values_of_that_value_s_list():
    fields, by, bare = _kinds()
    pool = V.build_pool(fields, constraint_values=12)
    on, lists = pool.conditional["name"]
    assert on == "kind" and set(lists) == {"person", "group"}
    assert [(v.value, v.tier) for v in lists["person"]] == [("Maria Meadow527", V.DECLARED), ("Tom Reyes", V.DECLARED)]
    assert pool.values == V.build_pool(bare, constraint_values=12).values and V.build_pool(bare, constraint_values=12).conditional == {}   # the plain list is unchanged
    assert V.build_pool(F.read_fields(Plain), constraint_values=12).to_json() == V.Pool(V.build_pool(F.read_fields(Plain), constraint_values=12).values).to_json()
    # merged with proposed and harvested lists in tier order, each value once
    V.merge_conditional(pool, {"name": ("kind", {"person": [V.PoolValue("Ada Obi", V.PROPOSED), V.PoolValue("Tom Reyes", V.PROPOSED)],
                                                 "login": [V.PoolValue("aobi01", V.PROPOSED)]})})
    V.merge_conditional(pool, {"name": ("kind", {"person": [V.PoolValue("Rec Person", V.HARVESTED)]})})
    assert [(v.value, v.tier) for v in pool.conditional["name"][1]["person"]] == [
        ("Rec Person", V.HARVESTED), ("Maria Meadow527", V.DECLARED), ("Tom Reyes", V.DECLARED), ("Ada Obi", V.PROPOSED)]
    pats = P.enumerate_patterns(fields)
    group = _kind_pattern(pats, "group")
    rows, _ = FL.fill_phrasing("show", Kinds, fields, group, PH.Phrasing("k:1", "show team {name}", "", "s"),
                               V.build_pool(fields, constraint_values=12), fills=2, validate_rows=False, distractor_rate=0)
    assert [r.arguments["name"] for r in rows] == ["Payroll Meadow177 COMET321"] and rows[0].conditioned_on == {"name": "kind=group"}


def test_the_writer_is_shown_an_example_of_the_pattern_s_choice_value():
    fields, by, bare = _kinds()
    pats = P.enumerate_patterns(fields)
    assert PH.slot_example(by["name"], _kind_pattern(pats, "person")) == "Maria Meadow527"          # the longest of its own
    assert PH.slot_example(by["name"], _kind_pattern(pats, "group")) == "Payroll Meadow177 COMET321"
    assert PH.slot_example(by["name"], _kind_pattern(pats, "login")) == "North Region Planning Board"   # no entry: as today
    absent = next(p for p in pats if p["kind"].state == P.ABSENT and p["name"].state == P.SLOT)
    assert PH.slot_example(by["name"], absent) == PH.slot_example(by["name"]) == "North Region Planning Board"
    prompt = PH.prompt_for("show", "", fields, _kind_pattern(pats, "person"), None)
    assert '"Maria Meadow527"' in prompt and "North Region" not in prompt
    assert PH.shown_examples(fields, _kind_pattern(pats, "person")) == {"name": "Maria Meadow527"}


def test_each_line_is_given_one_word_in_turn_and_every_word_is_used():
    fields, by, _ = _kinds()
    pats = P.enumerate_patterns(fields)
    person = _kind_pattern(pats, "person")
    plan = PH.choice_word_plan(fields, person, 6)
    assert {e["words"]["kind"] for e in plan} == {"person", "employee", "cedar628 member"}   # its own name is one option
    assert plan == PH.choice_word_plan(fields, person, 6)                                      # seeded
    prompt = PH.prompt_for("show", "", fields, person, None, count=6)
    assert 'call `kind` "employee"' in prompt and 'Users call this value by any of these words: "person", "employee", ' \
        '"cedar628 member"' in prompt and prompt == PH.prompt_for("show", "", fields, person, None, count=6)
    assert "team" not in prompt                                                                    # another value's words
    # across the command's phrasings every declared word of every value is used (4 per pattern, 3 options per value)
    used = {}
    for p in pats:
        if p["kind"].state == P.VALUE:
            for e in PH.choice_word_plan(fields, p, 4):
                if "kind" in e["words"]:
                    used.setdefault(p["kind"].value, set()).add(e["words"]["kind"])
    assert used == {"person": {"person", "employee", "cedar628 member"}, "group": {"group", "team", "role"}}
    # the phrasings carry their word
    phs, _ = PH.phrase("show", "", fields, person, [], complete=lambda p: json.dumps(
        [f"show the record {{name}} {i}" for i in range(6)]), model="m", count=6)
    assert {dict(ph.choice_words).get("kind") for ph in phs} >= {"person", "employee", "cedar628 member"}


def test_the_words_of_an_omitted_choice_are_its_value_and_its_declared_words():
    # round 3 removed the omission of a choice word from the writer (choice_word_omit_share, text_problem(omitted=));
    # the words an implied row may not write remain (fill.fill_implied reads them)
    fields, by, _ = _kinds()
    words = PH.omitted_words(by["kind"], "person")
    assert set(words) == {"person", "employee", "cedar628 member"}              # fix-0iuo.23: declared forms only


def test_the_blind_check_accepts_not_stated_or_the_value_for_an_implied_choice_and_nothing_else():
    fields, by, _ = _kinds()
    person = _kind_pattern(P.enumerate_patterns(fields), "person")
    blind = [f for f in fields]
    for said, today, implied in (("person", True, True), ("not stated", False, True), ("group", False, False)):
        answers = {"name": "Maria Meadow527", "kind": said, "note": "not stated"}
        assert B.verdict(blind, person, answers)["ok"] is today
        assert B.verdict(blind, person, answers, implied=("kind",))["ok"] is implied
    assert B.expected(by["kind"], person) == {"person"} and B.expected(by["kind"], person, True) == {"person", "not stated"}
    item = B.BlindItem("1", "show {name}", "show Maria Meadow527", person, implied=("kind",))
    got, _ = B.check("show", "", blind, [item], complete=lambda p: '{"1": {"name": {"words": "Maria Meadow527", '
                     '"value": "Maria Meadow527"}, "kind": null, "note": null}}', model="m")
    assert got["1"]["ok"] and "implied" not in B.prompt_for("show", "", blind, [item])
    assert B.BlindItem("1", "a", "b", person) == B.BlindItem("1", "a", "b", person, implied=("kind",))


def test_implied_rows_keep_the_label_carry_the_marker_and_count_as_stated():
    fields, by, _ = _kinds()
    pats = P.enumerate_patterns(fields)
    person = _kind_pattern(pats, "person")
    pool = V.build_pool(fields, constraint_values=12)
    ph = PH.Phrasing("k:1", "pull up {name}", "", "s", implied=("kind",))
    rows, counts = FL.fill_phrasing("show", Kinds, fields, person, ph, pool, fills=2, validate_rows=False, distractor_rate=0)
    assert [r.arguments["kind"] for r in rows] == ["person", "person"] and all(r.implied == ["kind"] for r in rows)
    assert rows[0].to_json()["implied"] == ["kind"] and counts["implied choice rows"] == 2
    plain_rows, _ = FL.fill_phrasing("show", Kinds, fields, person, PH.Phrasing("k:2", "pull up {name}", "", "s"), pool,
                                     fills=1, validate_rows=False, distractor_rate=0)
    assert "implied" not in plain_rows[0].to_json()                     # rows as before when nothing is implied
    row = rows[0].to_json()
    assert D.row_stated(row) == {"name", "kind"}
    # a value that writes the word anyway: a written row, not an implied one
    worded = V.Pool(pool.values, {"name": ("kind", {"person": [V.PoolValue("Ann the Employee", V.PROPOSED)]})})
    rows, counts = FL.fill_phrasing("show", Kinds, fields, person, ph, worded, fills=1, validate_rows=False, distractor_rate=0)
    assert rows[0].implied == [] and counts["implied choice written by a filled value"] == 1
    # no per-choice list for the value: the row cannot imply it and is dropped
    rows, counts = FL.fill_phrasing("show", Kinds, fields, person, ph, V.Pool(pool.values), fills=1, validate_rows=False)
    assert rows == [] and counts["dropped: implied choice has no per-choice value: kind"] == 1
    # a distractor never names a value that writes the omitted choice's words
    side = [FL.SideValue("the employee Bo Li", "other", "text", "c.other"), FL.SideValue("Bo Li", "other", "text", "c.other")]
    rows, _ = FL.fill_phrasing("show", Kinds, fields, person, ph, pool, fills=2, validate_rows=False, distractor_rate=1.0,
                               side_values=side)
    assert all(r.distractor["value"] == "Bo Li" for r in rows if r.kind == "distractor")


def test_declared_words_are_reference_words():
    fields, _, bare = _kinds()
    absent_note = next(p for p in P.enumerate_patterns(fields) if p["note"].state == P.ABSENT and p["kind"].state == P.VALUE
                       and p["kind"].value == "person" and p["name"].state == P.SLOT)
    # fix-0iuo.23: "that employee" is no value because the reader says so, with or without declared words
    said = B.parse_answers('{"1": {"name": {"words": "Maria Meadow527", "value": "Maria Meadow527"}, "kind": "person", '
                           '"note": {"words": "that employee", "value": null}}}', 1, fields)[0]
    assert B.verdict(bare, absent_note, said, {"name": "Maria Meadow527"})["ok"]
    assert B.verdict(fields, absent_note, said, {"name": "Maria Meadow527"})["ok"]


# ---- set v3d (bd fix-0iuo.16): implied choices by construction, the blind reader shown the declared words, a bare choice
# word read as no value, and cache keys of what a prompt shows. Digests marked "pre-change" were computed before the change.

def _declared_index(fields):
    """Which per-choice lists the fields' own examples_by give (phrasings.declared_index was removed in round 3: the
    pool's conditional_index of a pool built from the fields alone is the same)."""
    return PH.conditional_index(V.build_pool(fields, constraint_values=12))


def _twins(fields):
    return P.implied_sources(fields, P.enumerate_patterns(fields, drop_null_required=True), _declared_index(fields))


def test_implied_sources_are_choice_absent_twins_of_a_required_choice_with_a_per_choice_list():
    fields, by, bare = _kinds()
    pats = P.enumerate_patterns(fields, drop_null_required=True)
    assert all(p["kind"].state == P.VALUE for p in pats)                   # the enumeration is untouched
    twins = _twins(fields)
    assert twins and all(t.choice == "kind" and t.pattern["kind"].state == P.ABSENT and t.pattern["name"].state == P.SLOT
                         for t in twins)
    assert all(t.values == ("person", "group") and t.carriers == ("name",) for t in twins)   # login has no list
    assert len({t.pattern.key() for t in twins}) == len(twins)            # one twin for the patterns that differ in kind only
    for t in twins:
        assert all(P.Pattern.from_key(k) == t.stated(P.Pattern.from_key(k)["kind"].value) for k in t.sources)
    assert P.implied_sources(bare, pats, _declared_index(bare)) == []   # no per-choice list: nothing to imply
    assert P.implied_sources(bare, pats, {"name": ("kind", frozenset({"login"}))})[0].values == ("login",)   # a pool's lists
    # a choice with a default (an absent one means the default) or one the classifier decides never qualifies
    plain = F.read_fields(Plain)
    assert P.implied_sources(plain, P.enumerate_patterns(plain), {"name": ("kind", frozenset({"person", "group"}))}) == []
    decided = [dataclasses_replace(f, classifier_decides=True) if f.name == "kind" else f for f in fields]
    assert P.implied_sources(decided, pats, _declared_index(fields)) == []


def test_an_implied_row_is_labelled_with_the_value_whose_list_filled_its_slot():
    fields, by, _ = _kinds()
    twin = _twins(fields)[0]
    pool = V.build_pool(fields, constraint_values=12)
    ph = PH.Phrasing("k:9", "pull up {name}", "", "s")
    rows, counts = FL.fill_implied("show", Kinds, fields, twin, ph, pool, fills=3, validate_rows=False, distractor_rate=0)
    lists = {v: {x.value for x in pool.conditional["name"][1][v]} for v in ("person", "group")}
    assert rows and all(r.arguments["kind"] in ("person", "group") and r.arguments["name"] in lists[r.arguments["kind"]]
                        for r in rows)
    assert all(r.implied == ["kind"] and r.phrased_as == twin.pattern.key()
               and r.pattern_key == twin.stated(r.arguments["kind"]).key() for r in rows)
    assert rows[0].to_json()["phrased_as"] == twin.pattern.key()
    assert sum(counts[f"implied fills: kind={v}"] for v in ("person", "group")) == 3
    again, _ = FL.fill_implied("show", Kinds, fields, twin, ph, pool, fills=3, validate_rows=False, distractor_rate=0)
    assert [r.to_json() for r in again] == [r.to_json() for r in rows]      # seeded
    # weights: only the values with a positive weight are implied
    only, _ = FL.fill_implied("show", Kinds, fields, twin, ph, pool, fills=3, validate_rows=False, distractor_rate=0,
                              weights={"group": 1.0, "person": 0})
    assert {r.arguments["kind"] for r in only} == {"group"}
    assert FL.implied_draws(twin, "k:9", 200, pool, weights={"person": 3, "group": 1}).count("person") > 120
    # the row counts as stating the choice; it is usable for extraction although the phrasing left the choice absent
    row = rows[0].to_json()
    assert D.row_stated(row) >= {"name", "kind"} and D.constructed_choice(row) == "kind"
    absent_row = {**row, "pattern_key": twin.pattern.key()}
    del absent_row["phrased_as"]
    # validate_rows=False marks the rows "not validated" (bd fix-0iuo.23): the extraction view keeps them only when asked
    assert D.usable_for_extraction([row], required_choices={"show": ["kind"]})[0] == [] and row["unvalidated"]
    usable, _ = D.usable_for_extraction([row, absent_row], required_choices={"show": ["kind"]}, keep_unvalidated=True)
    assert usable == [row]                                                   # a null for a required choice stays out
    # rows of every other phrasing are as before: no phrased_as key
    plain_rows, _ = FL.fill_phrasing("show", Kinds, fields, twin.stated("person"), PH.Phrasing("k:2", "pull up {name}", "", "s"),
                                     pool, fills=1, validate_rows=False, distractor_rate=0)
    assert "phrased_as" not in plain_rows[0].to_json()


def test_an_implied_row_that_writes_another_value_s_word_is_dropped_and_its_own_word_makes_a_written_row():
    fields, by, _ = _kinds()
    twin = _twins(fields)[0]
    pool = V.build_pool(fields, constraint_values=12)
    team = PH.Phrasing("k:3", "show the team {name}", "", "s")          # "team" is a declared word of group
    person_only = {"person": 1.0}
    rows, counts = FL.fill_implied("show", Kinds, fields, twin, team, pool, fills=2, validate_rows=False,
                                   distractor_rate=0, weights=person_only)
    assert rows == [] and counts["dropped: implied row writes another value's word: kind"] == 2
    rows, counts = FL.fill_implied("show", Kinds, fields, twin, team, pool, fills=1, validate_rows=False,
                                   distractor_rate=0, weights={"group": 1.0})
    assert rows and rows[0].implied == [] and counts["implied choice written by a filled value"] == 1
    assert rows[0].arguments["kind"] == "group" and rows[0].phrased_as == twin.pattern.key()
    # a distractor of an implied row never names a value that writes another value's word
    side = [FL.SideValue("Team Bo", "other", "text", "c.other"), FL.SideValue("Bo Li", "other", "text", "c.other")]
    rows, _ = FL.fill_implied("show", Kinds, fields, twin, PH.Phrasing("k:4", "show {name}", "", "s"), pool, fills=2,
                              validate_rows=False, distractor_rate=1.0, side_values=side, weights=person_only)
    assert all(r.distractor["value"] == "Bo Li" for r in rows if r.kind == "distractor")
    # the earlier omission path is unchanged: another value's word is not checked there
    ph = PH.Phrasing("k:5", "show the team {name}", "", "s", implied=("kind",))
    rows, counts = FL.fill_phrasing("show", Kinds, fields, twin.stated("person"), ph, pool, fills=1, validate_rows=False,
                                    distractor_rate=0)
    assert rows and not any(k.startswith("dropped") for k in counts)


def test_the_blind_reader_is_shown_the_declared_words_and_every_other_prompt_is_today_s():
    fields, by, bare = _kinds()
    person = _kind_pattern(P.enumerate_patterns(fields), "person")
    item = B.BlindItem("1", "show {name}", "show Maria Meadow527", person)
    # fix-0iuo.23 rewrote the reader's prompts: the digests of before are gone
    said = 'Users also call a value by other words: person: "employee", "cedar628 member"; group: "team", "role".'
    assert said in B.prompt_for("show", Kinds.__doc__, fields, [item]) and said in B.prompt_for("show", "", fields, [item],
                                                                                                confirm=True)
    assert B.prompt_for("show", Kinds.__doc__, fields, [item]).replace(" " + said, "") == \
        B.prompt_for("show", Kinds.__doc__, bare, [item])                 # nothing else moves


def test_a_bare_choice_word_is_no_value_for_an_absent_slot():
    fields, by, bare = _kinds()
    no_name = next(p for p in P.enumerate_patterns(fields) if p["name"].state == P.ABSENT and p["kind"].state == P.VALUE
                   and p["kind"].value == "group" and p["note"].state == P.ABSENT)
    # the reader says the words name only the kind ("value": null); the verdict reads that
    for said, gives in (("the team", False), ("Teams", False), ("Maple361 team", True), ("Maria Meadow527", True)):
        raw = json.dumps({"1": {"name": {"words": said, "value": said if gives else None}, "kind": "group", "note": None}})
        for f in (fields, bare):
            answers = B.parse_answers(raw, 1, f)[0]
            assert B.verdict(f, no_name, answers, {})["ok"] is (not gives), said


def test_a_cached_reading_is_asked_again_only_when_it_failed_on_a_choice_whose_declared_word_the_request_writes(tmp_path):
    fields, by, _ = _kinds()
    person = _kind_pattern(P.enumerate_patterns(fields), "person")
    cache = PH.JsonCache(tmp_path / "b.json")
    items = [B.BlindItem("w", "show the employee {name}", "show the employee Maria Meadow527", person),
             B.BlindItem("n", "show the record {name}", "show the record Maria Meadow527", person),
             B.BlindItem("ok", "show person {name}", "show person Maria Meadow527", person)]
    name = '{"words": "Maria Meadow527", "value": "Maria Meadow527"}'
    first = '{"1": {"name": %s, "kind": null, "note": null}, "2": {"name": %s, "kind": null, "note": null}, ' \
            '"3": {"name": %s, "kind": "person", "note": null}}' % (name, name, name)
    got, stats = B.check("show", "", fields, items, complete=lambda p: first, model="m", cache=cache, batch_size=3)
    assert [got[i]["ok"] for i in ("w", "n", "ok")] == [False, False, True] and "reread" not in stats
    assert all(r["words_shown"] for r in cache.data.values())
    for r in cache.data.values():
        r.pop("words_shown", None)           # as a reading made before the reader was shown the words
    asked = []

    def complete(prompt):
        asked.append(prompt)
        return '{"1": {"name": %s, "kind": "person", "note": null}}' % name
    rule = B.misread_declared_word(fields)
    got, stats = B.check("show", "", fields, items, complete=complete, model="m", cache=cache, reread=rule)
    assert stats == {"calls": 1, "cached": 2, "parse_failures": 0, "unanswered": 0, "reread": 1} and "show the employee" in asked[0]
    assert [got[i]["ok"] for i in ("w", "n", "ok")] == [True, False, True]
    # the new reading replaced the old one: read again, nothing is asked
    got, stats = B.check("show", "", fields, items, complete=None, model="m", cache=cache, reread=rule)
    assert stats["calls"] == 0 and stats["reread"] == 0 and got["w"]["ok"]
    assert B.misread_declared_word(F.read_fields(Plain))(items[0], {"kind": "not stated"}) is False   # nothing declared
    # a reading made with the words shown is never asked again, even when it still disagrees
    again = '{"1": {"name": %s, "kind": null, "note": null}}' % name
    cache2 = PH.JsonCache(tmp_path / "b2.json")
    B.check("show", "", fields, items[:1], complete=lambda p: again, model="m", cache=cache2)
    got, stats = B.check("show", "", fields, items[:1], complete=None, model="m", cache=cache2, reread=rule)
    assert stats["reread"] == 0 and not got["w"]["ok"]


def test_cache_keys_follow_what_the_prompt_shows_and_keep_their_digest_for_a_command_without_per_choice_examples(tmp_path):
    fields, by, bare = _kinds()
    plain = F.read_fields(Plain)
    assert PH.command_fingerprint("look_up", Plain.__doc__, plain, ["x"], examples_by=False) == "d6d66b5a7663a9f2"
    assert PH.command_fingerprint("show", "", bare, [], examples_by=False) == "0473f3ac80a88219"   # pre-change digest
    assert PH.command_fingerprint("show", "", fields, []) == "90a8488545e5a402"                     # digest of this (renamed) fixture
    assert PH.command_fingerprint("show", "", fields, [], examples_by=False) != PH.command_fingerprint("show", "", fields, [])
    no_words = [dataclasses_replace(f, words=()) for f in fields]
    assert PH.command_fingerprint("show", "", no_words, [], examples_by=False) == PH.command_fingerprint("show", "", bare, [])
    assert len(PH.cache_keys("m", "look_up", "", plain, [], "k", "p")) == 1 and len(PH.cache_keys("m", "show", "", fields, [], "k", "p")) == 2
    # fix-0iuo.23: a reading's key is the model, the reader and the whole prompt for that one request
    assert B.reading_key("m", "look_up", "", plain, "t") == B.item_key("m", B.reading_prompt("look_up", "", plain, "t"))
    # a change of per-choice examples that the prompt does not show asks nothing again
    login = _kind_pattern(P.enumerate_patterns(fields), "login")
    cache = PH.JsonCache(tmp_path / "p.json")
    answer = json.dumps([f"show {{name}} now {i}" for i in range(4)])
    _, rec = PH.phrase("show", "", fields, login, [], complete=lambda p: answer, model="m", count=4, cache=cache)
    assert rec["asked"]
    moved = [dataclasses_replace(f, examples_by=("kind", (("person", ("Ann Lee",)),))) if f.name == "name" else f
             for f in fields]
    assert PH.prompt_for("show", "", moved, login, None, count=4) == PH.prompt_for("show", "", fields, login, None, count=4)
    _, rec = PH.phrase("show", "", moved, login, [], complete=None, model="m", count=4, cache=cache)
    assert not rec["asked"]
    # one cached under the earlier key (the whole declaration) is still found
    old = PH.JsonCache(tmp_path / "old.json")
    full = PH.fingerprint("m", PH.command_fingerprint("show", "", fields, []), login.key(),
                          PH.prompt_for("show", "", fields, login, None, count=4))
    old.set(full, {**cache.data[next(iter(cache.data))]})
    _, rec = PH.phrase("show", "", fields, login, [], complete=None, model="m", count=4, cache=old)
    assert not rec["asked"]


# ---- set v3e (bd fix-0iuo.19): quoting a slot value at fill time. Default: no quoting, rows byte for byte as before.

def _quote_pool():
    return V.Pool({"ticket": [V.PoolValue(v, V.DECLARED) for v in ("Printer down", "VPN drops at night on the third floor",
                                                                   "Bob's laptop", "Wiki", "'Already quoted'")],
                   "priority": [V.PoolValue(n, V.CONSTRAINT) for n in (2, 7, 25)],
                   "retries": [V.PoolValue(n, V.CONSTRAINT) for n in (4, 5, 6)]})


def _ticket_pattern(fields):
    return next(p for p in P.enumerate_patterns(fields, max_patterns=_product_size(fields)) if p["ticket"].state == P.SLOT and p["priority"].state == P.SLOT
                and p["assignee_name"].state == P.ABSENT and p["retries"].state == P.SLOT)


def test_without_a_quote_policy_rows_are_byte_identical_to_before():
    fields = F.read_fields(Ticketing)
    pool = _quote_pool()
    before, before_counts = _ticket_rows(fields, pool, fills=5)
    # the texts as the implementation before the change wrote them: the plain render of the drawn values
    assert len(before) == 5 and all(
        r.text == f"move {r.arguments['ticket']} at priority {r.arguments['priority']}, retry {r.arguments['retries']} times"
        for r in before)
    for quote in (None, FL.QuotePolicy({}), FL.QuotePolicy({"1": 0.0, "2-3": 0.0, "4+": 0.0}, bounds=(1, 3))):
        rows, counts = _ticket_rows(fields, pool, fills=5, quote=quote)
        assert [r.to_json() for r in rows] == [r.to_json() for r in before] and counts == before_counts
    assert FL.render("a {x} b", {"x": "v w"}) == "a v w b"
    # with distractors, and an implied fill
    side = [FL.SideValue("Maple361", "unit", "text", "other.unit")]
    ph = PH.Phrasing("t:1", "move {ticket} at priority {priority}, retry {retries} times", "", "s")
    run = lambda **kw: FL.fill_phrasing("zephyr590", Ticketing, fields, _ticket_pattern(fields), ph, pool,  # noqa: E731
                                        validate_rows=False, distractor_rate=1.0, side_values=side, fills=4,
                                        distractor_phrasings=["(not {v})"], **kw)
    assert any(r.kind == "distractor" for r in run()[0])
    assert [r.to_json() for r in run()[0]] == [r.to_json() for r in run(quote=FL.QuotePolicy({}))[0]]
    fields_k, _, _ = _kinds()
    twin = _twins(fields_k)[0]
    kpool = V.build_pool(fields_k, constraint_values=12)
    kph = PH.Phrasing("k:9", "pull up {name}", "", "s")
    assert [r.to_json() for r in FL.fill_implied("show", Kinds, fields_k, twin, kph, kpool, fills=3, validate_rows=False)[0]] == \
        [r.to_json() for r in FL.fill_implied("show", Kinds, fields_k, twin, kph, kpool, fills=3, validate_rows=False,
                                              quote=None)[0]]


def test_the_quote_policy_quotes_free_text_by_length_and_the_label_stays_unquoted():
    fields = F.read_fields(Ticketing)
    pool = _quote_pool()
    plain, _ = _ticket_rows(fields, pool, fills=5)
    always = FL.QuotePolicy({"1": 1.0, "2-3": 1.0, "4+": 1.0}, bounds=(1, 3))
    rows, counts = _ticket_rows(fields, pool, fills=5, quote=always)
    assert len(rows) == len(plain)
    for before, row in zip(plain, rows):
        assert row.arguments == before.arguments and row.pattern_key == before.pattern_key
        ticket = re.search(r"move (.*) at priority", before.text).group(1)
        if ticket == "'Already quoted'":
            want = ticket                                  # already wrapped: written as it is
        elif "'" in ticket:
            want = f'"{ticket}"'                           # contains the mark: the other one
        else:
            want = f"'{ticket}'"
        assert row.text == before.text.replace(f"move {ticket} at", f"move {want} at", 1)
        assert re.search(r"priority \d+, retry \d+ times", row.text)     # numbers are never quoted
    assert counts["value quoted"] == sum(r.text != p.text for r, p in zip(rows, plain))
    # only the bucket with a probability: 4+ words
    long_only, _ = _ticket_rows(fields, pool, fills=5, quote=FL.QuotePolicy({"4+": 1.0}, bounds=(1, 3)))
    for before, row in zip(plain, long_only):
        ticket = re.search(r"move (.*) at priority", before.text).group(1)
        assert (row.text != before.text) == (FL.length_bucket(ticket, (1, 3)) == "4+")
    assert [FL.length_bucket(v, (1, 3)) for v in ("a", "a b", "a b c", "a b c d", "")] == ["1", "2-3", "2-3", "4+", "1"]
    assert FL.length_bucket("a b c d") == "all" and FL.length_buckets() == ("all",)      # the neutral default: one bucket
    # a value with both marks, a number in a text field, and not text at all: written as they are
    rng = __import__("random").Random(0)
    assert always("x", "it's \"x\"", rng) is None and always("x", "1,200", rng) is None and always("x", 7, rng) is None
    assert always("x", "Ann Lee", rng) == "'Ann Lee'" and \
        FL.QuotePolicy({"2-3": 1.0}, char='"', bounds=(1, 3))("x", "Ann Lee", rng) == '"Ann Lee"'
    # seeded per phrasing, argument and value: the same rows every run
    half = FL.QuotePolicy({"1": 0.5, "2-3": 0.5, "4+": 0.5}, bounds=(1, 3))
    assert [r.to_json() for r in _ticket_rows(fields, pool, fills=5, quote=half)[0]] == \
        [r.to_json() for r in _ticket_rows(fields, pool, fills=5, quote=half)[0]]


def test_a_slot_the_phrasing_already_quotes_is_left_alone():
    assert FL.slot_in_quotes("close '{t}' now", "t") and FL.slot_in_quotes('close "{t}" now', "t")
    assert FL.slot_in_quotes("close “{t}”", "t") and FL.slot_in_quotes('close "the {t} case" now', "t")
    assert FL.slot_in_quotes("close 'the {t} case' now", "t")
    assert not FL.slot_in_quotes("close {t} now", "t") and not FL.slot_in_quotes("Ann's case {t} now", "t")
    assert not FL.slot_in_quotes("close 'x' and {t}", "t") and not FL.slot_in_quotes("close {u}", "t")
    always = FL.QuotePolicy({"1": 1.0, "2-3": 1.0, "4+": 1.0}, bounds=(1, 3))
    # round 3: quoting is applied before render (fill.quoted_values), render takes no quote
    def rendered(template, values):
        return FL.render(template, FL.quoted_values(template, values, always, "k")[0])
    assert rendered("close '{t}' for {u}", {"t": "Ann Lee", "u": "Bo"}) == "close 'Ann Lee' for 'Bo'"
    assert rendered("Ann's {t} now", {"t": "Bo Chan"}) == "Ann's 'Bo Chan' now"


def test_quotes_change_nothing_that_compares_values_or_texts():
    # the blind reader's match, the decontamination squash and the choice-word checks set quotes aside
    from fastworkflow.train.shared_utterances import verify as VF   # noqa: PLC0415  (round 11: the code check)
    assert VF.code_check("explain 'VPN drops at night'", {"x": "VPN drops at night"}, []) is None
    assert D.squash("Explain 'VPN drops at night', please") == D.squash("Explain VPN drops at night, please")
    deco = D.Decontaminator(["explain VPN drops at night please"])
    assert deco.contaminated("Explain 'VPN drops at night', please")
    assert PH.writes_any("the team 'Maple361 group'", ["group"]) and PH.writes_any("the 'Maple361' team", ["team"])
    # a distractor after a quoted value keeps the value whole
    text, clause = FL.distractor("move 'Printer down'", __import__("random").Random(1),
                                 FL.SideValue("Maple361", "unit", "text", "other.unit"), ["(not {v})"], back_share=0.5)
    assert text.startswith("move 'Printer down' ") or text.endswith(" move 'Printer down'")   # no "." is added (round 3)
