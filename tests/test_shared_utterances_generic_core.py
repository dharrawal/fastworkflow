"""The shared utterance generator's core made generic (bd fix-0iuo.23, stream A): fields, patterns, pools, proposals,
fill, probe and dataset, on fixtures of two domains unlike the one it was first run on (retail orders and a library) and
on unusual shapes (no argument, int/float/bool/date/datetime/list/Optional, several Literals, a 40-member Literal,
non-ASCII values, values with quotes, commas and slashes). No mock of a framework component.

Run with ``tests/run_shared_utterances_tests.sh`` (the current framework, the package attached by path).

    pytest tests/test_shared_utterances_generic_core.py -q
"""
from __future__ import annotations

import datetime
import math
import random
import sys
from pathlib import Path
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field, model_validator

from fastworkflow.train.shared_utterances import dataset as D
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import fill as FL
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import value_pool as V
from fastworkflow.train.shared_utterances import value_proposals as VP

PACKAGE = Path(F.__file__).resolve().parent
WORKTREE = PACKAGE.parents[2]


# ---------------------------------------------------------------- fixtures: two domains, unusual shapes

class Order(BaseModel):
    """Cancel a pending order."""
    order_id: str = Field(description="The order to cancel", pattern=r"#?[A-Z0-9]+")
    reason: Literal["no longer needed", "ordered by mistake"] = Field("ordered by mistake", description="Why")


SHELVES = tuple(f"shelf {i:02d}" for i in range(40))
Shelf = Literal.__getitem__(SHELVES)


class Loan(BaseModel):
    """Lend a book."""
    title: str = Field(description="The book's title", examples=["Cien años de soledad", "L'Étranger",
                                                                    "Ana Karenina, Vol. 2", 'The "Best" of A/B'])
    copies: int = Field(1, ge=1, le=5)
    due: datetime.date = Field(description="When it is due back", examples=["03/01/2025", "04/15/2025"])
    renew: bool = True
    fee: float = Field(0.0, ge=0, examples=["2", "3.5"])
    branch: Optional[str] = None
    tags: list[str] = Field(default_factory=list)


class Move(BaseModel):
    """Move a book between two shelves."""
    source: Shelf
    target: Shelf
    note: str = ""


class NoArguments(BaseModel):
    """List every branch."""


class Coordinates(BaseModel):
    coord_x: int = Field(description="the x coordinate")
    coord_y: int = Field(description="the y coordinate")
    address1: str = Field("", description="First line of the street address")
    address2: str = Field("", description="Second line of the street address")
    person: str = Field(description="the first person the request names")
    person_2: str = Field("", description="a second person the request names")


# ---------------------------------------------------------------- framework contract and no literal marker

#: The package modules of this stream (fields, patterns, pools, proposals, cache files, fill, probe, dataset).
CORE_MODULES = ("fields.py", "patterns.py", "probe.py", "value_pool.py", "value_proposals.py", "jsonfiles.py", "fill.py",
                "dataset.py")


def test_the_package_names_no_not_given_marker_of_its_own():
    marker = "NOT" + "_FOUND"
    hits = [name for name in CORE_MODULES if marker in (PACKAGE / name).read_text(encoding="utf-8")]
    assert hits == [], hits


def test_a_missing_framework_function_raises_one_named_environment_error():
    with pytest.raises(F.FrameworkContractMissing, match="no_such_function"):
        F.framework_function("fastworkflow", "no_such_function", "a test")
    with pytest.raises(F.FrameworkContractMissing, match="no_such_module"):
        F.framework_function("fastworkflow.no_such_module", "x", "a test")


def test_a_spec_without_its_field_info_has_no_not_given_value():
    spec = F.FieldSpec(name="x", kind=F.TEXT, required=True, default=None, has_default=False)
    with pytest.raises(ValueError, match="FieldInfo"):
        F.not_given_for(spec)


def test_the_not_given_label_is_the_frameworks_own_for_every_type():
    from fastworkflow.parameters.signatures import not_given_value

    class Shapes(BaseModel):
        text: str
        count: int
        price: float
        when: datetime.date
        flag: bool
        pick: Literal["a", "b"]
        maybe: Optional[str] = None
        items: list[str] = Field(default_factory=list)
        size: int = 3

    from fastworkflow.train.shared_utterances import labels as L

    fields = F.read_fields(Shapes)
    absent = P.Pattern(tuple((f.name, P.Level(P.ABSENT)) for f in fields))
    gold = P.expected_arguments(fields, absent, {})
    # the label is what the framework extractor's signature tells the model to answer (labels.extraction_defaults); the
    # runtime's not-given value (not_given_value) differs only for an Optional text or number and a list factory
    assert gold == L.extraction_defaults(Shapes) == {f.name: f.extraction_default for f in fields}
    runtime = {name: not_given_value(info) for name, info in Shapes.model_fields.items()}
    assert {n for n in gold if gold[n] != runtime[n]} == {"maybe", "items"}
    assert gold["items"] is None and gold["size"] == 3 and gold["maybe"] == "NOT_FOUND" and gold["count"] == -sys.maxsize
    assert P.not_given_arguments(fields, absent) == [f.name for f in fields]          # every absent argument
    assert {f.name for f in fields if f.null_when_absent} == {"when", "flag", "pick"}
    # a required argument whose not-given value is None is never left absent when drop_null_required asks it
    pats = P.enumerate_patterns(fields, drop_null_required=True)
    assert all(p[n].state != P.ABSENT for p in pats for n in ("when", "flag", "pick"))


# ---------------------------------------------------------------- declarations (decision 13, 4, 14)

def test_removed_and_unknown_keys_are_not_read_and_are_reported():
    class Legacy(BaseModel):
        kind: str = Field("a", json_schema_extra={"enum": ["a", "b"], "used_by": ["x"]})
        code: str = Field("", json_schema_extra={"pattern": r"\d+", "available_from": ["c.d"], "ui": {"widget": "radio"}})

    # the current framework refuses a removed key at load: so does the generator
    with pytest.raises(F.DeclarationRefused, match="removed"):
        F.read_fields(Legacy)

    class Current(BaseModel):
        kind: Literal["a", "b"] = Field("a", json_schema_extra={"ui": {"widget": "radio"}})
        code: str = Field("", json_schema_extra={"available_from": ["c.d"]})

    # a key the framework reads (ui, available_from) is not "ignored"
    kind, code = F.read_fields(Current)
    assert kind.ignored_keys == () and code.ignored_keys == () and code.sources == ("c.d",)

    class Unknown(BaseModel):
        kind: Literal["a", "b"] = Field("a", json_schema_extra={"colour": "red"})

    # the current framework refuses a key it does not know at load (ignored_keys stays for a framework that allows one)
    with pytest.raises(F.DeclarationRefused, match="unknown option"):
        F.read_fields(Unknown)


def test_a_default_factory_is_a_default_and_the_after_command_name_option_is_read():
    class Typed(BaseModel):
        tags: list[str] = Field(default_factory=list)
        query: str = Field("", json_schema_extra={"command_text_after_command_name": True})

    tags, query = F.read_fields(Typed)
    assert tags.has_default and tags.default == [] and not tags.required
    assert query.after_command_name and not tags.after_command_name


def test_int_bounds_with_fractional_limits_are_the_whole_numbers_they_allow():
    class B(BaseModel):
        a: int = Field(gt=0, lt=4)
        c: float = Field(gt=0.5)

    a, c = F.read_fields(B)
    assert (a.low, a.high, a.low_exclusive, a.high_exclusive) == (1, 3, False, False)
    assert (c.low, c.low_exclusive) == (0.5, True)


def test_datetime_is_its_own_kind_and_gets_values_with_a_time_of_day():
    class When(BaseModel):
        at: datetime.datetime = Field(examples=["2025-03-01 09:30", "2025-03-20 17:05"])
        on: datetime.date = Field(examples=["2025-03-01"])

    at, on = F.read_fields(When)
    assert (at.kind, on.kind) == (F.DATETIME, F.DATE) and at.is_slot
    made = V.from_constraints(at, random.Random(0), 12)
    assert made and all(isinstance(v, datetime.datetime) for v in made)
    assert any(v.time() != datetime.time(0, 0) for v in made)
    assert all(datetime.date(2025, 3, 1) <= v.date() <= datetime.date(2025, 3, 20) for v in made)


def test_a_command_description_follows_the_frameworks_rule_and_an_empty_one_is_left_out_of_prompts():
    class Documented:
        """Lend a book
           to a member."""

    class Silent:
        pass

    assert F.command_description(Documented) == "Lend a book to a member."
    assert F.command_description(Silent) == ""
    fields = F.read_fields(Loan)
    title = fields[0]
    settings = VP.ProposalSettings(count=5)
    assert "What it does" not in VP.records_prompt("lend", "", [title], fields, VP.WorkflowContext(), settings)
    assert "What it does: Lend a book." in VP.records_prompt("lend", "Lend a book.", [title], fields, VP.WorkflowContext(),
                                                             settings)


def test_the_dependency_prompt_names_no_domain_and_the_pattern_is_a_whole_value_constraint():
    fields = F.read_fields(Order)
    prompt = VP.dependency_prompt("cancel", "Cancel a pending order.", fields, VP.WorkflowContext())
    for noun in ("person", "product", "place", "login", "record", "identity"):
        assert noun not in prompt.casefold().replace("cancel a pending order", ""), noun
    order_id = fields[0]
    settings = VP.ProposalSettings(count=5)
    assert "as a whole" in VP.records_prompt("cancel", "", [order_id], fields, VP.WorkflowContext(), settings)
    assert VP.conditional_prompt("cancel", "", order_id, fields[1], "no longer needed", fields, VP.WorkflowContext(),
                                 settings).count("as a whole") == 1


# ---------------------------------------------------------------- patterns: no argument, caps, families (1, 5, 6)

def test_a_command_with_no_argument_gets_one_plain_pattern():
    assert F.read_fields(NoArguments) == []
    report: dict = {}
    patterns = P.enumerate_patterns(F.read_fields(NoArguments), report=report)
    assert [p.key() for p in patterns] == [""] and P.Pattern.from_key("") == patterns[0]
    assert report["no_arguments"] and report["kept"] == 1


def test_a_callers_budget_cuts_the_covers_and_the_cut_is_reported():
    fields = F.read_fields(Move)
    levels = [P.levels_of(f) for f in fields]
    cap = 4 * 41                                            # round 11: a budget is the caller's (no cap formula)
    report: dict = {}
    pairwise = P.enumerate_patterns(fields, report=report, max_patterns=cap)
    assert len(pairwise) <= cap and report["left_out"] > 0 and report["strategy"] == "covers"
    assert report["product"] == 41 * 41 * 2 and report["budget"] == cap
    for name in ("source", "target"):                       # every level of each wide argument is still there
        assert {repr(p[name]) for p in pairwise} == {repr(lv) for lv in P.levels_of(fields[0])}
    assert P.enumerate_patterns(fields, max_patterns=10, seed=1) == P.enumerate_patterns(fields, max_patterns=10, seed=1)
    # round 9: the plainest pattern and its single-argument variations are never cut; a cap below them is reported
    small: dict = {}
    head = 1 + sum(len(lv) - 1 for lv in levels)
    assert len(P.enumerate_patterns(fields, max_patterns=10, report=small)) == head > 10
    assert small["budget_exceeded"] and small["budget_exceeded_by"] == head - 10 and small["groups"]["two_wise"] == 0


def test_a_small_product_is_returned_whole():
    fields = F.read_fields(Order)
    product = math.prod(len(P.levels_of(f)) for f in fields)
    assert len(P.enumerate_patterns(fields)) == product == 6




def test_a_required_argument_no_value_can_be_written_for_still_gives_intent_patterns():
    class Exchange(BaseModel):
        order_id: str
        item_ids: list[str]

    report: dict = {}
    patterns = P.enumerate_patterns(F.read_fields(Exchange), report=report)
    assert patterns and list(report["held_absent"]) == ["item_ids"]
    assert all(p["item_ids"].state == P.ABSENT for p in patterns)


def test_the_implied_report_works_for_any_choice_and_says_what_to_declare():
    class Find(BaseModel):
        kind: Literal["book", "member"]
        name: str = Field(json_schema_extra={"examples_by": {"kind": {"book": ["Dune"], "member": ["Ann Lee"]}}})
        sort: Literal["new", "old"] = "new"

    class Bare(BaseModel):
        kind: Literal["book", "member"]
        name: str

    report = P.implied_report(F.read_fields(Find), {"name": ("kind", ("book", "member"))})
    assert report["eligible"] == {"kind": ["name"]} and "default" in report["not_eligible"]["sort"]
    bare = P.implied_report(F.read_fields(Bare), {})
    assert "examples_by" in bare["not_eligible"]["kind"] and "no choice argument is eligible for implied rows" in bare["lines"]
    assert P.implied_report(F.read_fields(Order), {})["eligible"] == {}
    assert D.IMPLIED_SHARE == 0.0


# ---------------------------------------------------------------- pools: regex, whole match, no invented numbers (4, 12)

def test_a_text_pattern_is_matched_as_a_whole_and_is_never_a_source_of_values_by_default():
    fields = F.read_fields(Order)
    order_id = fields[0]
    assert V.accepts(order_id, "#A77") and not V.accepts(order_id, "x#A77y")       # unanchored pattern, whole match
    pool = V.build_pool(fields, constraint_values=12)
    assert pool.values["order_id"] == [] and pool.notes["order_id"] == ["no_value"]
    assert pool.needs_proposals(fields) == {"order_id": 0}
    proposed = V.build_pool(fields, constraint_values=12, proposed={"order_id": ["#W1", "W 2", "zz#W3"]})
    assert [v.value for v in proposed.values["order_id"]] == ["#W1"]


def test_numbers_and_dates_get_values_only_from_what_the_field_declares():
    class N(BaseModel):
        free: int
        one_side: int = Field(ge=10, examples=[15, 40])
        lone: float = Field(ge=2)
        day: datetime.date
        window: datetime.date = Field(examples=["2025-01-10", "2025-01-20"])

    free, one_side, lone, day, window = F.read_fields(N)
    rng = random.Random(0)
    assert V.from_constraints(free, rng, 12) == []
    made = V.from_constraints(one_side, rng, 12)
    assert made and min(made) == 10 and max(made) <= 40
    notes: list = []
    assert V.from_constraints(lone, rng, 12, notes=notes) == [2.0] and notes == ["one_bound_no_example"]
    notes = []
    assert V.from_constraints(day, rng, 12, notes=notes) == [] and notes == ["date_without_window"]
    assert all(datetime.date(2025, 1, 10) <= d <= datetime.date(2025, 1, 20) for d in V.from_constraints(window, rng, 12))


def test_outputs_feed_an_input_only_as_it_declares_them():
    class Out(BaseModel):
        orders: list[str] = Field(examples=[["#A1", "#B2"]])
        order_id: str = Field(examples=["#Z9"])

    class In(BaseModel):
        order_id: str = Field(json_schema_extra={"from_command_output": "Shop/list_orders.orders"})
        other_id: str

    order_id, other_id = F.read_fields(In)
    assert V.from_outputs(order_id, {"Shop/list_orders": Out}) == ["#A1", "#B2"]
    assert V.from_outputs(other_id, {"Shop/list_orders": Out}) == []          # no name matching


def test_proposals_that_start_with_an_article_are_kept():
    fields = F.read_fields(Loan)
    pool = V.build_pool(fields, constraint_values=12, proposed={"title": ["The Hobbit", "A Tale of Two Cities"]})
    assert {"The Hobbit", "A Tale of Two Cities"} <= {v.value for v in pool.values["title"]}


# ---------------------------------------------------------------- how a value is written (7)

def test_values_are_written_in_the_forms_the_declared_examples_show_else_a_canonical_one():
    title, copies, due, renew, fee, branch, tags = F.read_fields(Loan)
    assert FL.value_formats(due) == ("%m/%d/%Y",)
    assert FL.render_value(due, datetime.date(2025, 7, 4), random.Random(0)) == ("07/04/2025", "%m/%d/%Y")
    assert FL.render_value(fee, 2.0, random.Random(0)) == ("2", "plain")                  # no ".0" noise
    assert FL.render_value(fee, 3.25, random.Random(0)) == ("3.25", "plain")

    class Plain(BaseModel):
        on: datetime.date
        at: datetime.datetime
        price: float = Field(examples=["2.0", "1,250.5"])

    on, at, price = F.read_fields(Plain)
    assert FL.render_value(on, datetime.date(2025, 7, 4), random.Random(0)) == ("2025-07-04", FL.CANONICAL_DATE)
    assert FL.render_value(at, datetime.datetime(2025, 7, 4, 9, 5), random.Random(0))[0] == "2025-07-04 09:05"
    assert set(FL.value_formats(price)) == {"grouped,.", "trailing zero."}    # its decimal mark named (bd fix-0iuo.24 G14)
    assert {FL.render_value(price, 1250.0, random.Random(s))[0] for s in range(20)} == {"1,250", "1250.0"}

    class European(BaseModel):
        price: float = Field(examples=["1.250,5", "3 400,25"])

    (price,) = F.read_fields(European)
    assert set(FL.value_formats(price)) == {"grouped.,", "grouped ,"}      # the marks the examples write
    assert {FL.render_value(price, 12500.75, random.Random(s))[0] for s in range(20)} == {"12.500,75", "12 500,75"}


# ---------------------------------------------------------------- distractors (11)

def test_a_distractor_needs_a_clause_phrasing_supplied_for_the_workflow():
    side = FL.SideValue("#Q1", "order_id", F.TEXT, "other.order_id")
    with pytest.raises(ValueError, match=r"\{v\}"):
        FL.distractor("Cancel #A1.", random.Random(0), side, [], back_share=0.5)
    text, clause = FL.distractor("Cancel #A1.", random.Random(0), side, ["(not {v})"], back_share=0.5)
    assert clause == "(not #Q1)" and clause in text
    assert not hasattr(FL, "DISTRACTOR_TEMPLATES")


# ---------------------------------------------------------------- dataset: flags, not_given, views (8, 9, 12)

def _row(**kw):
    row = {"text": "t", "command": "c", "arguments": {}, "pattern_key": "", "phrasing_id": "p", "kind": "plain",
           "not_given": []}
    row.update(kw)
    return row


def test_a_flag_is_stated_relative_to_its_default():
    assert D.value_is_stated(False, True) and not D.value_is_stated(True, True)
    assert D.value_is_stated(True, False) and not D.value_is_stated(False, False)
    archived = _row(pattern_key="include_archived=False")
    assert D.row_stated(archived, {"include_archived": True}) == {"include_archived"}
    assert D.row_stated(archived, {"include_archived": False}) == frozenset()
    # leaves_unstated is about absence only: a flag stated at its default is still stated
    assert not D.leaves_unstated(_row(pattern_key="include_archived=True"), ["include_archived"])
    assert D.leaves_unstated(_row(pattern_key="include_archived:absent"), ["include_archived"])

    class Flags(BaseModel):
        include_archived: bool = True
        reason: Literal["a", "b"] = "a"

    assert D.choice_defaults({"c": F.read_fields(Flags)}) == {"c": {"include_archived": True, "reason": "a"}}


def test_a_value_is_held_only_when_the_row_does_not_name_it_not_given():
    assert not D.holds_value(_row(arguments={"x": "anything"}, not_given=["x"]), "x")
    assert D.holds_value(_row(arguments={"x": "Dune"}), "x") and not D.holds_value(_row(arguments={"x": None}), "x")


def test_the_extraction_view_drops_unusable_and_unvalidated_labels_and_the_intent_view_keeps_them():
    rows = [_row(text="a"), _row(text="b", extraction_unusable=["refused: x"]), _row(text="c", unvalidated="KeyError: w")]
    kept, counts = D.usable_for_extraction(rows)
    assert [r["text"] for r in kept] == ["a"] and (counts["label_usable"], counts["validated"]) == (2, 1)
    assert [r["text"] for r in D.usable_for_extraction(rows, keep_unvalidated=True)[0]] == ["a", "c"]
    assert [r["text"] for r in D.usable_for_intent(rows)[0]] == ["a", "b", "c"]


def test_distractor_rows_are_sampled_in_proportion_by_default_and_the_intent_view_has_no_fixed_cap():
    rows = [_row(text=f"p{i}", phrasing_id=f"p{i}") for i in range(30)]
    rows += [_row(text=f"d{i}", phrasing_id=f"d{i}", kind="distractor") for i in range(10)]
    sample = D.sample_per_command(rows, 20, 0)
    assert sum(r["kind"] == "distractor" for r in sample) == 5 and len(sample) == 20
    assert len(D.sample_for_intent(rows)[0]) == 40          # every distinct phrasing, no cap


def test_test_inputs_are_compared_unicode_aware():
    assert D.squash("ＣＡＦÉ Straße!") == D.squash("café STRASSE")


# ---------------------------------------------------------------- the framework's validation, labels and probe (2, 3, 9)

class _Workflow:
    """A stand-in workflow object with the one thing the validator below reads (a real loaded workflow would give it)."""
    known = {"A1": "#A1"}


class Checked(BaseModel):
    """Look up an order."""
    order_id: str = Field(examples=["A1", "B2"])

    @model_validator(mode="after")
    def known(self, info):
        workflow = info.context["workflow"]
        self.order_id = workflow.known[self.order_id] if self.order_id in workflow.known else self.order_id
        return self


def _phrasing(text):
    from fastworkflow.train.shared_utterances.phrasings import Phrasing
    return Phrasing("p1", text, "", "")


def test_a_validator_that_raises_keeps_the_row_marked_unvalidated_unless_the_caller_drops_it():
    fields = F.read_fields(Checked)
    pool = V.build_pool(fields, constraint_values=12)
    pattern = next(p for p in P.enumerate_patterns(fields) if p["order_id"].state == P.SLOT)
    rows, counts = FL.fill_phrasing("look_up", Checked, fields, pattern, _phrasing("show order {order_id}"), pool)
    assert rows and all(r.unvalidated.startswith("AttributeError") for r in rows)
    assert any(k.startswith("unvalidated (validator raised): AttributeError") for k in counts)
    with_workflow, _ = FL.fill_phrasing("look_up", Checked, fields, pattern, _phrasing("show order {order_id}"), pool,
                                        workflow=_Workflow())
    assert {r.arguments["order_id"] for r in with_workflow} == {"#A1", "B2"} and not any(r.unvalidated for r in with_workflow)
    assert [r.rewritten for r in with_workflow].count(True) == 1


def test_a_refused_row_stays_for_intent_and_the_probe_never_prunes_it():
    class Strict(BaseModel):
        """Return a book."""
        title: str = Field(examples=["Dune", "Emma"])

        @model_validator(mode="after")
        def never(self):
            import fastworkflow
            raise fastworkflow.Refused("no such title", field="title")

    from fastworkflow.train.shared_utterances import probe as PR
    fields = F.read_fields(Strict)
    pool = V.build_pool(fields, constraint_values=12)
    slot = next(p for p in P.enumerate_patterns(fields) if p["title"].state == P.SLOT)
    rows, counts = FL.fill_phrasing("give_back", Strict, fields, slot, _phrasing("return {title}"), pool)
    assert rows and all(r.extraction_unusable and r.extraction_unusable[0].startswith("refused") for r in rows)
    as_json = [r.to_json() for r in rows]
    assert D.usable_for_extraction(as_json)[0] == [] and len(D.usable_for_intent(as_json)[0]) == len(rows)
    kept, probes, pcounts = PR.probe_all(Strict, "give_back", fields, [slot], pool, fills=4)
    assert kept == [slot] and probes[slot.key()].intent_only and any(k.startswith("intent only") for k in pcounts)


def test_rows_of_unusual_shapes_carry_framework_labels_and_their_written_forms():
    fields = F.read_fields(Loan)
    pool = V.build_pool(fields, constraint_values=12)
    pattern = next(p for p in P.enumerate_patterns(fields, max_patterns=10 ** 6)       # the whole product
                   if p["title"].state == P.SLOT and p["due"].state == P.SLOT
                   and p["fee"].state == P.ABSENT and p["branch"].state == P.ABSENT)
    text = "lend " + ", ".join("{" + n + "}" for n, lv in pattern.levels if lv.state == P.SLOT)
    rows, counts = FL.fill_phrasing("lend", Loan, fields, pattern, _phrasing(text), pool, fills=4)
    assert rows
    for row in rows:
        assert row.arguments["title"] in row.text and row.value_formats["due"] == "%m/%d/%Y"
        # the extractor's labels: an Optional text is the text marker, a list factory None (labels.extraction_defaults)
        assert row.arguments["tags"] is None and row.arguments["fee"] == 0.0 and row.arguments["branch"] == "NOT_FOUND"
        absent = [n for n, lv in pattern.levels if lv.state == P.ABSENT]
        assert row.not_given == absent and row.to_json()["not_given"] == absent   # every absent one, default or not
        written = datetime.date.fromisoformat(row.arguments["due"]).strftime("%m/%d/%Y")
        assert written in row.text
    assert {r.arguments["title"] for r in rows} <= set(Loan.model_fields["title"].examples)
    assert "Cien años de soledad" in {r.arguments["title"] for r in rows} or 'The "Best" of A/B' in {r.arguments["title"] for r in rows}


def test_a_command_with_no_argument_gives_a_row_whose_label_is_empty():
    fields = F.read_fields(NoArguments)
    (pattern,) = P.enumerate_patterns(fields)
    rows, _ = FL.fill_phrasing("list_branches", NoArguments, fields, pattern, _phrasing("which branches are there?"),
                               V.build_pool(fields, constraint_values=12))
    assert [(r.text, r.arguments, r.pattern_key) for r in rows] == [("which branches are there?", {}, "")]


def test_a_required_unsupported_argument_gives_rows_unusable_for_extraction():
    class Exchange(BaseModel):
        """Exchange items of an order."""
        order_id: str = Field(examples=["#W1"])
        item_ids: list[str]

    fields = F.read_fields(Exchange)
    pattern = next(p for p in P.enumerate_patterns(fields) if p["order_id"].state == P.SLOT)
    rows, _ = FL.fill_phrasing("exchange", Exchange, fields, pattern, _phrasing("swap the items of {order_id}"),
                               V.build_pool(fields, constraint_values=12))
    assert rows and all("required argument no value can be written for: item_ids" in r.extraction_unusable for r in rows)
    assert D.usable_for_extraction([r.to_json() for r in rows])[0] == []


def test_the_frameworks_option_reader_reads_the_marks_and_refuses_what_it_refuses():
    class Marked(BaseModel):
        ticket: str = Field(json_schema_extra={"record_named_in_command_text": {"ignore": ["ticket"]}})
        owner: str = Field("", json_schema_extra={"copied_from_command_text": True})
        decided: bool = Field(False, json_schema_extra={"classifier_decides": True})

    ticket, owner, decided = F.read_fields(Marked)
    assert (ticket.mark, ticket.ignore, owner.mark, decided.classifier_decides) == ("record", ("ticket",), "copied", True)
    assert F.strip_ignore_words("the Printer ticket", ["ticket"]) == "the Printer"

    class Removed(BaseModel):
        kind: str = Field("a", json_schema_extra={"enum": ["a", "b"]})

    with pytest.raises(F.DeclarationRefused):
        F.read_fields(Removed)


def test_a_required_argument_left_out_is_labelled_with_the_frameworks_value_and_named_not_given():
    from fastworkflow.parameters.signatures import not_given_value

    class Reserve(BaseModel):
        """Reserve copies of a book."""
        title: str = Field(examples=["Cien años de soledad"])
        copies: int = Field(examples=[2, 3])

    fields = F.read_fields(Reserve)
    pattern = next(p for p in P.enumerate_patterns(fields) if p["title"].state == P.SLOT and p["copies"].state == P.ABSENT)
    rows, counts = FL.fill_phrasing("reserve", Reserve, fields, pattern, _phrasing("reserve {title}"), V.build_pool(fields, constraint_values=12))
    assert rows and all(r.not_given == ["copies"] for r in rows)
    assert {r.arguments["copies"] for r in rows} == {not_given_value(Reserve.model_fields["copies"])}
    # a pool value the runtime reads as "not given" is never written as a stated value
    marker = not_given_value(Reserve.model_fields["title"])
    pool = V.Pool({"title": [V.PoolValue(marker, V.PROPOSED)], "copies": [V.PoolValue(2, V.DECLARED)]})
    both = next(p for p in P.enumerate_patterns(fields) if p["title"].state == P.SLOT and p["copies"].state == P.SLOT)
    skipped, counts = FL.fill_phrasing("reserve", Reserve, fields, both, _phrasing("reserve {copies} of {title}"), pool)
    assert skipped == [] and counts["value the runtime reads as not given skipped: title"] == FL.FILLS_DEFAULT


def test_a_number_in_any_common_writing_is_never_quoted():
    policy = FL.QuotePolicy({"1": 1.0, "2-3": 1.0, "4+": 1.0}, bounds=(1, 3))
    for text in ("1.200,50", "1 200", "١٢٣", "12%"):
        assert policy("x", text, random.Random(0)) is None, text
    assert policy("x", "Ana Karenina, Vol. 2", random.Random(0)) == "'Ana Karenina, Vol. 2'"
