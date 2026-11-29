"""Round 8 generator fixes (bd fix-0iuo.23).

1. Coverage of declared answer shapes: every choice value, both flag states, given / not given of an optional argument
   (``generate.answer_shapes``, from declarations only) is planned (every enumerated pattern written), asked again when
   the view lacks it (round 11: the coverage loop replaced the top-up's carriers), and reported with the stage that
   lost it when it still has no row (``coverage_report``).
2. The blind check: per argument level, how many rows passed and how often the reader agreed on THAT argument
   (``_blind_by_level``); a check that refuses every row of a declared value is reported as suspect, with why.
3. Targets: a required argument is stated in every row unless recordings show a rate; an optional one at the day-zero
   rate; a choice's values uniform unless recordings show shares (``_answer_targets``; ``harvest.StatisticsRules`` now
   uses a recorded statistic as soon as one call shows it).
4. The pair target is the framework's ``extraction_answer`` byte for byte; an absent required choice is labelled what
   the framework's prompt says (None).

Fixtures: invented Inputs of a retail return desk and a library loan desk (a 40-member non-ASCII Literal, an int with a
default, an Optional date, a flag defaulting True, quotes, slashes), a list field, and the framework's own retail
example (copied at test time). No framework component is replaced; models are scripted ``complete(prompt) -> text``.

    bash tests/run_shared_utterances_tests.sh
"""
from __future__ import annotations

import collections
import datetime
import json
import re
import shutil
from pathlib import Path
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import harvest as H
from fastworkflow.train.shared_utterances import instructions as I
from fastworkflow.train.shared_utterances import labels as L
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import phrasings as PH
from fastworkflow.train.shared_utterances import report as R

BRANCHES = tuple(f"Zweigstelle {i:02d}" for i in range(40))


class ReturnOrder(BaseModel):
    """A retail return desk: send some lines of an order back."""
    order_id: str = Field(description="the order's number, such as the one on the receipt", examples=["#W-2041/7"])
    reason: Literal["damaged", "wrong size", "no longer needed"] = Field(description="why it goes back")
    refund_to_card: bool = Field(default=True, description="refund to the card that paid")
    quantity: Optional[int] = Field(default=None, description="how many units")


class LoanBook(BaseModel):
    """A library loan desk: lend a book to a member."""
    title: str = Field(description="the book's title", examples=['Über "Bäume", Band 2/3'])
    member_card: str = Field(description="the member's card number", examples=["LC-00917"])
    branch: Literal[BRANCHES] = Field(default="Zweigstelle 00", description="the branch lending it")   # type: ignore[valid-type]
    copies: int = Field(default=0, description="how many copies; 0 when not said")
    due: Optional[datetime.date] = Field(default=None, description="the day it is due back")


class Shelve(BaseModel):
    """A shelf desk: put books on shelves (a list field the generator cannot write)."""
    shelf: Optional[Literal["A", "B"]] = Field(default=None, description="which shelf")
    titles: Optional[list[str]] = Field(default=None, description="the titles to shelve")


@pytest.fixture(scope="module")
def initialised():
    fastworkflow.init(env_vars={})


def _copy(name: str, tmp_path: Path) -> Path:
    dst = tmp_path / name
    shutil.copytree(Path(fastworkflow.__file__).resolve().parent / "examples" / name, dst,
                    ignore=shutil.ignore_patterns("___*", "__pycache__"))
    return dst


# ---------------------------------------------------------------- 3. the answer targets

def test_a_required_argument_is_stated_an_optional_one_at_the_day_zero_rate_and_values_are_uniform():
    targets, basis = G._answer_targets({"Shop/return": F.read_fields(ReturnOrder),
                                        "Desk/lend": F.read_fields(LoanBook)}, None, 0.5)
    shop = targets["Shop/return"]
    assert shop["order_id"] == 1.0 and shop["reason"] == 1.0                    # required: every row
    assert shop["refund_to_card"] == 0.5 and shop["quantity"] == 0.5            # optional: day_zero_stated_rate
    assert {k: v for k, v in shop.items() if "=" in k} == {G.value_feature("reason", v): round(1 / 3, 6)
                                                            for v in ("damaged", "wrong size", "no longer needed")}
    assert basis["Shop/return"]["order_id"]["stated"] == R.BASIS_REQUIRED and not basis["Shop/return"]["order_id"]["recorded"]
    assert basis["Shop/return"]["quantity"]["stated"] == R.BASIS_OPTIONAL.format(rate=0.5)
    lend = targets["Desk/lend"]
    # the default branch is not a stated value: the 39 others share the optional rate
    values = {k: v for k, v in lend.items() if k.startswith("branch=")}
    assert len(values) == 39 and G.value_feature("branch", "Zweigstelle 00") not in values
    assert all(v == round(0.5 / 39, 6) for v in values.values())
    assert basis["Desk/lend"]["branch"]["values"] == R.BASIS_VALUES_UNIFORM.format(n=39)


def test_recorded_rates_and_shares_replace_the_declared_basis_and_one_call_is_enough():
    assert H.StatisticsRules().min_rate_calls == 1 and H.StatisticsRules(max_rate_se=0.05).min_rate_calls == 100
    statistics = {"commands": {"Shop/return": {"calls": 8, "arguments": {
        "order_id": {"stated_rate": {"calls": 8, "stated": 6, "rate": 0.75, "used": True}},
        "reason": {"stated_rate": {"calls": 8, "stated": 8, "rate": 1.0, "used": True},
                   "choice_weights": {"calls": 8, "counts": {"damaged": 6, "wrong size": 2, "no longer needed": 0},
                                      "used": True}},
        "quantity": {"stated_rate": {"calls": 0, "stated": 0, "rate": None, "used": False}}}}}}
    targets, basis = G._answer_targets({"Shop/return": F.read_fields(ReturnOrder)}, statistics, 0.5, recorded_shares=True)
    t = targets["Shop/return"]
    assert t["order_id"] == 0.75 and basis["Shop/return"]["order_id"]["recorded"]
    assert basis["Shop/return"]["order_id"]["stated"] == R.BASIS_RECORDED.format(stated=6, calls=8)
    # bd fix-0iuo.24 H1: a declared value with no recorded call is never zeroed: the rule of succession (+1 per value)
    assert t[G.value_feature("reason", "damaged")] == round(7 / 11, 6)
    assert t[G.value_feature("reason", "no longer needed")] == round(1 / 11, 6) > 0
    assert basis["Shop/return"]["reason"]["zero_guard"] == ["values"]
    assert t["quantity"] == 0.5 and not basis["Shop/return"]["quantity"]["recorded"]     # no call: the basis




def test_the_plan_writes_every_pattern_and_spreads_a_choices_values():
    fields = F.read_fields(ReturnOrder)
    targets, _ = G._answer_targets({"c": fields}, None, 0.5)
    patterns = P.enumerate_patterns(fields)
    minimum = [p.key() for p in patterns if P.required_absent(fields, p)]       # round 11: in the product, minimum only
    counts, plan = G.plan_phrasings(fields, patterns, targets["c"], 6 * len(patterns), fills=6, min_rows=1,
                                    minimum_only=minimum)
    assert min(counts.values()) >= 1 and plan["min_rows"] == 1 and plan["minimum_only"] == len(minimum)
    assert sum(counts.values()) == 6 * len(patterns)
    for v in ("damaged", "wrong size", "no longer needed"):
        assert abs(plan["arguments"][G.value_feature("reason", v)]["planned"] - 1 / 3) < 0.05
    assert plan["unreachable"]["order_id"] == "every_pattern_states_it"




# ---------------------------------------------------------------- 1. declared answer shapes and coverage

def test_answer_shapes_come_from_the_declarations_only():
    shapes = G.answer_shapes(F.read_fields(ReturnOrder))
    assert shapes == [("order_id", "given"), ("order_id", "not given"), ("reason", "damaged"), ("reason", "wrong size"),
                      ("reason", "no longer needed"), ("reason", "not given"), ("refund_to_card", "true"),
                      ("refund_to_card", "false"), ("quantity", "given"), ("quantity", "not given")]   # round 9: required too
    lend = dict(collections.Counter(a for a, _ in G.answer_shapes(F.read_fields(LoanBook))))
    assert lend == {"title": 2, "member_card": 2, "branch": 40, "copies": 2, "due": 2}    # the default branch is a value
    shelve = G.answer_shapes(F.read_fields(Shelve))
    assert ("shelf", "not given") in shelve and ("titles", "given") in shelve
    flag = next(f for f in F.read_fields(ReturnOrder) if f.name == "refund_to_card")
    assert G.shape_of(flag, P.Level(P.ABSENT)) == "true"          # an absent flag teaches its default


def _row(pattern: P.Pattern, *, ok=True, misread=(), pid="p", command="c", unusable=()):
    check = {"reader": R.BLIND, "ok": ok, **({"misread": list(misread)} if misread else {})}
    return {"command": command, "pattern_key": pattern.key(), "phrasing_id": pid, "kind": "plain",
            "text": pid, "arguments": {}, "not_given": [], "blind_check": check,
            "extraction_unusable": list(unusable) if unusable else
            ([f"{R.BLIND}: {R.MISREAD} {', '.join(misread)}"] if not ok else [])}




def test_a_blind_check_that_refuses_every_row_of_a_value_is_reported_with_why():
    fields = F.read_fields(ReturnOrder)
    never = P.Pattern.from_key("order_id:slot|reason='wrong size'|refund_to_card:absent|quantity:absent")
    beside = P.Pattern.from_key("order_id:slot|reason='damaged'|refund_to_card=False|quantity:slot")
    fine = P.Pattern.from_key("order_id:slot|reason='no longer needed'|refund_to_card:absent|quantity:absent")
    rows = ([_row(never, ok=False, misread=["reason"], pid=f"n{i}") for i in range(2)]
            + [_row(beside, ok=False, misread=["quantity"], pid=f"b{i}") for i in range(3)]
            + [_row(fine, pid="f")])
    table, suspect = G._blind_level_report(fields, G._blind_by_level(rows))
    assert suspect["reason='wrong size'"]["reason"] == R.SUSPECT_NEVER_READ.format(read=2)
    assert suspect["reason='damaged'"]["agreed"] == 3 and "quantity" in suspect["reason='damaged'"]["reason"]
    assert "reason='no longer needed'" not in suspect
    assert table["reason 'damaged'"] == {"read": 3, "passed": 0, "agreed": 3, "pass_rate": 0.0, "agreement": 1.0}
    assert table["refund_to_card False"]["agreed"] == 3                 # misread rows of OTHER arguments still agree


def test_the_coverage_report_names_the_stage_that_lost_each_shape():
    fields = F.read_fields(ReturnOrder)
    command = G.Command("Shop/return", None, ReturnOrder, None, ReturnOrder.__doc__, (), False, ("Shop",), fields)
    state = G._State(command)
    p_ok = P.Pattern.from_key("order_id:slot|reason='damaged'|refund_to_card:absent|quantity:slot")
    p_writer = P.Pattern.from_key("order_id:slot|reason='wrong size'|refund_to_card=False|quantity:absent")
    p_misread = P.Pattern.from_key("order_id:slot|reason='no longer needed'|refund_to_card:absent|quantity:absent")
    state.patterns = [p_ok, p_writer, p_misread]
    state.writer_refusals[p_writer.key()].update({PH.IMPOSSIBLE: 4})
    ok = _row(p_ok, pid="ok")
    state.rows = [ok] + [_row(p_misread, ok=False, misread=["reason"], pid=f"m{i}") for i in range(2)]
    asked = {p_ok.key(): 2, p_writer.key(): 4, p_misread.key(): 2}
    cov = G.coverage_report(fields, state, {G.D.row_id(ok)}, None, asked)
    assert cov["zero"]["reason=wrong size"]["stage"] == "writer"
    assert PH.IMPOSSIBLE.replace("_", " ") in cov["zero"]["reason=wrong size"]["reason"]
    entry = cov["zero"]["reason=no longer needed"]
    assert entry["stage"] == R.LOSS_MISREAD and entry["this_argument_misread"] == 2
    assert entry["reason"] == R.SHAPE_MISREAD_SELF.format(n=2, of=2, argument="reason", shape="no longer needed")
    assert cov["zero"]["refund_to_card=false"]["stage"] == "writer"
    assert cov["rows_by_shape"]["reason=damaged"] == 1 and cov["joint_shapes"] == 1
    assert cov["declared"] == 10 and cov["with_rows"] == 4                # order_id, damaged, true (absent), quantity
    assert cov["shape_pairs"]["realised"] == 6


# ---------------------------------------------------------------- run-level: retail, the coverage loop and pairs

def test_a_run_asks_a_missing_value_again_states_required_arguments_and_writes_the_frameworks_answer(initialised,
                                                                                                     tmp_path):
    folder = _copy("retail_workflow", tmp_path)
    seen: collections.Counter = collections.Counter()

    def model(prompt: str) -> str:
        count = re.search(r"Answer with one JSON array of (\d+)", prompt)
        n = int(count.group(1)) if count else 6
        if prompt.startswith("You are preparing test data"):
            keys = re.search(r"each with exactly the keys (.+), and nothing else", prompt)
            if keys:
                return json.dumps([{k: f"#X{i}y" for k in json.loads("[" + keys.group(1) + "]")} for i in range(n)])
            return json.dumps([f"#X{i}y" for i in range(n)])
        if prompt.startswith("You are writing test requests"):
            slots = list(dict.fromkeys(re.findall(r"write a slot `\{(\w+)\}`", prompt)))
            block = prompt.split("An example request")[0]
            seen[block] += 1
            if "the value 'no longer needed'" in block and seen[block] == 1:      # the first round refuses it
                return json.dumps([{"impossible": "x"}] * n)
            return json.dumps([f"cancel it, case {seen[block]}-{i} " + " ".join("{" + s + "}" for s in slots)
                               for i in range(n)])
        return "[]"

    out = tmp_path / "out"
    manifest = G.generate(folder, out, complete=model, model_id="m",
                          options=G.Options(commands=("cancel_pending_order",), blind_check=False, command_check=False,
                                            fills=2, phrasings_per_pattern=2))
    entry = manifest["commands"]["cancel_pending_order"]
    # round 11: the coverage loop writes the pattern its first round left empty again
    assert any("reason='no longer needed'" in key for key in entry["regenerated"])
    assert entry["coverage"]["zero"] == {} and entry["coverage"]["rows_by_shape"]["reason=no longer needed"] > 0
    rows = [json.loads(line) for line in (out / G.EXTRACTION_FILE).read_text(encoding="utf-8").splitlines()]
    # required: stated in every row of the rate accounting; round 9 adds the "not given" coverage rows apart
    assert entry["stated_rates"]["arguments"]["order_id"]["rate"] == 1.0
    cover = [r for r in rows if "order_id" in r["not_given"]]
    assert cover and len(cover) == entry["rows"]["not_given_coverage"]["extraction"]
    assert manifest["settings"]["answer_target_basis"]["value"]["cancel_pending_order"]["order_id"]["stated"] == \
        R.BASIS_REQUIRED
    assert manifest["views"]["extraction"]["coverage"]["shapes_without_rows"] == 0
    from fastworkflow.parameters.signatures import extraction_answer
    pairs = [json.loads(line) for line in (out / G.PAIRS_FILE).read_text(encoding="utf-8").splitlines()]
    commands = {c.name: c for c in G.load_workflow(folder)[0]}
    for pair in pairs:
        values = {k: v for k, v in json.loads(pair["target"]).items() if k != "reasoning"}
        assert pair["target"] == extraction_answer(commands[pair["command"]].input_model, values)   # byte for byte
    report = manifest["views"]["pairs"]
    assert report["answer_builder"] == R.ANSWER_BUILDER and report["targets_multi_line"] == len(pairs)


# ---------------------------------------------------------------- the writer's checks reach a prompt as instructions

def test_a_writer_check_is_described_by_the_instructions_and_parse_refusals_are_never_shown():
    assert I.ENGLISH.check_text(PH.MISSING_SLOT) == I.ENGLISH.check_missing_slot
    assert I.ENGLISH.check_text("scaffolding:argument_label") == I.ENGLISH.check_scaffolding
    assert I.ENGLISH.check_text("something new") == I.ENGLISH.check_other
    assert {PH.NO_JSON, PH.NOT_A_STRING, PH.IMPOSSIBLE, PH.MORE_THAN_ASKED} == PH.PARSE_REFUSALS
    text = " ".join(I.ENGLISH.check_text(r) for r in (PH.EMPTY, PH.SLOT_FOR_ABSENT, PH.UNKNOWN_SLOT, PH.REPEATED_SLOT,
                                                     PH.MISSING_SLOT, PH.BRACES_LEFT, PH.AFTER_NAME_NOT_LAST,
                                                     PH.EXAMPLE_COPIED, PH.STYLE_WORD_COPIED, PH.DUPLICATE))
    assert "_" not in text


# ---------------------------------------------------------------- 4. an absent required choice: what the prompt says

def test_an_absent_required_choice_is_labelled_what_the_frameworks_prompt_says(initialised):
    from fastworkflow.parameters.signatures import extraction_answer, extraction_signature
    signature = extraction_signature(ReturnOrder)
    assert "otherwise return None" in signature.__doc__           # the framework's instruction for a missing value
    assert "Default value" not in signature.output_fields["reason"].json_schema_extra["desc"]
    assert L.target(ReturnOrder, {"order_id": "#A1"})["reason"] is None
    answer = json.loads(extraction_answer(ReturnOrder, L.target(ReturnOrder, {"order_id": "#A1"})))
    assert answer["reason"] is None and answer["order_id"] == "#A1"


# ---------------------------------------------------------------- 2. the writer may be told what a request leaves out

def test_the_writer_is_told_the_absent_arguments_only_under_the_named_rule():
    fields = F.read_fields(LoanBook)
    pattern = P.Pattern.from_key("title:slot|member_card:slot|branch:absent|copies:absent|due:absent")
    hidden = PH.prompt_for("lend", LoanBook.__doc__, fields, pattern, None)
    named = PH.prompt_for("lend", LoanBook.__doc__, fields, pattern, None,
                          settings=PH.WriterSettings(absent_arguments="named"))
    assert "`branch`" not in hidden and "`due`" not in hidden                  # round 6's rule is the default
    line = next(x for x in named.splitlines() if x.startswith(I.ENGLISH.absent_arguments_line.strip()[:20]))
    assert all(f"`{n}`" in line for n in ("branch", "copies", "due")) and "`title`" not in line
    assert "the day it is due back" in line                                    # the declared description, not a marker
    with pytest.raises(ValueError):
        G.Options(absent_arguments="shown")




# ---------------------------------------------------------------- the framework's settings file names the examples

def test_splitter_examples_follow_the_frameworks_settings_file_and_a_removed_spelling_is_an_error(tmp_path):
    from fastworkflow.agent import workflow_agent
    from fastworkflow.train.shared_utterances import register as REG
    wf = tmp_path / "desk"
    (wf / "_commands").mkdir(parents=True)
    (wf / "_commands" / workflow_agent.WORKFLOW_FILE).write_text(
        'class Context:\n    split_examples = [("lend Dune and shelve Emma", ["lend Dune", "shelve \\"Emma\\""])]\n',
        encoding="utf-8")
    found = REG.splitter_examples(wf)
    assert found.texts == ("lend Dune", 'shelve "Emma"') and found.path.endswith(workflow_agent.WORKFLOW_FILE)
    old = tmp_path / "old_spelling"                  # a fresh folder: the framework may keep a folder's settings
    (old / "_commands").mkdir(parents=True)
    (old / "_commands" / "_split.py").write_text("split_examples = []\n", encoding="utf-8")
    with pytest.raises(REG.SplitFileError):
        REG.splitter_examples(old)
