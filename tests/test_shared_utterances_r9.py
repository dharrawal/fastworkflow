"""Round 9 of the generic rewrite (bd fix-0iuo.23): three fixes, generic.

1. The command check: a check that reads (at least ``command_check_suspect_share`` of) a command's phrasings as other
   commands is suspect, reported and not applied to that command (``command_check.suspect_commands``, ``suspend``);
   its verdict filters the intent view, while the extraction view keeps a row the blind reader agreed on and records
   the verdict on the row (``Options.command_check_extraction``, ``command_check.EXTRACTION_RULES``).
2. Plan order under a budget (round 11: only a caller's budget cuts the full product): the plainest pattern, then every
   single-argument variation of it, then the 2-wise and 3-wise covers, cut from their end; the first two groups are
   never cut (``patterns.enumerate_patterns``), and what the plan leaves out is reported.
3. "Required argument not given" is an answer shape: (round 11) the product's patterns that hold a required argument
   absent, outside the stated-rate accounting, the writer told which argument to leave unsaid
   (``Options.required_not_given``, ``phrasings.WriterSettings.unsaid``); labelled what the framework's prompt says.

Fixtures: invented Inputs of a retail return desk, a library loan desk (a 40-member non-ASCII Literal, an int with a
default, an Optional date, quotes, slashes) and a clinic booking desk (a required int, date, flag and Literal), and the
framework's own retail example (copied at test time). No framework component is replaced; models are scripted
``complete(prompt) -> text``.

    bash tests/run_shared_utterances_tests.sh
"""
from __future__ import annotations

import datetime
import itertools
import json
import re
import shutil
from pathlib import Path
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.train.shared_utterances import blind_check as B
from fastworkflow.train.shared_utterances import command_check as CC
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import instructions as I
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


class BookVisit(BaseModel):
    """A clinic desk: book a visit (every argument required)."""
    patient: str = Field(description="the patient's file number", examples=["P-77/ä"])
    day: datetime.date = Field(description="the day of the visit")
    minutes: int = Field(description="how long the visit takes, in minutes")
    urgent: bool = Field(description="whether it is urgent")
    ward: Literal["north", "süd", "east"] = Field(description="which ward")


@pytest.fixture(scope="module")
def initialised():
    fastworkflow.init(env_vars={})


def _copy(name: str, tmp_path: Path) -> Path:
    dst = tmp_path / name
    shutil.copytree(Path(fastworkflow.__file__).resolve().parent / "examples" / name, dst,
                    ignore=shutil.ignore_patterns("___*", "__pycache__"))
    return dst


# ---------------------------------------------------------------- 2. the plan order under the cap

def _plain(fields):
    held = P.held_absent_names(fields)
    return tuple(P.levels_of(f, held_absent=f.name in held)[0] for f in fields)


def test_the_plan_opens_with_the_plainest_pattern_and_every_single_argument_variation():
    fields = F.read_fields(LoanBook)
    report: dict = {}
    patterns = P.enumerate_patterns(fields, max_patterns=60, report=report)     # round 11: a caller's budget
    assert report["strategy"] == "covers" and report["product"] > report["budget"]
    plain = _plain(fields)
    assert tuple(lv for _n, lv in patterns[0].levels) == plain            # round 11: every argument absent
    assert patterns[0]["branch"].state == P.ABSENT and patterns[0]["title"].state == P.ABSENT
    assert report["groups"]["single"] == 40 + 1 + 1 + 1 + 1             # branch: its 40 values; the four slots
    head = patterns[:1 + report["groups"]["single"]]
    for p in head[1:]:                                                    # exactly one argument off its plain level
        assert sum(lv != pl for (_n, lv), pl in zip(p.levels, plain)) == 1
    # every declared level of every argument is in the plan; whatever is not is reported by name
    assert report["levels_not_in_plan"] == []
    assert report["kept"] == len(patterns) <= report["budget"] and not report["budget_exceeded"]
    assert report["pairs_not_in_plan_count"] == len(report["pairs_not_in_plan"])


def test_the_budget_cuts_the_covers_from_their_end_and_never_the_first_two_groups():
    fields = F.read_fields(LoanBook)
    small, large = {}, {}
    a = P.enumerate_patterns(fields, max_patterns=50, report=small, seed=2)
    b = P.enumerate_patterns(fields, max_patterns=60, report=large, seed=2)
    assert len(a) == 50 and len(b) == 60 and b[:50] == a                  # the larger plan only adds at its end
    tiny: dict = {}
    c = P.enumerate_patterns(fields, max_patterns=5, report=tiny)
    head = 1 + tiny["groups"]["single"]
    assert len(c) == head > 5 and tiny["budget_exceeded"] and tiny["budget_exceeded_by"] == head - 5
    assert tiny["groups"]["two_wise"] == 0 and tiny["pairs_not_in_plan"]   # the pairs the budget left out, named
    assert all(" & " in p for p in tiny["pairs_not_in_plan"])


class Parcel(BaseModel):
    """A parcel counter: send a parcel (two wording arguments)."""
    size: Literal["S", "M"] = Field(default="S", description="the parcel's size")
    express: bool = Field(default=False, description="send it express")


def test_a_product_under_the_cap_is_whole_and_still_opens_plain():
    fields = F.read_fields(Parcel)
    report: dict = {}
    patterns = P.enumerate_patterns(fields, report=report)
    levels = [P.levels_of(f) for f in fields]
    assert report["strategy"] == "product" and len(patterns) == len(list(itertools.product(*levels)))
    assert tuple(lv for _n, lv in patterns[0].levels) == _plain(fields)
    assert report["levels_not_in_plan"] == [] and report["pairs_not_in_plan"] == []


# ---------------------------------------------------------------- 3. required argument not given



def test_a_not_given_row_is_labelled_what_the_frameworks_prompt_says_for_each_type():
    fields = F.read_fields(BookVisit)
    by = {f.name: f for f in fields}
    plain = dict(zip([f.name for f in fields], _plain(fields)))
    for name, field in by.items():
        pattern = P.Pattern(tuple((n, P.Level(P.ABSENT) if n == name else lv) for n, lv in plain.items()))
        values = {"patient": "P-77/ä", "day": "2026-03-01", "minutes": 30}
        got = P.expected_arguments(fields, pattern, values)
        assert got[name] == field.extraction_default                     # the framework's own not-given answer
        assert name in P.not_given_arguments(fields, pattern)
        assert G.shape_of(field, P.Level(P.ABSENT)) == G.NOT_GIVEN_SHAPE


def test_the_writer_is_told_which_required_argument_to_leave_unsaid_only_on_coverage_patterns():
    fields = F.read_fields(ReturnOrder)
    pattern = P.Pattern.from_key("order_id:absent|reason='damaged'|refund_to_card:absent|quantity:absent")
    normal = P.Pattern.from_key("order_id:slot|reason='damaged'|refund_to_card:absent|quantity:absent")
    ins = I.ENGLISH
    marker = ins.absent_arguments_line.split("{")[0].strip()
    told = PH.prompt_for("Shop/return", ReturnOrder.__doc__, fields, pattern, None, count=2,
                         settings=PH.WriterSettings(unsaid=tuple(P.required_absent(fields, pattern))))
    assert marker in told and "`order_id`" in told
    assert "`quantity`" not in told.split(marker)[1]                     # an optional absent one stays hidden
    plain = PH.prompt_for("Shop/return", ReturnOrder.__doc__, fields, normal, None, count=2,
                          settings=PH.WriterSettings(unsaid=tuple(P.required_absent(fields, normal))))
    assert marker not in plain                                            # an ordinary pattern: round 6's rule
    assert plain == PH.prompt_for("Shop/return", ReturnOrder.__doc__, fields, normal, None, count=2)


def test_the_blind_check_reads_a_required_argument_left_unsaid_as_not_given():
    fields = F.read_fields(ReturnOrder)
    pattern = P.Pattern.from_key("order_id:absent|reason='damaged'|refund_to_card:absent|quantity:absent")
    ok = {"order_id": B.NOT_STATED, "reason": "damaged", "refund_to_card": B.NOT_STATED, "quantity": B.NOT_STATED}
    assert B.verdict(fields, pattern, ok)["ok"]
    stated = {**ok, "order_id": "#W-2041/7"}                            # the writer stated it anyway: a misread
    v = B.verdict(fields, pattern, stated)
    assert not v["ok"] and [m["argument"] for m in v["mismatches"]] == ["order_id"]




# ---------------------------------------------------------------- 1. the command check

def _verdicts():
    out = {}
    for i in range(4):
        out[f"Shop/return|a{i}"] = {"verdict": CC.OTHER, "command": "Shop/return", "answer": "Shop/exchange",
                                    "alternatives": []}
    for i in range(4):
        v = CC.AGREE if i % 2 else CC.OTHER
        out[f"Desk/lend|b{i}"] = {"verdict": v, "command": "Desk/lend", "answer": "Desk/renew" if v == CC.OTHER
                                  else "Desk/lend", "alternatives": []}
    out["Desk/lend|b9"] = {"verdict": CC.UNANSWERED, "command": "Desk/lend", "answer": None, "alternatives": []}
    out["Desk/lend|b8"] = {"verdict": CC.NONE, "command": "Desk/lend", "answer": "none", "alternatives": []}
    return out


def test_a_check_that_reads_every_phrasing_of_a_command_as_another_is_suspect_and_not_applied():
    by_key = _verdicts()
    suspect = CC.suspect_commands(by_key, 1.0)
    assert set(suspect) == {"Shop/return"}
    assert suspect["Shop/return"]["read"] == 4 and suspect["Shop/return"]["read_as"] == {"Shop/exchange": 4}
    acts = CC.actions_of(by_key, policy=CC.default_policy("filter"))
    settled = CC.suspend(acts, by_key, suspect)
    assert all(settled[v][k] == CC.FLAG for v in ("intent", "extraction") for k in by_key if k.startswith("Shop/"))
    assert settled["intent"]["Desk/lend|b0"] == CC.DROP                  # an ordinary check still applies
    # the share is the caller's: 0.5 also suspends a check that reads half (and none counts as not agree)
    assert set(CC.suspect_commands(by_key, 0.5)) == {"Shop/return", "Desk/lend"}


def test_the_extraction_rule_filters_the_intent_view_only_by_default():
    with pytest.raises(ValueError):
        CC.default_policy("nope")
    with pytest.raises(ValueError):
        G.Options(command_check_extraction="nope")
    with pytest.raises(ValueError):
        G.Options(command_check_suspect_share=0)
    assert G.Options().command_check_extraction == "drop_none" and G.Options().command_check_suspect_share is None
    by_key = _verdicts()
    record = CC.actions_of(by_key, policy=CC.default_policy("record"))
    assert record["intent"]["Desk/lend|b0"] == CC.DROP and record["extraction"]["Desk/lend|b0"] == CC.FLAG
    assert record["extraction"]["Desk/lend|b8"] == CC.FLAG
    drop_none = CC.actions_of(by_key, policy=CC.default_policy("drop_none"))
    assert drop_none["extraction"]["Desk/lend|b8"] == CC.DROP and drop_none["extraction"]["Desk/lend|b0"] == CC.FLAG
    old = CC.actions_of(by_key, policy=CC.default_policy("filter"))
    assert old["extraction"]["Desk/lend|b0"] == CC.DROP


# ---------------------------------------------------------------- run level (retail example, scripted model)

TAGS = {"cancel_pending_order": "alpha", "get_order_details": "beta"}


class Scripted:
    """Proposals: records; writer: tagged plain requests; command reader: every ``alpha`` request read as the other
    command, ``beta`` requests alternately as their own and the other."""

    def __init__(self):
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        count = re.search(r"Answer with one JSON array of (\d+)", prompt)
        n = int(count.group(1)) if count else 6
        if prompt.startswith("You are preparing test data"):
            keys = re.search(r"each with exactly the keys (.+), and nothing else", prompt)
            if keys:
                names = json.loads("[" + keys.group(1) + "]")
                return json.dumps([{k: f"#Q{k[:2]}{i}x" for k in names} for i in range(n)])
            return json.dumps([f"#V{i}y" for i in range(n)])
        if prompt.startswith("You are writing test requests"):
            command = re.search(r"Command: (\S+)", prompt).group(1)
            slots = list(dict.fromkeys(re.findall(r"write a slot `\{(\w+)\}`", prompt)))
            return json.dumps([(f"please {TAGS.get(command, 'gamma')} case {i} " + " ".join("{" + s + "}" for s in slots)
                                ).strip() for i in range(n)])
        if prompt.startswith(I.ENGLISH.command_prompt.split("{")[0][:40]):
            requests = re.findall(r"^(\d+)\. (.*)$", prompt.split("Requests:")[-1], re.M)
            answer = {}
            for k, text in requests:
                if "alpha" in text:
                    answer[k] = ["get_order_details"]
                elif "beta" in text:
                    case = int(re.search(r"case (\d+)", text).group(1))
                    answer[k] = ["get_order_details" if case % 2 == 0 else "cancel_pending_order"]
                else:
                    answer[k] = []
            return json.dumps(answer)
        if "JSON object" in prompt[-300:]:
            return "{}"
        return "[]"


def test_a_run_suspends_a_suspect_check_records_verdicts_and_teaches_required_not_given(initialised, tmp_path):
    folder = _copy("retail_workflow", tmp_path)
    model = Scripted()
    out = tmp_path / "out"
    manifest = G.generate(folder, out, complete=model, model_id="s9",
                          options=G.Options(commands=("cancel_pending_order", "get_order_details"), blind_check=False,
                                            fills=2, phrasings_per_pattern=2, validate=False, keep_unvalidated=True,
                                            command_check_suspect_share=1.0))   # an option since bd fix-0iuo.24 G1
    cc = manifest["command_check"]
    assert cc["run"] and set(cc["suspect"]["commands"]) == {"cancel_pending_order"}
    assert cc["extraction_rule"] == "drop_none"
    entry = manifest["commands"]["cancel_pending_order"]
    assert entry["command_check_suspect"]["read_as"] == {"get_order_details": entry["command_check_suspect"]["read"]}
    rows = [json.loads(line) for line in (out / G.ROWS_FILE).read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["kind"] != "agent"]          # round 11: part A rows are not command-checked
    assert rows and all(r.get("command_check", {}).get("verdict") for r in rows)
    assert all(r["command_check"].get("suspect") for r in rows if r["command"] == "cancel_pending_order")
    intent = [json.loads(line) for line in (out / G.INTENT_FILE).read_text(encoding="utf-8").splitlines()]
    extraction = [json.loads(line) for line in (out / G.EXTRACTION_FILE).read_text(encoding="utf-8").splitlines()]
    # the suspect command is in both views; the other one's "other" readings leave the intent view only
    assert any(r["command"] == "cancel_pending_order" for r in intent)
    assert any(r["command"] == "cancel_pending_order" for r in extraction)
    others = {r["phrasing_id"] for r in rows if r["command"] == "get_order_details"
              and r["command_check"]["verdict"] == CC.OTHER}
    assert others and not any(r["phrasing_id"] in others for r in intent)
    assert any(r["phrasing_id"] in others for r in extraction)
    assert R.LOSS_COMMAND_CHECK not in manifest["views"]["extraction"]["funnel"]["by_reason"]
    report = (out / G.AUTHOR_REPORT_FILE).read_text(encoding="utf-8")
    assert "## Command checks that read a command's phrasings as other commands" in report
    assert "`cancel_pending_order`" in report and "the check was NOT applied" in report
    # 3: every required argument has its "not given" rows, told to the writer, outside the rate accounting
    for name in ("cancel_pending_order", "get_order_details"):
        e = manifest["commands"][name]
        assert e["rows"]["not_given_coverage"]["extraction"] > 0
        assert e["coverage"]["rows_by_shape"]["order_id=not given"] > 0
        assert e["stated_rates"]["arguments"]["order_id"]["rate"] == 1.0
        assert e["plan"]["minimum_only"] > 0
    marker = I.ENGLISH.absent_arguments_line.split("{")[0].strip()
    told = [p for p in model.prompts if p.startswith("You are writing test requests") and marker in p]
    assert told and all("`order_id`" in p or "`reason`" in p for p in told)
    assert manifest["settings"]["required_not_given"]["value"] == "named"


