"""Round 11 (bd fix-0iuo.25): the redesign of the shared utterance generator.

1. Enumeration: every combination of argument STATES, required and optional alike; the full product by default (ONE
   default, ``enumerate_patterns`` and ``Options`` agree); a CALLER's budget keeps the plainest pattern and every
   single-argument variation, then a 2-wise and a 3-wise cover, and reports what was left out.
2. Frequency apart from existence: every pattern its minimum of rows; the rest by the targets or uniform; a "required
   argument not given" pattern covered by its minimum, never allowed to dominate.
3. Part A: agent-format rows built in code with exact labels, only for the forms the framework's parsers leave to the
   extraction model; extraction view only.
4. The writer: ONE example request per call, the unused seeds first, one that writes no argument the pattern holds
   absent preferred, else told what to leave out; the docstring's first sentence when there is no seed.
5. Verification: the code check (given values written, no other pool value written), then a reader for what code
   cannot judge (the LLM reader, or a decision model with neutral, given or calibrated thresholds).
6. Personas: style variations of passed rows from the framework's persona machinery, verified again.
7. The coverage loop: a pattern below its minimum is written again, up to the recorded attempt limit; generator-side
   losses are not.

Fixtures are invented domains unlike the one the package was first run on (a ferry ticket desk, a bakery order desk, a
greenhouse log), with unusual shapes (a flag whose default is True, a required int, a date, an Optional, non-ASCII
values), and the framework's own library and retail examples at run level with scripted models. No framework component
is replaced; models are scripted ``complete(prompt) -> text`` callables.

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
from fastworkflow.train.shared_utterances import agent_rows as AR
from fastworkflow.train.shared_utterances import blind_check as B
from fastworkflow.train.shared_utterances import dataset as D
from fastworkflow.train.shared_utterances import decision_reader as DR
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import instructions as I
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import phrasings as PH
from fastworkflow.train.shared_utterances import report as R
from fastworkflow.train.shared_utterances import value_pool as V
from fastworkflow.train.shared_utterances import variations as VA
from fastworkflow.train.shared_utterances import verify as VF


class BookCrossing(BaseModel):
    """A ferry ticket desk: book one crossing."""
    route: str = Field(description="the route, from one port to another", examples=["Åbo–Mariehamn"])
    sail_on: datetime.date = Field(description="the day of the crossing")
    cabin: Literal["deck", "inner", "sea view"] = Field(default="deck", description="which cabin class")
    with_car: bool = Field(default=False, description="a car travels along")
    meal: bool = Field(default=True, description="the meal on board is included")


class OrderLoaves(BaseModel):
    """A bakery order desk: order loaves for a day."""
    loaf: str = Field(description="the kind of loaf", examples=["Roggenbrot", "pain de campagne"])
    count: int = Field(description="how many loaves", ge=1, le=40)
    note: Optional[str] = Field(default=None, description="a note for the baker")


class LogWatering(BaseModel):
    """A greenhouse log: record a watering."""
    bed: str = Field(description="the bed's code")
    litres: float = Field(description="litres given")
    misted: bool = False
    by: Optional[str] = None
    when: Optional[datetime.date] = None


@pytest.fixture(scope="module")
def initialised():
    fastworkflow.init(env_vars={})


def _copy(name: str, tmp_path: Path) -> Path:
    dst = tmp_path / name
    shutil.copytree(Path(fastworkflow.__file__).resolve().parent / "examples" / name, dst,
                    ignore=shutil.ignore_patterns("___*", "__pycache__"))
    return dst


class Scripted:
    """A scripted model for whole runs: proposals, a writer that writes every slot, a reader that reads every
    argument as not stated, a command reader that agrees, a variation writer that keeps the slots."""

    def __init__(self, writer=None, reader=None):
        self.prompts: list[str] = []
        self.writer, self.reader = writer, reader

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        count = re.search(r"Answer with one JSON array of (\d+)", prompt)
        n = int(count.group(1)) if count else 6
        if prompt.startswith(I.ENGLISH.proposal_intro):
            keys = re.search(r"each with exactly the keys (.+), and nothing else", prompt)
            if keys:
                return json.dumps([{k: f"Qz{k[:2]}{i}x" for k in json.loads("[" + keys.group(1) + "]")}
                                   for i in range(n)])
            return json.dumps([f"Qz{i}y" for i in range(n)])
        if prompt.startswith("You are writing test requests"):
            slots = list(dict.fromkeys(re.findall(r"write a slot `\{(\w+)\}`", prompt)))
            if self.writer is not None:
                return json.dumps(self.writer(prompt, slots, n))
            return json.dumps([f"please handle case {i} " + " ".join("{" + s + "}" for s in slots) for i in range(n)])
        if prompt.startswith("You are rewriting test requests"):
            return json.dumps(["kindly, " + t for t in re.findall(r"Request: (.*)", prompt)])
        if prompt.startswith("You are checking what requests say"):
            k = len(re.findall(r"^\d+\. ", prompt.split("Requests:")[1], re.M))
            names = re.findall(r"^- `(\w+)`", prompt.split("Requests:")[0], re.M)
            if self.reader is not None:
                return self.reader(prompt, k, names)
            return json.dumps({str(i + 1): {nm: {"words": "", "value": None} for nm in names} for i in range(k)})
        if prompt.startswith("Users send requests"):
            k = len(re.findall(r"^\d+\. ", prompt.split("Requests:")[1], re.M))
            return json.dumps({str(i + 1): [] for i in range(k)})
        return "[]"


# ---------------------------------------------------------------- 1. enumeration

def test_the_full_product_is_the_one_default_and_holds_required_arguments_absent():
    fields = F.read_fields(BookCrossing)
    report: dict = {}
    patterns = P.enumerate_patterns(fields, report=report)
    levels = [P.levels_of(f) for f in fields]
    assert len(patterns) == len(list(itertools.product(*levels))) == report["product"] == report["kept"] == 2 * 2 * 4 * 3 * 3
    assert report["strategy"] == "product" and report["left_out"] == 0 and report["budget"] is None
    # ONE default for the budget, here and in the Options; the cap formula and its options are gone
    import inspect
    assert inspect.signature(P.enumerate_patterns).parameters["max_patterns"].default is None is G.Options().max_patterns
    for gone in ("CAP_RULES", "pattern_cap", "not_given_names", "holds_not_given", "_pairwise", "_cover_order"):
        assert not hasattr(P, gone), gone
    for gone in ("pattern_cap_rule", "pattern_cap_scale", "top_up", "coverage_top_up", "stated_rate_tolerance",
                 "regenerate", "writer_forms", "value_match", "min_phrasings_per_pattern"):
        assert gone not in G.Options.__dataclass_fields__ and gone not in R.SETTING_BASIS, gone
    # required and optional alike: the required ones are held absent too ("required argument not given")
    absent = {n for p in patterns for n in P.required_absent(fields, p)}
    assert absent == {"route", "sail_on"} and report["required_absent_patterns"] == len(patterns) - 4 * 3 * 3
    assert tuple(lv for _n, lv in patterns[0].levels) == tuple(P.Level(P.ABSENT) for _ in fields)   # the plainest


def test_a_callers_budget_keeps_the_plainest_and_single_variations_then_two_and_three_wise_covers():
    fields = F.read_fields(LogWatering)
    report: dict = {}
    head = 1 + sum(len(P.levels_of(f)) - 1 for f in fields)
    patterns = P.enumerate_patterns(fields, max_patterns=head + 6, report=report, seed=4)
    assert len(patterns) == head + 6 and report["strategy"] == "covers"
    assert report["groups"]["plain"] + report["groups"]["single"] == head
    assert report["groups"]["two_wise"] + report["groups"]["three_wise"] == 6
    assert report["left_out"] == report["product"] - len(patterns)
    big: dict = {}
    wide = P.enumerate_patterns(fields, max_patterns=report["product"] - 1, report=big, seed=4)
    assert big["pairs_not_in_plan_count"] == 0 and big["triples_not_in_plan_count"] == 0     # both covers fit
    assert big["groups"]["three_wise"] > 0 and len(wide) < big["product"]
    assert P.enumerate_patterns(fields, max_patterns=head + 6, seed=4) == patterns          # reproducible
    with pytest.raises(ValueError):
        P.enumerate_patterns(fields, max_patterns=0)


# ---------------------------------------------------------------- 2. frequency apart from existence

def test_every_pattern_gets_its_minimum_and_a_required_absent_pattern_only_that():
    fields = F.read_fields(OrderLoaves)
    patterns = P.enumerate_patterns(fields)
    targets, _ = G._answer_targets({"c": fields}, None)
    minimum = [p.key() for p in patterns if P.required_absent(fields, p)]
    counts, plan = G.plan_phrasings(fields, patterns, targets["c"], 4 * len(patterns), fills=3, min_rows=1,
                                    minimum_only=minimum)
    assert all(counts[p.key()] >= 1 for p in patterns) and all(counts[k] == 1 for k in minimum)
    rest = [p.key() for p in patterns if p.key() not in minimum]
    assert sum(counts[k] for k in rest) == 4 * len(patterns) - len(minimum)
    assert plan["arguments"]["loaf"]["planned"] == 1.0 and plan["arguments"]["count"]["planned"] == 1.0
    # beyond the minimum the optional note is uniform over its levels (absent, given): half the rated rows
    assert abs(plan["arguments"]["note"]["planned"] - 0.5) < 0.05
    # a minimum of rows asks the phrasings that give it: a pattern with no slot gives one row per phrasing
    none_slot = next(p for p in patterns if not any(lv.state == P.SLOT for _n, lv in p.levels))
    more, _ = G.plan_phrasings(fields, patterns, targets["c"], 0, fills=3, min_rows=4)
    assert more[none_slot.key()] == 4 and all(v >= 2 for v in more.values())


# ---------------------------------------------------------------- 3. part A

def test_part_a_builds_only_the_agent_forms_that_reach_the_extraction_model_with_exact_labels(initialised):
    fields = F.read_fields(OrderLoaves)
    pool = V.Pool({"loaf": [V.PoolValue("Roggenbrot", V.DECLARED), V.PoolValue("pain de campagne", V.DECLARED)],
                   "count": [V.PoolValue(12, V.DECLARED)],
                   "note": [V.PoolValue("ohne Kümmel", V.DECLARED)]}, {})
    patterns = P.enumerate_patterns(fields)
    rows, rec = AR.build("Bakery/order", OrderLoaves, fields, patterns, pool, validate_rows=False,
                         quota={p.key(): len(AR.FORMS) for p in patterns})
    from fastworkflow.parameters import fill
    assert rows and all(fill.fill_from_agent_text(r.text, OrderLoaves, "Bakery/order") is None for r in rows)
    assert rec["bound_in_code"].get("xml", 0) >= 1                   # every tag present: bound in code, not built
    assert set(rec["built"]) <= set(AR.FORMS) and sum(rec["built"].values()) == len(rows)
    for r in rows:
        assert r.kind == AR.KIND and r.text.startswith("order ")       # the command word stays, as the agent sends it
        pattern = P.Pattern.from_key(r.pattern_key)
        for f in fields:
            if pattern[f.name].state == P.ABSENT:
                assert f.name in r.not_given and r.arguments[f.name] == f.extraction_default
            else:
                assert str(r.arguments[f.name]) in r.text            # exact by construction
    forms = {r.style for r in rows}
    assert forms == {"xml", "key_value", "name_value"}
    kv = next(r for r in rows if r.style == "key_value" and r.not_given)
    assert all(f"{n}=" in kv.text for n in kv.not_given)            # absent ones written with no value: not plain
    # extraction view only: the intent view never holds them
    as_dicts = [r.to_json() for r in rows]
    intent, counts = D.usable_for_intent(as_dicts)
    assert intent == [] and counts["no_extraction_only"] == 0


def test_a_value_is_written_as_the_framework_writes_a_tool_argument():
    assert AR.value_text("Roggenbrot") == "Roggenbrot" and AR.value_text(True) == "true" and AR.value_text(12) == "12"


# ---------------------------------------------------------------- 4. the writer

def test_one_example_per_call_unused_seeds_first_and_one_that_writes_no_absent_argument_preferred():
    fields = F.read_fields(OrderLoaves)
    seeds = ["order rye bread for tomorrow", "12 loaves of Roggenbrot please", "bake some bread, note: none"]
    pattern = P.Pattern.from_key("loaf:slot|count:absent|note:absent")
    values = {"loaf": ["Roggenbrot"], "count": ["12"], "note": ["ohne Kümmel"]}
    used: dict = {}
    first = PH.choose_example(fields, pattern, seeds, "", values, used)
    assert first.text == seeds[0] and first.leave_out == ()          # the second writes a value, the third a name
    second = PH.choose_example(fields, pattern, seeds, "", values, used)
    assert second.text == seeds[0]                                  # only the first is clean: it is used again
    # every seed writes an argument held absent: the one writing fewest, told what to leave out
    writes = ["Roggenbrot twice, note: none", "12 loaves", "12 loaves of Roggenbrot, note: x"]
    chosen = PH.choose_example(fields, P.Pattern.from_key("loaf:absent|count:absent|note:absent"), writes, "",
                               values, {})
    assert chosen.text == writes[1] and chosen.leave_out == ("12",)
    prompt = PH.prompt_for("Bakery/order", "", fields, pattern, chosen, count=3)
    assert writes[1] in prompt and all(w not in prompt for w in (writes[0], writes[2]))
    assert I.ENGLISH.example_leave_out.split("{")[0].strip() in prompt and '"12"' in prompt
    assert prompt.count(I.ENGLISH.seed_form) == 3                   # every line follows the ONE example
    # unused seeds rotate before any is used twice
    clean = ["get bread", "a loaf order", "bread for the shop"]
    used = {}
    picks = [PH.choose_example(fields, pattern, clean, "", values, used).index for _ in range(5)]
    assert picks[:3] == [0, 1, 2] and sorted(picks) == [0, 0, 1, 1, 2]


def test_with_no_seed_the_docstrings_first_sentence_is_the_example():
    fields = F.read_fields(BookCrossing)
    pattern = P.enumerate_patterns(fields)[0]
    doc = "Book one crossing on a ferry. The cabin decides the price!"
    example = PH.choose_example(fields, pattern, [], doc, {}, {})
    assert example.text == "Book one crossing on a ferry." and example.source == "description"
    assert PH.first_sentence("Was kostet das？ Danke.") == "Was kostet das？"            # a full-width question mark
    assert PH.choose_example(fields, pattern, [], "", {}, {}) is None


def test_the_writer_is_told_the_required_arguments_held_absent_named():
    fields = F.read_fields(OrderLoaves)
    pattern = P.Pattern.from_key("loaf:absent|count:slot|note:absent")
    unsaid = tuple(P.required_absent(fields, pattern))
    assert unsaid == ("loaf",)
    marker = I.ENGLISH.absent_arguments_line.split("{")[0].strip()
    told = PH.prompt_for("Bakery/order", "", fields, pattern, None, count=2, settings=PH.WriterSettings(unsaid=unsaid))
    assert marker in told and "`loaf`" in told.split(marker)[1] and "`note`" not in told.split(marker)[1]


# ---------------------------------------------------------------- 5. verification

def test_the_code_check_needs_every_given_value_and_no_other_pool_value():
    pool = [("loaf", "Roggenbrot"), ("loaf", "Brot"), ("note", "ohne Kümmel"), ("count", "12")]
    assert VF.code_check("bake Roggenbrot, 12 of them", {"loaf": "Roggenbrot", "count": "12"}, pool) is None
    assert VF.code_check("bake Roggenbrot", {"loaf": "Roggenbrot", "count": "12"}, pool) == {"missing": ["count"],
                                                                                          "other": []}
    leak = VF.code_check("bake Roggenbrot ohne Kümmel", {"loaf": "Roggenbrot"}, pool)
    assert leak == {"missing": [], "other": ["note"]}
    # a pool value that is part of the given value is not a leak ("Brot" in "Roggenbrot" is no whole word anyway, and
    # "Ann" inside "Ann Lee" is masked by the given value)
    assert VF.code_check("call Ann Lee", {"who": "Ann Lee"}, [("who", "Ann"), ("who", "Ann Lee")]) is None
    assert VF.code_check("call Ann Lee and Ann", {"who": "Ann Lee"}, [("who", "Ann")]) == {"missing": [], "other": ["who"]}
    # the framework's own rule: dashes and case set aside
    assert VF.code_check("route ÅBO-MARIEHAMN", {"route": "Åbo–Mariehamn"}, []) is None


def test_the_llm_reader_never_compares_a_given_slot_and_still_reads_absent_choices_and_flags():
    fields = F.read_fields(BookCrossing)
    pattern = P.Pattern.from_key("route:slot|sail_on:absent|cabin='inner'|with_car:absent|meal=False")
    ok = {"route": "anything at all", "sail_on": B.NOT_STATED, "cabin": "inner", "with_car": B.NOT_STATED,
          "meal": "false"}
    assert B.verdict(fields, pattern, ok)["ok"]
    assert not B.verdict(fields, pattern, {**ok, "sail_on": "2026-05-01"})["ok"]          # an absent one stated
    assert not B.verdict(fields, pattern, {**ok, "cabin": "deck"})["ok"]
    assert not B.verdict(fields, pattern, {**ok, "meal": B.NOT_STATED})["ok"]             # its default is True


class Decider:
    """A scripted decision model: every probability from a table keyed by (point, argument)."""

    def __init__(self, table):
        self.table, self.calls = table, []

    def not_given(self, statement, input_model, name):
        self.calls.append(("absent", name, statement))
        return self.table[("absent", name)]

    def choose(self, request, job, question, options):
        name = re.search(r"Which (\w+)|ask for this: (.*)\?", question)
        key = ("choice", name.group(1)) if name.group(1) else ("flag", name.group(2))
        self.calls.append((key[0], key[1], request))
        return self.table[key]


def test_the_decision_reader_keeps_a_row_at_its_threshold_and_its_neutral_rule_is_even_odds():
    fields = F.read_fields(BookCrossing)
    model = Decider({("absent", "sail_on"): 0.7, ("choice", "cabin"): {"inner": 0.45, "deck": 0.5, "not stated": 0.05},
                     ("flag", "a car travels along"): {"true": 0.2, "false": 0.8},
                     ("flag", "the meal on board is included"): {"true": 0.1, "false": 0.9}})
    dm = DR.DecisionModel(model.not_given, model.choose, "dm")
    pattern = P.Pattern.from_key("route:slot|sail_on:absent|cabin='inner'|with_car:absent|meal=False")
    neutral = DR.Reader(dm, DR.POINTS, {p: DR.NEUTRAL_THRESHOLD for p in DR.POINTS})
    got = neutral.read("a crossing", fields, pattern, BookCrossing, "Book one crossing.")
    assert not got["ok"] and [m["argument"] for m in got["mismatches"]] == ["cabin"]       # 0.45 < 0.5
    assert got["scores"]["sail_on"] == 0.7 and got["scores"]["with_car"] == 0.8           # absent flag: its default
    lower = DR.Reader(dm, DR.POINTS, {DR.CHOICE_POINT: 0.4})
    assert lower.read("a crossing", fields, pattern, BookCrossing, "Book one crossing.")["ok"]
    assert all(c[1] != "route" for c in model.calls)              # a given slot is the code check's, never asked
    only = DR.Reader(dm, {DR.FLAG_POINT}, {})
    assert set(only.read("x", fields, pattern, BookCrossing, "")["scores"]) == {"with_car", "meal"}


def test_calibration_picks_the_threshold_that_drops_and_keeps_least_and_never_uses_held_out_cases(tmp_path):
    rows = [(0.9, False), (0.8, False), (0.6, False), (0.3, True), (0.2, True), (0.7, True)]
    best = DR.choose_threshold(rows)
    assert best["threshold"] == 0.31 and best["good_dropped"] == 0 and best["bad_kept"] == round(1 / 3, 4)
    assert DR.choose_threshold([(0.5, False)]) is None
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(c) for c in [
        {"id": "a", "command": "Bakery/order", "text": "two rye loaves", "arguments": {"loaf": "rye", "count": 2}},
        {"id": "held", "command": "Bakery/order", "text": "five loaves", "arguments": {"count": 5}},
        {"id": "b", "command": "Bakery/order", "text": "bake them all for the fair", "arguments": {}},
        {"bad": True}]))
    held = G.HeldOut(["bake them all"], {"tasks": ["held"]}, {})
    cases, counts = G._calibration_cases(path, held)
    assert [c["id"] for c in cases] == ["a"] and counts == {"read": 4, "not_a_case": 1, "held_out_left_out": 2, "used": 1}


def test_without_a_decision_model_every_point_is_read_by_the_llm_reader_and_the_run_says_so(initialised, tmp_path):
    folder = _copy("retail_workflow", tmp_path)
    manifest = G.generate(folder, tmp_path / "out", complete=lambda p: "[]", model_id="none",
                          options=G.Options(commands=("calculate",), budget=0, reader_flag="decision"))
    readers = manifest["readers"]
    assert readers["asked"]["flag"] == "decision" and readers["used"] == {p: "llm" for p in DR.POINTS}
    assert readers["fallback"] == R.NO_DECISION_MODEL and R.NO_DECISION_MODEL in manifest["warnings"]
    with pytest.raises(ValueError):
        G.Options(reader_choice="guess")
    with pytest.raises(ValueError):
        G.Options(decision_thresholds=(("leak", 0.3),))


# ---------------------------------------------------------------- 6. personas

def test_a_variation_keeps_the_slots_and_its_row_the_parent_label(initialised, tmp_path):
    pattern = P.Pattern.from_key("loaf:slot|count:slot|note:absent")
    ph = PH.Phrasing("Bakery/order:x:s0", "order {count} of {loaf}", "", "form")
    asked = [VA.Asked(ph, "a retired sailor", pattern), VA.Asked(ph, "a pastry chef", pattern)]
    found, rec = VA.vary("Bakery/order", "", asked, complete=lambda p: json.dumps(
        ["ahoy, {count} {loaf} for the galley", "order {loaf} only"]), model="m", batch_size=2)
    found = [v for _item, v in found]
    assert [v.text for v in found] == ["ahoy, {count} {loaf} for the galley"] and rec["refused"] == {"missing_slot": 1}
    assert found[0].persona == "a retired sailor" and found[0].id == "Bakery/order:x:s0:v0"
    prompt = VA.prompt_for("Bakery/order", "", asked)
    assert "a retired sailor" in prompt and "{count}" in prompt and "Roggenbrot" not in prompt
    parent = {"text": "order 12 of Roggenbrot", "command": "Bakery/order", "arguments": {"loaf": "Roggenbrot", "count": 12,
              "note": None}, "pattern_key": pattern.key(), "phrasing_id": ph.id, "persona": "", "value_sources": {},
              "not_given": ["note"], "written": {"loaf": "Roggenbrot", "count": "12"}}
    row = G._variation_row(parent, found[0])
    assert row.text == "ahoy, 12 Roggenbrot for the galley" and row.arguments == parent["arguments"]
    assert row.kind == "persona" and VF.code_check(row.text, row.written, []) is None


def test_personas_are_drawn_by_the_frameworks_machinery_from_the_workflows_file(initialised, tmp_path):
    folder = _copy("library", tmp_path)
    (folder / "personas.json").write_text(json.dumps({"schema_version": 1, "personas": ["a night-shift librarian",
                                                                                        "a student in a hurry"]}))
    personas, rec = VA.personas_for(folder, 2, 0, "Library/find_book")
    assert sorted(personas) == ["a night-shift librarian", "a student in a hurry"] and rec["drawn"] == 2
    assert personas == VA.personas_for(folder, 2, 0, "Library/find_book")[0]           # deterministic
    assert G.Options().persona_variations == 1 and "intent view only" in R.SETTING_BASIS["persona_variations"]


# ---------------------------------------------------------------- run level

def test_a_run_writes_one_example_per_call_verifies_rows_and_builds_part_a(initialised, tmp_path):
    folder = _copy("library", tmp_path)
    (folder / "personas.json").write_text(json.dumps({"schema_version": 1, "personas": ["a careful reader"]}))
    model = Scripted()
    out = tmp_path / "out"
    manifest = G.generate(folder, out, complete=model, model_id="r11b",
                          options=G.Options(commands=("Library/find_record",), fills=2, phrasings_per_pattern=1,
                                            persona_variations=1, command_check=False))
    entry = manifest["commands"]["Library/find_record"]
    writers = [p for p in model.prompts if p.startswith("You are writing test requests")]
    seeds = [s for c in G.load_workflow(folder)[0] if c.name == "Library/find_record" for s in c.seeds]
    assert writers and all(sum(s in p for s in seeds) <= 1 for p in writers)      # ONE example per call
    assert len(writers) >= len(entry["shapes"])                                   # one call per pattern (and loop)
    rows = [json.loads(line) for line in (out / G.ROWS_FILE).read_text().splitlines()]
    assert {r["kind"] for r in rows} >= {"plain", "agent", "persona"}
    extraction = [json.loads(line) for line in (out / G.EXTRACTION_FILE).read_text().splitlines()]
    intent = [json.loads(line) for line in (out / G.INTENT_FILE).read_text().splitlines()]
    assert any(r["kind"] == "agent" for r in extraction) and not any(r.get("kind") == "agent" for r in intent)
    assert manifest["agent_rows"]["views"] == R.AGENT_ROWS_VIEWS and manifest["agent_rows"]["built"]
    pairs = [json.loads(line) for line in (out / G.PAIRS_FILE).read_text().splitlines()]
    assert {p["kind"] for p in pairs} >= {"agent"} and manifest["views"]["pairs"]["by_kind"]["agent"] > 0
    # every row that reached the view passed the code check; the shapes are reported one by one
    assert all(not (r.get("blind_check") or {}).get("code") for r in extraction)
    assert len(entry["shapes"]) == entry["patterns"]["kept"]
    assert manifest["variations"]["per_row"] == 1 and entry["variations"]["source"]["source"] == "app_supplied"
    assert manifest["coverage_loop"]["attempts"] == 1


def test_the_coverage_loop_writes_a_pattern_again_and_not_one_lost_on_the_generators_side(initialised, tmp_path):
    folder = _copy("retail_workflow", tmp_path)
    seen: dict = {}

    def writer(prompt, slots, n):
        head = prompt.split("An example request")[0]
        seen[head] = seen.get(head, 0) + 1
        if slots and seen[head] == 1:
            return [{"impossible": "x"}] * n                      # the first ask of a slot pattern writes nothing
        return [f"please handle case {i} " + " ".join("{" + s + "}" for s in slots) for i in range(n)]
    model = Scripted(writer=writer, reader=lambda prompt, k, names: "not json")     # no reading at all
    manifest = G.generate(folder, tmp_path / "out", complete=model, model_id="loop",
                          options=G.Options(commands=("cancel_pending_order",), fills=1, phrasings_per_pattern=1,
                                            command_check=False, coverage_attempts=3))
    entry = manifest["commands"]["cancel_pending_order"]
    regenerated = entry["regenerated"]
    assert regenerated and all(v["attempts"] == 1 for v in regenerated.values())   # written once more, then unread
    assert all("order_id:slot" in k for k in regenerated)
    rounds = manifest["coverage_loop"]["rounds"]
    assert rounds[0]["patterns"] == len(regenerated) and rounds[1]["patterns"] == 0
    unread = [sh for sh in entry["shapes"].values() if not sh["usable"]]
    assert unread and all(sh["stage"] == R.LOSS_UNANSWERED for sh in unread)
