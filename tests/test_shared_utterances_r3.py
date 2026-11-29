"""Round 3 of the generic rewrite (bd fix-0iuo.23): the residue.

Fixtures: the framework's own retail and library examples (copied at test time) and invented Inputs of other domains
(a crate depot, a recipe box, a weather log) with unusual shapes: zero fields, int/float/bool/date/list/Optional,
several Literals, a 40-member Literal, non-ASCII values, values with quotes, commas and slashes. No framework component
is replaced; the model is a scripted ``complete(prompt) -> text`` callable (the caller's model).

    bash tests/run_shared_utterances_tests.sh
"""
from __future__ import annotations

import ast
import dataclasses
import datetime
import json
import re
import shutil
import sqlite3
from pathlib import Path
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import fill as FL
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import instructions as I
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import phrasings as PH
from fastworkflow.train.shared_utterances import value_pool as V
from fastworkflow.train.shared_utterances import value_proposals as VP

PACKAGE = Path(G.__file__).resolve().parent


@pytest.fixture(scope="module")
def initialised():
    fastworkflow.init(env_vars={})


def _copy(name: str, tmp_path: Path) -> Path:
    src = Path(fastworkflow.__file__).resolve().parent / "examples" / name
    dst = tmp_path / name
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("___*", "__pycache__"))
    return dst


class Crate(BaseModel):
    """A crate depot: every type, a default flag, an Optional, a list, non-ASCII and punctuation in examples."""
    label: str = Field(description="the crate label", examples=['Ölkanne "groß", 3/4'])
    count: int = Field(description="how many crates", ge=1, le=9)
    weight: float = Field(description="kilograms", ge=0.5, le=2.5)
    fragile: bool = False
    ship_on: datetime.date = Field(description="the day to ship", examples=["2026-03-01", "2026-04-01"])
    note: Optional[str] = None
    tags: list[str] = Field(default_factory=list)


Colour = Literal[tuple(f"c{i:02d}" for i in range(40))]


class Paint(BaseModel):
    """A 40-member Literal and two more choices."""
    colour: Colour = Field(description="the paint colour")
    finish: Literal["matte", "gloss"] = Field(description="the finish")
    coats: Literal["one", "two"] = "one"


# ---------------------------------------------------------------- item 2: flags with a default are stated like any argument

def test_a_flag_with_a_default_has_an_absent_level_and_its_default_value_is_not_stated():
    fields = F.read_fields(Crate)
    fragile = next(f for f in fields if f.name == "fragile")
    states = [lv.state for lv in P.levels_of(fragile)]
    assert states == [P.ABSENT, P.VALUE, P.VALUE]
    pattern = P.Pattern(tuple((f.name, P.Level(P.VALUE, False) if f.name == "fragile" else P.Level(P.ABSENT))
                              for f in fields))
    assert "fragile" not in P.stated_names(fields, pattern)             # its default, written in words: not stated
    pattern = P.with_level(pattern, "fragile", P.Level(P.VALUE, True))
    assert "fragile" in P.stated_names(fields, pattern)


def test_the_plan_aims_every_reachable_argument_at_its_target_flags_included():
    fields = F.read_fields(Crate)
    patterns = P.enumerate_patterns(fields, seed=3)
    targets = {f.name: 0.5 for f in fields if f.asked}
    counts, plan = G.plan_phrasings(fields, patterns, targets, 6 * len(patterns), min_rows=0)   # the targets alone
    assert sum(counts.values()) == 6 * len(patterns) == plan["phrasings"]
    assert plan["unreachable"] == {"tags": "no_pattern_states_it"}      # a list: never written
    for name, entry in plan["arguments"].items():
        if name not in plan["unreachable"]:
            # round 11: the full product (96 patterns here) ties many remainders when phrasings are rounded to whole
            # numbers, which can move a share by a few phrasings of the total (the solver itself is exact)
            assert abs(entry["planned"] - 0.5) <= 4 / (6 * len(patterns)) + 1e-4, (name, entry)   # planned: 4 decimals
    assert "fragile" in plan["arguments"]
    # a target the enumerated patterns cannot meet for every argument at once: the least-squares compromise, recorded
    # round 9: the plan holds the plainest pattern and every single-argument variation, so low targets are met now
    low = {name: 0.1 for name in targets}
    _counts, plan = G.plan_phrasings(fields, patterns, low, 6 * len(patterns), min_rows=0)
    assert plan["residual"] <= 4 / (6 * len(patterns)) + 1e-4                    # whole phrasings (above)
    wide = [p for p in patterns if P.stated_names(fields, p)]      # no pattern that states nothing: 0.1 each is out of reach
    _counts, plan = G.plan_phrasings(fields, wide, low, 6 * len(wide))
    assert plan["residual"] > 0.05


def test_the_plan_of_a_command_with_no_argument_is_all_phrasings_on_its_one_pattern():
    counts, plan = G.plan_phrasings([], P.enumerate_patterns([]), {}, 6)
    assert counts == {"": 6} and plan["arguments"] == {}


# ---------------------------------------------------------------- item 5: proposal prompts carry the workflow's own context

def test_every_proposal_prompt_carries_the_command_its_neighbours_and_the_field_s_own_texts():
    fields = F.read_fields(Crate)
    label = next(f for f in fields if f.name == "label")
    context = VP.WorkflowContext((("Depot/move_crate", "Move a crate between bays."),
                                  ("Depot/count_crates", "Count the crates in a bay.")))
    settings = VP.ProposalSettings(count=7)
    doc = "Register a crate at the depot."
    records = VP.records_prompt("Depot/register_crate", doc, [label], fields, context, settings)
    for text in (doc, "Move a crate between bays.", "Count the crates in a bay.", "Depot/move_crate", label.description,
                 json.dumps('Ölkanne "groß", 3/4', ensure_ascii=False)):
        assert text in records, text
    painted = F.read_fields(Paint)
    deps = VP.dependency_prompt("Shop/paint", "Paint a fence.", painted, context)
    assert "Move a crate between bays." in deps and "Paint a fence." in deps
    recipe = F.read_fields(Recipe)
    cond = VP.conditional_prompt("Kitchen/add", "Add a dish.", recipe[1], recipe[0], "dessert", recipe, context,
                                 settings)
    assert "Count the crates in a bay." in cond and "Add a dish." in cond and recipe[1].description in cond


# ---------------------------------------------------------------- item 4: examples are shape evidence, never repeated

class Recipe(BaseModel):
    course: Literal["starter", "dessert"] = Field(description="which course")
    dish: str = Field(description="the dish name", examples=["Crème brûlée", "Soup, cold"],
                      json_schema_extra={"examples_by": {"course": {"dessert": ["Crème brûlée"],
                                                                    "starter": ["Soup, cold"]}}})


def test_a_proposed_value_or_record_that_repeats_a_declared_example_is_refused():
    fields = F.read_fields(Recipe)
    dish = fields[1]
    answers = iter([json.dumps([{"dish": "Crème brûlée"}, {"dish": "Tarte Tatin"}, {"dish": "Tarte Tatin"}]),
                    json.dumps(["Soup, cold", "Gazpacho", "Gazpacho"])])
    prompts = []

    def model(prompt):
        prompts.append(prompt)
        return next(answers)
    records, rec = VP.suggest_records("Kitchen/add", "Add a dish.", [dish], fields, complete=model, model="m",
                                      settings=VP.ProposalSettings(count=3))
    assert records == [{"dish": "Tarte Tatin"}]
    assert rec["refused"]["repeats_declared_example"] == 1 and rec["refused"]["duplicate"] == 1
    assert "Values not to repeat" in prompts[0] and '"Crème brûlée"' in prompts[0]
    values, rec = VP.suggest_conditional("Kitchen/add", "Add a dish.", dish, fields[0], "starter", fields, complete=model,
                                         model="m", settings=VP.ProposalSettings(count=3))
    assert values == ["Gazpacho"] and rec["refused"]["repeats_declared_example"] == 1


def test_the_example_share_bound_applies_when_values_are_drawn_and_drops_no_row():
    fields = F.read_fields(Recipe)
    dish = fields[1]
    pool = V.build_pool([dish], constraint_values=4, proposed={"dish": ["Gazpacho", "Tarte Tatin", "Rösti"]})
    pool.conditional = {}
    pattern = P.Pattern((("dish", P.Level(P.SLOT)),))
    declared = {"dish": {repr(e) for e in dish.examples}}
    drawn = [FL._choose(pool, ["dish"], f"p{i}", k, 0, pattern, fills=3, example_share=0.0, declared=declared)["dish"]
             for i in range(20) for k in range(3)]
    assert len(drawn) == 60 and not any(v.value in dish.examples for v in drawn)
    plain = [FL._choose(pool, ["dish"], f"p{i}", k, 0, pattern, fills=3)["dish"] for i in range(20) for k in range(3)]
    assert any(v.value in dish.examples for v in plain)       # no bound: examples are drawn like any value


# ---------------------------------------------------------------- item 6: an identifier written as prose is scaffolding

def test_a_field_identifier_written_anywhere_is_refused_and_an_ordinary_word_is_not():
    class Address(BaseModel):
        address1: str = Field(description="First line of address")
        city: str = Field(description="City name")
        zip_code: str = Field(description="Postal code to deliver to")
    fields = F.read_fields(Address)
    scaffold = PH.scaffold_for("prompt", fields, workflow_texts=["Change where a parcel goes."])
    assert set(scaffold.identifiers) == {"address1", "zip_code"}         # 'city' is a word of the workflow's own texts
    assert PH.scaffolding_problem("Update my address1 to {city}", scaffold) == "scaffolding:argument_identifier"
    assert PH.scaffolding_problem("ship it, zip_code {city}", scaffold) == "scaffolding:argument_identifier"
    assert PH.scaffolding_problem("Postal code to deliver to: {city}", scaffold) == "scaffolding:description_label"
    assert PH.scaffolding_problem("Send it to my new city {city} please", scaffold) is None
    typed = dataclasses.replace(scaffold, typed=True)
    assert PH.scaffolding_problem("address1: {city}", typed) is None    # the workflow's seeds write that form


# ---------------------------------------------------------------- item 8: every prompt sentence lives in instructions.py

#: A literal of more than this many characters with a space in it is prose: the joiners a prompt builder needs
#: (", ", "\n- ", "; ", " | ") are at most four characters, and the shortest two-word phrase of the default templates
#: that is not a placeholder ("Command: {command}") is longer than ten.
PROSE_CHARS = 10
#: The argparse calls whose arguments are command-line help text (never a prompt).
ARGPARSE_CALLS = ("ArgumentParser", "add_argument", "add_argument_group", "add_mutually_exclusive_group")


def _prompt_modules() -> list[Path]:
    """The modules that build prompt text: every module importing ``instructions`` (round 5: the driver and the command
    line included; their person-facing texts live in ``report.py``, which imports no prompt module)."""
    out = []
    for path in sorted(PACKAGE.glob("*.py")):
        if path.name == "instructions.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if any(isinstance(n, ast.ImportFrom) and (n.module == "instructions" or (
                n.module is None and any(a.name == "instructions" for a in n.names))) for n in ast.walk(tree)):
            out.append(path)
    return out


def _prose_literals(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skip = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                skip.add(id(first.value))
        if isinstance(node, ast.Raise) and node.exc is not None:
            skip |= {id(n) for n in ast.walk(node.exc)}
        if isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if name in ("debug", "info", "warning", "error", "exception", "warn", "print"):
                skip |= {id(n) for n in ast.walk(node)}
            if name in ARGPARSE_CALLS:      # round 5: command-line help and description, identified structurally
                skip |= {id(n) for n in ast.walk(node)}
    return [(n.lineno, n.value) for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and id(n) not in skip and len(n.value) > PROSE_CHARS and " " in n.value]


def test_no_module_that_builds_a_prompt_holds_a_prompt_sentence():
    modules = _prompt_modules()
    assert {p.name for p in modules} >= {"phrasings.py", "blind_check.py", "command_check.py", "value_proposals.py",
                                         "register.py", "generate.py", "__main__.py"}
    found = [(p.name, line, text[:60]) for p in modules for line, text in _prose_literals(p)]
    assert not found, found


def test_only_the_prompt_modules_and_the_driver_call_the_model():
    callers = set()
    for path in PACKAGE.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", "")) in (
                    "complete", "_complete"):
                callers.add(path.name)
    assert callers <= {p.name for p in _prompt_modules()} | {"generate.py"}


_WORD = re.compile(r"[A-Za-z]{3,}")


def _marked(ins: I.Instructions) -> I.Instructions:
    """*ins* with every letter run outside a ``{field}`` replaced by a run of one non-Latin letter: another "language"."""
    def mark(text: str) -> str:
        parts = re.split(r"(\{\{|\}\}|\{[^{}]*\})", text)
        return "".join(p if p.startswith("{") or p.startswith("}") else re.sub(r"[A-Za-z]+", "ж", p) for p in parts)
    values = {}
    for f in dataclasses.fields(ins):
        v = getattr(ins, f.name)
        if f.name == "conventions":          # round 5: recognition tables, not prompt text
            values[f.name] = v
        elif f.name in ("language", "kind_names"):
            values[f.name] = "zz" if f.name == "language" else tuple((k, mark(n) + k[0].upper()) for k, n in v)
        elif isinstance(v, tuple):
            values[f.name] = tuple(mark(x) for x in v)
        else:
            values[f.name] = mark(v)
    return I.Instructions(**values)


class Echo:
    """A scripted model for replaced instructions: it answers a writer's prompt with requests that write the slots it
    finds, a proposer with values, and anything else with an empty answer; it keeps every prompt."""

    def __init__(self):
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        slots = list(dict.fromkeys(re.findall(r"`\{(\w+)\}`", prompt)))
        n = 3
        if "ж `{" in prompt or slots:
            return json.dumps([f"qq{i} " + " ".join("{" + s + "}" for s in slots) for i in range(n)])
        return "[]"


def _workflow_words(folder: Path) -> set[str]:
    words = set()
    for path in folder.rglob("*"):
        if path.is_file() and path.suffix in (".py", ".json"):
            words |= set(_WORD.findall(path.read_text(encoding="utf-8")))
    return words


def _framework_listing_words() -> set[str]:
    from fastworkflow.intent import intent_detector   # the matcher's own listing line is the framework's text, not ours
    line = intent_detector.candidate_line("qqa", "qqb", ["qqc"], 1)
    return set(_WORD.findall(line))


@pytest.mark.parametrize("name", ["retail_workflow", "library"])
def test_a_replaced_instructions_object_leaves_no_package_word_in_any_prompt(initialised, tmp_path, name):
    folder = _copy(name, tmp_path)
    model = Echo()
    ins = _marked(I.ENGLISH)
    G.generate(folder, tmp_path / "out", complete=model, model_id="echo",
               options=G.Options(instructions=ins, budget=60, fills=1, phrasings_per_pattern=1, pairs=False))
    assert model.prompts
    allowed = _workflow_words(folder) | _framework_listing_words()
    leaks = {w for p in model.prompts for w in _WORD.findall(p) if w not in allowed and not w.startswith("qq")}
    assert not leaks, sorted(leaks)[:40]
    # the workflow's docstrings share common words with the templates, so also no three-word run of a default template
    # may appear in a prompt unless the workflow's own files write it
    english = {g for f in dataclasses.fields(I.ENGLISH) if f.name != "conventions"       # round 5: tables, not text
               for t in _texts(getattr(I.ENGLISH, f.name)) for g in _grams(t)}
    own = {g for path in folder.rglob("*") if path.is_file() and path.suffix in (".py", ".json")
           for g in _grams(path.read_text(encoding="utf-8"))}
    copied = {g for p in model.prompts for g in _grams(p)} & (english - own)
    assert not copied, sorted(copied)[:20]


def _texts(value) -> list[str]:
    return [v if isinstance(v, str) else " ".join(map(str, v)) for v in (value if isinstance(value, tuple) else (value,))]


def _grams(text: str) -> set[tuple]:
    words = [w.casefold() for w in _WORD.findall(re.sub(r"\{[^{}]*\}", " | ", text))]
    return {tuple(words[i:i + 3]) for i in range(len(words) - 2)}


# ---------------------------------------------------------------- item 7 and the manifest: every option is recorded

def test_every_option_has_a_basis_and_a_command_line_flag_and_the_manifest_names_the_instructions(initialised,
                                                                                                tmp_path):
    from fastworkflow.train.shared_utterances import __main__ as M
    names = {f.name for f in dataclasses.fields(G.Options)}
    assert names == set(G.SETTING_BASIS)
    flags = {a.dest for a in M._parser()._actions}
    assert names - {"commands", "statistics_rules", "instructions"} <= flags
    folder = _copy("retail_workflow", tmp_path)
    manifest = G.generate(folder, tmp_path / "out", complete=Echo(), model_id="echo",
                          options=G.Options(commands=("calculate",), budget=0))
    assert manifest["instructions"]["language"] == "en" and manifest["instructions"]["digest"] == I.ENGLISH.digest()
    assert manifest["settings"]["private_check_min_chars"]["value"] == 1         # owner decision, 2026-11-25
    assert manifest["settings"]["derived_counts"]["source"] == G.DERIVED          # bd fix-0iuo.24 G7: one rule
    assert manifest["settings"]["derived_counts"]["value"]["values_per_slot"] == 6 * 3
    assert "stated_rate_gap" in manifest["views"]["extraction"]


def test_options_refuse_a_distractor_rate_without_distractors_and_a_non_instructions_object():
    with pytest.raises(ValueError):
        G.Options(distractor_rate=0.3)
    with pytest.raises(ValueError):
        G.Options(instructions="en")


# ---------------------------------------------------------------- the adapter: retired in round 5

def test_the_framework_adapter_is_gone_and_every_store_read_is_public():
    """Round 4 moved every private or text-parsed read to a public framework name; round 5 retired the last one (the
    count of spans without a turn is ``count_spans_without_turn(name=)``), so the module is deleted."""
    assert not (PACKAGE / "framework_adapter.py").exists()
    from fastworkflow.train.shared_utterances import harvest as H
    assert not hasattr(H.StoreReader, "COUNT_COLUMNS")
    assert H.store_contract()["span"]


# ---------------------------------------------------------------- end to end: stated rates, example share, report

def test_day_zero_records_target_planned_and_realised_per_argument_and_the_report_says_the_gap(initialised, tmp_path):
    folder = _copy("library", tmp_path)

    class Writer(Echo):
        def __call__(self, prompt):
            self.prompts.append(prompt)
            if prompt.startswith(I.ENGLISH.proposal_intro):
                keys = re.search(r"each with exactly the keys (.+), and nothing else", prompt)
                if keys:
                    names = json.loads("[" + keys.group(1) + "]")
                    return json.dumps([{k: f"Qv{k[:2]}{i}" for k in names} for i in range(12)])
                return json.dumps([f"Qv{i}" for i in range(12)])
            slots = list(dict.fromkeys(re.findall(r"write a slot `\{(\w+)\}`", prompt)))
            if prompt.startswith("You are writing test requests"):
                count = int(re.search(r"Answer with one JSON array of (\d+)", prompt).group(1))
                return json.dumps([f"case {i} " + " ".join("{" + s + "}" for s in slots) for i in range(count)])
            return "{}"
    out = tmp_path / "out"
    manifest = G.generate(folder, out, complete=Writer(), model_id="w",
                          options=G.Options(commands=("Library/member_report",), blind_check=False,
                                            command_check=False, pairs=False))
    entry = manifest["commands"]["Library/member_report"]
    args = entry["stated_rates"]["arguments"]
    assert set(args) == {"member", "loans", "notes"}
    for name in ("loans", "notes"):                      # flags with a default: a target, a plan and a realised rate
        # bd fix-0iuo.24 G8: uniform over a False-default flag's 3 levels (absent, True, False): 1 of them states it
        assert args[name]["target"] == 0.333333 and args[name]["planned"] is not None and args[name]["rate"] is not None
    # bd fix-0iuo.24 G3: the coverage patterns are inside the ONE plan (no flat count beside it)
    assert entry["plan"]["phrasings"] == 6 * entry["patterns"]["kept"] and "residual" in entry["plan"]
    assert entry["plan"]["minimum_only"] == entry["patterns"]["plan"]["required_absent_patterns"] > 0   # round 11
    report = (out / "author_report.md").read_text(encoding="utf-8")
    assert "## Stated rates off target" in report
    assert "## Slots filled mostly from declared examples" in report
