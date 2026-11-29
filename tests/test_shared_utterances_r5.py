"""Round 5 of the generic rewrite (bd fix-0iuo.23): recognition tables in one replaceable object, the stated-rate top-up,
cache-independent batching, the widened prompt scan, the private-value default, the retired framework adapter.

Fixtures: the framework's own library and retail examples (copied at test time) and invented Inputs of other domains
(a crate depot, a paint shop, a recipe box) with unusual shapes. No framework component is replaced; the model is a
scripted ``complete(prompt) -> text`` callable.

    bash tests/run_shared_utterances_tests.sh
"""
from __future__ import annotations

import ast
import dataclasses
import datetime
import hashlib
import json
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.train.shared_utterances import command_check as CC
from fastworkflow.train.shared_utterances import conventions as CONV
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import fill as FL
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import instructions as I
from fastworkflow.train.shared_utterances import register as REG
from fastworkflow.train.shared_utterances import value_pool as V

PACKAGE = Path(G.__file__).resolve().parent


@pytest.fixture(scope="module")
def initialised():
    fastworkflow.init(env_vars={})


def _copy(name: str, tmp_path: Path) -> Path:
    src = Path(fastworkflow.__file__).resolve().parent / "examples" / name
    dst = tmp_path / name
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("___*", "__pycache__"))
    return dst


class Shipment(BaseModel):
    """A crate depot: a date written the depot's own way, a grouped weight, a note with quotes and slashes."""
    ship_on: datetime.date = Field(description="the day to ship", examples=["01~03~2026", "15~04~2026"])
    weight: float = Field(description="kilograms", examples=["1_200·50"])
    note: Optional[str] = Field(default=None, description="a note", examples=['Ölkanne "groß", 3/4'])


# ---------------------------------------------------------------- item 1: the recognition tables are one replaceable object

#: Conventions of an invented writing system: a date written day~month~year, digits grouped with "_" and a decimal
#: "·", values quoted with ⟦ ⟧, sentences ended with "‼" and questions with "⁇".
INVENTED = CONV.Conventions(
    quote_pairs=(("⟦", "⟧"),), apostrophe_marks=(), quoted_value_patterns=(("⟦", r"⟦([^⟧\n]+)⟧"),),
    fallback_quote_marks=("⟦", "⟧"), number_marks_written=(("_", "·"),), number_marks_read=(("_", "·"),),
    number_text_marks="_·", number_suffix_marks="", date_formats=("%d~%m~%Y",), datetime_separators=("@",),
    time_formats=("%H:%M",), sentence_end_marks="‼⁇", question_marks="⁇", colon_marks="⁝", comma_marks="⸴",
    unspaced_run_letters=3)


def test_the_tables_the_generator_reads_are_the_replaced_ones():
    default = {f.name: f for f in F.read_fields(Shipment)}
    invented = {f.name: f for f in F.read_fields(Shipment, conventions=INVENTED)}
    # dates: an author's example is recognised only in a form of the conventions in use
    assert FL.value_formats(default["ship_on"]) == (FL.CANONICAL_DATE,)
    assert FL.value_formats(invented["ship_on"]) == ("%d~%m~%Y",)
    assert V.coerced(invented["ship_on"], "01~03~2026") == datetime.date(2026, 3, 1)
    assert V.coerced(default["ship_on"], "01~03~2026") is V._REFUSED
    # numbers: written in the grouped form the example shows only with the conventions that know its marks
    assert FL.value_formats(default["weight"]) == ("plain",)
    assert FL.value_formats(invented["weight"]) == ("grouped_·",)
    import random
    assert FL.render_value(invented["weight"], 1200.5, random.Random(0)) == ("1_200·5", "grouped_·")
    # quote marks: recognised, written around a slot, stripped from a command name
    assert REG.quoted_spans("ask ⟦Grüne Allee⟧ now", INVENTED) == [("⟦", "Grüne Allee")]
    assert REG.quoted_spans("ask ⟦Grüne Allee⟧ now") == []
    assert FL.slot_in_quotes("ship ⟦{t}⟧ now", "t", INVENTED) and not FL.slot_in_quotes("ship '{t}' now", "t", INVENTED)
    assert CC.resolve_name("⟦Depot/move⟧", ["Depot/move"], INVENTED) == "Depot/move"
    assert CC.resolve_name("⟦Depot/move⟧", ["Depot/move"]) is None
    # the register profile counts the conventions' sentence, question, colon and comma marks
    texts = ["Ship it⸴ now‼ Then count⁇", "Count crates⁝ all"]
    assert REG.register_profile(texts, INVENTED) == {**REG.register_profile(texts, INVENTED), "multi_sentence": 1,
                                                     "question": 1, "colon": 1, "comma": 1}
    english = REG.register_profile(texts)
    assert (english["multi_sentence"], english["question"], english["colon"], english["comma"]) == (0, 0, 0, 0)
    # the quoting policy derived from the workflow's own examples uses the conventions' marks and number rule
    policy, rep = REG.quote_policy_from_examples(["send ⟦Blue Crate⟧ today"], ["Blue Crate"], conventions=INVENTED)
    assert policy is not None and policy.char == "⟦" and policy.conventions is INVENTED
    assert policy("x", "12_000", random.Random(1)) is None           # a number in these conventions is never quoted


def test_a_replaced_conventions_object_reaches_a_whole_run_and_its_manifest(initialised, tmp_path):
    folder = _copy("library", tmp_path)

    class Writer:
        def __call__(self, prompt):
            if prompt.startswith(I.ENGLISH.proposal_intro):
                return "[]"
            return "[]"
    ins = dataclasses.replace(I.ENGLISH, conventions=INVENTED)
    manifest = G.generate(folder, tmp_path / "out", complete=Writer(), model_id="w",
                          options=G.Options(instructions=ins, budget=0))
    assert manifest["instructions"]["conventions_digest"] == INVENTED.digest() != CONV.ENGLISH.digest()
    assert manifest["instructions"]["digest"] == ins.digest() != I.ENGLISH.digest()
    # unspaced_run_letters=3: the workflow's own words are longer, so the tokenisation warning names that threshold
    assert "over 3 letters" in manifest["instructions"]["tokenisation_warning"]
    plain = G.generate(folder, tmp_path / "out2", complete=Writer(), model_id="w", options=G.Options(budget=0))
    assert plain["instructions"]["tokenisation_warning"] is None
    assert plain["instructions"]["conventions_digest"] == CONV.ENGLISH.digest()


def test_an_instructions_file_carries_its_conventions_object(tmp_path):
    from fastworkflow.train.shared_utterances import __main__ as M
    data = {"language": "zz", "conventions": dataclasses.asdict(INVENTED)}
    ins = I.Instructions.from_mapping(json.loads(json.dumps(data, ensure_ascii=False)))
    assert ins.conventions == INVENTED and ins.language == "zz" and ins.writer_prompt == I.ENGLISH.writer_prompt
    with pytest.raises(TypeError):
        I.Instructions.from_mapping({"conventions": {"no_such_table": []}})
    # the command line reads Optional options as "none" and every new option is a flag
    args = M._parser().parse_args(["wf", "--out", "o", "--max-patterns", "none", "--no-agent-rows",
                                   "--min-rows-per-shape", "2", "--decision-thresholds", '[["flag", 0.4]]'])
    assert args.max_patterns is None and args.agent_rows is False and args.min_rows_per_shape == 2
    assert args.decision_thresholds == (["flag", 0.4],)
    assert M._parser().parse_args(["wf", "--out", "o"]).min_rows_per_shape == 1




def _is_mark(value) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 3 and not any(ch.isalnum() for ch in value)


def _docstrings(tree) -> set:
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                out.add(id(first.value))
    return out


def _convention_tables(path: Path) -> list:
    """Every place *path* holds a writing-convention table: a tuple, list or set literal of constants (or of tuples of
    constants) with two or more mark-only strings (a JSON ``separators=`` argument excepted: the JSON format's own marks), a strftime directive outside a
    log call, or a string holding a punctuation, space or symbol character outside ASCII (typographic quotes, CJK marks,
    no-break spaces), docstrings excepted."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skip = _docstrings(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "separators":
            skip |= {id(n) for n in ast.walk(node.value)}
        if isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if name in ("debug", "info", "warning", "error", "exception"):
                skip |= {id(n) for n in ast.walk(node)}
    found = []
    for node in ast.walk(tree):
        if id(node) in skip:
            continue
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)) and node.elts and all(
                isinstance(e, ast.Constant) or (isinstance(e, (ast.Tuple, ast.List))
                                                and all(isinstance(x, ast.Constant) for x in e.elts))
                for e in node.elts):
            marks = [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and id(n) not in skip
                     and _is_mark(n.value)]
            if len(marks) >= 2:
                found.append((node.lineno, "mark table", marks[:4]))
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if re.search(r"%[YmdHMSbBaAyIp]", node.value):
                found.append((node.lineno, "date form", node.value[:30]))
            odd = [ch for ch in node.value if ord(ch) > 127 and unicodedata.category(ch)[0] in "PZS"]
            if odd:
                found.append((node.lineno, "non-ASCII mark", "".join(odd)[:10]))
    return found


def test_no_module_but_conventions_holds_a_writing_convention_table():
    seen = {}
    for path in sorted(PACKAGE.glob("*.py")):
        if path.name == "conventions.py":
            continue
        seen[path.name] = _convention_tables(path)
    assert not {k: v for k, v in seen.items() if v}, {k: v for k, v in seen.items() if v}
    # and the scan finds the tables where they now live
    assert len(_convention_tables(PACKAGE / "conventions.py")) >= 4


# ---------------------------------------------------------------- item 2: the stated-rate top-up

class Order(BaseModel):
    """A retail order: a slot, a flag with a default, a choice."""
    order_id: str = Field(description="the order to change", examples=["#W100"])
    gift: bool = Field(default=False, description="wrap it as a gift")
    speed: Literal["standard", "express"] = Field(default="standard", description="shipping speed")












# ---------------------------------------------------------------- item 3: batching never depends on the cache

def test_command_check_batches_hold_only_the_requests_with_no_cached_result():
    # round 11J (replaces round 5's "the same batches with and without a cache"): results are cached per request, and
    # the batches are built from the uncached requests alone, so a cached request changes no other request's batch
    infos = {f"Shop/c{i}": CC.CommandInfo(f"Shop/c{i}", f"Do thing {i}.") for i in range(3)}
    items = [CC.CommandItem(f"p{i}", f"Shop/c{i % 3}", f"request {i}") for i in range(10)]
    cache = G._Cache(None)
    plain, _cached, sets = CC.plan(items, infos, model="m", batch_size=3)
    for item in items[:4]:
        cache.set(sets[item.id][1], {"answer": {"answer": item.command, "alternatives": []}})
    cached_plan, cached, _ = CC.plan(items, infos, model="m", batch_size=3, cache=cache)
    assert set(cached) == {sets[i.id][1] for i in items[:4]}
    rest, _none, _s = CC.plan(items[4:], infos, model="m", batch_size=3)
    assert [b.items for b in cached_plan] == [b.items for b in rest] and [b.names for b in cached_plan] == \
        [b.names for b in rest]
    assert {i.id for b in cached_plan for i in b.items} == {i.id for i in items[4:]}


class Deterministic:
    """A scripted model whose every answer depends on the WHOLE prompt (so a batch of other members would read
    differently): writer, proposer, blind reader and command reader of the library."""

    def __init__(self, budget_after: Optional[int] = None):
        self.calls = 0

    def __call__(self, prompt):
        self.calls += 1
        h = int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16)
        if prompt.startswith(I.ENGLISH.proposal_intro):
            keys = re.search(r"each with exactly the keys (.+), and nothing else", prompt)
            if keys:
                names = json.loads("[" + keys.group(1) + "]")
                return json.dumps([{k: f"Qv{k[:2]}{i}" for k in names} for i in range(8)])
            return json.dumps([f"Qv{i}" for i in range(8)])
        if prompt.startswith("You are writing test requests"):
            slots = list(dict.fromkeys(re.findall(r"write a slot `\{(\w+)\}`", prompt)))
            count = int(re.search(r"Answer with one JSON array of (\d+)", prompt).group(1))
            return json.dumps([f"ask {h % 97} {i} " + " ".join("{" + s + "}" for s in slots) for i in range(count)])
        numbered = re.findall(r"^(\d+)\. ", prompt.split("Requests:")[-1], flags=re.M)
        if prompt.startswith("Users send requests"):
            names = re.findall(r"^- ([\w/]+)", prompt, flags=re.M) or re.findall(r"^([\w/]+):", prompt, flags=re.M)
            listed = [n for n in names if "/" in n] or names
            return json.dumps({k: ([listed[(h + int(k)) % len(listed)]] if listed else []) for k in numbered})
        return json.dumps({k: {} for k in numbered}) if (h % 3) else "not json"


def _outputs(out: Path) -> dict:
    return {name: (out / name).read_bytes() for name in (G.ROWS_FILE, G.INTENT_FILE, G.EXTRACTION_FILE,
                                                          G.AUTHOR_REPORT_FILE) if (out / name).exists()}


@pytest.mark.parametrize("blind", [True, False])
def test_partial_cache_then_complete_then_budget_zero_reproduce_the_same_files(initialised, tmp_path, blind):
    folder = _copy("library", tmp_path)
    out = tmp_path / "out"
    options = dict(commands=("Library/member_report", "Library/find_record"), blind_batch_size=4,
                   command_batch_size=3, max_attempts=2, pairs=False, blind_check=blind)
    first = G.generate(folder, out, complete=Deterministic(), model_id="d", options=G.Options(budget=25, **options))
    assert first["calls"]["total"] == 25 and first["calls"]["refused_by_budget"]          # a partial run
    complete = G.generate(folder, out, complete=Deterministic(), model_id="d", options=G.Options(**options))
    assert complete["calls"]["total"] > 0 and complete["command_check"]["run"]
    files = _outputs(out)
    again = G.generate(folder, out, complete=Deterministic(), model_id="d", options=G.Options(budget=0, **options))
    assert again["calls"]["total"] == 0 and again["calls"]["refused_by_budget"] == {}
    assert _outputs(out) == files
    fresh = tmp_path / "fresh"
    shutil.copytree(out / G.CACHE_DIR, fresh / G.CACHE_DIR)
    copied = G.generate(folder, fresh, complete=Deterministic(), model_id="d", options=G.Options(budget=0, **options))
    assert copied["calls"]["total"] == 0 and _outputs(fresh) == files


# ---------------------------------------------------------------- item 4: the prompt scan covers the driver and the command line

def _imports(path: Path) -> set:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            out |= {node.module} if node.module else {a.name for a in node.names}
    return out


def _prompt_module_names() -> set:
    """Modules that build or send prompt text: ``instructions`` and every module importing it."""
    return {"instructions"} | {p.stem for p in PACKAGE.glob("*.py") if "instructions" in _imports(p)}


def test_the_person_facing_texts_cannot_reach_a_prompt():
    prompt_modules = _prompt_module_names()
    assert {"generate", "__main__", "phrasings"} <= prompt_modules
    report = PACKAGE / "report.py"
    assert not (_imports(report) & prompt_modules), _imports(report)          # imports no prompt module
    tree = ast.parse(report.read_text(encoding="utf-8"))
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and getattr(n.func, "id", getattr(n.func, "attr", "")) in ("complete", "_complete")]
    assert "report" not in {m for p in PACKAGE.glob("*.py") if p.stem in prompt_modules - {"generate"}
                            for m in _imports(p)}
    # in the driver, no call of a prompt module is given a report text
    gen = ast.parse((PACKAGE / "generate.py").read_text(encoding="utf-8"))
    aliases = {a.asname or a.name: a.name for n in ast.walk(gen) if isinstance(n, ast.ImportFrom) and n.level == 1
               and n.module is None for a in n.names}
    prompt_aliases = {alias for alias, mod in aliases.items() if mod in prompt_modules}
    report_alias = next(alias for alias, mod in aliases.items() if mod == "report")
    leaks = []
    for node in ast.walk(gen):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and isinstance(node.func.value, ast.Name) and node.func.value.id in prompt_aliases:
            for arg in [*node.args, *(k.value for k in node.keywords)]:
                if any(isinstance(n, ast.Name) and n.id == report_alias for n in ast.walk(arg)):
                    leaks.append((node.lineno, ast.unparse(node)[:60]))
    assert not leaks, leaks


def test_the_widened_scan_covers_generate_and_main_and_exempts_only_help_text():
    import importlib.util                          # the one scan lives in round 3's test module
    spec = importlib.util.spec_from_file_location("r3_scan", Path(__file__).with_name("test_shared_utterances_r3.py"))
    R3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R3)
    names = {p.name for p in R3._prompt_modules()}
    assert {"generate.py", "__main__.py"} <= names
    assert R3._prose_literals(PACKAGE / "generate.py") == []
    assert R3._prose_literals(PACKAGE / "__main__.py") == []
    # what the scan would find without the argparse exemption: only help text
    tree = ast.parse((PACKAGE / "__main__.py").read_text(encoding="utf-8"))
    helps = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "attr", getattr(n.func, "id", "")) in R3.ARGPARSE_CALLS]
    assert helps


# ---------------------------------------------------------------- item 5: the private-value check's length, 4 by default

def test_the_private_value_check_matches_values_of_four_characters_or_more_and_counts_refusals(tmp_path):
    assert G.Options().private_check_min_chars == 1                 # bd fix-0iuo.24 G4: the strictest
    assert G.SETTING_BASIS["private_check_min_chars"].startswith("1 (the strictest")

    class Pool:
        def __init__(self, values):
            self.values = {"x": values}
            self.conditional = {}

    harvested = [V.PoolValue(v, V.HARVESTED) for v in ("Ida", "Malmö", "Qv1")]
    public = [V.PoolValue("Qv1", V.PROPOSED)]
    state = G._State(G.Command("Depot/x", None, None, None, "", (), False, ()))
    state.pool, state.prompt_pool = Pool(harvested), Pool(public)
    assert G._private_values({"Depot/x": state}, 4) == {"Malmö"}   # "Ida" is shorter than 4; "Qv1" is public
    private = G._private_values({"Depot/x": state}, G.Options().private_check_min_chars)
    assert private == {"Ida", "Malmö"}                              # the default checks every harvested value
    calls = G._Calls(lambda p: "ok", None)
    calls.set_private(private - {"Ida"})
    assert calls.bound("blind_check")("is Ida here") == "ok"
    with pytest.raises(G.PrivateValueInPrompt):
        calls.bound("blind_check")("ship to MALMÖ today")
    assert calls.refused_private == {"blind_check": 1}


# ---------------------------------------------------------------- item 6: the framework adapter is retired

def test_the_count_of_spans_without_a_turn_is_the_framework_s_and_required():
    from fastworkflow.train.shared_utterances import harvest as H
    assert not (PACKAGE / "framework_adapter.py").exists()
    assert not any("framework_adapter" in _imports(p) for p in PACKAGE.glob("*.py"))
    assert H.store_contract()                       # the running framework has the method, so the contract holds
    source = (PACKAGE / "harvest.py").read_text(encoding="utf-8")
    assert "count_spans_without_turn" in source and "sqlite3.connect" not in source   # no table read of its own
