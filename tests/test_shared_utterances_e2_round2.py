"""Round 2 of the generic rewrite (bd fix-0iuo.23, stream E2): labels, absent choices, scaffolding, the blind reader's
values, the matcher's evidence, the register through the framework, the held-out file, privacy routing, recordings end
to end, the command line, and the package-wide guard against application words.

Fixtures are two domains unlike the one the package was first run on: the framework's own retail and library examples (copied at
test time) and small invented Inputs (a crate depot, a recipe box). No framework component is replaced; the model is a
scripted ``complete(prompt) -> text`` callable, which is the caller's model.

    bash tests/run_shared_utterances_tests.sh
"""
from __future__ import annotations

import ast
import collections
import datetime
import json
import os
import re
import shutil
import subprocess
import unicodedata
from pathlib import Path
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.observability import tracing          # moved by the framework (fix-bl97, e1d1657)
from fastworkflow.observability import store as obs
from fastworkflow.train.shared_utterances import blind_check as B
from fastworkflow.train.shared_utterances import command_check as CC
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import labels as L
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import phrasings as PH
from fastworkflow.train.shared_utterances import register as R
from fastworkflow.train.shared_utterances import value_pool as V
from fastworkflow.train.shared_utterances.instructions import ENGLISH

PACKAGE = Path(G.__file__).resolve().parent
#: More application command folders whose vocabulary the package may not hold (bd fix-0iuo.24 G26): read at run time
#: from the environment, ``os.pathsep``-separated, so no public test names a private application or a machine path.
#: Unset, the check runs on the framework's public examples alone (it never skips).
EXTRA_VOCABULARY_ROOTS = "FW_SHARED_UTTERANCES_EXTRA_VOCABULARY_ROOTS"


@pytest.fixture(scope="module")
def initialised():
    fastworkflow.init(env_vars={})


def _examples_root() -> Path:
    return Path(fastworkflow.__file__).resolve().parent / "examples"


def _copy(name: str, tmp_path: Path) -> Path:
    dst = tmp_path / name
    shutil.copytree(_examples_root() / name, dst, ignore=shutil.ignore_patterns("___*", "__pycache__"))
    return dst


# ---------------------------------------------------------------- 3. labels: what the extractor is told to produce

class EveryType(BaseModel):
    """A crate depot: one field of every type the extractor's signature handles."""
    label: str = Field(description="the crate label")
    count: int = Field(description="how many crates")
    weight: float = Field(description="kilograms")
    fragile: bool = Field(description="handle with care")
    insured: bool = False
    ship_on: datetime.date = Field(description="the day to ship")
    pickup_at: datetime.datetime = Field(description="pickup time")
    speed: Literal["slow", "fast"] = Field(description="how fast")
    size: Literal["S", "M", "L"] = "M"
    note: Optional[str] = None
    floor: Optional[int] = None
    tags: list[str] = Field(default_factory=list)
    extra_tags: list[str]
    depot: Optional[Literal["north", "south"]] = None


def test_the_target_of_an_unmentioned_argument_is_what_the_extractor_s_signature_says_for_every_type():
    signature = L.extractor_signature(EveryType)
    defaults = L.extraction_defaults(EveryType)
    assert set(defaults) == set(EveryType.model_fields)
    for name in EveryType.model_fields:
        assert defaults[name] == signature.output_fields[name].default, name
    target = L.target(EveryType, {"label": "AB-1", "speed": "fast"})
    assert target["label"] == "AB-1" and target["speed"] == "fast"
    for name in set(EveryType.model_fields) - {"label", "speed"}:
        assert target[name] == signature.output_fields[name].default, name
    # where the runtime's not-given value differs, the label follows the prompt (and the difference is documented)
    from fastworkflow.parameters.signatures import not_given_value
    differs = {n for n, info in EveryType.model_fields.items() if not_given_value(info) != defaults[n]}
    assert differs == {"floor", "note", "tags", "extra_tags"}   # Optional numbers and texts; lists
    fields = {f.name: f for f in F.read_fields(EveryType)}
    assert all(fields[n].extraction_default == defaults[n] for n in defaults)
    with pytest.raises(KeyError):
        L.target(EveryType, {"no_such": 1})


def test_a_classifier_decided_argument_is_not_in_the_target():
    class Box(BaseModel):
        dish: str = Field(description="the recipe")
        vegan: bool = Field(False, description="only vegan", json_schema_extra={"classifier_decides": True})

    assert "vegan" not in L.target(Box, {"dish": "soup"})
    assert {f.name: f.asked for f in F.read_fields(Box)} == {"dish": True, "vegan": False}


def test_every_absent_argument_is_in_not_given_and_labelled_by_one_rule():
    fields = F.read_fields(EveryType)
    pattern = P.Pattern(tuple((f.name, P.Level(P.ABSENT)) for f in fields))
    assert P.not_given_arguments(fields, pattern) == [f.name for f in fields]
    expected = P.expected_arguments(fields, pattern, {})
    assert expected == {f.name: f.extraction_default for f in fields}


# ---------------------------------------------------------------- 4. an absent choice with a default

class Recipe(BaseModel):
    kind: Literal["dish", "drink"] = Field("dish", description="what is made")
    name: str = Field(description="its name", json_schema_extra={"examples_by": {"kind": {"drink": ["Mint tea"]}}})


def test_an_absent_choice_takes_its_default_s_values_or_none_never_another_choice_s():
    fields = F.read_fields(Recipe)
    pool = V.build_pool(fields, constraint_values=12)
    absent = P.Pattern((("kind", P.Level(P.ABSENT)), ("name", P.Level(P.SLOT))))
    stated = P.Pattern((("kind", P.Level(P.VALUE, "drink")), ("name", P.Level(P.SLOT))))
    assert [v.value for v in pool.values_for("name", stated)] == ["Mint tea"]
    assert pool.values_for("name", absent) == []                     # the default "dish" has no values
    assert pool.condition_of("name", absent) is None
    V.merge_conditional(pool, {"name": ("kind", {"dish": [V.PoolValue("Pea soup", V.PROPOSED)]})})
    assert [v.value for v in pool.values_for("name", absent)] == ["Pea soup"]
    assert pool.condition_of("name", absent) == "kind=dish"
    assert G._absent_choice_gaps(V.build_pool(fields, constraint_values=12)) == [{"slot": "name", "on": "kind"}]


# ---------------------------------------------------------------- 6. the prompt's own scaffolding

def test_scaffolding_is_refused_by_kind_and_ordinary_requests_are_not():
    fields = F.read_fields(Recipe)
    pattern = P.Pattern((("kind", P.Level(P.ABSENT)), ("name", P.Level(P.SLOT))))
    prompt = PH.prompt_for("Box/find_recipe", "Finds a recipe.", fields, pattern, PH.Example("find the mint tea recipe"))
    scaffold = PH.scaffold_for(prompt, fields, ["Finds a recipe.", "find the mint tea recipe", "any kind of dish"],
                               ["Box/find_recipe", "Box/list_all", "save"])
    cases = {
        "name: {name}": "scaffolding:argument_label",
        "form: find {name}": "scaffolding:instruction_label",
        "find {name} <unspecified>": "scaffolding:placeholder",
        "find {name} (none)": "scaffolding:placeholder",
        "find_recipe {name}": "scaffolding:command_identifier",
        "Box/list_all then {name}": "scaffolding:command_identifier",
    }
    for text, kind in cases.items():
        assert PH.scaffolding_problem(text, scaffold) == kind, text
    # round 6: an absent argument is not shown, so "absent" is no state word of this prompt (the state word check reads
    # only the state words the prompt itself writes: test_shared_utterances_r6b)
    for text in ("find the {name} recipe please", "save {name} for later", "show me {name} (the spicy one)",
                 "find {name}, kind absent"):
        assert PH.scaffolding_problem(text, scaffold) is None, text
    typed = PH.scaffold_for(prompt, fields, [], [], typed=True)
    assert PH.scaffolding_problem("name: {name}", typed) is None


def test_the_typed_form_is_asked_only_when_the_workflow_s_seeds_write_it():
    assert "name: value" not in ENGLISH.seed_form and "name: value" not in ENGLISH.seed_free_form
    assert PH.seeds_write_typed_form(["find name: Mint tea"], ["name"])
    assert not PH.seeds_write_typed_form(["find the Mint tea recipe"], ["name"])
    plans = PH.line_forms("k", 12, typed=True)
    assert any(form == ENGLISH.typed_form for form in plans)
    assert all(form != ENGLISH.typed_form for form in PH.line_forms("k", 12))


# ---------------------------------------------------------------- 7. a value written for an absent argument

class Sum(BaseModel):
    expression: str = Field(description="the arithmetic expression")


def test_the_blind_reader_reads_values_so_a_value_written_for_an_absent_argument_fails():
    fields = F.read_fields(Sum)
    pattern = P.Pattern((("expression", P.Level(P.ABSENT)),))
    item = B.BlindItem("p1#0", "work out the sum of 15 and 27", "work out the sum of 15 and 27", pattern)
    answer = json.dumps({"1": {"expression": {"words": "the sum of 15 and 27", "value": "15 + 27"}}})
    got, _ = B.check("calc", "Works out arithmetic.", fields, [item], complete=lambda p: answer, model="m")
    assert got["p1#0"]["ok"] is False
    assert "a program should receive" in B.prompt_for("calc", "", fields, [item])
    quiet = json.dumps({"1": {"expression": {"words": "the sum", "value": None}}})
    got, _ = B.check("calc", "Works out arithmetic.", fields, [item], complete=lambda p: quiet, model="m2")
    assert got["p1#0"]["ok"] is True


# ---------------------------------------------------------------- 8. the matcher's evidence

def test_the_command_check_lists_commands_as_the_framework_s_matcher_does(initialised, tmp_path):
    from fastworkflow.intent import intent_detector; from fastworkflow.agent import workflow_agent
    folder = _copy("retail_workflow", tmp_path)
    infos, report = CC.infos_from_framework(folder)
    assert report["contexts_failed"] == 0 and infos
    name = next(n for n, i in infos.items() if i.examples)
    info = infos[name]
    prompt = CC.prompt_for([name], infos, ["a request"], examples=CC.matcher_examples())
    assert intent_detector.candidate_line(name, info.description, info.examples, workflow_agent.MATCHER_EXAMPLES) in prompt
    assert CC.matcher_examples() == workflow_agent.MATCHER_EXAMPLES


# ---------------------------------------------------------------- 9. register through the framework, caseless quoting

def test_splitter_examples_come_through_the_framework_and_quoting_reads_declared_values_in_any_script(tmp_path):
    empty = tmp_path / "empty_wf"
    (empty / "_commands").mkdir(parents=True)
    assert R.splitter_examples(empty).source == R.NONE
    folder = tmp_path / "wf"
    (folder / "_commands").mkdir(parents=True)
    (folder / "_commands" / "_workflow.py").write_text('class Context:\n    split_examples = [("「東京物語」を探して借りる", '
                                                       '["「東京物語」を探す", "東京物語 を借りる"])]\n',
                                                     encoding="utf-8")
    found = R.splitter_examples(folder)
    assert found.source == R.WORKFLOW and len(found.texts) == 2
    evidence = R.quote_evidence(["「東京物語」を探す", "東京物語 を借りる", "“Mint tea” please"], ["東京物語", "Mint tea"])
    assert sum(evidence["quoted"].values()) + sum(evidence["unquoted"].values()) >= 3
    policy, report = R.quote_policy_from_examples(["“Mint tea” x"] * 5, ["Mint tea"], bounds=(1, 3))
    assert policy is not None and report["p_by_length"]["2-3"] == 1.0


# ---------------------------------------------------------------- 2. the held-out file

def test_a_held_out_file_reads_texts_and_ids_and_says_what_it_did_not_expect(tmp_path):
    path = tmp_path / "held.jsonl"
    path.write_text(json.dumps({"utterance": "track crate 7", "case": "c1", "note": "x"}) + "\n", encoding="utf-8")
    held = G.read_heldout(path, ("utterance",), {"case": "tasks"})
    assert held.texts == ["track crate 7"] and held.ids == {"tasks": ["c1"]}
    assert held.report["unexpected_keys"] == ["note"]
    with pytest.raises(G.GenerationError):
        G.read_heldout(path, ("text",))
    with pytest.raises(G.GenerationError):
        G.read_heldout(path, ("utterance",), {"case": "nonsense"})


def test_demos_that_equal_a_held_out_text_never_reach_a_pair(initialised, tmp_path):
    from fastworkflow.parameters.signatures import get_trainset
    folder = _copy("retail_workflow", tmp_path)
    (folder / "___command_info").mkdir()
    for labelled in (_examples_root() / "retail_workflow" / "___command_info").glob("*_param_labeled.json"):
        shutil.copy(labelled, folder / "___command_info" / labelled.name)
    commands, _report, _definition = G.load_workflow(folder)
    for c in commands:
        if c.input_model is None:
            continue
        trainset = get_trainset(c.name, str(folder))
        if not trainset:
            continue
        held = [" ".join(str(trainset[0][k]) for k in trainset[0].inputs().keys())]
        parts = G._extractor_parts(c.input_model, c.name, folder, held)
        assert parts.report["demos_heldout_removed"] >= 1
        assert all(G._demo_text(d) != G._normal_text(held[0]) for d in parts.demos)
        return
    raise AssertionError("no labelled demos in the copied example")


# ---------------------------------------------------------------- 1. privacy routing, 15. recordings end to end

class Scripted:
    """The caller's model: values and records for proposal prompts, slot-writing requests for writing prompts, ``{}`` /
    ``[]`` otherwise. Every prompt is kept so a test can look for a value in it."""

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
                return json.dumps([{k: f"Rec{k[:2]}{i}" for k in names} for i in range(n)])
            return json.dumps([f"Val{i}" for i in range(n)])
        if prompt.startswith("You are writing test requests"):
            slots = list(dict.fromkeys(re.findall(r"write a slot `\{(\w+)\}`", prompt)))
            return json.dumps([("please handle case " + str(i) + " " + " ".join("{" + s + "}" for s in slots)).strip()
                               for i in range(n)])
        if "JSON object" in prompt[-300:]:
            return "{}"
        return "[]"


def _seed_store(path: Path, command: str, params: list[dict]) -> None:
    sink = obs.SQLiteTraceSink(str(path))
    for i, p in enumerate(params):
        stamp = datetime.datetime(2026, 11, 1, tzinfo=datetime.timezone.utc) + datetime.timedelta(days=i)
        ns = int(stamp.timestamp() * 1e9)
        sink.emit_span(tracing.Span(span_id=f"s{i:04d}", trace_id=f"k{i}", name=tracing.SPAN_COMMAND,
                                    kind=tracing.KIND_TOOL, command_name=command, start_ns=ns, end_ns=ns + 1,
                                    status=tracing.STATUS_OK, task_id=f"t{i}",
                                    attributes={"raw_command": command, "parameters": p, "success": True,
                                                "response_text": "done"}))
        sink.emit_turn_record(fastworkflow.TurnResult(
            turn_output=fastworkflow.TurnOutput(turn_key=f"k{i}", status=fastworkflow.TurnStatus.COMPLETED, answer="ok",
                                                command_outputs=[fastworkflow.CommandOutput(
                                                    command_name=command, command_parameters=p,
                                                    command_response=fastworkflow.CommandResponse(response="r",
                                                                                                 success=True))]),
            channel_id="c", conversation_id=1, user_message=f"request {i}", started_at=stamp.isoformat(),
            task_id=f"t{i}"))
    assert sink.flush()
    sink.close()


RECORDED = ["#ZQ9001", "#ZQ9002", "#ZQ9003", "#ZQ9004"]


def _recorded_run(tmp_path: Path, out: Path, **options):
    folder = _copy("retail_workflow", tmp_path)
    store = tmp_path / "observability.sqlite3"
    _seed_store(store, "cancel_pending_order", [{"order_id": v, "reason": "no longer needed"} for v in RECORDED])
    held = tmp_path / "held.json"
    held.write_text(json.dumps([{"text": "request 0", "task": "t0"}]), encoding="utf-8")
    model = Scripted()
    manifest = G.generate(folder, out, complete=model, model_id="scripted", recordings=store, heldout=held,
                          heldout_id_keys={"task": "tasks"},
                          options=G.Options(commands=("cancel_pending_order",), blind_check=False, command_check=False,
                                            pairs=False, **options))
    return manifest, model


def test_recordings_end_to_end_keep_every_harvested_value_out_of_every_prompt(initialised, tmp_path):
    out = tmp_path / "out"
    manifest, model = _recorded_run(tmp_path, out)
    assert manifest["privacy"]["outputs"].startswith("in no git work tree")
    assert (out / "rows.jsonl").is_file() and (out / ".recorded_values_private").is_file()
    assert (out / "cache" / ".recorded_values_private").is_file()
    assert not any(v in p for p in model.prompts for v in RECORDED)
    assert manifest["heldout"]["ids"] == {"tasks": 1}
    assert manifest["recordings"]["store"] and manifest["valid"] is True


def test_with_recordings_an_output_folder_git_does_not_ignore_is_refused_unless_overridden(initialised, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    with pytest.raises(G.PrivateOutputError):
        _recorded_run(tmp_path / "a", repo / "out")
    manifest, _ = _recorded_run(tmp_path / "b", repo / "out2", allow_unignored_outputs=True)
    assert manifest["privacy"]["override"] is True and manifest["privacy"]["outputs"] == "NOT git-ignored"
    (repo / ".gitignore").write_text("out3/\n", encoding="utf-8")
    manifest, _ = _recorded_run(tmp_path / "c", repo / "out3")
    assert manifest["privacy"]["outputs"] == "git-ignored"


# ---------------------------------------------------------------- 5, 13: day-zero rates, manifest, the command check stage

def test_day_zero_targets_and_realised_rates_constants_and_the_package_source_are_recorded(initialised, tmp_path):
    folder = _copy("retail_workflow", tmp_path)
    out = tmp_path / "out"
    model = Scripted()
    manifest = G.generate(folder, out, complete=model, model_id="scripted",
                          options=G.Options(commands=("cancel_pending_order", "calculate"), pairs=True))
    target = manifest["settings"]["stated_rate_target"]
    # bd fix-0iuo.23 round 8: a required argument is stated in every row with no recorded rate; an optional one at the
    # day-zero rate (bd fix-0iuo.24 G8: uniform over its 3 enumerated levels, absent and its 2 values, 1 of which is not
    # the default); a choice's non-default values share its rate uniformly (here one value besides the default)
    assert target["value"]["cancel_pending_order"] == {"order_id": 1.0, "reason": 0.333333,
                                                        "reason='no longer needed'": 0.333333}
    assert manifest["settings"]["answer_target_basis"]["value"]["cancel_pending_order"]["order_id"]["stated"] == \
        "required: stated in every row (no recorded rate)"
    rates = manifest["commands"]["cancel_pending_order"]["stated_rates"]
    assert set(rates["arguments"]) == {"order_id", "reason"}
    assert set(rates["choice_values"]["reason"]) == {"no longer needed", "ordered by mistake"}
    assert manifest["package_digest"] == manifest["package_digest_at_end"] and manifest["valid"] is True
    assert (out / manifest["package_source"]).is_file()
    assert "phrasings.SCAFFOLD_KINDS" in manifest["constants"] and manifest["instructions"]["language"] == "en" and manifest["settings"]["drop_null_required"]["value"] is False
    assert manifest["command_check"]["run"] is True and manifest["command_check"]["examples_shown"] >= 1
    assert manifest["libraries"]["pydantic"] and "dirty" in manifest["framework"]
    report = (out / "author_report.md").read_text(encoding="utf-8")
    assert report.startswith("# What the workflow could declare") and "## Empty outputs" in report
    assert "does not read" not in report


# ---------------------------------------------------------------- the command line

def test_the_command_line_runs_end_to_end_with_no_call_at_budget_zero(initialised, tmp_path):
    from fastworkflow.train.shared_utterances import __main__ as M
    folder = _copy("retail_workflow", tmp_path)
    env = tmp_path / "fastworkflow.env"
    env.write_text("LLM_SYNDATA_GEN=openai/never-called\n", encoding="utf-8")
    out = tmp_path / "out"
    assert M.main([str(folder), "--out", str(out), "--env", str(env), "--budget", "0", "--commands", "calculate",
                   "--seed", "0", "--temperature", "1"]) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["calls"]["total"] == 0
    assert manifest["settings"]["seed"]["source"] == G.CALLER          # given explicitly, even at its default
    assert manifest["run_info"]["role"] == "SYNDATA_GEN" and str(env) in manifest["run_info"]["env_files"]
    with pytest.raises(SystemExit):
        M.main([str(folder), "--out", str(out), "--env", str(tmp_path / "missing.env")])


# ---------------------------------------------------------------- 15. no application word anywhere in the package

#: A token of an application's vocabulary that the framework's own non-example source, or the Python standard library's
#: own source (its tests left out), uses at least this many times is a word of the language the code is written in
#: (Python, English, the framework's own terms), not an application word. Basis: an application word reaches those
#: sources at most in a stray example or comment; three uses means they speak that word themselves. The excluded tokens
#: are computed here at test time, never written down.
COMMON_IN_FRAMEWORK = 3


def _tokens(text: str) -> list[str]:
    words = []
    for run in re.findall(r"\w+", unicodedata.normalize("NFKC", text)):
        for part in re.split(r"_+|(?<=[a-z0-9])(?=[A-Z])", run):
            if part and not part.isdigit():
                words.append(part.casefold())
    return words


def _vocabulary(commands_dir: Path) -> set[str]:
    """Command names, field names, declared example values, ``words`` and ``examples_by`` of every command file under
    *commands_dir*, as tokens (read with ``ast``: nothing is imported)."""
    vocab: set[str] = set()
    for path in commands_dir.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        vocab.update(_tokens(path.stem))
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                vocab.update(_tokens(node.target.id))
            if isinstance(node, ast.keyword) and node.arg == "examples":
                vocab.update(t for c in ast.walk(node.value) if isinstance(c, ast.Constant) and isinstance(c.value, str)
                             for t in _tokens(c.value))
            if isinstance(node, ast.Dict):      # the declared ``words`` and ``examples_by`` (never ``meanings`` prose)
                for key, value in zip(node.keys, node.values):
                    if isinstance(key, ast.Constant) and key.value in ("words", "examples_by"):
                        vocab.update(t for c in ast.walk(value)
                                     if isinstance(c, ast.Constant) and isinstance(c.value, str) for t in _tokens(c.value))
    return vocab


def _framework_counts() -> collections.Counter:
    """Token counts of the framework's non-example source and of the standard library's non-test source."""
    import sysconfig
    counts: collections.Counter = collections.Counter()
    roots = ((Path(fastworkflow.__file__).resolve().parent, {"examples", "__pycache__", "_workflows"}),
             (Path(sysconfig.get_paths()["stdlib"]), {"test", "tests", "idle_test", "__pycache__", "site-packages"}))
    for root, skipped in roots:
        for path in root.rglob("*.py"):
            if skipped & set(path.relative_to(root).parts):
                continue
            counts.update(_tokens(path.read_text(encoding="utf-8", errors="replace")))
    return counts


def _package_tokens() -> list[tuple[str, int, str]]:
    """``(file, line, token)`` for every token of every string literal and identifier of the package (AST walk)."""
    out = []
    for path in sorted(PACKAGE.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            texts = []
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                texts.append(node.value)
            elif isinstance(node, ast.Name):
                texts.append(node.id)
            elif isinstance(node, ast.Attribute):
                texts.append(node.attr)
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
                texts.append(node.name)
            elif isinstance(node, ast.arg):
                texts.append(node.arg)
            for text in texts:
                out += [(path.name, getattr(node, "lineno", 0), t) for t in _tokens(text)]
    return out


def test_the_package_holds_no_word_of_any_application_it_was_run_on():
    vocab = set()
    for example in sorted(p for p in _examples_root().iterdir() if (p / "_commands").is_dir()):
        vocab |= _vocabulary(example / "_commands")
    sources = ["public examples"]
    extra = [Path(p) for p in os.environ.get(EXTRA_VOCABULARY_ROOTS, "").split(os.pathsep) if p.strip()]
    for root in extra:
        assert root.is_dir(), f"{EXTRA_VOCABULARY_ROOTS} names a folder that does not exist"
        vocab |= _vocabulary(root)
    if extra:
        sources.append(f"{len(extra)} folder(s) of {EXTRA_VOCABULARY_ROOTS}")
    common = {t for t, n in _framework_counts().items() if n >= COMMON_IN_FRAMEWORK}
    application = vocab - common
    hits = [(f, line) for f, line, t in _package_tokens() if t in application]
    # never print the words: counts and file:line only
    assert not hits, f"{len(hits)} application token(s) in the package ({', '.join(sources)}): " + \
        ", ".join(f"{f}:{line}" for f, line in hits[:40])
