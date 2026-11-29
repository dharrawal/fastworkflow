"""The generator's single entry point (``shared_utterances.generate``, bd fix-0iuo.23 stream D) on real workflows.

The workflows are copies of two of the framework's own examples (a library with a context hierarchy, zero-argument
commands and planning commands; a retail order desk with typed and list fields), taken from the framework at test time
into a temp folder. The model is a scripted ANSWER SOURCE: the caller-supplied ``complete(prompt) -> text`` callable,
which answers each prompt from what the prompt itself asks (its slots, its count); no framework component is replaced.
Run on the current framework by ``tests/run_shared_utterances_tests.sh``.
"""
from __future__ import annotations

import ast
import json
import re
import shutil
from pathlib import Path

import pytest


PACKAGE = Path(__file__).resolve().parents[1] / "fastworkflow" / "train" / "shared_utterances"


def _examples_root() -> Path:
    import fastworkflow
    return Path(fastworkflow.__file__).resolve().parent / "examples"


def _copy(name: str, tmp_path: Path) -> Path:
    dst = tmp_path / name
    shutil.copytree(_examples_root() / name, dst, ignore=shutil.ignore_patterns("___*", "__pycache__"))
    return dst


class ScriptedModel:
    """The caller's model, scripted: values for a value prompt, requests that write every asked slot for a writing prompt,
    ``{}`` for a dependency prompt and ``[]`` for a reading prompt (which then reads nothing). Counts every call."""

    def __init__(self):
        self.calls = 0

    def __call__(self, prompt: str) -> str:
        self.calls += 1
        count = re.search(r"Answer with one JSON array of (\d+)", prompt)
        if prompt.startswith("You are preparing test data"):
            n = int(count.group(1)) if count else 6
            return json.dumps([f"Value{chr(0x41 + i % 26)}{i}" for i in range(n)])
        if prompt.startswith("You are writing test requests"):
            n = int(count.group(1)) if count else 6
            slots = list(dict.fromkeys(re.findall(r"write a slot `\{(\w+)\}`", prompt)))
            return json.dumps([("please do step " + str(i) + " " + " ".join("{" + s + "}" for s in slots)).strip()
                               for i in range(n)])
        if "JSON object" in prompt[-300:]:
            return "{}"
        return "[]"


@pytest.fixture(scope="module")
def initialised():
    import fastworkflow
    fastworkflow.init(env_vars={})


def _generate(folder, out, model, **options):
    from fastworkflow.train.shared_utterances import generate as G
    return G.generate(folder, out, complete=model, model_id="scripted|{}",
                      options=G.Options(blind_check=False, command_check=False, **options))


def test_the_whole_pipeline_runs_at_day_zero_and_the_manifest_says_where_every_setting_came_from(initialised, tmp_path):
    from fastworkflow.train.shared_utterances import generate as G
    for name in ("library", "retail_workflow"):
        folder = _copy(name, tmp_path)
        out = tmp_path / f"out_{name}"
        model = ScriptedModel()
        manifest = G.generate(folder, out, complete=model, model_id="scripted|{}",
                              options=G.Options(blind_check=False, command_check=False))
        on_disk = json.loads((out / G.MANIFEST_FILE).read_text())
        assert on_disk["model_id"] == "scripted|{}" and on_disk["calls"]["total"] == model.calls > 0
        assert set(on_disk["calls"]["made"]) <= {"dependencies", "proposals", "phrasings", "regenerate",   # r11: the coverage loop
                                                 "variations"}          # r11: the style variations (default 1)
        assert on_disk["framework"]["path"] and on_disk["package_digest"] and "samples" in on_disk["rerun"]
        assert on_disk["recordings"] == {"store": None} and on_disk["heldout"]["texts"] == 0
        for setting in on_disk["settings"].values():                     # every setting: value, source, basis
            assert {"value", "source", "basis"} <= set(setting) and setting["basis"]
            assert setting["source"] in (G.DEFAULT, G.WORKFLOW, G.RECORDINGS, G.R.AUTHOR, G.CALLER, G.DERIVED)
        assert {f for f in G.Options.__dataclass_fields__} <= set(on_disk["settings"])
        assert on_disk["settings"]["register_decided"]["source"] == G.WORKFLOW
        commands = on_disk["commands"]
        assert commands and on_disk["load"]["core_left_out"]                 # the framework's core commands are not generated for
        for entry in commands.values():
            assert {"kind", "contexts", "fields_by_kind", "rows", "skips"} <= set(entry)
            assert all({"stage", "reason"} <= set(s) for s in entry["skips"])
        rows = [json.loads(line) for line in (out / G.ROWS_FILE).read_text().splitlines()]
        assert {r["command"] for r in rows} <= set(commands)
        zero = [c for c, e in commands.items() if not e["fields"]]
        assert zero, name                                                 # each example has a command with no argument
        assert any(r["arguments"] == {} for r in rows if r["command"] in zero)
        report = (out / G.AUTHOR_REPORT_FILE).read_text()
        assert all(f"## {c}" in report for c in commands)
        pairs = [json.loads(line) for line in (out / G.PAIRS_FILE).read_text().splitlines()]
        assert pairs
        if name == "library":
            assert {e["kind"] for e in commands.values()} == {"execution", "planning"}
            assert len({tuple(e["contexts"]) for e in commands.values()}) > 2          # a context hierarchy
        manifest_rows = sum(e["rows"]["filled"] for e in commands.values())
        assert manifest_rows == len(rows) == manifest["views"]["rows"]


def test_a_pair_is_the_framework_extractor_s_own_prompt_and_answer_format(initialised, tmp_path):
    from fastworkflow import ModuleType
    from fastworkflow.core.command_routing import RoutingRegistry
    from fastworkflow.parameters.signatures import extraction_signature, not_given_value
    from fastworkflow.train.shared_utterances import dataset as D
    from fastworkflow.train.shared_utterances import generate as G
    folder = _copy("retail_workflow", tmp_path)
    out = tmp_path / "out"
    _generate(folder, out, ScriptedModel())
    definition = RoutingRegistry.get_definition(str(folder))
    pairs = [json.loads(line) for line in (out / G.PAIRS_FILE).read_text().splitlines()]
    extraction = {D.row_id(r): r for r in map(json.loads, (out / G.EXTRACTION_FILE).read_text().splitlines())}
    checked_absent = 0
    for pair in pairs:
        model = definition.get_command_class(pair["command"], ModuleType.COMMAND_PARAMETERS_CLASS)
        parts = G._extractor_parts(model, pair["command"], folder)
        assert pair["messages"] == G.extraction_messages(model, pair["command"], folder, pair["text"], parts)
        assert pair["messages"][-1]["content"].count(pair["text"]) == 1
        target = json.loads(pair["target"])
        signature = extraction_signature(model)
        # the chain-of-thought field, then the extractor's fields in its order
        assert list(target)[1:] == list(signature.output_fields) and list(target)[0] not in signature.output_fields
        row = extraction[pair["id"]]          # by row id: rows of different patterns may share a text
        for name in row.get("not_given") or ():
            if name in target:
                assert target[name] == json.loads(json.dumps(not_given_value(model.model_fields[name]), default=str))
                checked_absent += 1
    assert checked_absent                                     # a label with an absent argument holds the framework's value


def test_a_rerun_makes_no_model_call_and_writes_the_same_files(initialised, tmp_path):
    from fastworkflow.train.shared_utterances import generate as G
    folder = _copy("library", tmp_path)
    out = tmp_path / "out"
    first = ScriptedModel()
    _generate(folder, out, first)
    files = {n: (out / n).read_bytes() for n in (G.ROWS_FILE, G.INTENT_FILE, G.EXTRACTION_FILE, G.PAIRS_FILE)}
    again = ScriptedModel()
    manifest = _generate(folder, out, again)
    assert first.calls > 0 and again.calls == 0 and manifest["calls"]["total"] == 0
    assert files == {n: (out / n).read_bytes() for n in files}
    assert [p.name for p in out.iterdir() if p.is_dir()] == [G.CACHE_DIR]            # one cache folder


def test_the_budget_is_respected_and_what_it_stopped_is_reported(initialised, tmp_path):
    folder = _copy("library", tmp_path)
    model = ScriptedModel()
    manifest = _generate(folder, tmp_path / "out", model, budget=5)
    assert model.calls == manifest["calls"]["total"] <= 5
    assert manifest["calls"]["refused_by_budget"]
    stopped = [s for e in manifest["commands"].values() for s in e["skips"] if s["reason"] == "budget"]
    assert stopped and all(s["stage"] for s in stopped)
    # a later run without the cap pays only for what the capped run did not get: every answer it got is reused
    more = ScriptedModel()
    _generate(folder, tmp_path / "out", more)
    full = ScriptedModel()
    _generate(_copy("library", tmp_path / "again"), tmp_path / "out_full", full)
    assert model.calls + more.calls == full.calls


def test_the_readers_run_and_an_unreadable_answer_is_reported_never_silent(initialised, tmp_path):
    from fastworkflow.train.shared_utterances import generate as G
    folder = _copy("library", tmp_path)
    out = tmp_path / "out"
    manifest = G.generate(folder, out, complete=ScriptedModel(), model_id="scripted|{}",
                          options=G.Options(commands=("Library/find_book", "Library/count_overdue"), agent_rows=False))
    blind = [e["blind_check"] for e in manifest["commands"].values()]
    assert all(b.get("a:unanswered", 0) > 0 for b in blind)        # a reader that answers nothing keeps nothing
    # every fill a reader must judge is read; a row the check does not pass stays an intent row, unusable for
    # extraction, and says why. Round 11: a row whose every argument is a given value (the code check's) needs no reading
    extraction = [json.loads(line) for line in (out / G.EXTRACTION_FILE).read_text().splitlines()]
    assert all(not r["not_given"] for r in extraction)
    rows = [json.loads(line) for line in (out / G.ROWS_FILE).read_text().splitlines()]
    judged = [r for r in rows if r["not_given"]]
    # (round 11: the code check refuses first a row that writes another pool value, here a number of a pagination slot)
    assert judged and all(any(u.startswith(("blind check:", "code check:")) for u in r["extraction_unusable"])
                          for r in judged)
    assert all(sh["stage"] in (G.R.LOSS_UNANSWERED, G.R.LOSS_CODE) for e in manifest["commands"].values()   # per shape
               for sh in e["shapes"].values() if sh["rows"] and not sh["usable"])


def test_options_are_checked_and_an_unknown_command_is_an_error(initialised, tmp_path):
    from fastworkflow.train.shared_utterances import generate as G
    with pytest.raises(ValueError):
        G.Options(register="formal")
    with pytest.raises(ValueError):
        G.Options(implied_share=1.0)
    with pytest.raises(G.GenerationError, match="unknown command"):
        G.generate(_copy("library", tmp_path), tmp_path / "out", complete=ScriptedModel(), model_id="m",
                   options=G.Options(commands=("NoSuch/command",)))


def test_held_out_texts_are_read_by_the_caller_s_keys(tmp_path):
    from fastworkflow.train.shared_utterances import generate as G
    path = tmp_path / "h.json"
    path.write_text(json.dumps({"cases": [{"utterance": "Lend Dune to Ann", "id": "x"}, {"utterance": "Lend Dune to Ann"}],
                                "notes": ["not a case"]}))
    assert G.read_heldout(path, ("utterance",)).texts == ["Lend Dune to Ann"]
    with pytest.raises(G.GenerationError):                         # a wrong key never passes silently
        G.read_heldout(path, ("text",))
    lines = tmp_path / "h.jsonl"
    lines.write_text('{"text": "Cancel #A1"}\n{"text": "Rücksendung für Bestellung 7"}\n')
    assert G.read_heldout(lines).texts == ["Cancel #A1", "Rücksendung für Bestellung 7"]
    assert G.read_heldout(None).texts == []


def _framework_vocabulary(root: Path) -> set[str]:
    words = set()
    for path in root.rglob("*.py"):
        if "examples" in path.relative_to(root).parts:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        words |= {c.value.casefold() for c in ast.walk(tree) if isinstance(c, ast.Constant) and isinstance(c.value, str)}
    return words


def test_the_package_source_holds_no_word_of_any_example_workflow():
    """No module-level string literal of the package equals a command name, a field name or a declared example value of
    ANY of the framework's example workflows, read here at test time (the words are never written in this file). A word
    the framework's own code uses as a literal (``name``, ``text``, ``status``) is framework vocabulary, not an
    application's, and is set aside."""
    import fastworkflow
    root = Path(fastworkflow.__file__).resolve().parent
    application: set[str] = set()
    for path in (root / "examples").rglob("_commands/**/*.py"):
        application.add(path.stem.casefold())
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                application.add(node.target.id.casefold())
            if isinstance(node, ast.keyword) and node.arg in ("examples", "examples_by"):
                application |= {c.value.casefold() for c in ast.walk(node.value)
                                if isinstance(c, ast.Constant) and isinstance(c.value, str)}
    assert len(application) > 50
    application -= _framework_vocabulary(root)
    found = {}
    for path in sorted(PACKAGE.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                for c in ast.walk(node.value):
                    if isinstance(c, ast.Constant) and isinstance(c.value, str) and c.value.casefold() in application:
                        found.setdefault(path.name, []).append(c.value)
    assert not found, found


def test_a_validator_s_rewrite_of_an_absent_argument_never_becomes_its_label_and_refusals_are_read_from_data():
    from pydantic import BaseModel, model_validator

    import fastworkflow
    from fastworkflow.parameters.signatures import not_given_value
    from fastworkflow.train.shared_utterances import fill as FL

    class Ticket(BaseModel):
        ticket: str
        shelf: str = ""

        @model_validator(mode="after")
        def prefix(self):
            if not self.ticket.startswith("#"):
                self.ticket = "#" + self.ticket          # decorates whatever it is given, the not-given value too
            return self

    marker = not_given_value(Ticket.model_fields["ticket"])
    status, gold, _ = FL.check_row(Ticket, "t", "open a ticket", {"ticket": marker, "shelf": ""}, {"ticket"})
    assert status == "ok" and gold["ticket"] == marker
    status, gold, _ = FL.check_row(Ticket, "t", "open ticket A1", {"ticket": "A1", "shelf": ""}, set())
    assert status == "rewritten" and gold["ticket"] == "#A1"

    class Words(BaseModel):
        code: str
        note: str = ""

        @model_validator(mode="after")
        def refuse(self):
            raise fastworkflow.Refused("code and note do not fit")      # names no field in its data

    # the words name both fields, but only the refusal's data is read: unattributed, so the row is refused
    assert FL.check_row(Words, "w", "x", {"code": marker, "note": "n"}, {"code"})[0] == "dropped"


def test_the_slot_order_check_reads_only_stated_groups_and_keeps_an_after_command_name_slot_last():
    from fastworkflow.train.shared_utterances import phrasings as PH
    text = "move from {target} to {source}"
    assert PH.text_problem(text, ["source", "target"], []) is None                        # no group stated: no order rule
    assert PH.text_problem("note {text} on {member}", ["member", "text"], [], after_command_name=["text"]) == \
        "after_command_name_slot_not_last"
    assert PH.text_problem("on {member} note {text}", ["member", "text"], [], after_command_name=["text"]) is None


def test_a_prompt_holding_a_harvested_value_is_never_sent_and_answers_replay(tmp_path):
    from fastworkflow.train.shared_utterances import generate as G
    sent = []
    calls = G._Calls(lambda p: sent.append(p) or "ok", budget=3, model_id="m", answers=tmp_path / "answers.jsonl")
    calls.set_private({"Ölmez Kaya"})
    with pytest.raises(G.PrivateValueInPrompt):
        calls.bound("blind_check")("Read: lend it to Ölmez Kaya")
    with pytest.raises(G.PrivateValueInPrompt):                    # whole words, case folded
        calls.bound("blind_check")("Read: lend it to ÖLMEZ KAYA.")
    assert sent == [] and calls.refused_private["blind_check"] == 2 and calls.refused["blind_check"] == 0
    assert calls.bound("blind_check")("Read: lend it to Ölmez Kayan") == "ok" and len(sent) == 1   # not the whole word
    sent.clear()
    ask = calls.bound("phrasings")
    assert ask("write it") == "ok" and ask("write it") == "ok" and len(sent) == 2     # asked twice: two calls
    with pytest.raises(G.BudgetExhausted):
        ask("another prompt")
    again = G._Calls(lambda p: pytest.fail("no call on a replay"), budget=0, model_id="m",
                     answers=tmp_path / "answers.jsonl")
    assert again.bound("phrasings")("write it") == "ok" and again.bound("phrasings")("write it") == "ok"
    assert again.total == 0 and again.replayed["phrasings"] == 2
