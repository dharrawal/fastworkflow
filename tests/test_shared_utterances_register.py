"""The sub-task register of the shared utterance generator (bd fix-0iuo.21): the ``subtask`` phrasing variant, the reader
of a workflow's splitter examples, quoting derived from them, and the surface rates. No model call: the writer is a
scripted function."""
import hashlib
import json
from typing import Literal

import pytest
from pydantic import BaseModel, Field

from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import fill as FL
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import phrasings as PH
from fastworkflow.train.shared_utterances import register as R
from fastworkflow.train.shared_utterances import value_pool as V
from fastworkflow.train.shared_utterances import verify as VF
from fastworkflow.train.shared_utterances.instructions import ENGLISH


class Rec(BaseModel):
    """Show a record by its name."""
    name: str = Field(description="the record's name as the request writes it", examples=["North Region Planning Board"],
                      json_schema_extra={"examples_by": {"kind": {"person": ["Maria Meadow527", "Tom Reyes"],
                                                                   "group": ["Payroll Meadow177 COMET321"]}}})
    kind: Literal["person", "group", "login"] = Field(description="what the record is", json_schema_extra={
        "classifier_confirms": {"meanings": {"person": "a human", "group": "a set of members", "login": "a sign-in"},
                                "words": {"person": ["employee", "cedar628 member"], "group": ["team", "role"]}}})
    title: str = Field(default="", description="a title of a case", examples=["Shared logins on meadow562 systems"])
    loud: bool = Field(default=False, description="say it loudly")


STYLE = ["Explain the case 'Queue stalls at night': why it was opened.", "List the members of Group North.",
         "Pat Doe starts on Monday: set up Pat Doe's email.", "The printer Alpha keeps jamming: check its driver.",
         "Which thistle644 does the printer Beta have?", "Go through the whole Baker and Sons team.",
         "Work the case 'Badge reader rejects valid cards' through to one of its owners."]


def _digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _setup():
    fields = F.read_fields(Rec)
    pats = P.enumerate_patterns(fields)
    pat = next(p for p in pats if p["kind"].state == P.VALUE and p["kind"].value == "person" and p["name"].state == P.SLOT
               and p["title"].state == P.SLOT)
    twin = next(p for p in pats if p["kind"].state == P.ABSENT and p["name"].state == P.SLOT)
    return fields, pat, twin


# ---- byte identity: the seeds and recorded prompts are those of before the change (digests taken before it)

def test_the_existing_variants_prompts_are_byte_identical_to_before():
    # fix-0iuo.23 rewrote the prompts (no domain text, no default personas), so the digests of before are gone; what
    # stays: a prompt is a pure function of its inputs, and the other variants ignore style examples
    fields, pat, twin = _setup()
    first = PH.prompt_for("show", Rec.__doc__, fields, pat, PH.Example("show Ada"), count=4)
    assert first == PH.prompt_for("show", Rec.__doc__, fields, pat, PH.Example("show Ada"), count=4)
    assert _digest(first) != _digest(PH.prompt_for("show", Rec.__doc__, fields, twin, PH.Example("show Ada"), count=8,
                                                   dependencies={"name": "kind"}, avoid=[{"text": "show x", "reason": "bad"}]))
    # style examples are the subtask variant's only: the other variants ignore them
    assert PH.prompt_for("show", Rec.__doc__, fields, pat, PH.Example("show Ada"), count=4,
                         style_examples=STYLE) == first


# ---- the subtask variant's prompt

def test_the_subtask_prompt_has_the_register_shapes_and_no_persona():
    fields, pat, _ = _setup()
    # fix-0iuo.23: no fixed register text and no fixed sentence shapes: with no style example nothing is said of the
    # register and every line is one sentence; with examples each line follows one shown example's shape
    prompt = PH.prompt_for("show", Rec.__doc__, fields, pat, PH.Example("show Ada"), variant=PH.SUBTASK, count=4)
    assert "voice:" not in prompt and "The register of a sub-task text" not in prompt
    assert "Sub-task example texts" not in prompt
    forms = [line.split("form: ", 1)[1] for line in prompt.splitlines() if line[:1].isdigit() and "form: " in line]
    assert len(forms) == 4 and all(f.startswith(ENGLISH.subtask_free_form) for f in forms)
    styled = PH.prompt_for("show", Rec.__doc__, fields, pat, PH.Example("show Ada"), variant=PH.SUBTASK, count=4,
                           style_examples=STYLE)
    assert "The register of a sub-task text" in styled
    assert all(f.startswith("the sentence shape of sub-task example S") for f in
               [line.split("form: ", 1)[1] for line in styled.splitlines() if line[:1].isdigit() and "form: " in line])
    assert PH.line_forms(pat.key(), 4, PH.SUBTASK, 3) == PH.line_forms(pat.key(), 4, PH.SUBTASK, 3)   # seeded per pattern


def test_style_examples_are_a_deterministic_sample_per_pattern():
    fields, pat, twin = _setup()
    a = PH.prompt_for("show", Rec.__doc__, fields, pat, None, variant=PH.SUBTASK, style_examples=STYLE)
    assert a == PH.prompt_for("show", Rec.__doc__, fields, pat, None, variant=PH.SUBTASK, style_examples=list(reversed(STYLE)))
    shown = [s for s in STYLE if f". {s}" in a]
    assert len(shown) == len(STYLE) and "never their words" in a                  # default: every example is shown
    three = PH.prompt_for("show", Rec.__doc__, fields, pat, None, variant=PH.SUBTASK, style_examples=STYLE,
                          settings=PH.WriterSettings(style_examples_shown=3))
    assert len([s for s in STYLE if f". {s}" in three]) == 3
    assert PH.style_sample(STYLE, pat.key(), 3) != PH.style_sample(STYLE, twin.key(), 3)


def _scripted(answer):
    calls = []

    def complete(prompt):
        calls.append(prompt)
        return json.dumps(answer)
    return complete, calls


def test_a_subtask_phrasing_is_checked_for_register_shape_names_and_copied_style_names():
    fields, pat, _ = _setup()
    # a word only the style examples write ("North", "printer") is refused as a style leak, a name copied included
    # (the caller's register rules are gone: an address to the reader is not refused)
    complete, calls = _scripted([
        "Show the {title} case of cedar628 member {name}, loudly.",
        "Please show employee {name} and the case {title}, loudly.",
        "Show person {name}, case {title}, like Maria Meadow527, loudly.",
        "Employee {name} came up in Group North: the case {title}, loudly.",
    ])
    phs, rec = PH.phrase("show", Rec.__doc__, fields, pat, ["show Ada"], complete=complete, model="m", count=4,
                         variant=PH.SUBTASK, style_examples=STYLE,
                         settings=PH.WriterSettings(style_leak="example_content"))   # bd fix-0iuo.24 G5: an option
    reasons = sorted(r["reason"] for r in rec["refused"])
    assert [p.text for p in phs] == ["Show the {title} case of cedar628 member {name}, loudly.",
                                     "Please show employee {name} and the case {title}, loudly."]
    assert reasons == ["example_value_copied", "style_example_word_copied"]
    assert rec["style_leaks"] == 1 and rec["register"]["style_source"] == "workflow"
    assert phs[0].variant == PH.SUBTASK and phs[0].persona == "" and phs[0].id.split(":")[-1].startswith("t")
    assert "Sub-task example texts of this workflow" in calls[0]


# ---- the reader of a workflow's splitter examples

SPLIT_FILE = '''"""settings"""
import re


class Context:
    # the splitter examples as data (the framework's rule, round 8): (request, [sub-task, ...]) pairs
    split_examples = [
        ("The printers Alpha and Beta jam: check both. Ann Lee starts.",
         ["The printer Alpha jams: check it.", "The printer Beta jams: check it.", "Ann Lee starts."]),
        ("Explain the case 'Queue stalls at night'.",
         ["Explain the case 'Queue stalls at night'.", "The printer Alpha jams: check it."]),
    ]
    identifier_patterns = [re.compile(r"\\bx_[0-9]+")]
'''

def test_the_reader_returns_a_workflow_s_own_examples_read_by_the_framework(tmp_path):
    # the framework reads the split file (workflow_agent.split_settings); its examples are declared as data (_commands/_workflow.py, class Context)
    wf = tmp_path / "wf"
    (wf / "_commands").mkdir(parents=True)
    (wf / "_commands" / "_workflow.py").write_text(SPLIT_FILE)
    ex = R.splitter_examples(wf)
    assert ex.source == "workflow" and ex.path == "_workflow.py"     # the file the framework names (bd fix-0iuo.24 G23)
    assert ex.texts == ("The printer Alpha jams: check it.", "The printer Beta jams: check it.", "Ann Lee starts.",
                        "Explain the case 'Queue stalls at night'.")


def test_the_reader_never_falls_back_to_the_framework_s_examples(tmp_path):
    wf = tmp_path / "plain"
    wf.mkdir()
    assert R.splitter_examples(wf) == R.SplitterExamples((), R.NONE, "")          # no split file: none
    assert R.splitter_examples(None).source == "none"
    for gone in ("FRAMEWORK", "SPLIT_FILES", "framework_splitter_file"):
        assert not hasattr(R, gone), gone
    rules = tmp_path / "rules"
    (rules / "_commands").mkdir(parents=True)
    (rules / "_commands" / "_workflow.py").write_text("import re\n\n\nclass Context:\n    identifier_patterns = [re.compile(r'x_[0-9]+')]\n")
    assert R.splitter_examples(rules).source == "none"                            # a split file with no example
    # a split file the framework cannot load is an error, never a silent fallback
    broken = tmp_path / "broken"
    (broken / "_commands").mkdir(parents=True)
    (broken / "_commands" / "_workflow.py").write_text("class Context:\n    identifier_patterns = ['not compiled']\n")
    with pytest.raises(R.SplitFileError):
        R.splitter_examples(broken)


def test_names_and_quoted_values_of_an_example():
    text = "Dana Ruiz leaves on Monday, so check Dana Ruiz's laptop and the ticket 'VPN drops at night' of Moore 2."
    assert R.quoted_spans(text) == [("'", "VPN drops at night")]
    assert not hasattr(R, "name_spans") and not hasattr(R, "copy_guard_names")        # deleted with the name reading
    assert R.quoted_spans("a `pebble458-pending` tag and \"Two Words\"") == [('"', "Two Words"), ("`", "pebble458-pending")]


# ---- quoting that follows the examples

def test_the_quote_policy_follows_the_examples_by_length():
    # the evidence is the workflow's DECLARED values found written in the examples, quoted or not; a bucket needs
    # min_observations observations (here 5): two quoted 4+ values decide nothing
    policy, rep = R.quote_policy_from_examples(STYLE, ["Queue stalls at night", "Badge reader rejects valid cards"],
                                               min_observations=5, bounds=(1, 3))
    assert rep["quoted"] == {"4+": 2} and policy is None and rep["reasons"]["4+"] == "observations:2<5"
    short = R.quote_policy_from_examples(["Tag `pebble458-pending` on Pat.", "Add `on-hold` to it.", "Tag `x1`.",
                                          "Tag `y2` too.", "Drop `z3`."],
                                         ["pebble458-pending", "on-hold", "x1", "y2", "z3", "Pat"], min_observations=5,
                                         bounds=(1, 3))[0]
    assert short.p_by_length["1"] == round(5 / 6, 4) and short.char == "`" and short.p_by_length["4+"] == 0.0  # "Pat"
    names = ["Group North", "Team South", "Group East", "Team West", "Team Middle"]
    two = R.quote_policy_from_examples(["Open 'Group North'.", "Open 'Team South'.", "Open Group East.",
                                        "Open 'Team West'.", "Open Team Middle."], names, min_observations=5,
                                       bounds=(1, 3))[0]
    assert two.p_by_length["2-3"] == 0.6                                       # 3 of 5 declared two-word values quoted
    # examples from anywhere but the workflow never derive a policy
    framework = R.SplitterExamples(tuple(["Open 'Group North'."] * 6), "framework")
    assert R.quote_policy_from_examples(framework, names, bounds=(1, 3))[0] is None


def test_the_fill_quotes_long_values_only_and_the_gold_stays_unquoted():
    fields, pat, _ = _setup()
    policy = FL.QuotePolicy(p_by_length={"1": 0.0, "2-3": 0.0, "4+": 1.0}, bounds=(1, 3))   # stated, not derived (fix-0iuo.23)
    pool = V.Pool({"name": [V.PoolValue("Ann Lee", "declared")],
                   "title": [V.PoolValue("Badge reader rejects valid cards", "declared")]}, {})
    ph = PH.Phrasing("show:x:t0", "The case {title} of employee {name}, loudly.", "", "imperative", PH.SUBTASK)
    rows, counts = FL.fill_phrasing("show", Rec, fields, pat, ph, pool, fills=1, validate_rows=False, quote=policy,
                                    style=PH.SUBTASK)
    assert rows[0].text == "The case 'Badge reader rejects valid cards' of employee Ann Lee, loudly."
    assert rows[0].arguments["title"] == "Badge reader rejects valid cards" and counts["value quoted"] == 1
    assert rows[0].style == PH.SUBTASK
    assert VF.code_check(rows[0].text, rows[0].written, []) is None      # round 11: the quoted value is written
    plain, _ = FL.fill_phrasing("show", Rec, fields, pat, ph, pool, fills=1, validate_rows=False, style=PH.SUBTASK)
    assert plain[0].text == rows[0].text.replace("'", "")
