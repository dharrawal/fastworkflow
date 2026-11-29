"""Round 11, phase 1 (bd fix-0iuo.24.6, .10, .21): the owner's defaults and refusal texts stored whole.

Fixtures are invented domains (a seed-library lending desk, a ferry timetable) with two wide choices; nothing is called.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from fastworkflow.train.shared_utterances import command_check as CC
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import phrasings as PH
from fastworkflow.train.shared_utterances import report as R

PACKAGE = Path(G.__file__).resolve().parent
TESTS = Path(__file__).resolve().parent
VARIETIES = Literal["tomato", "kale", "bean", "leek", "dill", "sage", "mint", "chive", "okra", "pea"]
PIERS = Literal["north", "south", "east", "west", "upper", "lower", "inner", "outer", "mid", "far"]


class LendSeeds(BaseModel):
    variety: VARIETIES = Field(description="seed variety")
    jar: PIERS = Field(description="shelf of the jar")
    note: str = Field(default="", description="free note")




def test_the_command_check_default_is_drop_none_in_options_and_in_default_policy():
    assert G.Options().command_check_extraction == "drop_none"
    assert CC.default_policy() == CC.default_policy(G.Options().command_check_extraction, G.Options().command_check_intent)
    ext = CC.default_policy().extraction
    assert ext[CC.NONE] == "drop" and ext[CC.OTHER] == "flag" and ext[CC.SEVERAL] == "flag"
    assert set(CC.EXTRACTION_RULES) == {"drop_none", "record", "filter"}


def test_the_manifest_basis_texts_say_the_owners_choice_and_what_it_means():
    ext = R.SETTING_BASIS["command_check_extraction"]
    assert ext.startswith("drop_none") and "owner" in ext and "no candidate" in ext
    assert "record: no effect" in ext and "filter" in ext
    assert "neutral" not in ext


def _pattern():
    fields = F.read_fields(LendSeeds)
    return P.enumerate_patterns(fields)[0]


def test_refusal_texts_are_stored_uncut():
    long_text = "ferry " * 200                      # 1,200 characters
    kept, refused = PH.parse_phrasings(long_text, _pattern(), 3)
    assert kept == [] and refused[0]["reason"] == PH.NO_JSON and refused[0]["text"] == long_text
    big = {"not": "x" * 500}
    _, refused = PH.parse_phrasings(f'["fine", {__import__("json").dumps(big)}]', _pattern(), 3)
    assert any(r["reason"] == PH.NOT_A_STRING and r["text"] == str(big) and len(r["text"]) > 200 for r in refused)
    why = "the pier is unknown " * 40
    key = PH.ENGLISH.impossible_key
    _, refused = PH.parse_phrasings(f'[{{"{key}": "{why}"}}]', _pattern(), 3)
    assert refused[0]["reason"] == PH.IMPOSSIBLE and refused[0]["why"] == why


def test_no_package_source_cuts_a_refusal_text_and_no_test_header_names_an_experiment_arm():
    import re
    assert not re.search(r"\[:(200|300)\]", (PACKAGE / "phrasings.py").read_text())
    for name in ("test_shared_utterances_r7.py", "test_shared_utterances_r8.py"):
        head = (TESTS / name).read_text().split("\n\n")[0]
        assert "arm" not in head.lower().split() and "generator fixes" in head
