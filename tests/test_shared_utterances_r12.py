"""Round 12 (bd fix-0iuo.28): why verification drops rows.

1. The decision reader's counts: one ``Reader`` reads every command of a run, so its ``stats`` run over the run; a
   command's report holds THAT command's counts (a per-read tally), never the running total, which added the earlier
   commands' counts once more per command.

Fixtures are invented domains (a tide-gauge station, a seed library) with unusual shapes (a flag whose default is True,
a choice with non-ASCII values, a float), and the framework's own library example at run level with scripted models.
No framework component is replaced; models are scripted callables.

    bash tests/run_shared_utterances_tests.sh
"""
from __future__ import annotations

import collections
import json
import re
import shutil
import threading
from pathlib import Path
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.train.shared_utterances import decision_reader as DR
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import patterns as P


class LogTide(BaseModel):
    """A tide-gauge station: log one reading of the water level."""
    gauge: str = Field(description="the gauge's code", examples=["KW-03"])
    level_m: float = Field(description="the water level in metres")
    datum: Literal["chart", "mean sea level", "lowest astronomical"] = Field(default="chart",
                                                                              description="the level's reference")
    corrected: bool = Field(default=True, description="the reading is corrected for air pressure")


class LendSeeds(BaseModel):
    """A seed library: lend packets of one variety."""
    variety: str = Field(description="the variety", examples=["Ochsenherz", "Kabocha"])
    packet: Literal["klein", "groß", "familie"] = Field(default="klein", description="the packet size")
    organic_only: bool = Field(default=False, description="only organically grown seed")
    note: Optional[str] = Field(default=None, description="a note for the lender")


class Counted:
    """A scripted decision model that counts its own questions (thread-safe: commands are read in parallel)."""

    def __init__(self):
        self.asked = 0
        self._lock = threading.Lock()

    def _one(self):
        with self._lock:
            self.asked += 1

    def not_given(self, statement, input_model, name):
        self._one()
        return 0.9

    def choose(self, request, job, question, options):
        self._one()
        return {str(v): 1.0 / len(options) for v, _m in options}


def test_a_read_adds_its_own_counts_to_its_tally_and_the_reader_keeps_the_run_total():
    model = Counted()
    reader = DR.Reader(DR.DecisionModel(model.not_given, model.choose, "counted"), DR.POINTS,
                       {p: DR.NEUTRAL_THRESHOLD for p in DR.POINTS}, cache=None)
    tide, seeds = F.read_fields(LogTide), F.read_fields(LendSeeds)
    tide_pattern = P.Pattern.from_key("gauge:slot|level_m:slot|datum='mean sea level'|corrected=False")
    seed_pattern = P.Pattern.from_key("variety:slot|packet='groß'|organic_only:absent|note:absent")
    first, second = {}, {}
    reader.read("KW-03 at 1.2 m above mean sea level, uncorrected", tide, tide_pattern, LogTide, "log", tally=first)
    reader.read("a big packet of Kabocha", seeds, seed_pattern, LendSeeds, "lend", tally=second)
    reader.read("a big packet of Kabocha, please", seeds, seed_pattern, LendSeeds, "lend", tally=second)
    assert first["calls"] == 2                               # the choice and the flag; given slots are never asked
    assert second["calls"] == 2 * 3                          # the choice, the absent flag, the absent note: twice
    assert reader.stats["calls"] == first["calls"] + second["calls"] == model.asked
    # no tally given: the run total still counts
    reader.read("tide at KW-03", tide, tide_pattern, LogTide, "log")
    assert reader.stats["calls"] == model.asked == 10 and first["calls"] == 2


def test_a_cached_reading_counts_as_cached_in_the_reads_tally(tmp_path):
    from fastworkflow.train.shared_utterances.phrasings import JsonCache
    model = Counted()
    cache = JsonCache(tmp_path / "decision.json")
    reader = DR.Reader(DR.DecisionModel(model.not_given, model.choose, "counted"), {DR.CHOICE_POINT}, {}, cache=cache)
    seeds = F.read_fields(LendSeeds)
    pattern = P.Pattern.from_key("variety:slot|packet='familie'|organic_only=True|note:absent")
    once, again = {}, {}
    reader.read("family packet of Ochsenherz", seeds, pattern, LendSeeds, "lend", tally=once)
    reader.read("family packet of Ochsenherz", seeds, pattern, LendSeeds, "lend", tally=again)
    assert once == {"calls": 1} and again == {"cached": 1} and model.asked == 1
    assert reader.stats["calls"] == 1 and reader.stats["cached"] == 1


@pytest.fixture(scope="module")
def initialised():
    fastworkflow.init(env_vars={})


def _copy(name: str, tmp_path: Path) -> Path:
    dst = tmp_path / name
    shutil.copytree(Path(fastworkflow.__file__).resolve().parent / "examples" / name, dst,
                    ignore=shutil.ignore_patterns("___*", "__pycache__"))
    return dst


def test_each_commands_decision_counts_are_its_own_and_add_up_to_the_models_questions(initialised, tmp_path):
    from tests.test_shared_utterances_r11b import Scripted
    folder = _copy("library", tmp_path)
    model = Counted()
    commands = ("Library/member_report", "Library/find_record")
    manifest = G.generate(folder, tmp_path / "out", complete=Scripted(), model_id="r12",
                          decision=DR.DecisionModel(model.not_given, model.choose, "counted"),
                          options=G.Options(commands=commands, fills=1, phrasings_per_pattern=1, command_check=False,
                                            persona_variations=0, agent_rows=False, coverage_attempts=0,
                                            reader_absent="decision", reader_choice="decision",
                                            reader_flag="decision"))
    assert manifest["readers"]["used"] == {p: "decision" for p in DR.POINTS}
    per = collections.Counter()
    for name in commands:
        entry = manifest["commands"][name]
        for record in ("blind_check", "refill_blind_check", "replan_blind_check", "regenerated_blind_check"):
            stats = entry.get(record) or (entry.get("fill_report") or {}).get(record) or {}
            per[name] += stats.get("decision:calls", 0)
    assert model.asked > 0 and all(per[n] > 0 for n in commands)
    assert sum(per.values()) == model.asked        # the running total, added per command, would exceed it


# ---------------------------------------------------------------- 2. the writer told each value's declared meaning

from fastworkflow.train.shared_utterances import blind_check as B           # noqa: E402
from fastworkflow.train.shared_utterances import phrasings as PH            # noqa: E402
from fastworkflow.train.shared_utterances import report as R                # noqa: E402


def _prompt(model, key, wording):
    fields = F.read_fields(model)
    return PH.prompt_for("Station/" + model.__name__, model.__doc__, fields, P.Pattern.from_key(key), count=2,
                         settings=PH.WriterSettings(value_wording=wording))


def test_explicit_wording_writes_each_values_declared_meaning_into_its_rule():
    seeds = "variety:slot|packet='groß'|organic_only=False|note:absent"
    plain, explicit = _prompt(LendSeeds, seeds, "plain"), _prompt(LendSeeds, seeds, "explicit")
    assert "the packet size): the request must make it unmistakable" in explicit
    assert "the packet size): the request must make it" not in plain
    # a flag at its default (False): may stay unsaid, must not invite the opposite reading
    assert "must write nothing a reader could take as asking for this: only organically grown seed" in explicit
    assert "must say so in words" in plain and "must say so in words" not in explicit
    tide = "gauge:slot|level_m:slot|datum='mean sea level'|corrected=False"
    explicit = _prompt(LogTide, tide, "explicit")
    # False is NOT this flag's default (True): the negation must be stated
    assert "that it does NOT want this: the reading is corrected for air pressure" in explicit
    at_default = _prompt(LogTide, tide.replace("corrected=False", "corrected=True"), "explicit")
    assert "could take as declining this: the reading is corrected for air pressure" in at_default
    with pytest.raises(ValueError):
        PH.WriterSettings(value_wording="loud")
    with pytest.raises(ValueError):
        G.Options(value_wording="loud")
    assert G.Options().value_wording == "plain" and "explicit" in R.SETTING_BASIS["value_wording"]


# ---------------------------------------------------------------- 3. a rewrite told what was read

def test_a_named_rejection_says_per_argument_what_was_read_against_what_the_pattern_gives():
    ins = G.I.ENGLISH
    pattern = P.Pattern.from_key("variety:slot|packet='familie'|organic_only:absent|note:absent")
    check = {"reader": R.BLIND, "ok": False, "misread": ["note", "organic_only", "packet"],
             "read": {"packet": "klein", "organic_only": "true", "note": None}}
    why = G.rejection_reason(check, pattern, ins)
    assert "`packet` was read as klein, but THIS request gives familie" in why
    assert "`organic_only` was read as true, but THIS request gives no value for it" in why
    assert "`note` was read as given a value" in why
    unstated = G.rejection_reason({"misread": ["packet"], "read": {"packet": B.NOT_STATED}}, pattern, ins)
    assert "`packet` was read as not stated, but THIS request gives familie" in unstated
    code = {"reader": R.CODE, "ok": False, "code": {"missing": ["variety"], "other": ["note"]}}
    why = G.rejection_reason(code, pattern, ins)
    assert "the value of `variety` was not written as given" in why
    assert "a value of `note` was written, but THIS request gives no value for it" in why
    tide = P.Pattern.from_key("gauge:slot|level_m:slot|datum:absent|corrected=True")
    assert "a second value of `gauge` was written" in G.rejection_reason(
        {"reader": R.CODE, "code": {"missing": [], "other": ["gauge"]}}, tide, ins)
    # the one rule: the round 11 sentence and its option are deleted; a record that names no argument says nothing
    assert not hasattr(G.Options(), "rejection_detail") and "rejection_detail" not in R.SETTING_BASIS
    assert G.rejection_reason({"misread": []}, pattern, ins) is None


def test_only_a_declared_reading_is_kept_never_a_filled_or_undeclared_value():
    fields = {f.name: f for f in F.read_fields(LendSeeds)}
    assert G._declared_reading(fields["packet"], {"answered": "groß", "slot": False}) == "groß"
    assert G._declared_reading(fields["packet"], {"answered": "GROSS bag", "slot": False}) is None
    assert G._declared_reading(fields["organic_only"], {"answered": "true", "slot": False}) == "true"
    assert G._declared_reading(fields["organic_only"], {"answered": "yes please", "slot": False}) is None
    assert G._declared_reading(fields["note"], {"answered": "water weekly", "slot": True}) is None
    assert G._declared_reading(fields["packet"], {"answered": B.NOT_STATED, "slot": False}) == B.NOT_STATED


# ---------------------------------------------------------------- 4. the author sees where verification drops rows

def test_verification_is_counted_by_the_number_of_choice_and_flag_values_and_by_round():
    fields = F.read_fields(LendSeeds)
    rows = [
        {"kind": "plain", "pattern_key": "variety:slot|packet:absent|organic_only:absent|note:absent",
         "phrasing_id": "a", "blind_check": {"ok": True}},
        {"kind": "plain", "pattern_key": "variety:slot|packet='groß'|organic_only=True|note:absent",
         "phrasing_id": "b", "blind_check": {"ok": False, "misread": ["organic_only"]}},
        {"kind": "plain", "pattern_key": "variety:slot|packet='groß'|organic_only=True|note:absent",
         "phrasing_id": "c", "blind_check": {"ok": True}},
        {"kind": "plain", "pattern_key": "variety:slot|packet='klein'|organic_only:absent|note:slot",
         "phrasing_id": "c", "blind_check": {"reader": R.CODE, "ok": False}},
        {"kind": "persona", "pattern_key": "variety:slot|packet='groß'|organic_only=True|note:absent",
         "phrasing_id": "b", "blind_check": {"ok": False, "misread": ["packet"]}},     # a variation: not counted
    ]
    got = G.verification_by_values(rows, fields, regenerated={"c"})
    assert got["by_given_values"] == {"0": {"rows": 1, "passed": 1}, "1": {"rows": 1, "code": 1},
                                      "2": {"rows": 2, "misread": 1, "passed": 1}}
    assert got["by_round"] == {"first": {"rows": 2, "passed": 1, "misread": 1},
                               "regenerated": {"rows": 2, "passed": 1, "code": 1}}
    assert got["misread_arguments"] == {"organic_only (given)": 1}
    totals = G._verification_totals({"x": {"verification": got}, "y": {"verification": got}})
    assert totals["by_given_values"]["2"] == {"rows": 4, "misread": 2, "passed": 2}


def test_a_run_tells_the_rewrite_what_was_read_and_reports_verification(initialised, tmp_path):
    from tests.test_shared_utterances_r11b import Scripted
    folder = _copy("library", tmp_path)
    model = Scripted()                  # its reader reads every argument as not stated: a given choice is misread
    manifest = G.generate(folder, tmp_path / "out", complete=model, model_id="r12n",
                          options=G.Options(commands=("Library/find_record",), fills=1, phrasings_per_pattern=1,
                                            command_check=False, persona_variations=0, agent_rows=False))
    rewrites = [p for p in model.prompts if p.startswith("You are writing test requests") and "were rejected" in p]
    assert rewrites and any("`kind` was read as not stated, but THIS request gives" in p for p in rewrites)
    assert not any("read its arguments differently" in p for p in rewrites)
    entry = manifest["commands"]["Library/find_record"]["verification"]
    assert entry["by_given_values"]["1"]["misread"] > 0 and entry["by_round"]["first"]["rows"] > 0
    assert manifest["verification"]["by_given_values"]["1"]["misread"] == entry["by_given_values"]["1"]["misread"]
    report = (tmp_path / "out" / G.AUTHOR_REPORT_FILE).read_text()
    assert "Written rows misread by the number of choice and flag values" in report
