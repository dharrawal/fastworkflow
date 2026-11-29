"""Round 11H (bd fix-0iuo.25, the owner's halving rule of 2026-11-26).

1. A writer request that keeps NO phrasing (none passed parsing and the writer checks) is split into two requests of
   ceil(n/2) and n - ceil(n/2) lines, each under the same rule, down to a request of one line (``generate.ask_halving``);
   each part is its own cache entry.
2. A request that keeps any phrasing, however few, is not split.
3. A one-line request that keeps nothing ends its branch, and its rows are reported unfilled at the writer stage with
   the writer checks' reason (``fill_report``: ``ended_at_one``, ``ended_at_one_reasons``).

Fixtures are invented domains unlike the one the package was first run on (a beekeeper's hive journal and a harbour
office's tide gauge log), and the framework's library example at run level with the package's scripted model. No
framework component is replaced.

    bash tests/run_shared_utterances_tests.sh
"""
from __future__ import annotations

import json
import re
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import phrasings as PH


class InspectHive(BaseModel):
    """A beekeeper's journal: note one inspection of a hive."""
    hive: str = Field(description="which hive", examples=["Linden 3", "Orchard row B"])
    frames_with_brood: Optional[int] = Field(default=None, description="frames that hold brood", examples=[4, 7])
    queen_seen: bool = Field(default=False, description="the queen was seen")


class ReadGauge(BaseModel):
    """A harbour office: log one reading of a tide gauge."""
    gauge: str = Field(description="the gauge read", examples=["Pier 2 staff", "Kvarnholmen"])
    level_cm: int = Field(description="the water level in centimetres", examples=[112, 87])
    datum: Literal["chart", "mean sea level"] = Field(default="chart", description="the level's datum")


DOMAINS = [("Hive/inspect", InspectHive, ["note that Linden 3 was inspected"]),
           ("Harbour/read_gauge", ReadGauge, ["log 112 cm on the Pier 2 staff"])]


def _count(prompt: str) -> int:
    return int(re.search(r"Answer with one JSON array of (\d+)", prompt).group(1))


class Writer:
    """A scripted writer: a request of more than *cap* lines gets an answer cut short (no complete JSON array: it keeps
    nothing); a shorter one gets one request per line writing every slot, numbered by call so no two calls repeat.
    *good_lines*: the lines (of each answer) that write the slots; the others write none (refused by the writer checks)."""

    def __init__(self, cap: int, good_lines: Optional[set] = None):
        self.cap, self.good_lines, self.asked = cap, good_lines, []

    def __call__(self, prompt: str) -> str:
        n = _count(prompt)
        self.asked.append(n)
        if n > self.cap:
            return '["please note case'                                      # cut short: no complete JSON array
        slots = list(dict.fromkeys(re.findall(r"write a slot `\{(\w+)\}`", prompt)))
        call = len(self.asked)
        return json.dumps([f"please note case {call * 100 + i} " + " ".join("{" + s + "}" for s in slots)
                           if self.good_lines is None or i in self.good_lines else f"please note it, case {call}{i}"
                           for i in range(n)])


def _given(fields):
    return next(p for p in P.enumerate_patterns(fields)
                if all(lv.state != P.ABSENT for _n, lv in p.levels) and any(lv.state == P.SLOT for _n, lv in p.levels))


def _asker(name, model, seeds, writer, cache):
    fields = F.read_fields(model)
    pattern = _given(fields)

    def ask(first, lines, part):
        return PH.phrase(name, model.__doc__, fields, pattern, seeds, complete=writer, model="r11h", cache=cache,
                         count=lines, first=first)
    return ask


# ---------------------------------------------------------------- 1. a request that keeps nothing is halved

@pytest.mark.parametrize("name,model,seeds", DOMAINS)
def test_a_request_that_keeps_nothing_is_halved_until_its_parts_keep(name, model, seeds, tmp_path):
    writer = Writer(cap=3)
    cache = PH.JsonCache(tmp_path / "w.json")
    found, parts = G.ask_halving(_asker(name, model, seeds, writer, cache), 10)
    shape = [(p["first"], p["count"], p["kept"], p["part"]) for p in parts]
    assert shape == [(0, 10, 0, False), (0, 5, 0, True), (0, 3, 3, True), (3, 2, 2, True),
                     (5, 5, 0, True), (5, 3, 3, True), (8, 2, 2, True)]
    assert writer.asked == [10, 5, 3, 2, 5, 3, 2]
    # every line of the request is asked once by the parts that kept, and the ids are the unsplit request's line numbers
    assert len(found) == 10 and sorted(int(re.search(r"(\d+)$", ph.id).group(1)) for ph in found) == list(range(10))
    # each part that kept is its own cache entry; a rerun asks only what kept nothing (never cached) and gets the same
    assert len(cache.data) == 4
    again = Writer(cap=3)
    found2, _ = G.ask_halving(_asker(name, model, seeds, again, cache), 10)
    assert [ph.text for ph in found2] == [ph.text for ph in found] and again.asked == [10, 5, 5]


@pytest.mark.parametrize("name,model,seeds", DOMAINS)
def test_two_parts_whose_prompts_read_the_same_are_two_asks(name, model, seeds, tmp_path):
    writer = Writer(cap=1)
    found, parts = G.ask_halving(_asker(name, model, seeds, writer, PH.JsonCache(tmp_path / "w.json")), 2)
    assert [p["kept"] for p in parts] == [0, 1, 1] and writer.asked == [2, 1, 1]
    assert len({ph.text for ph in found}) == 2                                    # the second part was not the first replayed


# ---------------------------------------------------------------- 2. a non-zero keep is not split

@pytest.mark.parametrize("name,model,seeds", DOMAINS)
def test_a_request_that_keeps_some_phrasings_is_not_split(name, model, seeds, tmp_path):
    writer = Writer(cap=50, good_lines={4})                                       # 1 of 9 lines passes the writer checks
    found, parts = G.ask_halving(_asker(name, model, seeds, writer, PH.JsonCache(tmp_path / "w.json")), 9)
    assert len(found) == 1 and len(parts) == 1 and writer.asked == [9]


# ---------------------------------------------------------------- run level: the library example, scripted model

def _library_model(cap: int, refuse_slots: Optional[frozenset] = None):
    """The round 11G scripted model (``test_shared_utterances_r11g._model``) whose writer answers a request of more than
    *cap* lines with an answer cut short."""
    from tests.test_shared_utterances_r11g import _model
    base = _model(refuse_slots)

    class Capped(type(base)):
        def __call__(self, prompt: str) -> str:
            if prompt.startswith("You are writing test requests") and _count(prompt) > cap:
                self.prompts.append(prompt)
                return '["please handle case'
            return super().__call__(prompt)
    return Capped()


def _writer_prompts(model):
    return [p for p in model.prompts if p.startswith("You are writing test requests")]


def test_a_run_halves_what_keeps_nothing_and_a_rerun_asks_nothing(tmp_path):
    from tests.test_shared_utterances_r11g import _copy, _run
    import fastworkflow
    fastworkflow.init(env_vars={})
    folder = _copy("library", tmp_path)
    model = _library_model(cap=1)
    manifest = _run(folder, tmp_path / "out", G.NO_BUDGET, model, attempts=0)
    req = manifest["writer_requests"]
    # every multi-line request kept nothing and was halved down to one-line requests, which keep
    multi = sum(1 for p in _writer_prompts(model) if _count(p) > 1)
    assert req["split_requests"] > 0 and req["ended_at_one"] == 0
    assert manifest["calls"]["made"]["phrasings_split"] == req["halves"]
    assert req["requests"] + req["halves"] == len(_writer_prompts(model)) and multi > 0
    for c in manifest["commands"].values():
        for key, entries in ((c.get("writer_split") or {}).get("patterns") or {}).items():
            for e in entries:
                leaves = sorted(f for f, n, kept in e["parts"] if kept)
                assert leaves == list(range(e["lines"]))                          # each line kept once, alone
    rows = (tmp_path / "out" / G.ROWS_FILE).read_text()
    # a rerun into the same folder replays every answer: the same requests, no call, the same rows
    rerun = _run(folder, tmp_path / "out", G.NO_BUDGET, _library_model(cap=1), attempts=0)
    assert rerun["calls"]["total"] == 0 and rerun["writer_requests"] == req
    assert (tmp_path / "out" / G.ROWS_FILE).read_text() == rows


def test_a_one_line_request_that_keeps_nothing_is_reported_at_the_writer_stage(tmp_path):
    from tests.test_shared_utterances_r11g import _copy, _run
    import fastworkflow
    fastworkflow.init(env_vars={})
    folder = _copy("library", tmp_path)
    target = frozenset({"query", "start"})                                        # Library/find_book's two-slot pattern
    model = _library_model(cap=10_000, refuse_slots=target)
    manifest = _run(folder, tmp_path / "out", G.NO_BUDGET, model, attempts=1)
    c = manifest["commands"]["Library/find_book"]
    key = next(k for k in c["shapes"] if all(lv.state == P.SLOT for _n, lv in P.Pattern.from_key(k).levels))
    asked = c["shapes"][key]["asked"]
    assert asked > 1
    split = c["writer_split"]
    # the first request and the top-up were each halved down to one-line requests, every one of which kept nothing
    entries = split["patterns"][key]
    assert [e["stage"] for e in entries] == ["phrasings", "regenerate"]
    for e in entries:
        assert all(kept == 0 for _f, _n, kept in e["parts"])
        leaves = [(f, n) for f, n, _k in e["parts"] if n == 1]
        assert sorted(f for f, _n in leaves) == list(range(e["lines"]))          # every line asked alone once
    written = c["rows_plan"]["written"]
    assert written["ended_at_one"] == split["ended_at_one"] == sum(e["lines"] for e in entries)
    assert written["ended_at_one_reasons"] == {PH.MISSING_SLOT: written["ended_at_one"]}
    assert written["missing_by_stage"].get(G.WRITER_SHORT)
    summary = manifest["command_row_budget"]["rows_plan"]["written"]
    assert summary["ended_at_one"] >= written["ended_at_one"]
    assert manifest["writer_requests"]["ended_at_one_reasons"][PH.MISSING_SLOT] >= written["ended_at_one"]
    assert manifest["calls"]["made"]["regenerate_split"] > 0
