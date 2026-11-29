"""Round 11I (bd fix-0iuo.25, the owner's decision of 2026-11-26 on R11H triage T4, option b).

1. A writer request the private-value check refuses (its prompt holds a harvested value, so it is never sent) is halved
   by the round 11H rule, ceil(n/2) and n - ceil(n/2) lines, recursively, down to one line (``generate.ask_halving``,
   ``halve_on``); each part is its own cache entry and its own prompt, checked again.
2. A one-line request still refused ends its branch and is reported at the writer stage with the reason
   ``generate.REFUSED_PRIVATE`` (``ended_at_one_reasons``); the refused splits are counted apart in the manifest's
   ``writer_requests`` (``refused_split_requests``, ``refused_split_kept``, ``refused_halves``).
3. A request the CALL BUDGET refuses is not split.

The private value used here is a numeral: a writer prompt numbers its lines and says how many it asks, so a harvested
value that is a number written as a whole word is refused in a request long enough to write it, and passes in a shorter
part. Fixtures are invented domains unlike the one the package was first run on (a glassblower's kiln log and a
bell-ringers' peal book), and the framework's library example at run level with recordings and the package's scripted
model. No framework component is replaced.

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


class FireKiln(BaseModel):
    """A glassblower's studio: log one firing of a kiln."""
    kiln: str = Field(description="which kiln was fired", examples=["the annealer", "Ugn Nord"])
    peak_celsius: Optional[int] = Field(default=None, description="the highest temperature reached")
    vented: bool = Field(default=False, description="the kiln was vented during the firing")


class RingPeal(BaseModel):
    """A bell-ringers' peal book: enter one peal rung at a tower."""
    tower: str = Field(description="the tower the peal was rung at", examples=["St Mary-le-Bow", "Ålands kyrka"])
    method: str = Field(description="the method rung", examples=["Grandsire Triples", "Plain Bob"])
    band: Literal["home", "visiting"] = Field(default="home", description="whose band rang it")


DOMAINS = [("Studio/fire_kiln", FireKiln, ["log that the annealer was fired"]),
           ("Tower/ring_peal", RingPeal, ["enter a peal of Plain Bob at St Mary-le-Bow"])]


def _count(prompt: str) -> int:
    return int(re.search(r"Answer with one JSON array of (\d+)", prompt).group(1))


class Writer:
    """A scripted writer: one request per line writing every slot, numbered by call so no two calls repeat."""

    def __init__(self):
        self.asked = []

    def __call__(self, prompt: str) -> str:
        n = _count(prompt)
        self.asked.append(n)
        slots = list(dict.fromkeys(re.findall(r"write a slot `\{(\w+)\}`", prompt)))
        call = len(self.asked)
        return json.dumps([f"please enter case {call * 100 + i} " + " ".join("{" + s + "}" for s in slots)
                           for i in range(n)])


def _given(fields):
    return next(p for p in P.enumerate_patterns(fields)
                if all(lv.state != P.ABSENT for _n, lv in p.levels) and any(lv.state == P.SLOT for _n, lv in p.levels))


def _asker(name, model, seeds, calls, cache):
    """The run's own ask: the writer's prompt (``phrasings.phrase``) sent through the run's guarded call
    (``generate._Calls.bound``), which refuses a prompt holding a private value."""
    fields = F.read_fields(model)
    pattern = _given(fields)

    def ask(first, lines, part):
        return PH.phrase(name, model.__doc__, fields, pattern, seeds, model="r11i", cache=cache, count=lines,
                         first=first, complete=calls.bound(G.SPLIT_STAGES["phrasings"] if part else "phrasings"))
    return ask


def _halving(asker):
    return G.ask_halving(asker, 10, refusals=(G.CallRefused,), halve_on=(G.PrivateValueInPrompt,))


# ---------------------------------------------------------------- 1. a refused request is halved until its parts pass

@pytest.mark.parametrize("name,model,seeds", DOMAINS)
def test_a_refused_request_is_halved_until_its_parts_pass(name, model, seeds, tmp_path):
    writer = Writer()
    calls = G._Calls(writer, None)
    calls.set_private(["3"])                       # written by any request of three lines or more
    cache = PH.JsonCache(tmp_path / "w.json")
    found, parts = _halving(_asker(name, model, seeds, calls, cache))
    shape = [(p["first"], p["count"], p["kept"], p.get("halved")) for p in parts]
    assert shape == [(0, 10, 0, True), (0, 5, 0, True), (0, 3, 0, True), (0, 2, 2, None), (2, 1, 1, None),
                     (3, 2, 2, None), (5, 5, 0, True), (5, 3, 0, True), (5, 2, 2, None), (7, 1, 1, None),
                     (8, 2, 2, None)]
    assert all(p["refused"] == G.PrivateValueInPrompt.reason for p in parts if p.get("halved"))
    # the refused prompts were never sent; every line is asked once by the parts that were, under its own number
    assert writer.asked == [2, 1, 2, 2, 1, 2]
    assert calls.refused_private == {"phrasings": 1, "phrasings_split": 4}
    assert calls.counts == {"phrasings_split": 6}
    assert len(found) == 10 and sorted(int(re.search(r"(\d+)$", ph.id).group(1)) for ph in found) == list(range(10))
    # each part that was sent is its own cache entry; a rerun sends nothing and keeps the same phrasings
    assert len(cache.data) == 6
    again = Writer()
    calls2 = G._Calls(again, None)
    calls2.set_private(["3"])
    found2, _ = _halving(_asker(name, model, seeds, calls2, cache))
    assert [ph.text for ph in found2] == [ph.text for ph in found] and again.asked == []


@pytest.mark.parametrize("name,model,seeds", DOMAINS)
def test_a_one_line_request_still_refused_ends_its_branch(name, model, seeds, tmp_path):
    writer = Writer()
    calls = G._Calls(writer, None)
    calls.set_private(["1"])                       # every writer prompt numbers its first line
    found, parts = _halving(_asker(name, model, seeds, calls, PH.JsonCache(tmp_path / "w.json")))
    assert found == [] and writer.asked == []
    leaves = [p for p in parts if p["count"] == 1]
    assert sorted(p["first"] for p in leaves) == list(range(10))
    assert all(p["refused"] == G.PrivateValueInPrompt.reason and not p["halved"] for p in leaves)
    assert all(p["halved"] for p in parts if p["count"] > 1)


# ---------------------------------------------------------------- 3. a budget refusal is not split

@pytest.mark.parametrize("name,model,seeds", DOMAINS)
def test_a_request_the_call_budget_refuses_is_not_split(name, model, seeds, tmp_path):
    writer = Writer()
    calls = G._Calls(writer, 0)
    found, parts = _halving(_asker(name, model, seeds, calls, PH.JsonCache(tmp_path / "w.json")))
    assert found == [] and writer.asked == []
    assert [(p["count"], p["refused"], p["halved"]) for p in parts] == [(10, G.BudgetExhausted.reason, False)]
    assert calls.refused == {"phrasings": 1}


# ---------------------------------------------------------------- run level: the library example with recordings

def _run_with_recordings(tmp_path, recorded, budget=None, attempts=1):
    """The library example's ``Library/find_book`` with recordings whose ``query`` values are *recorded* (so they are
    harvested and private), the round 11G scripted model with a writer numbered by call."""
    import fastworkflow
    from tests.test_shared_utterances_r11g import _copy, _model
    from tests.test_shared_utterances_r7 import _seed_store
    fastworkflow.init(env_vars={})
    folder = _copy("library", tmp_path)
    store = tmp_path / "observability.sqlite3"
    _seed_store(store, "Library/find_book", [{"query": v} for v in recorded])
    base = _model()

    class Numbered(type(base)):
        def __call__(self, prompt: str) -> str:
            if prompt.startswith("You are writing test requests"):
                self.prompts.append(prompt)
                slots = list(dict.fromkeys(re.findall(r"write a slot `\{(\w+)\}`", prompt)))
                call = sum(1 for p in self.prompts if p.startswith("You are writing test requests"))
                return json.dumps([f"please handle case {call * 100 + i} " + " ".join("{" + s + "}" for s in slots)
                                   for i in range(_count(prompt))])
            return super().__call__(prompt)
    model = Numbered()
    manifest = G.generate(folder, tmp_path / "out", complete=model, model_id="r11i", recordings=store,
                          options=G.Options(commands=("Library/find_book",), fills=2, phrasings_per_pattern=3,
                                            command_check=False, persona_variations=0, blind_batch_size=12,
                                            coverage_attempts=attempts, command_row_budget=G.NO_BUDGET,
                                            budget=budget))
    return manifest, model


RECORDED = ["Quellbrunn", "Zarnwick Hollow", "Plimsoll Vane"]


def test_a_run_halves_a_refused_request_and_counts_the_refused_splits_apart(tmp_path):
    manifest, model = _run_with_recordings(tmp_path, [*RECORDED, "3"], attempts=0)
    req = manifest["writer_requests"]
    assert req["refused_split_requests"] >= 1 and req["refused_split_kept"] == req["refused_split_requests"]
    assert 0 < req["refused_halves"] <= req["halves"]
    assert req["ended_at_one"] == 0 and G.REFUSED_PRIVATE not in req["ended_at_one_reasons"]
    calls = manifest["calls"]
    assert calls["refused_private"].get("phrasings") and calls["refused_private"].get("phrasings_split")
    assert calls["made"]["phrasings_split"] == req["halves"] - calls["refused_private"]["phrasings_split"]
    split = manifest["commands"]["Library/find_book"]["writer_split"]
    refused = [e for entries in split["patterns"].values() for e in entries if e.get("refused_parts")]
    assert refused
    for e in refused:                                   # every line kept once, by a part that was sent
        kept = sorted((f, n) for f, n, k in e["parts"] if k)
        assert [f for f, _n in kept] == [sum(n for _f, n in kept[:i]) for i in range(len(kept))]
        assert sum(n for _f, n in kept) == e["lines"]
    # no refused prompt reached the model, and no recorded value is in any prompt sent
    assert not any(re.search(r"(?<!\w)3(?!\w)", p) for p in model.prompts if p.startswith("You are writing"))
    assert not any(v.casefold() in p.casefold() for p in model.prompts for v in RECORDED)


@pytest.mark.parametrize("name,model,seeds", DOMAINS)
@pytest.mark.parametrize("stage", ["phrasings", "regenerate"])        # the first round and the coverage loop
def test_a_one_line_refusal_is_reported_at_the_writer_stage_with_its_reason(name, model, seeds, stage, tmp_path):
    # (at run level a one-line prompt writes only the numeral one, which the library example's public text writes, so
    # the run's private-value check does not refuse it there: the record is built from the run's own ask and report functions)
    calls = G._Calls(Writer(), None)
    calls.set_private(["1"])                       # every writer prompt numbers its first line
    found, parts = _halving(_asker(name, model, seeds, calls, PH.JsonCache(tmp_path / "w.json")))
    fields = F.read_fields(model)
    pattern = _given(fields)
    state = G._State(G.Command(name, None, model, None, model.__doc__, tuple(seeds), False, (name.split("/")[0],),
                               fields=fields))
    state.budget_rows = {pattern.key(): 10}
    kept, recs = G.split_parts(state, pattern.key(), stage, 10, found, parts)
    assert kept == [] and recs == []
    split = state.record["writer_split"]
    assert split["ended_at_one"] == 10 and split["ended_at_one_reasons"] == {G.REFUSED_PRIVATE: 10}
    assert (split["refused_split_requests"], split["refused_split_kept"]) == (1, 0)
    assert split["refused_halves"] == sum(1 for p in parts if p["part"]) == len(parts) - 1
    assert split["patterns"][pattern.key()][0]["refused_parts"] == len(parts)
    # only the parts that ended a branch are skips of the stage, each with the check's reason
    assert [s["reason"] for s in state.skips] == [G.PrivateValueInPrompt.reason] * 10
    written = G.fill_report(state, {})["written"]
    assert written["ended_at_one_reasons"] == {G.REFUSED_PRIVATE: 10}
    assert written["missing_by_stage"] == {G.WRITER_NOT_CALLED: 10}   # no part was sent: the writer was not called
    totals = G._split_totals({name: state})
    assert totals["ended_at_one_reasons"] == {G.REFUSED_PRIVATE: 10} and totals["refused_split_requests"] == 1


def test_a_run_does_not_split_a_request_the_call_budget_refuses(tmp_path):
    manifest, model = _run_with_recordings(tmp_path, RECORDED, budget=0, attempts=0)
    req = manifest["writer_requests"]
    assert req["requests"] > 0 and req["split_requests"] == 0 and req["halves"] == 0
    assert req["refused_split_requests"] == 0 and req["ended_at_one"] == 0
    assert manifest["calls"]["refused_by_budget"].get("phrasings") == req["requests"]
    assert "phrasings_split" not in manifest["calls"]["refused_by_budget"] and model.prompts == []
