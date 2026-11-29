"""Round 11G (bd fix-0iuo.25, the owner's decisions of 2026-11-26): the planned rows are filled on every run.

1. Ask for what is needed: a pattern's writer request is sized by the rows the plan gives it (one phrasing per planned
   row, never more than the plan without a budget asks; ``generate.writer_count``), and a pattern planned no row is
   never asked for, in the first round and in the coverage loop alike.
2. Top up only what fell short: a pattern whose usable rows fall below its planned rows first takes the rest from its own
   kept phrasings' other fills (no writer call), then the coverage loop asks the writer for the shortfall only.
3. Re-plan after the writer: the rows a pattern still cannot fill go to the other patterns of the same command that have
   rows to spare, by the plan's frequency (``generate.replan``); the command's planned total is never passed, and a
   command that cannot reach it ends below it, reported with the count and the stage (``generate.fill_report``).
4. Part A follows the same rule (``agent_rows.Builder``: a pattern's rows are made lazily, so a pattern that runs out
   of distinct texts leaves its rows to the others).
5. A request for fewer lines of a prompt already answered for more is served by that answer's first lines with no call
   (``phrasings.phrase(longer=)``): a smaller budget after a larger one costs no writer call.

Fixtures are invented domains unlike the one the package was first run on (a lighthouse keeper's lamp log and a choir's
rehearsal booking), and the framework's library example at run level with a scripted model. No framework component is
replaced.

    bash tests/run_shared_utterances_tests.sh
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.train.shared_utterances import agent_rows as AR
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import phrasings as PH
from fastworkflow.train.shared_utterances import value_pool as V


class LogLamp(BaseModel):
    """A lighthouse keeper's log: record one night of the lamp."""
    light: str = Field(description="which light", examples=["Vingå fyr", "Skerry 7"])
    hours: Optional[int] = Field(default=None, description="hours the lamp burned", examples=[11, 14])
    fog_signal: bool = Field(default=False, description="the fog signal sounded")


class BookRehearsal(BaseModel):
    """A choir's office: book a rehearsal of one piece."""
    piece: str = Field(description="the piece to rehearse", examples=["Ave verum corpus", "Kalevala-sarja"])
    voice: Literal["soprano", "alto", "tenor", "bass"] = Field(description="the section that rehearses")
    room: Optional[str] = Field(default=None, description="the room booked")


def _plan(model, mean: int = 4, fills: int = 3):
    fields = F.read_fields(model)
    patterns = P.enumerate_patterns(fields)
    targets, _ = G._answer_targets({"c": fields}, None)
    minimum = [p.key() for p in patterns if P.required_absent(fields, p)]
    counts, _ = G.plan_phrasings(fields, patterns, targets["c"], mean * len(patterns), fills, minimum_only=minimum)
    eligible = [p for p in patterns if AR.eligible(fields, p)]
    agent, _ = G.plan_phrasings(fields, eligible, targets["c"], mean * len(eligible), 1,
                                minimum_only=[k for k in minimum if k in {p.key() for p in eligible}])
    return fields, patterns, targets["c"], minimum, counts, agent


# ---------------------------------------------------------------- 1. requests sized by the plan

@pytest.mark.parametrize("model", [LogLamp, BookRehearsal])
def test_a_writer_request_is_sized_by_the_planned_rows_and_none_for_a_pattern_planned_none(model):
    fields, patterns, targets, minimum, counts, agent = _plan(model)
    full = {p.key(): counts[p.key()] * G.rows_per_phrasing(p, 3) for p in patterns}
    # no binding budget: every pattern is asked exactly what the plan asks (one call per pattern, its phrasings)
    rows, _a, _rec = G.budget_plan(fields, patterns, targets, counts, agent, None, 3, minimum_only=minimum)
    assert {k: G.writer_count(rows[k], counts[k]) for k in rows} == counts
    # a binding budget: one phrasing per planned row, never more than the plan without the budget, none for zero
    budget = (sum(full.values()) + sum(agent.values())) // 4
    rows, _a, rec = G.budget_plan(fields, patterns, targets, counts, agent, budget, 3, minimum_only=minimum)
    assert rec["binding"]
    asked = {k: G.writer_count(rows[k], counts[k]) for k in rows}
    assert all(asked[k] == min(rows[k], counts[k]) for k in rows)
    assert all(asked[k] <= counts[k] and asked[k] <= rows[k] for k in rows)
    assert all(asked[k] == 0 for k in rows if rows[k] == 0)
    assert sum(asked.values()) < sum(counts.values())
    assert G.writer_count(0, 9) == 0 and G.writer_count(5, 2) == 2 and G.writer_count(2, 5) == 2


def test_more_fills_spreads_over_phrasings_first_and_goes_on_where_it_stopped():
    used = {"p:s0": 0, "p:s1": 0, "p:s2": 0}
    first = G.more_fills(used, 4, 3, "seed")
    assert sorted(len(v) for v in first.values()) == [1, 1, 2]                    # every phrasing once, then a second fill
    made = {k: len(first.get(k, ())) for k in used}
    second = G.more_fills(made, 10, 3, "seed")                                    # only the fills left (9 - 4 = 5)
    assert sum(len(v) for v in second.values()) == 5 == G.spare_fills(used, made, 3)
    assert all(set(second[k]).isdisjoint(first.get(k, ())) and max(second[k]) < 3 for k in second)
    assert G.more_fills({k: 3 for k in used}, 2, 3, "seed") == {}                 # no fill left: nothing


# ---------------------------------------------------------------- 3. the re-plan, never past the plan

def test_the_replan_moves_missing_rows_by_the_plans_frequency_and_never_passes_the_planned_total():
    planned = {"a": 6, "b": 4, "c": 2, "held": 1}
    have = collections.Counter({"a": 1, "b": 4, "c": 2, "held": 1})               # a misses 5
    room = {"a": 0, "b": 30, "c": 30, "held": 30}
    made_by = collections.Counter()

    def give(alloc):
        for k, n in alloc.items():
            room[k] -= n
            made_by[k] += n
        return dict(alloc)
    rec = G.replan(planned, have, ["a", "b", "c"], lambda k: room[k], give)       # "held" (at its minimum) never gets one
    assert rec["rows_missing"] == 5 and rec["moved"] == 5 and rec["unfilled"] == 0
    assert made_by["held"] == 0 and made_by["a"] == 0
    assert made_by["b"] > made_by["c"] and made_by["b"] + made_by["c"] == 5       # 4 : 2, largest remainder


def test_a_command_that_cannot_reach_its_plan_ends_below_it_with_the_count_and_is_never_exceeded():
    planned = {"a": 5, "b": 3, "c": 2}
    room = {"a": 0, "b": 1, "c": None}                                            # c's room is unknown until asked

    def give(alloc):
        out = {}
        for k, n in alloc.items():
            if room[k] is None:                                                   # c runs out after one row
                out[k] = min(n, 1)
                room[k] = 0
            else:
                out[k] = min(n, room[k])
                room[k] -= n
        return out
    rec = G.replan(planned, {"a": 1, "b": 3, "c": 2}, ["a", "b", "c"], lambda k: room[k], give)
    assert rec["rows_missing"] == 4 and rec["moved"] == 2 and rec["unfilled"] == 2
    assert rec["assigned"] >= rec["moved"]
    # nothing to move to: the shortfall is reported whole
    assert G.replan({"a": 3}, {"a": 1}, ["a"], lambda k: 0, lambda alloc: pytest.fail("asked"))["unfilled"] == 2


# ---------------------------------------------------------------- 4. part A: lazy, the same rule

@pytest.fixture(scope="module")
def initialised():
    fastworkflow.init(env_vars={})


def _lamp_pool():
    return V.Pool({"light": [V.PoolValue(v, V.DECLARED) for v in ("Vingå fyr", "Skerry 7", "Nidingen")],
                   "hours": [V.PoolValue(v, V.DECLARED) for v in (11, 14)]}, {})


def test_part_a_rows_are_made_lazily_in_one_order_and_a_pattern_that_runs_out_says_so(initialised):
    fields = F.read_fields(LogLamp)
    patterns = [p for p in P.enumerate_patterns(fields) if AR.eligible(fields, p)]
    key = next(p.key() for p in patterns if all(lv.state != P.ABSENT for _n, lv in p.levels))
    one = AR.Builder("Log/lamp", LogLamp, fields, patterns, _lamp_pool(), validate_rows=False)
    rows = one.take(key, 2) + one.take(key, 3)
    whole = AR.Builder("Log/lamp", LogLamp, fields, patterns, _lamp_pool(), validate_rows=False).take(key, 5)
    assert [r.text for r in rows] == [r.text for r in whole] and len(rows) == 5   # asked in parts = asked at once
    assert len({r.text for r in rows}) == len(rows)
    # values first, then forms: the first rows each draw another value
    assert len({r.arguments["light"] for r in rows[:3]}) == 3
    # a pattern runs out when no distinct text that reaches the model is left; the rows missing are counted
    big = AR.Builder("Log/lamp", LogLamp, fields, patterns, _lamp_pool(), validate_rows=False)
    got = big.take(key, 10_000)
    assert key in big.exhausted and 0 < len(got) < 10_000
    assert big.record["not_built"] == 10_000 - len(got)
    from fastworkflow.parameters import fill
    assert all(fill.fill_from_agent_text(r.text, LogLamp, "Log/lamp") is None for r in got)


def test_part_a_rows_a_pattern_cannot_give_go_to_the_commands_other_patterns(initialised):
    fields = F.read_fields(BookRehearsal)
    patterns = [p for p in P.enumerate_patterns(fields) if AR.eligible(fields, p)]
    pool = V.Pool({"piece": [V.PoolValue(v, V.DECLARED) for v in ("Ave verum corpus", "Kalevala-sarja")],
                   "room": [V.PoolValue(v, V.DECLARED) for v in ("Aula", "Sali 2")]}, {})
    builder = AR.Builder("Choir/book", BookRehearsal, fields, patterns, pool, validate_rows=False)
    minimum = {p.key() for p in patterns if P.required_absent(fields, p)}
    free = [p.key() for p in patterns if p.key() not in minimum]
    planned = {k: (500 if i == 0 else 2) for i, k in enumerate(free)}            # the first one asks far too much
    rows = [r for k, n in planned.items() for r in builder.take(k, n)]
    assert free[0] in builder.exhausted

    def give(alloc):
        got = collections.Counter()
        for k, n in alloc.items():
            new = builder.take(k, n)
            rows.extend(new)
            got[k] += len(new)
        return got
    rec = G.replan(planned, builder.usable, free, lambda k: 0 if k in builder.exhausted else None, give)
    assert rec["moved"] > 0 and len(rows) <= sum(planned.values())               # moved, never past the plan
    assert rec["unfilled"] == sum(planned.values()) - len(rows)                  # what no pattern could give is counted
    assert not any(r.pattern_key in minimum for r in rows)                        # a held pattern never receives


# ---------------------------------------------------------------- 5. a smaller request served by a longer answer

def test_a_shorter_request_is_served_by_the_first_lines_of_a_longer_answer_with_no_call(tmp_path):
    fields = F.read_fields(BookRehearsal)
    pattern = next(p for p in P.enumerate_patterns(fields) if all(lv.state != P.ABSENT for _n, lv in p.levels))
    cache = PH.JsonCache(tmp_path / "w.json")
    slots = [n for n, lv in pattern.levels if lv.state == P.SLOT]
    answer = ["rehearse " + " ".join("{" + s + "}" for s in slots) + f" now {i}" for i in range(5)]
    answer[1] = "rehearse it now"                                                 # line 1 refused (missing slots)
    seed = ["book the altos for Ave verum corpus"]
    kw = dict(model="m", cache=cache, variant=PH.SEEDS)
    long, rec = PH.phrase("Choir/book", BookRehearsal.__doc__, fields, pattern, seed, count=5,
                          complete=lambda p: json.dumps(answer), **kw)
    assert rec["asked"] and len(long) == 4
    short, rec = PH.phrase("Choir/book", BookRehearsal.__doc__, fields, pattern, seed, count=3, longer=5,
                           complete=lambda p: pytest.fail("a call was made"), **kw)
    assert not rec["asked"] and rec["served_from"] == 5
    assert [p.text for p in short] == [p.text for p in long[:2]]                 # lines 0 and 2 (line 1 was refused)
    assert [r["index"] for r in rec["refused"]] == [1]                            # refusals of lines past 3 left out
    # with no longer answer cached the writer is asked
    asked = []
    PH.phrase("Choir/book", BookRehearsal.__doc__, fields, pattern, seed, count=2, longer=4,
              complete=lambda p: asked.append(p) or json.dumps(answer[:2]), **kw)
    assert len(asked) == 1


# ---------------------------------------------------------------- run level: the library example, scripted model

def _copy(name: str, tmp_path: Path) -> Path:
    dst = tmp_path / name
    shutil.copytree(Path(fastworkflow.__file__).resolve().parent / "examples" / name, dst,
                    ignore=shutil.ignore_patterns("___*", "__pycache__"))
    return dst


def _model(refuse_slots: Optional[frozenset] = None):
    """The r11e scripted model (proposals), with a writer that numbers its lines and a reader that reads every argument
    as not stated (right for a command whose arguments are all slots: a given slot is the code check's, an absent one
    must be read as not stated), except that the writer refuses, in every round, the patterns whose slots are exactly
    *refuse_slots* (a text with no slot: ``missing_slot``)."""
    from tests.test_shared_utterances_r11e import Scripted, _requests

    class Model(Scripted):
        def __call__(self, prompt: str) -> str:
            if prompt.startswith("You are writing test requests"):
                self.prompts.append(prompt)
                n = int(re.search(r"Answer with one JSON array of (\d+)", prompt).group(1))
                slots = list(dict.fromkeys(re.findall(r"write a slot `\{(\w+)\}`", prompt)))
                if refuse_slots is not None and frozenset(slots) == refuse_slots:
                    return json.dumps([f"please handle it, case {i}" for i in range(n)])
                base = int(hashlib.sha256(prompt.encode()).hexdigest()[:5], 16) * 1000
                return json.dumps([f"please handle case {base + i} " + " ".join("{" + s + "}" for s in slots)
                                   for i in range(n)])
            if prompt.startswith("You are checking what requests say"):
                self.prompts.append(prompt)
                names = re.findall(r"^- `(\w+)`:", prompt.split("Requests:")[0], re.M)
                return json.dumps({str(i + 1): {nm: {"words": "", "value": None} for nm in names}
                                   for i, _t in enumerate(_requests(prompt))})
            return super().__call__(prompt)
    return Model()


def _run(folder, out, budget, model, attempts=1):
    return G.generate(folder, out, complete=model, model_id="r11g",
                      options=G.Options(fills=2, phrasings_per_pattern=3, command_check=False, persona_variations=0,
                                        blind_batch_size=12, coverage_attempts=attempts, command_row_budget=budget))


def _writer_counts(model):
    return [int(re.search(r"Answer with one JSON array of (\d+)", p).group(1)) for p in model.prompts
            if p.startswith("You are writing test requests")]


def test_a_run_asks_the_writer_by_the_plan_and_never_for_a_pattern_planned_no_row(initialised, tmp_path):
    folder = _copy("library", tmp_path)
    model = _model()
    manifest = _run(folder, tmp_path / "out", 8, model, attempts=0)
    first_round = 0
    for name, c in manifest["commands"].items():
        b = c.get("budget") or {}
        for key, e in (c.get("shapes") or {}).items():
            unbudgeted = e["planned"] + ((b.get("left_out") or {}).get("written") or {}).get(key, 0)
            per = G.rows_per_phrasing(P.Pattern.from_key(key), 2)
            assert e["asked"] == G.writer_count(e["planned"], unbudgeted // per)
            if not e["planned"]:
                assert e["asked"] == 0 and e["regenerated"] == 0
                if unbudgeted:
                    assert e["stage"] == "budget"
            first_round += e["asked"] > 0
    assert any(c["budget"]["binding"] for c in manifest["commands"].values() if c.get("budget"))
    # one call per asked pattern, no more (a command with no Input has one pattern and no shape report)
    no_input = [n for n, c in manifest["commands"].items() if not c.get("shapes")]
    calls = [p for p in model.prompts if p.startswith("You are writing test requests")]
    of = lambda names: [p for p in calls if re.search(r"^Command: (.+)$", p, re.M).group(1) in names]   # noqa: E731
    assert len(calls) - len(of(no_input)) == first_round
    assert sum(_writer_counts(model)) - sum(int(re.search(r"JSON array of (\d+)", p).group(1)) for p in of(no_input)) \
        == sum(e["asked"] for c in manifest["commands"].values() for e in (c.get("shapes") or {}).values())


def test_a_pattern_the_writer_kept_too_few_for_is_topped_up_for_the_shortfall_then_replanned(initialised, tmp_path):
    folder = _copy("library", tmp_path)
    target = frozenset({"query", "start"})                                        # Library/find_book's two-slot pattern
    model = _model(target)
    manifest = _run(folder, tmp_path / "out", 8, model, attempts=1)
    c = manifest["commands"]["Library/find_book"]
    assert c["budget"]["binding"]
    key = next(k for k in c["shapes"] if all(lv.state == P.SLOT for _n, lv in P.Pattern.from_key(k).levels))
    entry = c["shapes"][key]
    assert entry["planned"] > 0 and entry["usable"] == 0 and entry["stage"] == "writer"
    # the coverage loop asked for the shortfall only (all of its planned rows), told what was refused
    regen = c["regenerated"][key]
    assert regen["attempts"] == 1 and regen["rows_missing"] == entry["planned"]
    assert regen["asked"] == G.writer_count(entry["planned"], entry["asked"] - regen["asked"])
    regen_prompts = [p for p in model.prompts if "were rejected" in p
                     and frozenset(re.findall(r"write a slot `\{(\w+)\}`", p)) == target]
    # round 11H: the top-up asks the shortfall once; it keeps nothing, so it is halved down to one-line requests
    # (ask_halving), each line asked alone once
    sizes = [int(re.search(r"JSON array of (\d+)", p).group(1)) for p in regen_prompts]
    assert sizes[0] == regen["asked"] and sizes.count(1) == regen["asked"]
    # then the re-plan gave its rows to the command's other pattern with rows to spare, never past the plan
    plan = c["rows_plan"]["written"]
    assert plan["moved"] == entry["planned"] and plan["unfilled"] == 0 and plan["filled"] == plan["planned"]
    assert plan["missing_by_stage"] == {G.WRITER_SHORT: entry["planned"]}
    rows = [json.loads(line) for line in (tmp_path / "out" / G.ROWS_FILE).read_text().splitlines()]
    usable = [r for r in rows if r["command"] == "Library/find_book" and r["kind"] == "plain"
              and not r.get("extraction_unusable")]
    assert len(usable) == plan["planned"]
    receivers = {k for k, e in c["shapes"].items() if e["refill"]["moved_in"]}
    assert receivers and key not in receivers
    held = [k for k in receivers if dict(P.Pattern.from_key(k).levels)["query"].state == P.ABSENT]
    assert not held                                                               # a pattern held at its minimum gets none


def test_the_run_reports_every_command_below_its_plan_with_the_count_and_the_stage(initialised, tmp_path):
    folder = _copy("library", tmp_path)
    manifest = _run(folder, tmp_path / "out", G.NO_BUDGET, _model(), attempts=0)
    summary = manifest["command_row_budget"]["rows_plan"]
    below = summary["commands_below_plan"]
    assert below                                                                  # single-slot commands have no agent text
    for name, missing in below.items():
        plan = manifest["commands"][name]["rows_plan"]
        for kind, n in missing.items():
            assert n == plan[kind]["unfilled"] == plan[kind]["planned"] - plan[kind]["filled"] > 0
            assert sum(plan[kind]["missing_by_stage"].values()) >= n
    for kind in ("written", "agent"):
        assert summary[kind]["filled"] <= summary[kind]["planned"]
        assert summary[kind]["unfilled"] == sum(m.get(kind, 0) for m in below.values())
    agent = [n for n, m in below.items() if "agent" in m]
    assert all(manifest["commands"][n]["rows_plan"]["agent"]["missing_by_stage"].get(G.NO_TEXT_LEFT) for n in agent)
    report = (tmp_path / "out" / G.AUTHOR_REPORT_FILE).read_text()
    assert "## Commands below their planned rows" in report and agent[0] in report
