"""Round 11, the owner's decisions of 2026-11-25 on the two problems the genH measurement found (bd fix-0iuo.25):

1. Part A (agent-format rows) follows the SAME frequency rule as the written rows: the same plan
   (``generate.plan_phrasings``), so a pattern that holds a required argument absent gets only its minimum and the
   other patterns are weighted as the written rows are.
2. Every command gets the same row budget (option b): the budget lives in the PLAN (``generate.budget_plan``): it decides
   how many of the writer's phrasings and fills are filled and read and how many part A rows are built, every pattern's
   minimum first, the rest by the plan's own weights. The default is derived (the run's planned rows spread equally over
   its commands). What it leaves out is counted per command and pattern. The writer is asked what it is asked without a
   budget, so a fresh run and a rebuild from a cache made without the budget give the same rows with no new call.

Fixtures are invented domains unlike the one the package was first run on (a beekeeper's hive inspection, a ferry
timetable query whose argument product is far larger than the others), and the framework's library example at run
level with a scripted model. No framework component is replaced.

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
from fastworkflow.train.shared_utterances import instructions as I
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import report as R
from fastworkflow.train.shared_utterances import value_pool as V


class InspectHive(BaseModel):
    """A beekeeper's log: record one hive inspection."""
    hive: str = Field(description="the hive's painted number", examples=["Stock 4", "Linde-2"])
    queen_seen: bool = Field(default=False, description="the queen was seen")


class FerryTimes(BaseModel):
    """A ferry timetable: list the crossings between two harbours."""
    harbour_from: str = Field(description="where the crossing starts", examples=["Puttgarden", "Rødby"])
    harbour_to: Optional[str] = Field(default=None, description="where it ends")
    day: Optional[str] = Field(default=None, description="the day of travel")
    vessel: Literal["any", "fast craft", "car ferry", "night boat"] = Field(default="any", description="the vessel")
    with_car: bool = Field(default=False, description="a car travels too")
    cabins_only: bool = Field(default=False, description="only crossings with cabins")
    operator: Optional[str] = Field(default=None, description="the shipping line")


def _plan(model, mean: int = 2, fills: int = 3, min_rows: int = 1):
    fields = F.read_fields(model)
    patterns = P.enumerate_patterns(fields)
    targets, _ = G._answer_targets({"c": fields}, None)
    minimum = [p.key() for p in patterns if P.required_absent(fields, p)]
    counts, _ = G.plan_phrasings(fields, patterns, targets["c"], mean * len(patterns), fills, min_rows=min_rows,
                                 minimum_only=minimum)
    eligible = [p for p in patterns if AR.eligible(fields, p)]
    agent, _ = G.plan_phrasings(fields, eligible, targets["c"], mean * len(eligible), 1, min_rows=min_rows,
                                minimum_only=[k for k in minimum if k in {p.key() for p in eligible}])
    return fields, patterns, targets["c"], minimum, counts, agent


# ---------------------------------------------------------------- 1. part A follows the written rows' rule

@pytest.mark.parametrize("model", [InspectHive, FerryTimes])
def test_part_a_gets_the_written_plans_weights_and_only_the_minimum_where_a_required_argument_is_absent(model):
    fields, patterns, targets, minimum, counts, agent = _plan(model, mean=30)
    assert minimum and all(agent[k] == 1 for k in minimum if k in agent)          # minimum only, as written rows
    free = [p for p in patterns if p.key() not in minimum and p.key() in agent]
    # beyond the minimum, part A's rows per pattern are the written plan's ROWS per pattern up to rounding: one rule
    written_rows = {p.key(): counts[p.key()] * G.rows_per_phrasing(p, 3) for p in free}
    tw, ta = sum(written_rows.values()), sum(agent[p.key()] for p in free)
    for p in free:
        assert abs(agent[p.key()] / ta - written_rows[p.key()] / tw) < 0.02
    # so the share of part A rows with a required argument unstated is the written plan's, not the patterns' share
    share = sum(agent[k] for k in minimum if k in agent) / sum(agent.values())
    assert share < len(minimum) / len(patterns)


def test_part_a_builds_each_patterns_quota_rotating_through_the_forms_that_reach_the_model():
    fastworkflow.init(env_vars={})
    fields = F.read_fields(FerryTimes)
    pool = V.Pool({"harbour_from": [V.PoolValue(v, V.DECLARED) for v in ("Puttgarden", "Rødby", "Gedser Havn")],
                   "harbour_to": [V.PoolValue(v, V.DECLARED) for v in ("Rostock", "Helsingør")],
                   "day": [V.PoolValue(v, V.DECLARED) for v in ("Sankt Hans", "next Tuesday")],
                   "operator": [V.PoolValue(v, V.DECLARED) for v in ("Scandlines", "Molslinjen A/S")]}, {})
    patterns = P.enumerate_patterns(fields)
    quota = {p.key(): (3 if i % 2 else 1) for i, p in enumerate(patterns)}
    rows, rec = AR.build("Ferry/times", FerryTimes, fields, patterns, pool, quota=quota, validate_rows=False)
    per = collections.Counter(r.pattern_key for r in rows)
    assert all(per[k] <= q for k, q in quota.items()) and rec["planned"] == sum(
        q for p in patterns for k, q in [(p.key(), quota[p.key()])] if AR.eligible(fields, p))
    assert rec["planned"] - rec["not_built"] == len(rows) == sum(rec["built"].values())
    assert set(rec["built"]) == set(AR.FORMS)                                     # the rotation reaches every form
    from fastworkflow.parameters import fill
    assert all(fill.fill_from_agent_text(r.text, FerryTimes, "Ferry/times") is None for r in rows)
    assert len({(r.pattern_key, r.text) for r in rows}) == len(rows)              # no text twice in a pattern
    # a pattern with no argument given has no agent form and is planned none
    bare = next(p for p in patterns if not any(lv.state in (P.SLOT, P.VALUE) for _n, lv in p.levels))
    assert not AR.eligible(fields, bare) and bare.key() not in per
    # the same inputs give the same rows
    again, _ = AR.build("Ferry/times", FerryTimes, fields, patterns, pool, quota=quota, validate_rows=False)
    assert [r.text for r in again] == [r.text for r in rows]


# ---------------------------------------------------------------- 2. the per-command budget, in the plan

def test_the_derived_budget_spreads_the_runs_planned_rows_equally_and_zero_turns_it_off():
    assert G.command_budget(None, {"a": 10, "b": 31, "c": 4})[:2] == (15, G.DERIVED)
    value, source, basis = G.command_budget(None, {"a": 10, "b": 31, "c": 4})
    assert "45" in basis and "3" in basis and "15" in basis
    assert G.command_budget(G.NO_BUDGET, {"a": 10})[:2] == (None, G.CALLER)
    assert G.command_budget(7, {"a": 10})[:3] == (7, G.CALLER, R.GIVEN)
    assert G.command_budget(None, {})[0] is None
    assert "command_row_budget" in G.SETTING_BASIS and G.Options().command_row_budget is None
    with pytest.raises(ValueError):
        G.Options(command_row_budget=-1)


def test_a_command_under_the_budget_keeps_its_plan_exactly():
    fields, patterns, targets, minimum, counts, agent = _plan(InspectHive)
    w, a, rec = G.budget_plan(fields, patterns, targets, counts, agent, 10_000, 3, minimum_only=minimum)
    assert w == {p.key(): counts[p.key()] * G.rows_per_phrasing(p, 3) for p in patterns} and a == agent
    assert rec["binding"] is False and rec["left_out"] == {"written": {}, "agent": {}}
    assert G.budget_plan(fields, patterns, targets, counts, agent, None, 3, minimum_only=minimum)[:2] == (w, a)


def test_a_command_over_the_budget_keeps_every_minimum_then_the_plans_weights_and_counts_what_it_leaves_out():
    fields, patterns, targets, minimum, counts, agent = _plan(FerryTimes, mean=4)
    full_w = {p.key(): counts[p.key()] * G.rows_per_phrasing(p, 3) for p in patterns}
    budget = (sum(full_w.values()) + sum(agent.values())) // 3
    w, a, rec = G.budget_plan(fields, patterns, targets, counts, agent, budget, 3, minimum_only=minimum,
                              missing_shape="pattern")      # every pattern its minimum (r11f: the option's other values)
    assert rec["binding"] and not rec["minimums_exceed_budget"]
    assert sum(w.values()) + sum(a.values()) == rec["planned_rows"]["total"] == budget
    assert all(1 <= w[k] <= full_w[k] for k in full_w) and all(1 <= a[k] <= agent[k] for k in agent)
    assert all(w[k] == 1 for k in minimum) and all(a[k] == 1 for k in minimum if k in a)   # minimum only
    # every row left out is counted per pattern and kind
    assert sum(rec["left_out"]["written"].values()) == sum(full_w.values()) - sum(w.values())
    assert sum(rec["left_out"]["agent"].values()) == sum(agent.values()) - sum(a.values())
    # the kinds keep the plan's proportion, and beyond the minimum the patterns keep the plan's weights
    fw, fa = len(full_w), len(agent)                                  # each kind's minimums (one row per pattern)
    assert abs((sum(w.values()) - fw) / (budget - fw - fa)
               - (sum(full_w.values()) - fw) / (sum(full_w.values()) + sum(agent.values()) - fw - fa)) < 0.01
    free = [k for k in full_w if k not in minimum]
    big = max(free, key=lambda k: full_w[k])
    small = min(free, key=lambda k: full_w[k])
    assert w[big] >= w[small]
    # the required-unstated share is the minimum's, far below the patterns' share
    assert sum(w[k] for k in minimum) / sum(w.values()) < len(minimum) / len(patterns)


def test_a_command_whose_minimums_pass_the_budget_keeps_them_and_says_so():
    fields, patterns, targets, minimum, counts, agent = _plan(FerryTimes)
    w, a, rec = G.budget_plan(fields, patterns, targets, counts, agent, 5, 3, minimum_only=minimum,
                              missing_shape="pattern")
    assert rec["minimums_exceed_budget"] and rec["binding"]
    assert all(v == 1 for v in w.values()) and all(v == 1 for v in a.values())
    assert rec["planned_rows"]["total"] == rec["minimum_rows"] == len(patterns) + len(agent) > 5


def test_a_cap_that_does_not_bind_changes_nothing_and_one_that_binds_is_never_passed():
    fields, patterns, targets, minimum, counts, _ = _plan(FerryTimes, mean=3)
    loose = {k: 10_000 for k in counts}
    again, _ = G.plan_phrasings(fields, patterns, targets, 3 * len(patterns), 3, minimum_only=minimum, caps=loose)
    assert again == counts
    tight = {k: (2 if i % 3 else 5) for i, k in enumerate(counts)}
    capped, _ = G.plan_phrasings(fields, patterns, targets, sum(tight.values()) - 4, 1, minimum_only=minimum,
                                 caps=tight)
    assert all(capped[k] <= tight[k] for k in tight) and sum(capped.values()) == sum(tight.values()) - 4


def test_a_patterns_rows_go_over_its_phrasings_first_then_their_fills_by_a_seeded_choice():
    ids = ["p:a", "p:b", "p:c"]

    def phrasing_fills(ids_, rows, per, seed):          # r11g: generate.more_fills from no fill made, as counts
        return {k: len(v) for k, v in G.more_fills({i: 0 for i in ids_}, rows, per, seed).items()}
    assert phrasing_fills(ids, 9, 3, "s") == {i: 3 for i in ids}                  # the whole plan: every fill
    assert phrasing_fills(ids, 50, 3, "s") == {i: 3 for i in ids}
    one = phrasing_fills(ids, 1, 3, "s")
    assert list(one.values()) == [1]
    assert sorted(phrasing_fills(ids, 5, 3, "s").values()) == [1, 2, 2]         # phrasings first, then fills
    assert sorted(phrasing_fills(ids, 2, 3, "s").values()) == [1, 1]
    assert phrasing_fills(ids, 2, 3, "s") == phrasing_fills(list(reversed(ids)), 2, 3, "s")   # seeded, not ordered
    picks = {tuple(sorted(phrasing_fills(ids, 1, 3, f"s{i}"))) for i in range(20)}
    assert len(picks) > 1
    assert phrasing_fills([], 4, 3, "s") == {}


# ---------------------------------------------------------------- run level: the library example, scripted model

@pytest.fixture(scope="module")
def initialised():
    fastworkflow.init(env_vars={})


def _copy(name: str, tmp_path: Path) -> Path:
    dst = tmp_path / name
    shutil.copytree(Path(fastworkflow.__file__).resolve().parent / "examples" / name, dst,
                    ignore=shutil.ignore_patterns("___*", "__pycache__"))
    return dst


def _requests(prompt: str) -> list[str]:
    return re.findall(r"^\d+\. (.*)$", prompt.split("Requests:")[1] if "Requests:" in prompt else prompt, re.M)


class Scripted:
    """A scripted model: proposals, a writer that numbers its phrasings in the order of its prompts' texts (so the same
    prompt gets the same phrasings in any run), a reader that reads a request writing an odd case number with a value
    for every argument, and a command reader that names the request's own command."""

    def __init__(self):
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        count = re.search(r"Answer with one JSON array of (\d+)", prompt)
        n = int(count.group(1)) if count else 6
        if prompt.startswith(I.ENGLISH.proposal_intro):
            keys = re.search(r"each with exactly the keys (.+), and nothing else", prompt)
            if keys:
                return json.dumps([{k: f"Qz{k[:2]}{i}x" for k in json.loads("[" + keys.group(1) + "]")}
                                   for i in range(n)])
            return json.dumps([f"Qz{i}y" for i in range(n)])
        if prompt.startswith("You are writing test requests"):
            slots = list(dict.fromkeys(re.findall(r"write a slot `\{(\w+)\}`", prompt)))
            base = int(hashlib.sha256(prompt.encode()).hexdigest()[:7], 16) * 100
            return json.dumps([f"please handle case {base + i} " + " ".join("{" + s + "}" for s in slots)
                               for i in range(n)])
        if prompt.startswith("You are checking what requests say"):
            texts = _requests(prompt)
            head = prompt.split("Requests:")[0]
            # every argument listed, answered in its kind's form: a flag a JSON literal, a choice one of its values
            kinds = {m.group(1): (True if "true when" in m.group(2) else
                                  (re.search(r"Values: ([^.,]+)", m.group(2)) or [None, "v"])[1].strip())
                     for m in re.finditer(r"^- `(\w+)`:(.*)$", head, re.M)}
            return json.dumps({str(i + 1): {nm: {"words": "", "value": (v if _odd(t) else None)}
                                            for nm, v in kinds.items()} for i, t in enumerate(texts)})
        return "[]"


def _odd(text: str) -> bool:
    found = re.search(r"case (\d+)", text)
    return bool(found) and int(found.group(1)) % 2 == 1


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _run(folder: Path, out: Path, budget, model=None) -> tuple[dict, Scripted]:
    model = model or Scripted()
    manifest = G.generate(folder, out, complete=model, model_id="r11e",
                          options=G.Options(fills=2, phrasings_per_pattern=3, command_check=False, persona_variations=0,
                                            blind_batch_size=12, coverage_attempts=0, command_row_budget=budget))
    return manifest, model


def test_a_run_under_the_budget_fills_reads_and_builds_only_what_the_plan_keeps(initialised, tmp_path):
    folder = _copy("library", tmp_path)
    free, free_model = _run(folder, tmp_path / "free", G.NO_BUDGET)
    commands = [n for n, c in free["commands"].items() if (c.get("budget") or {}).get("planned_rows")]
    sizes = {n: free["commands"][n]["budget"]["planned_rows"]["total"] for n in commands}
    assert len(commands) > 1 and max(sizes.values()) > min(sizes.values())
    budget = sorted(sizes.values())[len(sizes) // 2]
    cut, cut_model = _run(folder, tmp_path / "cut", budget)
    assert cut["settings"]["command_row_budget_used"]["value"] == budget
    record = cut["command_row_budget"]
    assert record["commands_cut"] == sorted(n for n in commands if sizes[n] > budget)
    rows_free, rows_cut = _lines(tmp_path / "free" / G.ROWS_FILE), _lines(tmp_path / "cut" / G.ROWS_FILE)
    for name in commands:
        b = cut["commands"][name]["budget"]
        mine = [r for r in rows_cut if r["command"] == name]
        if sizes[name] <= budget:
            assert not b["binding"] and mine == [r for r in rows_free if r["command"] == name]
            continue
        # r11g: the USABLE rows (written and part A) never pass the budget; rows the readers dropped were replaced from
        # spare fills, so more rows may be made than planned, never more kept
        plan = cut["commands"][name]["rows_plan"]
        usable = [r for r in mine if not r.get("extraction_unusable") and r["kind"] in ("plain", AR.KIND)
                  and (r.get("blind_check") or {}).get("ok", r["kind"] == AR.KIND)]
        assert len(usable) <= max(budget, b["minimum_rows"])
        assert plan["written"]["planned"] + plan["agent"]["planned"] == b["planned_rows"]["total"]
        # every row the plan leaves out is counted per pattern, written and part A
        shapes = cut["commands"][name]["shapes"]
        assert sum((e.get("budget_left_out") or {}).get("written", 0) for e in shapes.values()) == \
            sum(b["left_out"]["written"].values()) > 0
        assert sum(1 for r in mine if r["kind"] == AR.KIND and not r.get("extraction_unusable")) == \
            plan["agent"]["filled"] == plan["agent"]["planned"] - plan["agent"]["unfilled"]
        # the intent view takes the same written rows, so it is held by the same budget
        assert cut["commands"][name]["rows"]["intent"] <= free["commands"][name]["rows"]["intent"]
    assert record["left_out_rows"]["written"] > 0
    # r11g: the writer is asked what the plan needs (fewer phrasings of a cut command), and the reader reads fewer
    asked = lambda m: sum(int(re.search(r"Answer with one JSON array of (\d+)", p).group(1))     # noqa: E731
                          for p in m.prompts if p.startswith("You are writing test requests"))
    reads = lambda m: sum(len(_requests(p)) for p in m.prompts if p.startswith("You are checking"))   # noqa: E731
    assert asked(cut_model) < asked(free_model)
    assert reads(cut_model) < reads(free_model)
    # a rebuild under the budget from the cache made WITHOUT it makes no call: each smaller writer request is served by
    # the first lines of the cached answer to the larger one (phrasings.phrase(longer=))
    shutil.copytree(tmp_path / "free" / G.CACHE_DIR, tmp_path / "rebuild" / G.CACHE_DIR)
    for name in ("calls.log", "answers.jsonl"):                   # the stage caches alone, not the answer log
        (tmp_path / "rebuild" / G.CACHE_DIR / name).unlink(missing_ok=True)
    rebuilt, rebuild_model = _run(folder, tmp_path / "rebuild", budget,
                                  model=lambda prompt: pytest.fail("a rebuild from the cache made a call"))
    assert rebuilt["calls"]["total"] == 0
    served = sum((c.get("phrasings") or {}).get("served_from_longer", 0) for c in rebuilt["commands"].values())
    assert served > 0
    free_ids = {r["phrasing_id"] for r in rows_free}
    assert {r["phrasing_id"] for r in _lines(tmp_path / "rebuild" / G.ROWS_FILE) if r["kind"] == "plain"} <= free_ids


def test_part_a_rows_of_a_run_hold_a_required_argument_absent_only_at_the_minimum(initialised, tmp_path):
    folder = _copy("library", tmp_path)
    manifest, _ = _run(folder, tmp_path / "out", G.NO_BUDGET)
    rows = [r for r in _lines(tmp_path / "out" / G.ROWS_FILE) if r["kind"] == AR.KIND]
    assert rows
    fields_of = {}
    for name, c in manifest["commands"].items():
        fields_of[name] = {f["name"]: f for f in c.get("fields") or ()}
    per = collections.Counter((r["command"], r["pattern_key"]) for r in rows)
    held = 0
    for (name, key), n in per.items():
        levels = dict(P.Pattern.from_key(key).levels)
        if any(fields_of[name][a]["required"] and lv.state == P.ABSENT for a, lv in levels.items()
               if a in fields_of[name]):
            held += 1
            assert n == 1                                    # min_rows_per_shape, as the written rows' plan
    assert held and any(n > 1 for n in per.values())
