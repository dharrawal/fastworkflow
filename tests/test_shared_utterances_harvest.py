"""The harvest tier (fastworkflow/train/shared_utterances/harvest.py), against a real observability store: the
framework's own sink writes the turn records and spans (``Seeder`` of the generic store tests), nothing is mocked.
The domain is an invented retail desk: a customer search with a numeric paging argument."""
from __future__ import annotations

import datetime
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Annotated, Optional

import pytest
from pydantic import BaseModel, Field

from fastworkflow.train.shared_utterances import fields as F, harvest as H, value_dedup as VD, value_pool as V
from tests.test_shared_utterances_generic_store import E, Seeder, T0, values_of

FIND = "Desk/find_customer"


class _FindIn(BaseModel):
    query: str = Field(description="words of a customer's name")
    start: Optional[int] = Field(default=None, description="where the page starts")


class _FindOut(BaseModel):
    customer_ids: list[str] = []
    names: list[str] = []
    total: int = 0


class _Open(BaseModel):
    customer_id: Annotated[str, Field(pattern=r"^cu-[a-z-]+$", description="the customer's id",
                                      json_schema_extra={"from_command_output": f"{FIND}.customer_ids"})]
    note: Optional[str] = Field(default=None, description="free text")
    start: int = Field(default=0, ge=0, le=1000)


FIELDS = {FIND: F.read_fields(_FindIn), "Desk/open_customer": F.read_fields(_Open), "Desk/open_desk": []}


def _decl():
    return H.Declarations.of(FIELDS, outputs={FIND: _FindOut})


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "observability.sqlite3"
    s = Seeder(path)
    s.turn("turn_1", [E(FIND, {"query": "Mira Okafor", "start": None},
                        {"customer_ids": ["cu-mira", "cu-mira-shop"], "names": ["Mira Okafor", "Mira O. Shop"], "total": 2}),
                      E(FIND, {"query": "x", "start": None}, {"customer_ids": ["cu-failed"], "total": 1}, ok=False),
                      E("Desk/open_desk", None, span=False)], task="task_a", day=1)
    s.turn("turn_2", [E(FIND, {"query": "Mira Okafor", "start": None}), E(FIND, {"query": "Tomas Lind", "start": None})],
           task="task_b", day=3)
    # not harvested: failed run, not-given markers
    s.call("turn_3", FIND, {"query": "Broken Run", "start": None}, task="task_a", ok=False)
    s.call("turn_4", FIND, {"query": "NOT_FOUND", "start": -9223372036854775807}, task="task_a")
    s.call("turn_5", FIND, {"query": "  ", "start": None}, task="task_a")
    s.call("turn_6", FIND, {"query": "Nobody Here", "start": None}, task="task_a")
    s.turn("turn_t", [E(FIND, {"query": "Held Out Person", "start": 60},
                        {"customer_ids": ["cu-held-out", "cu-mira"], "total": 2}),
                      E(FIND, {"query": "Mira Okafor", "start": 60})], task="task_test", day=4)
    s.call("turn_c", FIND, {"query": "Window Person", "start": None}, task="task_c", day=20)
    s.done()
    return str(path)


def harvest(store, out, **kw):
    return H.harvest_store(store, out, _decl(), **kw)


def values(run, command=FIND, arg="query"):
    return values_of(run, command, arg)


def test_only_validated_successful_calls_with_a_stated_value(store, tmp_path):
    run = harvest(store, tmp_path / "o")
    got = set(values(run))
    assert got == {"Mira Okafor", "Tomas Lind", "Held Out Person", "Nobody Here", "Window Person"}
    assert "Broken Run" not in got and "NOT_FOUND" not in got and "  " not in got
    assert values(run, arg="start") == [60]          # the framework's not-given number and null are not values
    assert "Desk/open_desk" not in run.harvest.arguments     # a call without parameters gives nothing
    assert run.report["reads"]["values_not_given"] >= 3 and run.report["reads"]["spans_failed_or_refused"] == 2


def test_count_tasks_last_seen_and_ranking(store, tmp_path):
    run = harvest(store, tmp_path / "o")
    seen = {s.value: s for s in run.harvest.arguments[FIND]["query"]}
    assert (seen["Mira Okafor"].count, seen["Mira Okafor"].tasks) == (3, 3)   # task_a, task_b, task_test
    assert seen["Mira Okafor"].last_seen.startswith("2026-11-05")
    assert values(run)[0] == "Mira Okafor"                  # most tasks first, then calls, then the value's key
    assert values(run)[1:] == sorted(values(run)[1:])


def test_a_response_wording_is_never_read(store, tmp_path):
    """What a command writes when it found nothing is the application's own wording, so nothing reads it."""
    run = harvest(store, tmp_path / "o")
    assert "Nobody Here" in values(run) and not any("response" in k for k in run.report["reads"])


def test_a_cap_is_the_callers_per_argument_and_deterministic(store, tmp_path):
    rules = VD.DedupRules(cap=2, top_share=1.0, buckets=(1,))
    a, b = (harvest(store, tmp_path / f"o{i}", dedup_rules=rules) for i in range(2))
    assert values(a) == values(b) and len(values(a)) == 2 and values(a)[0] == "Mira Okafor"
    assert a.report["slots"][f"{FIND}.query"]["dedup"]["dropped"]["over cap"] == 3
    assert a.harvest.to_json() == b.harvest.to_json()
    with pytest.raises(ValueError, match="top_share"):
        harvest(store, tmp_path / "bad", dedup_rules=VD.DedupRules(cap=2))


def test_ranking_puts_distinct_tasks_before_call_count(tmp_path):
    path = tmp_path / "observability.sqlite3"
    s = Seeder(path)
    for i in range(5):    # one task calling one value five times
        s.call(f"t{i}", FIND, {"query": "Repeated In One Task"}, task="task_a", day=i)
    for task in ("task_a", "task_b"):    # another value in two tasks
        s.call(f"u{task}", FIND, {"query": "Used In Two Tasks"}, task=task, day=1)
    s.call("u3", FIND, {"query": "Used In Two Tasks"}, task="task_a", day=9)
    s.done()
    run = harvest(path, tmp_path / "o")
    assert values(run)[:2] == ["Used In Two Tasks", "Repeated In One Task"]
    first, second = run.harvest.arguments[FIND]["query"][:2]
    assert (first.tasks, first.count) == (2, 3) and (second.tasks, second.count) == (1, 5)


def test_ranking_counts_a_call_without_a_task_by_its_turn_and_ties_are_deterministic(tmp_path):
    path = tmp_path / "observability.sqlite3"
    s = Seeder(path)
    for i in range(6):   # one replayed task, one value, six calls
        s.call(f"r{i}", FIND, {"query": "Replayed"}, task="task_a", day=1)
    for i in range(2):   # no task: each turn is an independent session
        s.call(f"s{i}", FIND, {"query": "Two Sessions"}, task=None, day=1)
    s.call("b", FIND, {"query": "B tie"}, task="task_b", day=1)
    s.call("c", FIND, {"query": "A tie"}, task="task_c", day=1)
    s.done()
    run = harvest(path, tmp_path / "o")
    assert values(run) == ["Two Sessions", "Replayed", "A tie", "B tie"]
    assert values(harvest(path, tmp_path / "o2")) == values(run)


def test_exclusion_by_task_removes_every_record_of_the_task_and_counts_what_it_removed(store, tmp_path):
    run = harvest(store, tmp_path / "o", exclude=H.Exclusions.of(tasks=["task_test"]))
    assert "Held Out Person" not in values(run)
    assert values(run, arg="start") == []                      # 60 occurs only in the excluded task
    mira = next(s for s in run.harvest.arguments[FIND]["query"] if s.value == "Mira Okafor")
    assert mira.count == 2                                     # the excluded call is not counted
    assert run.harvest.only_in_excluded == {f"{FIND}.query": 1, f"{FIND}.start": 1,
                                            f"output:{FIND}.customer_ids": 1}
    assert run.report["heldout"]["excluded"] == {"turns": {"task": 1}, "calls": {"task": 2}}


def test_exclusion_by_trace_span_and_window(store, tmp_path):
    by_trace = harvest(store, tmp_path / "a", exclude=H.Exclusions.of(traces=["turn_t"]))
    assert "Held Out Person" not in values(by_trace)
    con = sqlite3.connect(store)
    span = con.execute("select span_id from spans where trace_id='turn_2' order by span_id").fetchall()[1][0]
    con.close()
    by_span = harvest(store, tmp_path / "b", exclude=H.Exclusions.of(span_ids=[span]))
    assert "Tomas Lind" not in values(by_span)
    window = harvest(store, tmp_path / "c", exclude=H.Exclusions.of(
        since=T0 + datetime.timedelta(days=0.5), until=T0 + datetime.timedelta(days=10)))
    assert "Window Person" not in values(window) and "Tomas Lind" in values(window)
    assert window.report["heldout"]["excluded"]["turns"]["window"] >= 1


def test_values_written_in_held_out_texts_are_dropped_numbers_included(store, tmp_path):
    run = harvest(store, tmp_path / "o", heldout_texts=["please find TOMAS LIND for me", "x"])
    assert "Tomas Lind" not in values(run)
    assert run.report["heldout"]["values_written_in_heldout_texts"] == 1
    numbers = harvest(store, tmp_path / "n", heldout_texts=["show 60 rows"])   # a number is matched as a whole token
    assert values(numbers, arg="start") == []
    assert values(harvest(store, tmp_path / "m", heldout_texts=["show 600 rows"]), arg="start") == [60]


def test_the_store_is_opened_read_only_and_left_untouched(store, tmp_path):
    before = hashlib.sha256(Path(store).read_bytes()).hexdigest()
    harvest(store, tmp_path / "o")
    assert hashlib.sha256(Path(store).read_bytes()).hexdigest() == before
    # round 5: the package opens no connection of its own; every read goes through the framework's read-only store
    reader = H.StoreReader(store)
    assert type(reader.store).__name__ == "ReadOnlyObservabilityStore" and not hasattr(reader, "_uri")


def test_outputs_are_the_structured_output_of_successful_commands(store, tmp_path):
    run = harvest(store, tmp_path / "o")
    state = H.HarvestState.from_json((tmp_path / "o" / H.STATE_FILE).read_text())
    uids = {r["value"] for r in state.outputs[f"{FIND}.customer_ids"].values()}
    assert uids == {"cu-mira", "cu-mira-shop", "cu-held-out"}                 # not the failed command's
    assert {r["value"] for r in state.outputs[f"{FIND}.total"].values()} == {2}   # numbers are kept too
    assert run.report["reads"]["entries_failed"] == 2          # the failed search of turn_1 and the broken run


def test_outputs_feed_arguments_that_declare_a_source_and_the_pool_keeps_the_harvested_tier(store, tmp_path):
    run = harvest(store, tmp_path / "o")
    assert set(values(run, "Desk/open_customer", "customer_id")) == {"cu-mira", "cu-mira-shop", "cu-held-out"}
    fields = FIELDS["Desk/open_customer"]
    merged = {**run.harvest.values_for("Desk/open_customer"), "start": [60, 0, 5000], "note": ["NOT_FOUND", "a note"]}
    pool = V.build_pool(fields, constraint_values=12, harvested=merged, seed=0)
    by = {n: [(v.value, v.tier) for v in vs if v.tier == V.HARVESTED] for n, vs in pool.values.items()}
    assert {v for v, _ in by["customer_id"]} == {"cu-mira", "cu-mira-shop", "cu-held-out"}
    assert [v for v, _ in by["start"]] == [60]       # 0 is the default and 5000 is out of bounds


def test_a_value_two_tiers_give_keeps_the_first_tier_that_gave_it():
    """The harvested tier is first, so a value a model proposed and use also recorded is reported as
    harvested, and listed before the proposed ones."""
    pool = V.build_pool(FIELDS["Desk/open_customer"], constraint_values=12, proposed={"note": ["Mira"]}, harvested={"note": ["Mira", "Ada"]})
    assert {(v.value, v.tier) for v in pool.values["note"]} == {("Mira", V.HARVESTED), ("Ada", V.HARVESTED)}


def test_json_round_trip(store, tmp_path):
    run = harvest(store, tmp_path / "o", exclude=H.Exclusions.of(tasks=["task_test"]))
    again = H.Harvest.from_json(run.harvest.to_json())
    assert again.arguments == run.harvest.arguments and again.stats == run.harvest.stats
    assert again.version == H.HARVEST_VERSION
    json.loads(run.harvest.to_json())
    with pytest.raises(ValueError, match="version"):
        H.Harvest.from_json(json.dumps({"version": 1, "arguments": {}}))


# --- harvested values in the fill (bd fix-0iuo.8) ------------------------------------------

def _drawn(pool, name, ks=range(3), seed=0, phrasing_id="p1", **kw):
    from fastworkflow.train.shared_utterances import fill as FL
    return [FL._choose(pool, [name], phrasing_id, k, seed, **kw)[name] for k in ks]


def _mixed_pool(harvested=8, proposed=20):
    return V.build_pool(FIELDS["Desk/open_customer"], constraint_values=12, proposed={"note": [f"proposed note {i}" for i in range(proposed)]},
                        harvested={"note": [f"real note {i}" for i in range(harvested)]})


def test_without_a_share_the_draw_is_the_plain_seeded_shuffle_for_any_pool():
    import random
    for pool in (_mixed_pool(), V.build_pool(FIELDS["Desk/open_customer"], constraint_values=12, proposed={"note": [f"n{i}" for i in range(9)]})):
        vals = pool.values["note"]
        order = list(range(len(vals)))
        random.Random("0:p1:note").shuffle(order)
        expected = [vals[order[k % len(order)]] for k in range(9)]
        assert _drawn(pool, "note", ks=range(9)) == expected       # no tier is preferred (harvested_share is gone)
