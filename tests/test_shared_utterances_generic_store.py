"""The recordings side of the shared utterance generator holds no application knowledge (bd fix-0iuo.23, rounds 1
and 2): harvest, deduplication and links read every fact from the workflow's
declarations, the framework's own modules (its store reader, its turn-record model, its not-given predicate, its
source resolver), the recordings, or an explicit caller input; every policy is the caller's; every skip is counted;
recorded values stay private.

Two invented domains unlike the one the package was first run on: a lending library and a retail desk. Real observability stores
written by the framework's own sink in tmp_path; no framework component is mocked. ``Seeder`` is shared with the other
recordings test files.
"""
from __future__ import annotations

import dataclasses
import datetime
import json
import os
import sqlite3
from pathlib import Path
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.observability import tracing          # moved by the framework (fix-bl97, e1d1657)
from fastworkflow.observability import store as obs
from fastworkflow.train.shared_utterances import fields as F, harvest as H, measures as M
from fastworkflow.train.shared_utterances import value_dedup as VD, value_links as VL

T0 = datetime.datetime(2026, 11, 1, tzinfo=datetime.timezone.utc)
lid = VL.link_id
PARTS = "fw_sub_tasks"      # checked against the framework below (test_the_store_contract_names_come_from_the_framework)

#: The thresholds the earlier tests were written against, given explicitly: a caller's policy, not a package default.
RULES = VL.LinkRules(min_runs=3, min_tasks=2, min_values=2, min_share=0.75, output_min_values=2, output_min_share=0.5,
                     min_condition_runs=3, contained_min_tokens=2, contained_min_chars=6, contained_min_values=3,
                     contained_min_share=0.25, kind_min_share=0.25)


def _ns(day: float) -> int:
    return int((T0 + datetime.timedelta(days=day)).timestamp() * 1e9)


@dataclasses.dataclass
class E:
    """One command output of a turn: its command, parameters, structured output, sub-task (None: an unsplit turn),
    success, whether a ``fw.command`` span is written for it, and the framework's own-command flag."""
    command: str
    params: object
    output: object = None
    sub_task: Optional[int] = None
    ok: bool = True
    span: bool = True
    framework: Optional[bool] = None
    artifacts: dict = dataclasses.field(default_factory=dict)


class Seeder:
    """Turn records and their ``fw.command`` spans through the framework's own ``SQLiteTraceSink``. Each entry
    gets a call id shared by its span and its ``CommandOutput``; a turn may carry its request, its parts (the
    framework's parts artifact on its last output) and any status."""

    def __init__(self, path, prefix="a"):
        self.path, self.sink, self.n, self.prefix = str(path), obs.SQLiteTraceSink(str(path)), 0, prefix

    def turn(self, key, entries, *, task=None, day=0.0, request="a request", refined=None, parts=None,
             status=fastworkflow.TurnStatus.COMPLETED):
        outs = []
        for i, e in enumerate(entries):
            call = f"{key}:{i}"
            artifacts = dict(e.artifacts)
            if parts is not None and i == len(entries) - 1:
                artifacts[PARTS] = [{"number": n, "text": t} for n, t in enumerate(parts, 1)]
            outs.append(fastworkflow.CommandOutput(
                command_name=e.command, command_parameters=e.params, command_call_id=call, sub_task=e.sub_task,
                framework=e.framework, command_response=fastworkflow.CommandResponse(
                    response="r", success=e.ok, output=e.output, artifacts=artifacts)))
            if e.span:
                self.n += 1
                self.sink.emit_span(tracing.Span(
                    span_id=f"{self.prefix}{self.n:05d}", trace_id=key, name=tracing.SPAN_COMMAND,
                    kind=tracing.KIND_TOOL, command_name=e.command, start_ns=_ns(day), end_ns=_ns(day) + 1,
                    status=tracing.STATUS_OK if e.ok else tracing.STATUS_ERROR, task_id=task,
                    attributes={"raw_command": e.command, "parameters": e.params if isinstance(e.params, dict) else None,
                                "success": e.ok, "response_text": "r", tracing.ATTR_COMMAND_CALL_ID: call}))
        self.sink.emit_turn_record(fastworkflow.TurnResult(
            turn_output=fastworkflow.TurnOutput(turn_key=key, status=status, answer="ok", command_outputs=outs),
            channel_id="c", conversation_id=1, user_message=request, refined_user_message=refined,
            started_at=(T0 + datetime.timedelta(days=day)).isoformat(), task_id=task))

    def call(self, key, command, params, *, task=None, day=0.0, ok=True, request="a request"):
        """A turn of one execution command."""
        self.turn(key, [E(command, params, ok=ok)], task=task, day=day, request=request)

    def orphan_span(self, key, command, params, day=0.0):
        """A span whose turn record was never written (never read: counted)."""
        self.n += 1
        self.sink.emit_span(tracing.Span(
            span_id=f"{self.prefix}{self.n:05d}", trace_id=key, name=tracing.SPAN_COMMAND,
            kind=tracing.KIND_TOOL, command_name=command, start_ns=_ns(day), end_ns=_ns(day) + 1,
            status=tracing.STATUS_OK, attributes={"parameters": params, "success": True}))

    def done(self):
        assert self.sink.flush()
        self.sink.close()


def values_of(run, command, arg):
    return [s.value for s in run.harvest.arguments.get(command, {}).get(arg, [])]


# --- the library: a context-scoped planning command, a declared table, a 40-member Literal --------------------------

SHELVES = tuple(f"Shelf {i:02d}" for i in range(40))


class _FindBookIn(BaseModel):
    title: str = Field(description="words of the title")


class _FindBookOut(BaseModel):
    book_codes: list[str] = Field(default_factory=list, json_schema_extra={"ui": {"table": "books"}})
    titles: list[str] = Field(default_factory=list, json_schema_extra={"ui": {"table": "books"}})
    formats: list[str] = Field(default_factory=list, json_schema_extra={"ui": {"table": "books"}})


class FindBook:
    Input, Output = _FindBookIn, _FindBookOut


class _LendIn(BaseModel):
    book_code: str = Field(description="the copy's code", pattern=r"^[A-Za-z]{2}\d{3}$",
                           json_schema_extra={"from_command_output": "Catalog/find_book.book_codes"})
    weeks: int = Field(default=2, ge=1, le=8)


class Lend:
    Input, Output = _LendIn, None


class _ShelveIn(BaseModel):
    book: str = Field(description="the book's title")
    shelf: Literal[SHELVES] = Field(description="where it goes")          # 40 declared members
    status: Literal["on loan", "kept, for now", "a=b / \"c\"\nd"] = Field(default="on loan", description="its state")
    rush: bool = False


class Shelve:
    Input, Output = _ShelveIn, None


class _ListAll:
    """A command with no Input fields at all."""
    Input, Output = None, None


LIBRARY = {"Catalog/find_book": FindBook, "Catalog/lend": Lend, "Library/shelve_book": Shelve, "Library/list_all": _ListAll}
#: What the framework says: the planning command (its qualified name has a context) and the commands its steps call.
LIBRARY_PLANNING = {"Library/shelve_book"}
LIBRARY_CALLEES = {"Library/shelve_book": {"Catalog/find_book"}}


def _library(confirmations=None, callees=LIBRARY_CALLEES):
    return H.declarations_from_signatures(LIBRARY, LIBRARY_PLANNING, callees=callees, confirmations=confirmations)


TITLES = ["Le Petit Prince", "Straße der Sterne", "Cien años de soledad", "東京物語", "O'Brien, \"Notes\" / Vol. 2"]


def _seed_library(s):
    for i, title in enumerate(TITLES):
        code = f"bk{100 + i}"
        shelf, status = SHELVES[i], ("kept, for now" if i % 2 else "a=b / \"c\"\nd")
        s.turn(f"k{i}", [
            E("Catalog/find_book", {"title": title}, {"book_codes": [code, f"BK{100 + i}"], "titles": [title, title.upper()],
                                                      "formats": ["paper", "audio"]}),
            E("Catalog/lend", {"book_code": code, "weeks": 2 + (i % 2)}),
            E("Library/shelve_book", {"book": title, "shelf": shelf, "status": status, "rush": False})],
            task=f"t{i}", day=1 + i, request=f"shelve request {i}")
    # a search whose every list came back empty: it ran successfully, so its argument is a value (nothing is inferred)
    s.turn("k9", [E("Catalog/find_book", {"title": "Nothing Like This"}, {"book_codes": [], "titles": [], "formats": []})],
           task="t9", day=9)
    # a held-out task
    s.call("kt", "Catalog/find_book", {"title": "Held Out Title"}, task="test1", day=9)


@pytest.fixture
def library_store(tmp_path):
    path = tmp_path / "observability.sqlite3"
    s = Seeder(path)
    _seed_library(s)
    s.done()
    return str(path)


def _values(run, command, arg):
    return values_of(run, command, arg)


def test_declarations_come_from_the_workflow_not_from_names():
    decl = _library()
    assert decl.planning_commands == {"Library/shelve_book"}
    assert decl.id_fields == {"Catalog/find_book.book_codes"}               # the declared from_command_output source
    assert decl.tables["Catalog/find_book"] == (("book_codes", "titles", "formats"),)
    assert decl.pairs == {"Catalog/find_book.titles": "Catalog/find_book.book_codes",
                          "Catalog/find_book.formats": "Catalog/find_book.book_codes"}
    assert decl.fields_by_command["Library/list_all"] == () and decl.origin["commands_without_fields"] == 1
    assert decl.origin["callees"] == "declared" and decl.origin["confirmations"] == "none"
    assert decl.origin["sources_not_resolved"] == 1          # no resolver ran: the qualified text as declared
    unknown = _library(callees=None)
    assert unknown.callees is None and unknown.origin["callees"] == "unknown"


EXAMPLES = Path(fastworkflow.__file__).resolve().parent / "examples"


def test_an_unqualified_source_is_resolved_by_the_frameworks_own_resolver():
    """Round 2, item 3: the shipped library example declares ``find_book.book_uids`` (no context); the framework's
    resolver qualifies it, and the harvest reads what the resolver wrote, never the spelling."""
    decl = H.workflow_declarations(EXAMPLES / "library")
    from fastworkflow.planning import planning_commands
    model = planning_commands.resolve_field_sources(str(EXAMPLES / "library")).signatures["Library/open_book"].Input
    assert model.model_fields["book_uid"].json_schema_extra["from_command_output"] == "find_book.book_uids"   # as written
    opened = next(f for f in decl.fields_by_command["Library/open_book"] if f.name == "book_uid")
    assert opened.sources == ("Library/find_book.book_uids",) and H.resolved_sources(opened) == opened.sources
    assert "Library/find_book.book_uids" in decl.id_fields and decl.origin["sources_not_resolved"] == 0
    assert decl.origin["framework"] == "planning_commands.resolve_field_sources"
    assert decl.callees["Library/book_by_title"] >= {"Library/find_book"}


def test_planning_runs_follow_the_framework_and_links_need_its_evidence(library_store, tmp_path):
    run = H.harvest_store(library_store, tmp_path / "out", _library(), exclude=H.Exclusions.of(tasks=["test1"]),
                          link_rules=RULES)
    assert run.report["planning_runs"] == {"Library/shelve_book": 5}        # a qualified name with "/" is fine
    assert run.report["reads"]["planning_runs_single_part"] == 5             # single-part turns: no sub_task at all
    applied = {l.id for l in run.links.links}
    assert lid("Library/shelve_book.book", "argument:Catalog/find_book.title") in applied       # callee + rules: applied
    assert lid("Catalog/lend.book_code", "output:Catalog/find_book.book_codes") in applied       # declared
    proposed = {l.id for l in run.links.proposed}
    assert lid("Library/shelve_book.book", "output:Catalog/find_book.titles") in proposed        # recorded only
    no_callees = H.harvest_store(library_store, tmp_path / "nc", _library(callees=None), link_rules=RULES)
    assert lid("Library/shelve_book.book", "argument:Catalog/find_book.title") in {l.id for l in no_callees.links.proposed}
    assert "Library/shelve_book.book" not in {l.target for l in no_callees.links.links}
    assert no_callees.report["reads"]["planning_runs_without_callees"] == 5
    md = (tmp_path / "out" / H.LINKS_MD_FILE).read_text()
    assert not any(t in md for t in TITLES)


def test_the_neutral_link_rules_apply_no_derived_link_and_propose_it_with_its_counts(library_store, tmp_path):
    run = H.harvest_store(library_store, tmp_path / "out", _library())
    pass_through = lid("Library/shelve_book.book", "argument:Catalog/find_book.title")
    assert pass_through not in {l.id for l in run.links.links}
    link = next(l for l in run.links.proposed if l.id == pass_through)
    assert link.evidence["runs"] == 5 and "no apply thresholds" in link.evidence["needs_confirmation"]
    assert {l.rule for l in run.links.links} == {VL.DECLARED}                  # only the author's declaration applies
    assert not VL.LinkRules().applies and RULES.applies
    assert run.report["rules"]["links"]["min_runs"] is None


def test_a_single_part_turn_is_one_group_and_a_split_turn_groups_by_part(tmp_path):
    """Round 2, item 2: the framework stamps ``sub_task`` only on turns of two or more parts. A one-part turn's planning
    entry and its steps are read; in a split turn each part is its own run; an execution command before the planning
    command that its steps do not call is no step of it."""
    path = tmp_path / "o.sqlite3"
    s = Seeder(path)
    s.turn("one", [E("Catalog/lend", {"book_code": "zz999", "weeks": 3}),          # not a callee of shelve_book
                   E("Catalog/find_book", {"title": "Dune"}, {"book_codes": ["du001"], "titles": ["Dune"]}),
                   E("Library/shelve_book", {"book": "Dune", "shelf": SHELVES[3], "status": "on loan"})], task="a")
    s.turn("two", [E("Catalog/find_book", {"title": "Emma"}, {"book_codes": ["em001"]}, sub_task=1),
                   E("Library/shelve_book", {"book": "Emma", "shelf": SHELVES[4]}, sub_task=1),
                   E("Catalog/find_book", {"title": "Ulysses"}, {"book_codes": ["ul001"]}, sub_task=2),
                   E("Library/shelve_book", {"book": "Ulysses", "shelf": SHELVES[5]}, sub_task=2)], task="b")
    s.done()
    run = H.harvest_store(path, tmp_path / "out", _library())
    state = H.HarvestState.from_json((tmp_path / "out" / H.STATE_FILE).read_text())
    runs = sorted(state.runs, key=lambda r: r["unit"])
    assert len(runs) == 3 and run.report["reads"]["planning_runs_single_part"] == 1
    assert run.report["reads"]["planning_runs_of_a_part"] == 2
    assert all(r["passes"] == [["book", "Catalog/find_book.title"]] for r in runs)
    assert set(values_of(run, "Library/shelve_book", "book")) == {"Dune", "Emma", "Ulysses"}
    assert run.statistics["commands"]["Library/shelve_book"]["calls"] == 3
    assert run.report["reads"]["spans_of_planning_commands_read_from_turn_records"] == 3   # never counted twice


def test_a_call_is_never_judged_by_its_output_being_empty(library_store, tmp_path):
    """Round 2, item 5: the framework records no "found nothing"; a successful call keeps its argument."""
    run = H.harvest_store(library_store, tmp_path / "out", _library(), exclude=H.Exclusions.of(tasks=["test1"]))
    assert "Nothing Like This" in _values(run, "Catalog/find_book", "title")
    assert "spans_empty_result" not in run.report["reads"]
    assert "Held Out Title" not in _values(run, "Catalog/find_book", "title")
    assert run.report["heldout"]["excluded"]["calls"] == {"task": 1}
    assert run.report["heldout"]["values_only_in_excluded"] >= 1


def test_failed_framework_and_ask_user_entries_are_counted_never_read(tmp_path):
    path = tmp_path / "o.sqlite3"
    s = Seeder(path)
    s.turn("k", [E("Catalog/find_book", {"title": "Failed One"}, ok=False),
                 E("review_subtasks", {"x": "Framework One"}, {"titles": ["Framework One"]}, framework=True, span=False),
                 E("Catalog/find_book", {"title": "Kept One"}, {"titles": ["Kept One"]})])
    s.done()
    run = H.harvest_store(path, tmp_path / "out", _library())
    reads = run.report["reads"]
    assert reads["entries_failed"] == 1 and reads["entries_framework"] == 1 and reads["spans_failed_or_refused"] == 1
    assert _values(run, "Catalog/find_book", "title") == ["Kept One"]


def test_case_sensitive_ids_are_never_merged_and_unicode_values_round_trip(library_store, tmp_path):
    conf = H.Confirmations(confirmed=(lid("Library/shelve_book.book", "output:Catalog/find_book.titles"),))
    run = H.harvest_store(library_store, tmp_path / "out", _library(conf))
    codes = _values(run, "Catalog/lend", "book_code")
    # bk100 and BK100 are two copies (the declared pattern is case-sensitive): two values, never one
    assert "bk100" in codes and "BK100" in codes and run.report["slots"]["Catalog/lend.book_code"]["case_folded"] is False
    books = set(_values(run, "Library/shelve_book", "book"))
    assert set(TITLES) <= books and "東京物語" in books
    loaded = H.Harvest.from_json((tmp_path / "out" / H.HARVESTED_FILE).read_text(encoding="utf-8"))
    assert set(TITLES) <= {s.value for s in loaded.arguments["Library/shelve_book"]["book"]}


def test_case_rule_reads_declarations_only_and_the_key_removes_nothing_but_width_and_space():
    class _In(BaseModel):
        code: str = Field(pattern=r"^[a-z]+\d+$")
        loose: str = Field(pattern=r"(?i)^[a-z]+\d+$")
        free: str = Field(description="no declaration either way")
        mixed: str = Field(examples=["ab12", "AB12"], pattern=r"(?i)^[a-z]+\d+$")
        pick: Literal["Paper", "Audio"]
    f = {x.name: x for x in F.read_fields(_In)}
    assert [VD.case_rule(f[n]) for n in ("code", "loose", "free", "mixed", "pick")] == [False, True, False, False, True]
    obs_ = [VD.Observation("Straße", frozenset({"u1"})), VD.Observation("STRASSE", frozenset({"u2"}))]
    assert len(VD.deduplicate(obs_)[0]) == 2 and len(VD.deduplicate(obs_, VD.DedupRules(fold_case=True))[0]) == 1
    # no list of quote or punctuation characters: "注文。" and "注文" are two spellings
    assert VD.canonical_key("注文。") != VD.canonical_key("注文") and VD.canonical_key("「本」") != VD.canonical_key("本")
    assert VD.canonical_key("ＡＢ  12") == VD.canonical_key("AB 12")
    assert not hasattr(VD, "QUOTES") and not hasattr(VD, "SENTENCE_PUNCTUATION")


@pytest.mark.parametrize("values", [("a,b", "x=y"), ("on loan|kept", "a / b"), ("quote \" and ' marks", "new\nline"),
                                    ("東京", "ñandú")])
def test_link_ids_and_slot_keys_round_trip_any_choice_value(values):
    text = lid("Library/shelve_book.book", "argument:Catalog/find_book.title", ("status", values))
    assert VL.parse_link_id(text) == ("Library/shelve_book.book", ("status", values), "argument:Catalog/find_book.title")
    key = VL.slot_key("Library/shelve_book.book", "status", values[0])
    assert json.loads(key) == ["Library/shelve_book.book", "status", values[0]]
    with pytest.raises(ValueError, match="not a link id"):
        VL.parse_link_id("Library/shelve_book.book||argument:Catalog/find_book.title")


def test_the_confirmations_file_round_trips_and_rejects_unknown_keys(tmp_path):
    raw = {"version": 1,
           "confirmed_links": [{"target": "Library/shelve_book.book", "source": "output:Catalog/find_book.titles",
                                "condition": {"on": "status", "values": ["a=b / \"c\"\nd"]}}],
           "rejected_links": [lid("Catalog/lend.book_code", "argument:Catalog/find_book.title")],
           "link_options": [{"target": "Library/shelve_book.book", "values": "matched"}],
           "id_fields": ["Catalog/find_book.book_codes"], "pairs": [{"label": "X/y.name", "id": "X/y.code"}],
           "marker_fields": ["Catalog/find_book.formats"]}
    path = H.confirmations_path(tmp_path)
    path.write_text(json.dumps(raw), encoding="utf-8")
    conf = H.Confirmations.load(path)
    assert conf.to_dict() == {**raw, "rejected_links": [{"target": "Catalog/lend.book_code", "condition": None,
                                                         "source": "argument:Catalog/find_book.title"}]}
    assert H.Confirmations.from_dict(conf.to_dict()) == dataclasses.replace(conf, source="dict")
    assert H.Confirmations.load(tmp_path / "absent.json").source.startswith("no file at")
    with pytest.raises(ValueError, match="unknown keys"):
        H.Confirmations.from_dict({"confirmed": []})
    with pytest.raises(ValueError, match="values must be"):
        H.Confirmations.from_dict({"link_options": [{"target": "A/b.c", "values": "some"}]})


def test_recorded_statistics_are_off_by_default_and_the_callers_rules_turn_them_on(library_store, tmp_path):
    decl = _library()
    zero = H.recorded_statistics(None, decl)
    shelve = zero["commands"]["Library/shelve_book"]["arguments"]
    # bd fix-0iuo.23 round 8: with no rule, a recorded statistic is used as soon as one recorded call shows it (no call
    # at day zero, so nothing is used)
    assert zero["day_zero"] and shelve["book"]["stated_rate"] == {"calls": 0, "stated": 0, "rate": None, "used": False,
                                                                 "min_calls": 1}
    assert set(shelve["shelf"]["choice_weights"]["weights"].values()) == {round(1 / 40, 6)}     # uniform at day zero
    assert shelve["book"]["shape"]["n"] == 0 and shelve["book"]["shape"]["reason"] == "no reference"
    assert zero["commands"]["Library/list_all"] == {"calls": 0, "arguments": {}}                # no fields: no entries
    off = H.harvest_store(library_store, tmp_path / "off", decl, exclude=H.Exclusions.of(tasks=["test1"])).statistics
    w_off = off["commands"]["Library/shelve_book"]["arguments"]["status"]["choice_weights"]
    # round 8: no rule = the recorded shares as they are (2 and 3 of the 5 stated calls), used
    assert w_off["used"] and w_off["counts"]["kept, for now"] == 2 and w_off["weights"]["kept, for now"] == round(2 / 5, 6)
    assert w_off["weights"]["on loan"] == 0.0
    s_off = off["commands"]["Library/shelve_book"]["arguments"]["book"]["stated_rate"]
    assert s_off["used"] and s_off["rate"] == 1.0 and s_off["min_calls"] == 1
    rules = H.StatisticsRules(max_rate_se=0.05, choice_prior=1.0, max_shape_noise_tvd=0.25, word_buckets=(1, 2, 4, 8, 16))
    run = H.harvest_store(library_store, tmp_path / "out", decl, exclude=H.Exclusions.of(tasks=["test1"]),
                          statistics_rules=rules)
    stats = run.statistics
    shelve = stats["commands"]["Library/shelve_book"]["arguments"]
    assert stats["commands"]["Library/shelve_book"]["calls"] == 5 and shelve["book"]["stated_rate"]["rate"] == 1.0
    assert shelve["status"]["stated_rate"]["stated"] == 5          # never its default ("on loan") in these runs
    assert shelve["rush"]["stated_rate"]["stated"] == 0            # False is the flag's default
    w = shelve["status"]["choice_weights"]
    assert w["used"] and w["counts"] == {"on loan": 0, "kept, for now": 2, "a=b / \"c\"\nd": 3}
    assert w["weights"]["a=b / \"c\"\nd"] == round(4 / 8, 6)       # (3 + 1) / (5 stated + 3 choices)
    lend = stats["commands"]["Catalog/lend"]["arguments"]["weeks"]["stated_rate"]
    assert lend["stated"] == 2 and lend["used"] is False and lend["min_calls"] == 100   # too few calls
    assert stats["excluded_calls"] == 1 and stats["excluded_by_rule"] == {"task": 1}
    assert shelve["book"]["shape"]["n"] == 5 and sum(shelve["book"]["shape"]["words"].values()) == 5
    assert run.report["rules"]["statistics"]["choice_prior"] == 1.0
    text = (tmp_path / "out" / H.STATISTICS_FILE).read_text(encoding="utf-8")
    assert not any(t in text for t in TITLES)
    with pytest.raises(ValueError, match="word buckets"):
        H.recorded_statistics(None, decl, H.StatisticsRules(max_shape_noise_tvd=0.25))


# --- privacy ------------------------------------------------------------------------------------------------

def _all_public(run, out):
    """Every structure a harvest returns as public, and every public file, as one text."""
    files = [(out / n).read_text(encoding="utf-8") for n in (H.REPORT_FILE, H.LINKS_FILE, H.LINKS_MD_FILE,
                                                              H.STATISTICS_FILE)]
    return "\n".join([json.dumps(run.report, ensure_ascii=False, default=str), json.dumps(run.statistics, ensure_ascii=False),
                      run.links.to_json(), json.dumps(run.warnings, ensure_ascii=False), *files])


def _keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _keys(v)


def test_recorded_values_never_reach_a_public_structure_or_key(library_store, tmp_path):
    """Round 2, item 8."""
    root = tmp_path / "private"
    conf = H.Confirmations(confirmed=(lid("Library/shelve_book.book", "output:Catalog/find_book.titles"),))
    run = H.harvest_store(library_store, root / "harvest", _library(conf), root=root,
                          heldout_texts=["shelve request 0"], link_rules=RULES)
    text = _all_public(run, root / "harvest")
    recorded = [*TITLES[1:], "Nothing Like This", "Held Out Title", "bk101", "BK103", "shelve request"]
    assert not any(v in text for v in recorded)
    keys = " ".join(str(k) for k in _keys(json.loads(json.dumps(run.report, default=str))))
    assert not any(v in keys for v in recorded)
    assert (root / "harvest" / H.PRIVATE_MARKER_FILE).is_file()
    assert run.report["privacy"]["marker"] == H.PRIVATE_MARKER_FILE and "git_ignored" in run.report["privacy"]
    with pytest.raises(H.PrivacyError, match="outside"):
        H.harvest_store(library_store, tmp_path / "elsewhere", _library(), root=root)
    (root / "harvest" / "victim").write_text("x")
    os.symlink(root / "harvest" / "victim", root / "harvest" / "link")
    with pytest.raises(H.PrivacyError):
        H.write_private((root / "harvest").resolve(), "link", "values")


def test_an_undeclared_recorded_choice_value_never_becomes_a_key(tmp_path):
    path = tmp_path / "o.sqlite3"
    s = Seeder(path)
    for i in range(3):
        s.turn(f"k{i}", [E("Catalog/find_book", {"title": f"T{i}"}),
                         E("Library/shelve_book", {"book": f"T{i}", "shelf": "Private Shelf Name", "status": "Secret State"})],
               task=f"t{i}")
    s.done()
    run = H.harvest_store(path, tmp_path / "out", _library())
    assert run.report["reads"]["choice_values_not_declared"] == 6
    assert "Secret State" not in _all_public(run, tmp_path / "out")


def test_fields_a_later_step_used_are_proposed_as_id_fields_and_integer_ids_are_ids(tmp_path):
    """Round 2, item 6: an integer id field links and groups like a text one."""
    path = tmp_path / "o.sqlite3"
    s = Seeder(path)
    for i in range(3):
        s.turn(f"k{i}", [E("Orders/search", {"text": f"blue mug {i}"}, {"order_refs": [f"ORD-{i}"],
                                                                         "order_nos": [1000 + i, 2000 + i],
                                                                         "names": [f"Mug {i}", f"Cup {i}"]}),
                         E("Orders/show", {"ref": f"ORD-{i}", "number": 1000 + i}, {"total": 3.5})], day=i)
    s.done()

    class _Search(BaseModel):
        text: str

    class _Show(BaseModel):
        ref: str
        number: int

    class _Found(BaseModel):
        order_refs: list[str] = []
        order_nos: list[int] = Field(default_factory=list, json_schema_extra={"ui": {"table": "orders"}})
        names: list[str] = Field(default_factory=list, json_schema_extra={"ui": {"table": "orders"}})

    conf = H.Confirmations(id_fields=frozenset({"Orders/search.order_nos"}))
    decl = H.Declarations.of({"Orders/search": F.read_fields(_Search), "Orders/show": F.read_fields(_Show)},
                             outputs={"Orders/search": _Found}, confirmations=conf)
    run = H.harvest_store(path, tmp_path / "out", decl)
    assert run.report["proposed_id_fields"] == [{"field": "Orders/search.order_refs", "turns": 3,
                                                  "used_by": ["Orders/show.ref"]}]
    assert decl.pairs == {"Orders/search.names": "Orders/search.order_nos"}
    state = H.HarvestState.from_json((tmp_path / "out" / H.STATE_FILE).read_text())
    assert state.handoffs["Orders/search.order_nos"] == {"Orders/show.number": state.handoffs["Orders/search.order_nos"][
        "Orders/show.number"]} and len(state.handoffs["Orders/search.order_nos"]["Orders/show.number"]) == 3
    names = state.outputs["Orders/search.names"]
    assert names[H._vkey("Mug 0")]["entities"] == {"uid:1000"} and names[H._vkey("Cup 0")]["entities"] == {"uid:2000"}
    assert state.resolved["Orders/search.text"] == {"Orders/search.order_nos": state.resolved["Orders/search.text"][
        "Orders/search.order_nos"], "Orders/search.order_refs": state.resolved["Orders/search.text"][
        "Orders/search.order_refs"]}
    assert run.report["store_schema"] == obs.SCHEMA_VERSION


# --- the store contract and the one adapter --------------------------------------------------------------------

def test_the_store_contract_names_come_from_the_framework():
    from fastworkflow.engine import workflow_execution_context as wec
    contract = H.store_contract()
    assert contract["span"] == tracing.SPAN_COMMAND and contract["ok_status"] == tracing.STATUS_OK
    assert contract["call_id_attribute"] == tracing.ATTR_COMMAND_CALL_ID and contract["parts_artifact"] == PARTS
    assert wec.TURN_PARTS_ARTIFACT == PARTS and contract["schema_version"] == obs.SCHEMA_VERSION
    assert contract["terminal_turn_statuses"] == sorted(obs.TERMINAL_TURN_STATUSES)


def test_an_unknown_store_schema_is_a_specific_error_saying_what_was_found(library_store, tmp_path):
    assert H.StoreReader(library_store).schema_version == obs.SCHEMA_VERSION
    newer = tmp_path / "newer.sqlite3"
    newer.write_bytes(Path(library_store).read_bytes())
    con = sqlite3.connect(newer)
    con.execute(f"pragma user_version = {obs.SCHEMA_VERSION + 7}")
    con.commit()
    con.close()
    with pytest.raises(H.StoreSchemaError, match=rf"reads schema v{obs.SCHEMA_VERSION}.*v{obs.SCHEMA_VERSION + 7}"):
        H.StoreReader(newer)
    with pytest.raises(H.StoreSchemaError, match="no observability store"):
        H.harvest_store(tmp_path / "missing.sqlite3", tmp_path / "o", _library())


def _renamed_span_column(library_store, tmp_path, old, new):
    broken = tmp_path / f"broken_{old}.sqlite3"
    broken.write_bytes(Path(library_store).read_bytes())
    con = sqlite3.connect(broken)
    con.execute(f"alter table spans rename column {old} to {new}")
    con.commit()
    con.close()
    return broken


def test_the_span_columns_the_harvest_reads_are_checked_and_named(library_store, tmp_path):
    """Round 4: spans are read through the framework's ``spans_for_turns(keys, name=)``, and a row lacking a column the
    harvest reads raises naming it. Round 5: the count of spans without a turn is the framework's
    ``count_spans_without_turn(name=)``; a store it cannot read raises ``StoreSchemaError`` naming that call."""
    reader = H.StoreReader(_renamed_span_column(library_store, tmp_path, "attributes", "attrs"))
    with pytest.raises(H.StoreSchemaError, match=r"a span row lacks \['attributes'\]"):
        reader.command_spans(reader.turn_keys())
    with pytest.raises(H.StoreSchemaError, match=r"count_spans_without_turn cannot read it"):
        H.StoreReader(_renamed_span_column(library_store, tmp_path, "name", "span_name")).spans_without_turn()
    assert H.StoreReader.SPAN_COLUMNS[-1] == "attributes" and "record_json" in H.StoreReader.TURN_KEYS


def test_spans_without_a_turn_record_are_counted_and_reported(tmp_path):
    path = tmp_path / "o.sqlite3"
    s = Seeder(path)
    s.call("k1", "Catalog/find_book", {"title": "Read"})
    s.orphan_span("nowhere", "Catalog/find_book", {"title": "Never Read"})
    s.done()
    run = H.harvest_store(path, tmp_path / "out", _library())
    assert run.report["spans_without_turn"] == 1 and any("no turn record" in w for w in run.warnings)
    assert _values(run, "Catalog/find_book", "title") == ["Read"]


def test_a_value_the_store_scrubbed_as_a_credential_is_never_a_value(tmp_path):
    """The framework's sink replaces a credential shape with its redaction text; such a value is dropped and counted."""
    path = tmp_path / "o.sqlite3"
    s = Seeder(path)
    s.call("k1", "Catalog/find_book", {"title": "token ghp_" + "A" * 24})
    s.call("k2", "Catalog/find_book", {"title": "Plain Title"})
    s.done()
    run = H.harvest_store(path, tmp_path / "out", _library())
    assert _values(run, "Catalog/find_book", "title") == ["Plain Title"]
    assert run.report["reads"]["values_redacted_by_the_store"] == 1
    assert run.report["framework"]["redaction_marker_known"] and "_redacted" not in run.report["framework"]


def test_a_store_with_no_turn_is_an_error_not_an_empty_success(tmp_path):
    path = tmp_path / "o.sqlite3"
    Seeder(path).done()
    with pytest.raises(H.EmptyHarvestError):
        H.harvest_store(path, tmp_path / "o", _library())
    assert H.harvest_store(path, tmp_path / "o", _library(), allow_empty=True).harvest.arguments == {}


# --- not given ----------------------------------------------------------------------------------------------

def test_not_given_is_the_frameworks_own_predicate_for_every_type():
    """Round 2, item 4: every not-given value the framework has, obtained from it, not enumerated here."""
    from pydantic.fields import FieldInfo
    from fastworkflow.parameters import signatures as S
    ng = H.NotGiven.from_framework()
    assert ng.field_given is not None and ng.unknown_marker is S.is_unknown_marker
    for annotation in (str, int, float, Optional[str], Optional[int], list[str]):
        marker = S.not_given_value(FieldInfo.from_annotation(annotation))
        assert not H.is_given(marker), annotation
    for text in ("", "   ", "None", "<UNKNOWN>", "&amp;lt;UNKNOWN&amp;gt;", S.NOT_FOUND):
        assert not H.is_given(text), text
    for number in (S.INVALID_INT_VALUE, -S.INVALID_INT_VALUE, S.INVALID_FLOAT_VALUE, float("nan"), float("inf")):
        assert not H.is_given(number), number
    assert all(H.is_given(v) for v in (0, -1, 2.5, "null", "none of these", "N/A", "Ünïcode"))
    assert not H.is_given(True) and not H.is_given(None) and not H.is_given(["a"])
    assert ng.describe()["framework_predicate"] and "fastworkflow.parameters.check.is_given" in ng.sources

    class _In(BaseModel):
        n: int = 5
        word: str = Field(default="any")
    f = {x.name: x for x in F.read_fields(_In)}
    assert not ng.stated(f["n"], 5) and ng.stated(f["n"], 6) and not ng.stated(f["word"], "any")
    empty = H.NotGiven()                        # a hand-built one: only its own markers
    assert H.is_given("NOT_FOUND", empty) and not H.is_given("  ", empty) and not H.is_given(float("inf"), empty)
    assert not H.is_given(-1, H.NotGiven(integers=(-1,)))


# --- held out -----------------------------------------------------------------------------------------------

def test_request_key_is_normalised():
    assert H.request_key("  Shelve ＤＵＮＥ\tplease ") == "shelve dune please"


def _heldout_store(path):
    s = Seeder(path)
    s.turn("k1", [E("Catalog/find_book", {"title": "Middlemarch"}, {"book_codes": ["mm001"]}),
                  E("Catalog/lend", {"book_code": "mm001", "weeks": 4})], task="t1", request="Lend Middlemarch for 4 weeks")
    s.turn("k2", [E("Catalog/find_book", {"title": "Beloved"}), E("Catalog/lend", {"book_code": "be001", "weeks": 6})],
           task="t2", request="lend beloved", refined="Lend the book Beloved for six weeks")
    s.turn("k3", [E("Catalog/find_book", {"title": "Persuasion"}, sub_task=1),
                  E("Catalog/find_book", {"title": "Ivanhoe"}, sub_task=2)], task="t3",
           request="find persuasion and ivanhoe", parts=["find Persuasion", "find Ivanhoe"])
    s.turn("k4", [E("Catalog/find_book", {"title": "Walden"}), E("Catalog/lend", {"book_code": "wa001", "weeks": 7})],
           task="t4", request="a kept request")
    s.done()


def test_held_out_requests_are_excluded_by_whole_text_and_by_id_and_counted_by_rule(tmp_path):
    """Round 2, item 1."""
    path = tmp_path / "o.sqlite3"
    _heldout_store(path)
    run = H.harvest_store(path, tmp_path / "out", _library(),
                          exclude=H.Exclusions.of(tasks=["t2"]),
                          heldout_texts=["LEND  middlemarch for 4 weeks", "find ivanhoe", "7"])
    titles = set(_values(run, "Catalog/find_book", "title"))
    assert titles == {"Walden"}                                    # k1 by its text, k2 by its task, k3 by a part's text
    assert run.report["heldout"]["excluded"]["turns"] == {"request_text": 2, "task": 1}
    assert run.report["heldout"]["excluded"]["calls"] == {"request_text": 4, "task": 2}
    assert run.statistics["excluded_by_rule"] == {"request_text": 4, "task": 2} and run.statistics["excluded_calls"] == 6
    assert run.report["heldout"]["matched"] == {"tasks": 1, "traces": 0, "span_ids": 0, "texts": 2}
    # the number 7 is written in a held-out text: the recorded value 7 is dropped from the pool
    assert 7 not in _values(run, "Catalog/lend", "weeks") and run.report["heldout"]["values_written_in_heldout_texts"] == 1
    assert run.statistics["commands"]["Catalog/lend"]["calls"] == 1
    assert not run.warnings or all("held-out" not in w for w in run.warnings)


def test_held_out_inputs_that_match_nothing_give_a_warning_the_driver_must_show(tmp_path):
    path = tmp_path / "o.sqlite3"
    _heldout_store(path)
    run = H.harvest_store(path, tmp_path / "out", _library(),
                          exclude=H.Exclusions.of(tasks=["nope"], turn_keys=["absent"]),
                          heldout_texts=["a text nobody wrote"])
    held = [w for w in run.warnings if w.startswith("held-out")]
    assert len(held) == 3 and all("none matched" in w for w in held)
    assert run.report["warnings"] == run.warnings
    assert run.report["heldout"]["given"] == {"tasks": 1, "traces": 1, "span_ids": 0, "texts": 1}
    window = H.harvest_store(path, tmp_path / "w", _library(), exclude=H.Exclusions(since=T0 - datetime.timedelta(days=9)))
    assert any("time window" in w for w in window.warnings)


def test_a_held_out_span_id_and_trace_are_excluded(tmp_path):
    path = tmp_path / "o.sqlite3"
    _heldout_store(path)
    con = sqlite3.connect(path)
    span = con.execute("select span_id from spans where trace_id='k4' order by span_id").fetchone()[0]
    con.close()
    run = H.harvest_store(path, tmp_path / "out", _library(), exclude=H.Exclusions.of(span_ids=[span], traces=["k1"]))
    assert "Walden" not in _values(run, "Catalog/find_book", "title")
    assert run.report["heldout"]["excluded"]["calls"] == {"span": 1, "trace": 2}
    assert run.report["heldout"]["matched"]["span_ids"] == 1 and run.report["heldout"]["matched"]["traces"] == 1


# --- a slot conditioned on two choices ----------------------------------------------------------------------

class _PlaceIn(BaseModel):
    item: str = Field(description="what to place")
    room: Literal["hall", "annex"] = Field(description="which room")
    size: Literal["small", "large"] = Field(description="its size")


class _Place:
    Input, Output = _PlaceIn, None


class _FindRoomIn(BaseModel):
    query: str


class _FindSizeIn(BaseModel):
    query: str


def test_a_slot_conditioned_on_two_choices_keeps_both_and_reports_the_one_given_to_the_pool(tmp_path):
    """Round 2, item 6: the second choice's conditional lists are kept, not dropped."""
    path = tmp_path / "o.sqlite3"
    s = Seeder(path)
    n = 0
    for room, source in (("hall", "Rooms/find_hall"), ("annex", "Rooms/find_annex")):
        for i in range(3):
            n += 1
            s.turn(f"r{n}", [E(source, {"query": f"{room} item {i}"}),
                             E("Rooms/place", {"item": f"{room} item {i}", "room": room, "size": "small"})], task=f"t{n}")
    for size, source in (("small", "Sizes/find_small"), ("large", "Sizes/find_large")):
        for i in range(3):
            n += 1
            s.turn(f"s{n}", [E(source, {"query": f"{size} thing {i}"}),
                             E("Rooms/place", {"item": f"{size} thing {i}", "room": "hall", "size": size})], task=f"t{n}")
    s.done()
    callees = {"Rooms/place": {"Rooms/find_hall", "Rooms/find_annex", "Sizes/find_small", "Sizes/find_large"}}
    fields = {"Rooms/place": F.read_fields(_PlaceIn), **{c: F.read_fields(_FindRoomIn) for c in callees["Rooms/place"]}}
    decl = H.Declarations.of(fields, {"Rooms/place"}, callees=callees)
    rules = dataclasses.replace(RULES, min_share=0.5, split_max_leak=0.0)
    run = H.harvest_store(path, tmp_path / "out", decl, link_rules=rules)
    conds = {(l.source, l.condition) for l in run.links.links if l.condition}
    assert ("argument:Rooms/find_annex.query", ("room", ("annex",))) in conds
    assert any(c[1][0] == "size" for c in conds)
    every = run.harvest.conditional_all_for("Rooms/place")["item"]
    assert [on for on, _ in every] == ["room", "size"]
    chosen = run.harvest.conditional_for("Rooms/place")["item"]
    assert chosen[0] in ("room", "size") and run.report["conditional"]["slots_on_several_choices"] == 1
    assert run.report["conditional"]["choices"] == {"Rooms/place.item": ["room", "size"]}
    loaded = H.Harvest.from_json((tmp_path / "out" / H.HARVESTED_FILE).read_text())
    assert loaded.conditional_all_for("Rooms/place") == run.harvest.conditional_all_for("Rooms/place")
    v2 = json.dumps({"version": 2, "arguments": {}, "conditional": {"C/x": {"a": {"on": "k", "values": {
        "v": [{"value": "w", "count": 1, "tasks": 1, "last_seen": ""}]}}}}})
    assert H.Harvest.from_json(v2).conditional_for("C/x") == {"a": ("k", {"v": ["w"]})}


# --- the helpers the recorded statistics use (measures.py, cut to them in round 4) -------------------------------

def test_the_recorded_statistics_helpers_are_the_callers_buckets_and_bounds():
    buckets = M.word_buckets((1, 2, 4, 8, 16))
    assert [b[0] for b in buckets] == ["1", "2", "3-4", "5-8", "9-16", "17+"]
    assert M.min_reference_for(buckets, 0.25) == 24
    assert [M.bucket_label(n, buckets) for n in (0, 1, 3, 16, 400)] == ["1", "1", "3-4", "9-16", "17+"]
    assert M.distribution([]) == {"n": 0, "mean": None, "median": None, "p10": None, "p90": None, "max": None}
    assert M.distribution([3, 1, 2, 10]) == {"n": 4, "mean": 4.0, "median": 2.5, "p10": 1, "p90": 10, "max": 10}
    for gone in ("report", "value_shape_measure", "realism", "pipeline_yield", "WORD_BUCKETS"):
        assert not hasattr(M, gone), gone
