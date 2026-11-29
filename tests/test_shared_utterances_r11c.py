"""The harvest reads the framework's renamed command span (bd fix-0iuo.27; span contract 63).

Stores are written by the framework's own sink under the NEW names (``tracing.SPAN_COMMAND``) and, for the proof of the
explicit report, under an older name. The older name is built from the framework's constant plus a suffix, never copied.
A store written before the rename is not read: the harvest says so in its report and goes on without recordings.
"""
from __future__ import annotations

import fastworkflow
from fastworkflow.observability import tracing          # moved by the framework (fix-bl97, e1d1657)
from fastworkflow.observability import store as obs
from fastworkflow.train.shared_utterances import harvest as H

from tests.test_shared_utterances_generic_store import Seeder, _library, values_of, _ns, T0  # noqa: F401

OLD_COMMAND_SPAN = tracing.SPAN_COMMAND + ".execute"      # the name before contract 63: not a framework constant any more


def _old_store(path, n=3):
    """Turns whose spans carry an older contract's names only (the turn span keeps its name)."""
    sink = obs.SQLiteTraceSink(str(path))
    for i in range(n):
        key = f"old{i}"
        sink.emit_span(tracing.Span(span_id=f"o{i}a", trace_id=key, name=tracing.SPAN_TURN, kind=tracing.KIND_TOOL,
                                    start_ns=_ns(i), end_ns=_ns(i) + 2, status=tracing.STATUS_OK,
                                    attributes={"turn_key": key}))
        sink.emit_span(tracing.Span(span_id=f"o{i}b", trace_id=key, name=OLD_COMMAND_SPAN, kind=tracing.KIND_TOOL,
                                    command_name="Catalog/find_book", start_ns=_ns(i), end_ns=_ns(i) + 1,
                                    status=tracing.STATUS_OK,
                                    attributes={"parameters": {"title": "x"}, "success": True}))
        sink.emit_turn_record(fastworkflow.TurnResult(
            turn_output=fastworkflow.TurnOutput(turn_key=key, status=fastworkflow.TurnStatus.COMPLETED, answer="ok",
                                                command_outputs=[]),
            channel_id="c", conversation_id=1, user_message="a request", refined_user_message=None,
            started_at=T0.isoformat(), task_id=None))
    assert sink.flush()
    sink.close()


def test_the_contract_names_the_current_command_span_and_no_older_one():
    contract = H.store_contract()
    assert contract["span"] == tracing.SPAN_COMMAND and contract["span"] in tracing.SPAN_CONTRACTS
    assert OLD_COMMAND_SPAN not in tracing.SPAN_CONTRACTS and not hasattr(tracing, "SPAN_COMMAND_EXECUTE")
    assert {"parameters", "success"} <= set(tracing.SPAN_CONTRACTS[tracing.SPAN_COMMAND].attributes)
    assert tracing.SPAN_COMMAND in contract["_current_names"]


def test_a_store_under_the_new_names_is_read_with_no_contract_warning(tmp_path):
    path = tmp_path / "observability.sqlite3"
    s = Seeder(path)
    s.call("t1", "Catalog/find_book", {"title": "x"})
    s.call("t2", "Catalog/find_book", {"title": "y"})
    s.orphan_span("lost", "Catalog/find_book", {"title": "z"})
    s.done()
    run = H.harvest_store(path, tmp_path / "out", _library())
    assert run.report["reads"]["spans_read"] == 2 and run.report["spans_without_turn"] == 1
    assert run.report["span_contract"]["recordings"] == "current_or_none"
    assert run.report["span_contract"]["name"] == tracing.SPAN_COMMAND and run.report["span_contract"]["reason"] is None
    assert not any("older span contract" in w for w in run.warnings)
    assert sorted(values_of(run, "Catalog/find_book", "title")) == ["x", "y"]


def test_a_store_under_older_names_is_reported_explicitly_and_read_without_recordings(tmp_path):
    path = tmp_path / "observability.sqlite3"
    _old_store(path)
    run = H.harvest_store(path, tmp_path / "out", _library(), allow_empty=True)
    info = run.report["span_contract"]
    assert info["recordings"] == "older_contract" and "older span contract; re-record" in info["reason"]
    assert run.report["read"]["recordings_under_older_span_contract"] == 3
    assert run.report["reads"].get("spans_read", 0) == 0
    assert any("older span contract; re-record" in w for w in run.warnings)
    assert values_of(run, "Catalog/find_book", "title") == []


def test_a_new_store_whose_turns_ran_no_command_is_not_called_old(tmp_path):
    path = tmp_path / "observability.sqlite3"
    sink = obs.SQLiteTraceSink(str(path))
    sink.emit_span(tracing.Span(span_id="s1", trace_id="k1", name=tracing.SPAN_RESOLVE, kind=tracing.KIND_TOOL,
                                start_ns=_ns(0), end_ns=_ns(0) + 1, status=tracing.STATUS_OK, attributes={}))
    sink.emit_turn_record(fastworkflow.TurnResult(
        turn_output=fastworkflow.TurnOutput(turn_key="k1", status=fastworkflow.TurnStatus.COMPLETED, answer="ok",
                                            command_outputs=[]),
        channel_id="c", conversation_id=1, user_message="a request", refined_user_message=None,
        started_at=T0.isoformat(), task_id=None))
    assert sink.flush()
    sink.close()
    run = H.harvest_store(path, tmp_path / "out", _library(), allow_empty=True)
    assert run.report["span_contract"]["recordings"] == "current_or_none"
    assert not any("older span contract" in w for w in run.warnings)
