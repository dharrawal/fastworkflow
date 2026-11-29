"""The ``harvested`` tier of the value pool: values recorded from use (bd fix-0iuo.8, values part;
fix-0iuo.14; made generic in fix-0iuo.23).

**What a harvest takes.** A store path (the workflow's observability store, ``observability.sqlite3``,
whose default location is the framework's own ``state_paths.observability_db(workflow)``:
``default_store_path``) and a workflow (``Declarations``: what the workflow's own definitions say,
read from the framework by ``workflow_declarations(folder)`` or built from loaded ``Signature``
classes by ``declarations_from_signatures``). Optionally: the workflow's confirmations file
(``Confirmations``: link confirmations and rejections, link options, id fields and pairs a person
confirmed; ``<workflow>/harvest_confirmations.json``), the held-out records (``Exclusions``: ids and a
time window) and the held-out request texts. Nothing else: no field-name pattern, no application
wording, no command list.

**How the store is read.** Through the framework's own read-only store
(``observability.store.ReadOnlyObservabilityStore``: it refuses a store of another schema version), its
turn readers (``list_turns`` to enumerate turn keys, ``get_turn`` for one turn's row) and the framework's
turn-record model (``fastworkflow.TurnResult``: the record's ``command_outputs`` are read as the
framework's ``CommandOutput`` objects). The framework has no reader for the ``fw.command`` spans
of a turn alone (``get_spans`` returns every span of the turn with its whole attribute JSON), so that one
query lives in ONE adapter, ``StoreReader.command_spans``, which checks the columns it reads first and
raises ``StoreSchemaError`` naming what it found (a proposed framework addition: a span reader filtered by
span name). The span name, its attribute contract, the call-id attribute, the ok status and the terminal
turn statuses are the framework's own names (``store_contract``).

* **Arguments.** One ``fw.command`` span per dispatched command of a turn has ``command_name``
  (qualified ``Context/command``), ``status`` and the attributes ``parameters`` (the *validated*
  ``Signature.Input``) and ``success``. A call counts when its span status is the framework's ok status,
  ``success`` is true and ``parameters`` is an object. A successful call keeps its arguments: whether a
  call "found nothing" is not recorded by the framework, so it is not inferred.
* **Outputs.** Each successful ``CommandOutput`` of the turn record with a structured
  ``command_response.output``. Entries the framework marks as its own (``framework``) and ask-user
  exchanges (``is_ask_user``) are never read, and are counted.
* A value that is not given (``NotGiven``: the framework's own predicate, ``parameters.check.is_given``,
  and its not-given values) is never kept; a value equal to the field's default is dropped later.

**Planning commands** are the ones the framework says are planning commands
(``Declarations.planning_commands``). A planning run is read from a turn record: the framework stamps
``CommandOutput.sub_task`` only on turns of two or more parts, so the entries of a turn are grouped by
``sub_task`` (None: the whole unsplit turn is one group), and within a group each planning command's own
entry closes its run: its steps are the entries before it, back to the previous planning entry it does not call,
whose commands the framework says it calls (``callees``, nested planning commands included; an entry it does not call
is counted, ``planning_entries_before_not_called``); with the callees unknown, every entry back to the previous
planning entry (counted as ``planning_runs_without_callees``).

**Ids and labels** (entity grouping, the same-kind rule): an Output field holds record ids when the
workflow declares it as the source of an argument (``from_command_output``, as the framework's resolver
qualifies it: ``available_from``) or the confirmations file names it; a label sits beside an id when both
are columns of one declared Output table (``ui.table``) or the confirmations file pairs them. Text ids and
integer ids are both ids. Fields whose values a later step of a turn used verbatim are only reported
(``proposed_id_fields``) for a person to confirm.

**Links** (``value_links``): applied only with framework evidence (a ``from_command_output``
declaration, or a pass-through to a command the planning command's steps call, under the caller's
``LinkRules``) or a confirmation; every other link is proposed. **Recorded statistics**
(``recorded_statistics``): per-field stated rate, per-choice weights and value-shape distributions, from
the same non-held-out records; each is OFF unless the caller's ``StatisticsRules`` turn it on.

**Held-out data.** Harvested values and statistics feed synthetic TRAINING rows, so held-out records are
never read into the result: by id (``Exclusions``: tasks, traces, span ids, turn keys, a time window) and
by request text (a turn whose request, refined request or one of its recorded parts, normalised with
``request_key``, equals a held-out text is excluded whole). A value (text or number) written as whole
words in a held-out text is also dropped. Each rule's count is reported; held-out ids or texts that match
no record give a ``warnings`` entry the driver must surface.

**Privacy.** Objects that hold recorded values (``Harvest``, ``HarvestState``, ``Seen``, ``value_dedup`` values):
``Harvest``, ``HarvestState``, ``Seen``, and ``value_dedup``'s ``Value`` and ``Observation``. Everything
else a harvest returns (``HarvestRun.report``, ``.statistics``, ``.links``, ``.warnings``) holds counts,
declared names and declared choice values only, as values and as keys. Files are written inside the
caller-given directory only (``PrivacyError`` otherwise), the directory gets a marker file
(``PRIVATE_MARKER_FILE``), and the report says whether git ignores it; ``require_ignored`` turns "not
ignored" into an error. No function here logs or prints a value.

**Automatic, incremental, deduplicated.** ``harvest_store`` checks the store, tallies only the terminal
turns not tallied before (their opaque ids are kept in ``harvest_state.json``), derives the links and
rebuilds the harvested file from ALL tallies with ``value_dedup``, so harvesting in two halves gives the
same files as harvesting once. A turn not yet terminal is tallied into the files of this harvest but not
into the saved state; it is read again until it ends.

**Per-link options** (``Confirmations.link_options``), keyed by a link id or by a target ``"Cmd.arg"``:
``{"values": "all" | "matched", "exclude": {"fields": ["Cmd.field", ...], "marker": {"field": name,
"values": [...]}, "unused_rows": True}}``. ``values`` concerns a ``contained`` link: every value the Output
field returned (default) or only those a recorded fragment matched. ``exclude.fields`` drops those Output
sources; ``exclude.marker`` drops rows whose marker field (a confirmed ``marker_fields`` entry that is a
column of the same declared table) holds one of the values; ``exclude.unused_rows`` drops rows whose id
no later step used.
"""
from __future__ import annotations

import copy
import dataclasses
import datetime
import hashlib
import importlib
import inspect
import json
import math
import re
import sqlite3
import statistics
import subprocess
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping, Optional

from . import value_dedup as VD
from . import value_links as VL

HARVEST_VERSION = 3


class FrameworkSupportError(RuntimeError):
    """The running fastworkflow lacks a definition the harvest reads (named in the message)."""


class StoreSchemaError(RuntimeError):
    """The store is not one this framework's store module reads, or lacks what the harvest reads; the
    message says what was found."""


class EmptyHarvestError(RuntimeError):
    """A first read found no turn record: almost always a wrong store."""


class PrivacyError(RuntimeError):
    """A harvested file would be written outside the caller-given directory, or the directory is not
    ignored by git while the caller required it."""


def _framework(module: str, *names: str) -> tuple:
    """``module.name`` for each of *names* from the running framework, or ``FrameworkSupportError`` naming what lacks."""
    try:
        mod = importlib.import_module(module)
    except ImportError as exc:
        raise FrameworkSupportError(f"the harvest needs {module}, which this fastworkflow lacks ({exc})") from exc
    missing = [n for n in names if not hasattr(mod, n)]
    if missing:
        raise FrameworkSupportError(f"the harvest needs {module}.{', '.join(missing)}, which this fastworkflow lacks")
    return tuple(getattr(mod, n) for n in names)


# --- what "not given" is: the framework's own predicate ----------------------------------------------

@dataclasses.dataclass(frozen=True)
class NotGiven:
    """What "not given" is in a recorded call, as the framework says it (``from_framework``):

    * ``field_given(field_info, value)``: the framework's own predicate (``parameters.check.is_given``): False for
      its not-given values, its ``<UNKNOWN>`` marker, its not-given texts and numbers, and the field's default.
    * ``texts`` / ``integers`` / ``floats``: what the framework holds for a required field of that type when nothing
      gives it (``signatures.not_given_value`` of one probe field per type), for the report.
    * a value whose field is not known is judged with a probe field of the value's own type (no default).

    A caller may build one by hand (a test of a recording made with other markers): then only its ``texts``,
    ``integers``, ``floats`` and ``unknown_marker`` are markers. ``sources`` names what each came from."""
    texts: tuple = ()
    integers: tuple = ()
    floats: tuple = ()
    unknown_marker: Optional[Callable[[Any], bool]] = dataclasses.field(default=None, compare=False)
    field_given: Optional[Callable[[Any, Any], bool]] = dataclasses.field(default=None, compare=False)
    probe: Optional[Callable[[Any], Any]] = dataclasses.field(default=None, compare=False)
    sources: tuple = ()

    @staticmethod
    def from_framework() -> "NotGiven":
        """From ``fastworkflow.parameters.check.is_given`` and ``fastworkflow.parameters.signatures.not_given_value`` /
        ``is_unknown_marker``; ``FrameworkSupportError`` on a framework without them (nothing falls back)."""
        (is_given_fn,) = _framework("fastworkflow.parameters.check", "is_given")
        not_given_value, unknown = _framework("fastworkflow.parameters.signatures", "not_given_value", "is_unknown_marker")
        from pydantic.fields import FieldInfo   # noqa: PLC0415

        cache: dict = {}

        def probe(annotation: Any) -> Any:
            key = repr(annotation)
            if key not in cache:
                cache[key] = FieldInfo.from_annotation(annotation)
            return cache[key]

        found = {t: not_given_value(probe(t)) for t in (str, int, float)}
        return NotGiven((found[str],), (found[int],), (found[float],), unknown, is_given_fn, probe,
                        ("fastworkflow.parameters.check.is_given", "fastworkflow.parameters.signatures.not_given_value",
                         "fastworkflow.parameters.signatures.is_unknown_marker"))

    def given(self, value: Any) -> bool:
        return is_given(value, self)

    def stated(self, field: Any, value: Any) -> bool:
        """Whether *value* of *field* (a ``fields.FieldSpec``) is stated: given and not the field's default. The
        framework's own predicate on the field's ``FieldInfo``; a hand-built ``NotGiven`` or a field without its
        ``FieldInfo`` compares with the field's default as JSON."""
        info = getattr(field, "info", None)
        if self.field_given is not None and info is not None:
            return bool(self.field_given(info, value))
        values = value if isinstance(value, list) else [value]
        if not any(isinstance(v, bool) or self.given(v) for v in values):
            return False
        return not (getattr(field, "has_default", False) and json.dumps(value, sort_keys=True, default=str)
                    == json.dumps(field.default, sort_keys=True, default=str))

    def describe(self) -> dict:
        return {"texts": list(self.texts), "integers": list(self.integers), "floats": [repr(f) for f in self.floats],
                "unknown_marker": self.unknown_marker is not None, "framework_predicate": self.field_given is not None,
                "sources": list(self.sources)}

    def digest_part(self) -> list:
        return [list(self.texts), list(self.integers), [repr(f) for f in self.floats], self.unknown_marker is not None,
                self.field_given is not None]


_FRAMEWORK_NOT_GIVEN: list = []


def _framework_not_given() -> NotGiven:
    if not _FRAMEWORK_NOT_GIVEN:
        _FRAMEWORK_NOT_GIVEN.append(NotGiven.from_framework())
    return _FRAMEWORK_NOT_GIVEN[0]


def is_given(value: Any, not_given: Optional[NotGiven] = None) -> bool:
    """Whether *value* is one a call stated as a pool value: a text, an integer or a float that is not "not given"
    (*not_given*, default ``NotGiven.from_framework()``: the framework's predicate with a probe field of the value's
    own type). NaN and the infinities are never values. Lists, mappings, booleans and None are not pool values."""
    ng = not_given if not_given is not None else _framework_not_given()
    if isinstance(value, bool) or value is None or not isinstance(value, (str, int, float)):
        return False
    if isinstance(value, float) and not math.isfinite(value):
        return False
    if ng.field_given is not None and ng.probe is not None:
        return bool(ng.field_given(ng.probe(type(value)), value))
    if isinstance(value, str):
        text = value.strip()
        if not text or text in ng.texts:
            return False
        return not (ng.unknown_marker is not None and ng.unknown_marker(text))
    if isinstance(value, int):
        return value not in ng.integers
    return value not in ng.floats


def _ns(moment: datetime.datetime) -> int:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=datetime.timezone.utc)
    return int(moment.timestamp() * 1_000_000_000)


@dataclasses.dataclass(frozen=True)
class Exclusions:
    """Records a harvest must not read (the held-out ids). Every field is optional and they combine with OR."""
    tasks: frozenset[str] = frozenset()
    traces: frozenset[str] = frozenset()       # a trace id is the turn key of its turn
    span_ids: frozenset[str] = frozenset()
    turn_keys: frozenset[str] = frozenset()
    since: Optional[datetime.datetime] = None  # records started before this are excluded
    until: Optional[datetime.datetime] = None  # records started at or after this are excluded

    @staticmethod
    def of(*, tasks: Iterable[str] = (), traces: Iterable[str] = (), span_ids: Iterable[str] = (),
           turn_keys: Iterable[str] = (), since: Optional[datetime.datetime] = None,
           until: Optional[datetime.datetime] = None) -> "Exclusions":
        """The exclusions as given: a task id is a task id whatever it is written like (bd fix-0iuo.24 M16: no prefix is
        read as another kind of id; a case known only by its turn goes in *traces* or *turn_keys*)."""
        return Exclusions(frozenset(map(str, tasks)), frozenset(map(str, traces)), frozenset(map(str, span_ids)),
                          frozenset(map(str, turn_keys)), since, until)

    def reason(self, *, task_id: Optional[str], trace_id: Optional[str], span_id: Optional[str],
               started_ns: Optional[int]) -> Optional[str]:
        """Why a record is excluded (``task``, ``trace``, ``span``, ``window``), or None."""
        if task_id is not None and task_id in self.tasks:
            return "task"
        if trace_id is not None and (trace_id in self.traces or trace_id in self.turn_keys):
            return "trace"
        if span_id is not None and span_id in self.span_ids:
            return "span"
        if started_ns is not None and (
                (self.since is not None and started_ns < _ns(self.since))
                or (self.until is not None and started_ns >= _ns(self.until))):
            return "window"
        return None

    @property
    def given(self) -> bool:
        return bool(self.tasks or self.traces or self.span_ids or self.turn_keys or self.since or self.until)

    def counts(self) -> dict:
        return {"tasks": len(self.tasks), "traces": len(self.traces), "span_ids": len(self.span_ids),
                "turn_keys": len(self.turn_keys), "window": [self.since.isoformat() if self.since else None,
                                                             self.until.isoformat() if self.until else None]}


@dataclasses.dataclass(frozen=True)
class Seen:
    """One distinct value, how many successful calls gave it, in how many tasks, and when last.
    ``tasks`` is the number of distinct tasks (else turns) over every variant; ``variants`` the other surface forms
    of the same thing; ``sources`` where it was recorded. Holds a recorded value: private."""
    value: Any
    count: int
    tasks: int
    last_seen: str   # UTC, ISO 8601
    variants: tuple = ()
    sources: tuple = ()


@dataclasses.dataclass
class Harvest:
    """``arguments``: ``{"Context/command": {argument: [Seen, ...]}}`` (every source of a slot, deduplicated);
    ``conditional``: ``{"Context/command": {argument: [{"on": choice, "values": {choice value: [Seen, ...]}}, ...]}}``,
    one entry per choice argument the recordings condition the slot on. Holds recorded values: private."""
    arguments: dict[str, dict[str, list[Seen]]] = dataclasses.field(default_factory=dict)
    stats: dict[str, Any] = dataclasses.field(default_factory=dict)
    #: ``{"command.argument" or "output:command.field": n}``: values found only in excluded records.
    only_in_excluded: dict[str, int] = dataclasses.field(default_factory=dict)
    conditional: dict[str, dict[str, list]] = dataclasses.field(default_factory=dict)
    version: int = HARVEST_VERSION

    def values_for(self, command: str) -> dict[str, list[Any]]:
        """``{argument name: values}`` of one command, in the order kept: the shape
        ``value_pool.build_pool(harvested=...)`` takes."""
        return {name: [s.value for s in seen] for name, seen in self.arguments.get(command, {}).items()}

    def conditional_all_for(self, command: str) -> dict[str, list[tuple[str, dict[str, list[Any]]]]]:
        """``{argument: [(choice, {choice value: values}), ...]}`` of one command: every choice the recordings
        condition each slot on, in choice-name order."""
        return {a: [(e["on"], {k: [s.value for s in v] for k, v in e["values"].items()}) for e in entries]
                for a, entries in self.conditional.get(command, {}).items()}

    def conditional_for(self, command: str) -> dict[str, tuple[str, dict[str, list[Any]]]]:
        """``{argument: (choice, {choice value: values})}`` of one command: for a slot conditioned on several choices,
        the one whose lists hold the most values (ties: the first choice name); the others stay in
        ``conditional_all_for`` and the harvest report counts them (``conditional``)."""
        out = {}
        for arg, entries in self.conditional_all_for(command).items():
            out[arg] = min(entries, key=lambda e: (-sum(len(v) for v in e[1].values()), e[0]))
        return out

    def to_json(self) -> str:
        pack = lambda seen: [dataclasses.asdict(s) for s in seen]   # noqa: E731
        body = {"version": self.version, "stats": self.stats, "only_in_excluded": self.only_in_excluded,
                "arguments": {c: {a: pack(v) for a, v in sorted(args.items())}
                              for c, args in sorted(self.arguments.items())},
                "conditional": {c: {a: [{"on": e["on"], "values": {k: pack(v) for k, v in sorted(e["values"].items())}}
                                        for e in entries] for a, entries in sorted(args.items())}
                                for c, args in sorted(self.conditional.items())}}
        return json.dumps(body, indent=1, sort_keys=True, ensure_ascii=False)

    @staticmethod
    def from_json(text: str) -> "Harvest":
        """A harvested file of version 2 (one choice per slot) or 3."""
        raw = json.loads(text)
        version = raw.get("version", 1)
        if version not in (2, HARVEST_VERSION):
            raise ValueError(f"harvested file version {version}; this code reads versions 2 and {HARVEST_VERSION}")
        unpack = lambda rows: [_unpack(r) for r in rows]   # noqa: E731
        conditional = {}
        for c, args in (raw.get("conditional") or {}).items():
            for a, entries in args.items():
                entries = [entries] if isinstance(entries, Mapping) else entries
                conditional.setdefault(c, {})[a] = [{"on": e["on"], "values": {k: unpack(v) for k, v in e["values"].items()}}
                                                    for e in entries]
        return Harvest({c: {a: unpack(v) for a, v in args.items()} for c, args in raw["arguments"].items()},
                       raw.get("stats", {}), raw.get("only_in_excluded", {}), conditional, HARVEST_VERSION)


def _unpack(row: Mapping[str, Any]) -> Seen:
    return Seen(row["value"], row["count"], row["tasks"], row["last_seen"],
                tuple(row.get("variants", ())), tuple(row.get("sources", ())))


# --- held-out texts ------------------------------------------------------------------------------

def request_key(text: Any) -> Optional[str]:
    """The form a whole request is compared in: Unicode NFKC, case folded, whitespace runs (any Unicode space) one
    space, ends stripped; None for no text."""
    if not isinstance(text, str):
        return None
    key = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return key or None


def _texts_index(texts: Iterable[str]) -> list[str]:
    return [k for k in (request_key(t) for t in texts) if k]


def _value_forms(value: Any) -> list[str]:
    """The texts a value is written as when matched in a held-out text: a text value as its NFKC case-folded words;
    an int as its decimal digits; a float as its shortest repr, and as an integer when it is one."""
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, int):
        return [str(value)]
    if isinstance(value, float):
        if not math.isfinite(value):
            return []
        return [repr(value)] + ([str(int(value))] if value.is_integer() else [])
    key = request_key(str(value))
    return [key] if key else []


def _written_in(value: Any, index: list[str], min_len: int, conventions: Any = None) -> bool:
    """Whether a held-out text of *index* writes *value* (whole words; a number not continued by a decimal mark of
    *conventions*, ``Conventions.decimal_marks``, and digits)."""
    if not index:
        return False
    from .conventions import ENGLISH   # noqa: PLC0415
    marks = re.escape((conventions or ENGLISH).decimal_marks())
    for form in _value_forms(value):
        if len(form) < min_len:
            continue
        body = r"\s+".join(re.escape(w) for w in form.split())
        numeric = isinstance(value, (int, float)) and not isinstance(value, bool)
        after = rf"(?!\w|[{marks}]\d)" if marks else r"(?!\w)"
        before = rf"(?<![\w{marks}])" if marks else r"(?<!\w)"
        left, right = (before, after) if numeric else (r"(?<!\w)", r"(?!\w)")
        pattern = re.compile(left + body + right)
        if any(pattern.search(t) for t in index):
            return True
    return False


# --- the framework's store contract and the one store adapter ------------------------------------------

#: The ``fw.command`` attributes the harvest reads; the framework's span contract must promise them.
SPAN_ATTRIBUTES_READ = ("parameters", "success")
STATE_VERSION = 4
HARVESTED_FILE, STATE_FILE, LINKS_FILE, REPORT_FILE, LINKS_MD_FILE, STATISTICS_FILE = (
    "harvested.json", "harvest_state.json", "harvest_links.json", "harvest_report.json", "links.md",
    "recorded_statistics.json")
#: The marker file every harvest output directory gets: it says the directory holds recorded values.
PRIVATE_MARKER_FILE = ".recorded_values_private"
_MARKER_TEXT = ("This directory holds values recorded from real use of a workflow (personal data). Keep it out of "
                "version control and never send its files to a model.\n")


def store_contract() -> dict:
    """What the running framework says about its store and spans: the schema version its store module reads, the
    terminal turn statuses, the ``fw.command`` span name, contract version and call-id attribute, the ok
    status and the turn record's parts artifact. ``FrameworkSupportError`` when the framework lacks one of them, or no
    longer promises an attribute the harvest reads."""
    version, terminal, reader, _incompatible, redacted = _framework(
        "fastworkflow.observability.store", "SCHEMA_VERSION", "TERMINAL_TURN_STATUSES", "ReadOnlyObservabilityStore",
        "IncompatibleObservabilityDB", "REDACTED")
    spans_for_turns = getattr(reader, "spans_for_turns", None)
    if spans_for_turns is None or "name" not in inspect.signature(spans_for_turns).parameters:
        raise FrameworkSupportError("the harvest needs fastworkflow.observability.store.ReadOnlyObservabilityStore"
                                    ".spans_for_turns(turn_keys, name=...), which this fastworkflow lacks")
    count_orphans = getattr(reader, "count_spans_without_turn", None)
    if count_orphans is None or "name" not in inspect.signature(count_orphans).parameters:
        raise FrameworkSupportError("the harvest needs fastworkflow.observability.store.ReadOnlyObservabilityStore"
                                    ".count_spans_without_turn(name=...), which this fastworkflow lacks")
    span, contracts, call_id, ok = _framework("fastworkflow.observability.tracing", "SPAN_COMMAND", "SPAN_CONTRACTS",
                                              "ATTR_COMMAND_CALL_ID", "STATUS_OK")
    stages, work = _framework("fastworkflow.observability.tracing", "STAGE_SPAN_NAMES", "WORK_SPAN_NAMES")
    (parts,) = _framework("fastworkflow.engine.workflow_execution_context", "TURN_PARTS_ARTIFACT")
    contract = contracts.get(span)
    if contract is None:
        raise FrameworkSupportError(f"the framework's SPAN_CONTRACTS has no entry for {span}")
    lost = [a for a in SPAN_ATTRIBUTES_READ if a not in set(contract.attributes)]
    if lost:
        raise FrameworkSupportError(f"the framework's {span} contract (v{contract.version}) no longer promises {lost}")
    return {"schema_version": version, "terminal_turn_statuses": sorted(terminal), "span": span,
            "span_contract_version": contract.version, "call_id_attribute": call_id, "ok_status": ok,
            "parts_artifact": parts, "_current_names": frozenset(stages) | frozenset(work) | {span},
            "redaction_marker_known": isinstance(redacted, str) and bool(redacted),
            "_redacted": redacted}


class StoreReader:
    """The ONE place the harvest reads the store. Turns through the framework's read-only store (``list_turns``,
    ``get_turn``), the ``fw.command`` spans of given turns through its ``spans_for_turns(keys, name=)``, and the
    count of such spans with no turn row through its ``count_spans_without_turn(name=)``. Every row shape the harvest
    relies on is checked; a mismatch raises ``StoreSchemaError`` naming what was found."""
    #: The keys of a span row the harvest reads (a row is kept with these keys only).
    SPAN_COLUMNS = ("trace_id", "span_id", "name", "command_name", "start_ns", "status", "attributes")
    #: The keys of a ``get_turn`` row the harvest reads.
    TURN_KEYS = ("turn_key", "status", "started_at", "record_json", "user_message", "refined_user_message", "task_id")
    PAGE = 500

    def __init__(self, path: str | Path) -> None:
        p = Path(path)
        if not p.is_file():
            raise StoreSchemaError(f"no observability store at {p}")
        self.contract = store_contract()
        reader, incompatible = _framework("fastworkflow.observability.store", "ReadOnlyObservabilityStore",
                                          "IncompatibleObservabilityDB")
        try:
            self.store = reader(str(p))
        except incompatible as exc:
            raise StoreSchemaError(f"{p}: the framework's store module reads schema "
                                   f"v{self.contract['schema_version']} ({exc})") from exc
        except sqlite3.Error as exc:
            raise StoreSchemaError(f"{p}: the framework's read-only store cannot open it ({type(exc).__name__}: {exc})"
                                   ) from exc
        self.path = p
        self.schema_version = self.store.schema_version

    def turn_keys(self) -> list[str]:
        """Every turn key in the store, ascending (``list_turns`` keyset pages)."""
        keys, before = [], None
        while True:
            rows = self.store.list_turns(limit=self.PAGE, before_turn_key=before)
            if not rows:
                break
            if "turn_key" not in rows[0]:
                raise StoreSchemaError(f"{self.path}: list_turns rows have no 'turn_key' (have {sorted(rows[0])})")
            keys += [r["turn_key"] for r in rows]
            before = rows[-1]["turn_key"]
            if len(rows) < self.PAGE:
                break
        return sorted(set(keys))

    def turn(self, key: str) -> Optional[dict]:
        """One turn's row (``get_turn``), checked for ``TURN_KEYS``."""
        row = self.store.get_turn(key)
        if row is None:
            return None
        missing = [k for k in self.TURN_KEYS if k not in row]
        if missing:
            raise StoreSchemaError(f"{self.path} (schema v{self.schema_version}): a turn row lacks {missing} "
                                   f"(has {sorted(row)})")
        return row

    def command_spans(self, keys: Iterable[str]) -> dict[str, list[dict]]:
        """``{turn key: [fw.command span row, ...]}`` in start order (the framework's
        ``spans_for_turns(keys, name=)``), each row over ``SPAN_COLUMNS``; a row without one raises ``StoreSchemaError``."""
        out: dict[str, list[dict]] = {}
        for key, rows in self.store.spans_for_turns(keys, name=self.contract["span"]).items():
            kept = []
            for row in rows:
                missing = [c for c in self.SPAN_COLUMNS if c not in row]
                if missing:
                    raise StoreSchemaError(f"{self.path} (schema v{self.schema_version}): a span row lacks {missing} "
                                           f"(has {sorted(row)})")
                kept.append({c: row[c] for c in self.SPAN_COLUMNS})
            out[key] = kept
        return out

    def recordings_contract(self, keys: Iterable[str]) -> str:
        """Which span contract the spans of *keys* were written under, judged by names alone: ``"current"`` when one of
        them has a name the framework's current contract gives its stages and work (``STAGE_SPAN_NAMES``,
        ``WORK_SPAN_NAMES``, ``SPAN_COMMAND``), ``"older"`` when they have spans and none has such a name (written
        before the rename; the framework reads no such store and neither does the harvest), ``"none"`` when they have
        no span at all. No name of an older contract is known here."""
        current, seen = self.contract["_current_names"], False
        for key in keys:
            for row in self.store.get_spans(key):
                seen = True
                if row.get("name") in current:
                    return "current"
        return "older" if seen else "none"

    def spans_without_turn(self) -> int:
        """How many ``fw.command`` spans have no turn row (never read: reported), by the framework's
        ``count_spans_without_turn(name=)``; a store that query cannot read raises ``StoreSchemaError``."""
        try:
            return int(self.store.count_spans_without_turn(name=self.contract["span"]))
        except sqlite3.Error as exc:
            raise StoreSchemaError(f"{self.path} (schema v{self.schema_version}): the framework's "
                                   f"count_spans_without_turn cannot read it ({type(exc).__name__}: {exc})") from exc


def default_store_path(workflow_folder: str | Path) -> Path:
    """The workflow's observability store where the framework keeps it (``state_paths.observability_db``)."""
    (fn,) = _framework("fastworkflow.session.state_paths", "observability_db")
    return Path(fn(str(workflow_folder)))


# --- what the workflow declares -----------------------------------------------------------------------

def _ui_table(info: Any) -> Optional[str]:
    """The ``ui.table`` group of an Output field (``field_options.UiOptions.table``), read by the framework's names."""
    ui_key, options = _framework("fastworkflow.parameters.field_options", "UI", "UiOptions")
    if _TABLE not in getattr(options, "__annotations__", {}):
        raise FrameworkSupportError(f"fastworkflow.parameters.field_options.UiOptions has no {_TABLE!r} option")
    extra = getattr(info, "json_schema_extra", None)
    ui = extra.get(ui_key) if isinstance(extra, dict) else None
    table = ui.get(_TABLE) if isinstance(ui, dict) else None
    return table if isinstance(table, str) and table else None


#: The ``UiOptions`` key that groups Output list fields into one table (checked against the framework's TypedDict).
_TABLE = "table"


def output_tables(output_model: Any) -> tuple:
    """The declared tables of an ``Output`` model: ``((field, ...), ...)``, the fields of each ``ui.table``
    group in field order (the framework's ``field_options.UiOptions.table``: list fields that are the
    columns of one table). A group of one field is no table."""
    groups: dict[str, list[str]] = {}
    for name, info in (getattr(output_model, "model_fields", None) or {}).items():
        table = _ui_table(info)
        if table:
            groups.setdefault(table, []).append(name)
    return tuple(tuple(g) for _, g in sorted(groups.items()) if len(g) >= 2)


@dataclasses.dataclass(frozen=True)
class Confirmations:
    """What a person confirmed about the recordings: the workflow's confirmations file
    (``<workflow>/harvest_confirmations.json``, ``CONFIRMATIONS_FILE``), never constants in code. JSON:

    ``{"version": 1,
      "confirmed_links": [<link>, ...], "rejected_links": [<link>, ...],
      "link_options": [{"target": "Cmd.arg" | "link": <link>, "values": "all" | "matched",
                        "exclude": {"fields": [...], "marker": {"field": f, "values": [...]}, "unused_rows": true}}],
      "id_fields": ["Cmd.field", ...], "pairs": [{"label": "Cmd.field", "id": "Cmd.id_field"}],
      "marker_fields": ["Cmd.field", ...]}``

    where ``<link>`` is the link's id (as ``harvest_links.json`` and ``links.md`` print it) or
    ``{"target": "Cmd.arg", "source": "argument:Cmd.param" | "output:Cmd.field", "condition": null |
    {"on": choice, "values": [...]}}``. Every key is optional. The file holds names and declared choice
    values only, never a recorded value: it can be committed with the workflow."""
    confirmed: tuple = ()
    rejected: tuple = ()
    link_options: Mapping[str, Mapping[str, Any]] = dataclasses.field(default_factory=dict)
    id_fields: frozenset = frozenset()
    pairs: Mapping[str, str] = dataclasses.field(default_factory=dict)
    marker_fields: frozenset = frozenset()
    source: str = "none"

    KEYS = ("version", "confirmed_links", "rejected_links", "link_options", "id_fields", "pairs", "marker_fields")

    @staticmethod
    def from_dict(raw: Mapping[str, Any], source: str = "dict") -> "Confirmations":
        if not isinstance(raw, Mapping):
            raise ValueError(f"{source}: a confirmations file is a JSON object")
        unknown = sorted(set(raw) - set(Confirmations.KEYS))
        if unknown:
            raise ValueError(f"{source}: unknown keys {unknown} (known: {list(Confirmations.KEYS)})")
        if raw.get("version", CONFIRMATIONS_VERSION) != CONFIRMATIONS_VERSION:
            raise ValueError(f"{source}: version {raw.get('version')}, this code reads {CONFIRMATIONS_VERSION}")
        links = lambda key: tuple(sorted({_link_text(x, source) for x in raw.get(key) or ()}))  # noqa: E731
        options: dict[str, dict] = {}
        for entry in raw.get("link_options") or ():
            if not isinstance(entry, Mapping) or ("target" in entry) == ("link" in entry):
                raise ValueError(f"{source}: each link option names exactly one of 'target' or 'link'")
            key = entry["target"] if "target" in entry else _link_text(entry["link"], source)
            options[key] = {k: v for k, v in entry.items() if k not in ("target", "link")}
        check_link_options(options)
        pairs = {}
        for p in raw.get("pairs") or ():
            if not isinstance(p, Mapping) or set(p) != {"label", "id"}:
                raise ValueError(f"{source}: each pair is {{'label': 'Cmd.field', 'id': 'Cmd.id_field'}}")
            pairs[_qualified(p["label"], source)] = _qualified(p["id"], source)
        return Confirmations(links("confirmed_links"), links("rejected_links"), options,
                             frozenset(_qualified(f, source) for f in raw.get("id_fields") or ()), pairs,
                             frozenset(_qualified(f, source) for f in raw.get("marker_fields") or ()), source)

    @staticmethod
    def load(path: str | Path) -> "Confirmations":
        """The confirmations file at *path*; an absent file is no confirmation (``source`` says so)."""
        p = Path(path)
        if not p.is_file():
            return Confirmations(source=f"no file at {p}")
        return Confirmations.from_dict(json.loads(p.read_text(encoding="utf-8")), str(p))

    def to_dict(self) -> dict:
        """The file form (links as ``{"target", "source", "condition"}``)."""
        entry = lambda key: ({"link": _link_dict(key)} if key.startswith("[") else {"target": key})  # noqa: E731
        return {"version": CONFIRMATIONS_VERSION, "confirmed_links": [_link_dict(i) for i in self.confirmed],
                "rejected_links": [_link_dict(i) for i in self.rejected],
                "link_options": [{**entry(k), **v} for k, v in sorted(self.link_options.items())],
                "id_fields": sorted(self.id_fields),
                "pairs": [{"label": k, "id": v} for k, v in sorted(self.pairs.items())],
                "marker_fields": sorted(self.marker_fields)}

    def digest_part(self) -> list:
        return [sorted(self.id_fields), sorted(self.pairs.items()), sorted(self.marker_fields)]


CONFIRMATIONS_FILE = "harvest_confirmations.json"
CONFIRMATIONS_VERSION = 1


def confirmations_path(workflow_folder: str | Path) -> Path:
    """Where a workflow keeps its confirmations file: ``<workflow folder>/harvest_confirmations.json``."""
    return Path(workflow_folder) / CONFIRMATIONS_FILE


def _link_dict(text: str) -> dict:
    target, cond, source = VL.parse_link_id(text)
    return {"target": target, "source": source,
            "condition": {"on": cond[0], "values": list(cond[1])} if cond else None}


def _qualified(name: Any, source: str) -> str:
    if not isinstance(name, str) or "." not in name:
        raise ValueError(f"{source}: {name!r} is not a qualified 'Context/command.field' name")
    return name


def _link_text(raw: Any, source: str) -> str:
    if isinstance(raw, str):
        VL.parse_link_id(raw)
        return raw
    if isinstance(raw, Mapping) and {"target", "source"} <= set(raw) <= {"target", "source", "condition"}:
        cond = raw.get("condition")
        if cond is not None and not (isinstance(cond, Mapping) and set(cond) == {"on", "values"}):
            raise ValueError(f"{source}: a link condition is {{'on': choice, 'values': [...]}} or null")
        return VL.link_id(raw["target"], raw["source"], (cond["on"], tuple(cond["values"])) if cond else None)
    raise ValueError(f"{source}: a link is its id or {{'target', 'source', 'condition'}}")


@dataclasses.dataclass(frozen=True)
class Declarations:
    """What the workflow's own definitions say, as the harvest reads it. ``fields_by_command``:
    ``{qualified command: (FieldSpec, ...)}`` (``fields.read_fields`` of each ``Signature.Input``; a command with
    no Input has no fields). ``planning_commands``: the commands the framework says are planning commands.
    ``callees``: per planning command, the qualified names its steps call (None: the framework did not say).
    ``tables``: per command, its Output's declared tables (``output_tables``). ``id_fields``: ``"Cmd.field"``
    Output fields that hold record ids (declared ``from_command_output`` sources, plus confirmed ones).
    ``pairs``: ``{"Cmd.label": "Cmd.id_field"}`` (the one id field of a declared table, plus confirmed pairs).
    ``marker_fields``: confirmed ``"Cmd.field"`` markers. ``confirmations``: what they were built with.
    ``origin``: where each fact came from (names and counts only)."""
    fields_by_command: Mapping[str, tuple] = dataclasses.field(default_factory=dict)
    planning_commands: frozenset = frozenset()
    callees: Optional[Mapping[str, frozenset]] = None
    tables: Mapping[str, tuple] = dataclasses.field(default_factory=dict)
    id_fields: frozenset = frozenset()
    pairs: Mapping[str, str] = dataclasses.field(default_factory=dict)
    marker_fields: frozenset = frozenset()
    confirmations: "Confirmations" = dataclasses.field(default_factory=lambda: Confirmations())
    origin: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    @staticmethod
    def of(fields_by_command: Mapping[str, Iterable[Any]], planning_commands: Collection[str] = (), *,
           callees: Optional[Mapping[str, Collection[str]]] = None,
           outputs: Optional[Mapping[str, Any]] = None,
           confirmations: Optional[Confirmations] = None, origin: Optional[Mapping[str, Any]] = None
           ) -> "Declarations":
        """From the read fields, the framework's planning commands and callees, and the commands' ``Output``
        models (*outputs*: ``{qualified command: Output model}``), plus the confirmations."""
        tables = {c: output_tables(m) for c, m in (outputs or {}).items() if m is not None}
        base = Declarations({c: tuple(fs) for c, fs in fields_by_command.items()}, frozenset(planning_commands),
                            None if callees is None else {c: frozenset(v) for c, v in callees.items()},
                            {c: t for c, t in tables.items() if t}, origin=dict(origin or {}))
        return base.with_confirmations(confirmations or Confirmations())

    def with_confirmations(self, confirmations: Confirmations) -> "Declarations":
        """These declarations with the id fields, pairs and markers of *confirmations* (replacing earlier ones)."""
        conf = confirmations
        declared_ids = {s for fs in self.fields_by_command.values() for f in fs for s in getattr(f, "sources", ())}
        id_fields = frozenset(declared_ids | set(conf.id_fields))
        pairs: dict[str, str] = {}
        for command, groups in self.tables.items():
            for group in groups:
                ids = [f for f in group if f"{command}.{f}" in id_fields]
                if len(ids) == 1:
                    for f in group:
                        if f != ids[0]:
                            pairs[f"{command}.{f}"] = f"{command}.{ids[0]}"
        table_pairs = len(pairs)
        pairs.update(conf.pairs)
        origin = {**self.origin, "id_fields": {"declared": len(declared_ids), "confirmed": len(conf.id_fields)},
                  "tables": sum(len(t) for t in self.tables.values()),
                  "pairs": {"declared_tables": table_pairs, "confirmed": len(conf.pairs)},
                  "planning_commands": len(self.planning_commands),
                  "callees": "unknown" if self.callees is None else "declared", "confirmations": conf.source,
                  "commands": len(self.fields_by_command),
                  "commands_without_fields": sum(1 for fs in self.fields_by_command.values() if not fs)}
        return dataclasses.replace(self, id_fields=id_fields, pairs=pairs, marker_fields=frozenset(conf.marker_fields),
                                   confirmations=conf, origin=origin)

    def ids_of(self, command: str) -> set:
        prefix = command + "."
        return {f[len(prefix):] for f in self.id_fields if f.startswith(prefix) and "." not in f[len(prefix):]}

    def pairs_of(self, command: str) -> dict:
        prefix = command + "."
        return {k[len(prefix):]: v[len(prefix):] for k, v in self.pairs.items()
                if k.startswith(prefix) and v.startswith(prefix)}

    def markers_for(self, command: str, field: str) -> list:
        """The confirmed marker fields that are columns of the same declared table as *field*."""
        out = []
        for group in self.tables.get(command, ()):
            if field in group:
                out += [m for m in group if m != field and f"{command}.{m}" in self.marker_fields]
        return sorted(set(out))

    def digest_part(self) -> list:
        facts = sorted((c, f.name, f.kind, f.has_default, json.dumps(f.default, default=str, sort_keys=True),
                        list(f.sources)) for c, fs in self.fields_by_command.items() for f in fs)
        return [sorted(self.planning_commands), sorted(self.id_fields), sorted(self.pairs.items()),
                sorted(self.marker_fields), {c: [list(g) for g in t] for c, t in sorted(self.tables.items())},
                {c: sorted(v) for c, v in sorted((self.callees or {}).items())}, facts]


def resolved_sources(field: Any) -> Optional[tuple]:
    """The qualified ``Context/command.field`` sources of *field* (a ``fields.FieldSpec``) as the framework's resolver
    wrote them (``json_schema_extra["available_from"]``, which ``planning_commands.resolve_field_sources`` writes from
    ``from_command_output`` in any spelling it accepts), or None when the resolver wrote none."""
    extra = getattr(getattr(field, "info", None), "json_schema_extra", None)
    found = extra.get("available_from") if isinstance(extra, dict) else None
    return tuple(str(s) for s in found) if found else None


def declarations_from_signatures(signatures: Mapping[str, Any], planning_commands: Collection[str] = (), *,
                                 callees: Optional[Mapping[str, Collection[str]]] = None,
                                 confirmations: Optional[Confirmations] = None,
                                 conventions: Any = None) -> Declarations:
    """``Declarations`` from loaded ``Signature`` classes (``{qualified command: Signature}``): each one's
    ``Input`` (``fields.read_fields``, with *conventions*: the run's ``conventions.Conventions``, None the default ones)
    and ``Output``. *planning_commands* and *callees* are what the framework
    says (``workflow_declarations`` asks it). A field's sources are the framework resolver's (``resolved_sources``)
    when it wrote them; otherwise the ``from_command_output`` text as declared, which matches recorded names only when
    written qualified (counted in ``origin["sources_not_resolved"]``)."""
    from .fields import read_fields   # noqa: PLC0415

    fields, unresolved = {}, 0
    for name, sig in signatures.items():
        model = getattr(sig, "Input", None)
        specs = (read_fields(model, conventions=conventions) if conventions is not None else read_fields(model)) \
            if model is not None else []
        out = []
        for f in specs:
            found = resolved_sources(f)
            if found is not None:
                f = dataclasses.replace(f, sources=found)
            elif f.sources:
                unresolved += 1
            out.append(f)
        fields[name] = out
    outputs = {name: getattr(sig, "Output", None) for name, sig in signatures.items()}
    return Declarations.of(fields, planning_commands, callees=callees, outputs=outputs, confirmations=confirmations,
                           origin={"sources_not_resolved": unresolved})


def workflow_declarations(workflow_folder: str | Path, conventions: Any = None) -> Declarations:
    """``Declarations`` of a workflow folder, from the framework: ``planning_commands.resolve_field_sources``
    (every command's ``Signature`` with its sources resolved, the planning commands that load, and the commands each
    one's steps call; the framework's own planning commands are left out), with the workflow's confirmations file
    unless *confirmations* is given. ``FrameworkSupportError`` on a framework without that reader."""
    resolve, is_framework = _framework("fastworkflow.planning.planning_commands", "resolve_field_sources",
                                       "is_framework_planning_command")
    resolution = resolve(str(workflow_folder))
    planning = {n for n, c in resolution.planning_commands.items() if not is_framework(c)}
    conf = Confirmations.load(confirmations_path(workflow_folder))
    decl = declarations_from_signatures(dict(resolution.signatures), planning,
                                        callees={n: set(v) for n, v in resolution.callees.items()},
                                        confirmations=conf, conventions=conventions)
    return dataclasses.replace(decl, origin={**decl.origin, "framework": "planning_commands.resolve_field_sources",
                                             "skipped_commands": len(resolution.skipped_commands)})


# --- privacy -----------------------------------------------------------------------------------------

def git_ignored(path: str | Path) -> Optional[bool]:
    """Whether git ignores *path* (True / False), or None when that cannot be told (not in a repository, no git)."""
    p = Path(path).resolve()
    try:
        done = subprocess.run(["git", "-C", str(p if p.is_dir() else p.parent), "check-ignore", "-q", str(p)],
                              capture_output=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return {0: True, 1: False}.get(done.returncode)


def private_dir(out_dir: str | Path, *, root: Optional[str | Path] = None) -> Path:
    """*out_dir* made ready for recorded values: inside *root* when one is given (``PrivacyError`` otherwise),
    created, with ``PRIVATE_MARKER_FILE`` in it."""
    out = Path(out_dir).resolve()
    if root is not None:
        base = Path(root).resolve()
        if out != base and base not in out.parents:
            raise PrivacyError(f"{out} is outside the directory the caller allows ({base})")
    out.mkdir(parents=True, exist_ok=True)
    marker = out / PRIVATE_MARKER_FILE
    if not marker.exists():
        marker.write_text(_MARKER_TEXT, encoding="utf-8")
    return out


def write_private(out: Path, name: str, text: str) -> Path:
    """Write *text* to ``out / name`` only when that path resolves directly inside *out* (no other directory, no
    symbolic link leading elsewhere); ``PrivacyError`` otherwise."""
    target = out / name
    if target.is_symlink() or target.resolve().parent != out.resolve() or Path(name).name != name:
        raise PrivacyError(f"refusing to write {name!r}: it does not resolve inside {out}")
    target.write_text(text, encoding="utf-8")
    return target


# --- the state ---------------------------------------------------------------------------------------

def _hid(*parts: Any) -> str:
    """An opaque id (tasks, turns and value keys are kept in the state only as these)."""
    return hashlib.sha1("\x1f".join(map(str, parts)).encode()).hexdigest()[:12]


def _iso(ns: int) -> str:
    return datetime.datetime.fromtimestamp(ns / 1e9, datetime.timezone.utc).isoformat(timespec="seconds")


def _vkey(value: Any) -> str:
    return f"{type(value).__name__}:{value!r}"


@dataclasses.dataclass(frozen=True)
class HarvestSettings:
    """What a read depends on: when it changes, the state is dropped and the store read again."""
    exclude: Exclusions = Exclusions()
    not_given: NotGiven = dataclasses.field(default_factory=NotGiven)
    declarations: Declarations = dataclasses.field(default_factory=Declarations)
    #: Containment evidence is kept only for values that could count under the link rules (None: every fragment).
    contained_min_tokens: Optional[int] = None
    contained_min_chars: Optional[int] = None
    terminal_statuses: frozenset = frozenset()
    call_id_attribute: Optional[str] = None
    ok_status: Optional[str] = None
    parts_artifact: Optional[str] = None
    #: ``request_key`` of every held-out text.
    heldout_requests: frozenset = frozenset()
    #: The store's redaction text: a recorded text holding it is a scrubbed credential, never a value.
    redacted: Optional[str] = None

    def digest(self) -> str:
        ex = self.exclude
        body = [sorted(ex.tasks), sorted(ex.traces), sorted(ex.span_ids), sorted(ex.turn_keys),
                ex.since.isoformat() if ex.since else None, ex.until.isoformat() if ex.until else None,
                self.not_given.digest_part(), self.declarations.digest_part(),
                self.contained_min_tokens, self.contained_min_chars, sorted(self.terminal_statuses),
                self.call_id_attribute, self.ok_status, self.parts_artifact, self.redacted,
                sorted(_hid(t) for t in self.heldout_requests), STATE_VERSION]
        return hashlib.sha1(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()

    def given(self, value: Any) -> bool:
        if self.redacted and isinstance(value, str) and self.redacted in value:
            return False
        return is_given(value, self.not_given)

    def choices_of(self, command: str) -> tuple:
        return tuple(sorted(f.name for f in self.declarations.fields_by_command.get(command, ()) if f.kind == "choice"))

    def field(self, command: str, name: str) -> Any:
        return next((f for f in self.declarations.fields_by_command.get(command, ()) if f.name == name), None)

    def declared_choice(self, command: str, choice: str, value: Any) -> Optional[str]:
        """*value* of choice argument *choice* as its declared member's text, or None when it is no declared member
        (a recorded value never becomes a key of a report)."""
        field = self.field(command, choice)
        members = {str(c) for c in getattr(field, "choices", ()) or ()}
        return str(value) if str(value) in members else None


class HarvestState:
    """The raw tallies a harvest is rebuilt from, and the turns already tallied. Sets are kept as sorted lists of
    opaque ids in the file. Values are kept as recorded (personal data: the file stays next to the harvested file)."""

    def __init__(self, digest: str = "") -> None:
        self.digest = digest
        self.reads: Counter = Counter()
        #: opaque ids of the terminal turns tallied
        self.done: set = set()
        #: {command: {argument: {vkey: record}}}; record: value, units, calls, last_ns, conds, element
        self.arguments: dict = defaultdict(lambda: defaultdict(dict))
        #: {"Cmd.field": {vkey: record}}; record: value, units, calls, last_ns, entities
        self.outputs: dict = defaultdict(dict)
        self.runs: list = []
        #: {"Cmd.param": {"Cmd.field": {"values", "units", "tasks", "rules"}}}
        self.echo: dict = defaultdict(dict)
        self.param_values: dict = defaultdict(set)
        #: opaque ids of (slot, value) seen only in excluded records
        self.excluded_keys: dict = defaultdict(set)
        #: {"Cmd.param": {"Cmd.field": {key id: {"units", "tasks", "hits", "ntok", "nchar"}}}}
        self.contained: dict = defaultdict(lambda: defaultdict(dict))
        #: {"Cmd.param": {"Cmd.field": turns}}: a later step used a value that field of the call returned
        self.resolved: dict = defaultdict(lambda: defaultdict(set))
        #: {"Cmd.field": {"Cmd.param": turns}}: a later step passed a value this Output field returned
        self.handoffs: dict = defaultdict(lambda: defaultdict(set))
        #: opaque ids of Output values a later step of their turn used
        self.used_uids: set = set()
        #: per-call statistics: {command: {"calls": n, "args": {arg: {"given", "stated", "values", "words", "chars"}}}}
        self.calls: dict = {}
        #: opaque ids of the held-out ids and texts that matched a record: {"tasks" | "traces" | "span_ids" | "texts"}
        self.matched: dict = defaultdict(set)

    # -- tallies ---------------------------------------------------------------------------
    def add_argument(self, command: str, arg: str, value: Any, unit: str, when_ns: int, *,
                     conds: Optional[Mapping[str, str]] = None, element: bool = False) -> None:
        rec = self.arguments[command][arg].setdefault(_vkey(value), {
            "value": value, "units": set(), "calls": 0, "last_ns": 0, "conds": defaultdict(set), "element": element})
        rec["units"].add(unit)
        rec["calls"] += 1
        rec["last_ns"] = max(rec["last_ns"], when_ns or 0)
        for choice, level in (conds or {}).items():
            rec["conds"][choice].add(level)

    def add_output(self, source: str, value: Any, unit: str, when_ns: int, entity: Optional[str],
                   markers: Optional[Mapping[str, Any]] = None) -> None:
        rec = self.outputs[source].setdefault(_vkey(value), {
            "value": value, "units": set(), "calls": 0, "last_ns": 0, "entities": set()})
        rec["units"].add(unit)
        rec["calls"] += 1
        rec["last_ns"] = max(rec["last_ns"], when_ns or 0)
        if entity:
            rec["entities"].add(entity)
        for name, marker in (markers or {}).items():
            rec.setdefault("markers", {}).setdefault(name, set()).add(str(marker))

    def add_contained(self, param: str, field: str, key_id: str, turn: str, task: str, hits: Iterable[str],
                      ntok: int, nchar: int) -> None:
        entry = self.contained[param][field].setdefault(key_id, {"units": set(), "tasks": set(), "hits": set(),
                                                                 "ntok": ntok, "nchar": nchar})
        entry["units"].add(turn)
        entry["tasks"].add(task)
        entry["hits"].update(hits)

    def add_echo(self, param: str, field: str, key_id: str, turn: str, task: str, rule: str) -> None:
        entry = self.echo[param].setdefault(field, {"values": set(), "units": set(), "tasks": set(), "rules": set()})
        entry["values"].add(key_id)
        entry["units"].add(turn)
        entry["tasks"].add(task)
        entry["rules"].add(rule)

    def add_call(self, command: str, params: Mapping[str, Any], settings: HarvestSettings) -> None:
        """One kept call of *command* for the recorded statistics: per declared argument whether it was given
        (not the framework's "not given") and stated (``NotGiven.stated``: given and not the field's default), the
        choice or flag value stated, and the word and character counts of each stated text value (counts only)."""
        fields = settings.declarations.fields_by_command.get(command)
        if fields is None:
            self.reads["calls_of_undeclared_commands"] += 1
            return
        entry = self.calls.setdefault(command, {"calls": 0, "args": {}})
        entry["calls"] += 1
        for field in fields:
            raw = params.get(field.name) if isinstance(params, Mapping) else None
            stats = entry["args"].setdefault(field.name, {"given": 0, "stated": 0, "values": {}, "words": {}, "chars": {}})
            elements = raw if isinstance(raw, list) else [raw]
            given = [v for v in elements if isinstance(v, bool) or settings.given(v)]
            if not given:
                continue
            stats["given"] += 1
            if not settings.not_given.stated(field, raw):
                continue
            stats["stated"] += 1
            if field.kind in ("choice", "flag") and not isinstance(raw, list):
                key = json.dumps(raw, ensure_ascii=False, default=str)
                stats["values"][key] = stats["values"].get(key, 0) + 1
            for v in given:
                if isinstance(v, str):
                    words = str(len(_conventions_of(field).words(v)))
                    chars = str(len(v.strip()))
                    stats["words"][words] = stats["words"].get(words, 0) + 1
                    stats["chars"][chars] = stats["chars"].get(chars, 0) + 1

    # -- file ------------------------------------------------------------------------------
    def to_json(self) -> str:
        srt = lambda xs: sorted(xs)   # noqa: E731
        return json.dumps({
            "version": STATE_VERSION, "digest": self.digest, "reads": dict(self.reads), "done": srt(self.done),
            "arguments": {c: {a: {k: {**r, "units": srt(r["units"]),
                                      "conds": {ch: srt(v) for ch, v in sorted(r["conds"].items())}}
                                  for k, r in sorted(vs.items())} for a, vs in sorted(args.items())}
                          for c, args in sorted(self.arguments.items())},
            "outputs": {s: {k: {**r, "units": srt(r["units"]), "entities": srt(r["entities"]),
                                **({"markers": {m: srt(v) for m, v in sorted(r["markers"].items())}} if "markers" in r else {})}
                            for k, r in sorted(vs.items())} for s, vs in sorted(self.outputs.items())},
            "runs": sorted(self.runs, key=lambda r: (r["cmd"], r["unit"])),
            "echo": {p: {f: {k: srt(v) for k, v in e.items()} for f, e in sorted(fs.items())}
                     for p, fs in sorted(self.echo.items())},
            "param_values": {p: srt(v) for p, v in sorted(self.param_values.items())},
            "excluded_keys": {k: srt(v) for k, v in sorted(self.excluded_keys.items())},
            "contained": {p: {f: {k: {**e, "units": srt(e["units"]), "tasks": srt(e["tasks"]), "hits": srt(e["hits"])}
                                  for k, e in sorted(ks.items())} for f, ks in sorted(fs.items())}
                          for p, fs in sorted(self.contained.items())},
            "resolved": {p: {u: srt(ts) for u, ts in sorted(us.items())} for p, us in sorted(self.resolved.items())},
            "handoffs": {f: {p: srt(ts) for p, ts in sorted(ps.items())} for f, ps in sorted(self.handoffs.items())},
            "used_uids": srt(self.used_uids), "calls": self.calls,
            "matched": {k: srt(v) for k, v in sorted(self.matched.items())}},
            sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    @staticmethod
    def from_json(text: str) -> "HarvestState":
        raw = json.loads(text)
        if raw.get("version") != STATE_VERSION:
            raise ValueError(f"harvest state version {raw.get('version')}, expected {STATE_VERSION}")
        st = HarvestState(raw["digest"])
        st.reads = Counter(raw["reads"])
        st.done = set(raw["done"])
        for c, args in raw["arguments"].items():
            for a, vs in args.items():
                for k, r in vs.items():
                    st.arguments[c][a][k] = {**r, "units": set(r["units"]),
                                             "conds": defaultdict(set, {ch: set(v) for ch, v in r["conds"].items()})}
        for s, vs in raw["outputs"].items():
            for k, r in vs.items():
                st.outputs[s][k] = {**r, "units": set(r["units"]), "entities": set(r["entities"])}
                if "markers" in r:
                    st.outputs[s][k]["markers"] = {m: set(v) for m, v in r["markers"].items()}
        st.runs = raw["runs"]
        for p, fs in raw["echo"].items():
            for f, e in fs.items():
                st.echo[p][f] = {k: set(v) for k, v in e.items()}
        st.param_values = defaultdict(set, {p: set(v) for p, v in raw["param_values"].items()})
        st.excluded_keys = defaultdict(set, {k: set(v) for k, v in raw["excluded_keys"].items()})
        for p, fs in raw["contained"].items():
            for f, ks in fs.items():
                st.contained[p][f] = {k: {**e, "units": set(e["units"]), "tasks": set(e["tasks"]), "hits": set(e["hits"])}
                                      for k, e in ks.items()}
        for p, us in raw["resolved"].items():
            for u, ts in us.items():
                st.resolved[p][u] = set(ts)
        for f, ps in raw["handoffs"].items():
            for p, ts in ps.items():
                st.handoffs[f][p] = set(ts)
        st.used_uids = set(raw["used_uids"])
        st.calls = raw["calls"]
        st.matched = defaultdict(set, {k: set(v) for k, v in raw.get("matched", {}).items()})
        return st

    def copy(self) -> "HarvestState":
        return copy.deepcopy(self)


def _elements(value: Any) -> tuple[list, bool]:
    return (list(value), True) if isinstance(value, list) else ([value], False)


def _key_id(value: Any) -> Optional[str]:
    """The opaque EVIDENCE key of a value (case-folded: ``value_dedup.match_key``)."""
    key = VD.match_key(value)
    return _hid(key) if key else None


def _padded(key: Optional[str]) -> tuple[str, int]:
    """`` tok1 tok2 `` of a canonical text key (contiguous token search by substring), and its token count."""
    tokens = VD.tokens(key) if key else []
    return (" " + " ".join(tokens) + " ", len(tokens)) if tokens else ("", 0)


def _is_fragment(ntok: int, nchar: int, settings: HarvestSettings) -> bool:
    if settings.contained_min_tokens is None and settings.contained_min_chars is None:
        return ntok >= 1
    return (settings.contained_min_tokens is not None and ntok >= settings.contained_min_tokens) or (
        settings.contained_min_chars is not None and nchar >= settings.contained_min_chars)


# --- reading -----------------------------------------------------------------------------------------

def _read_store(reader: StoreReader, state: HarvestState, settings: HarvestSettings) -> tuple[HarvestState, dict]:
    """Tally every terminal turn not tallied before into *state*; returns the view the files are built from (*state*
    plus the turns still open, which the saved state never holds) and this read's counts."""
    terminal = settings.terminal_statuses
    counts: Counter = Counter()
    pending, open_turns = [], []
    keys = reader.turn_keys()
    counts["turns_in_store"] = len(keys)
    for key in keys:
        if _hid("turn", key) in state.done:
            continue
        row = reader.turn(key)
        if row is None:
            counts["turns_vanished"] += 1
            continue
        (pending if row["status"] in terminal else open_turns).append(row)
    read_keys = [r["turn_key"] for r in pending + open_turns]
    spans = reader.command_spans(read_keys)
    if read_keys and not any(spans.values()):
        if reader.recordings_contract(read_keys) == "older":
            counts["recordings_under_older_span_contract"] = len(read_keys)
    for row in pending:
        _tally_turn(state, settings, row, spans.get(row["turn_key"], []))
        state.done.add(_hid("turn", row["turn_key"]))
        counts["turns_tallied"] += 1
    view = state
    if open_turns:
        view = state.copy()
        for row in open_turns:
            _tally_turn(view, settings, row, spans.get(row["turn_key"], []))
        counts["turns_open"] = len(open_turns)
    return view, dict(counts)


def _request_texts(row: Mapping[str, Any], outs: list, settings: HarvestSettings) -> list:
    """The turn's request texts: its request, its refined request, and the text of each part the framework recorded
    (the parts artifact of a split turn)."""
    texts = [row.get("user_message"), row.get("refined_user_message")]
    name = settings.parts_artifact
    for o in outs:
        parts = (o.command_response.artifacts or {}).get(name) if name else None
        if isinstance(parts, list):
            texts += [p.get("text") for p in parts if isinstance(p, Mapping)]
    return [t for t in texts if isinstance(t, str) and t.strip()]


def _turn_exclusion(state: HarvestState, settings: HarvestSettings, row: Mapping[str, Any], outs: list,
                    when_ns: Optional[int]) -> Optional[str]:
    """Why the whole turn is held out (``task``, ``trace``, ``window``, ``request_text``), recording which held-out ids
    and texts matched; None to read it."""
    ex = settings.exclude
    task_id, key = row.get("task_id"), row.get("turn_key")
    if task_id is not None and task_id in ex.tasks:
        state.matched["tasks"].add(_hid(task_id))
    if key in ex.traces or key in ex.turn_keys:
        state.matched["traces"].add(_hid(key))
    reason = ex.reason(task_id=task_id, trace_id=key, span_id=None, started_ns=when_ns)
    hits = {k for k in (request_key(t) for t in _request_texts(row, outs, settings)) if k in settings.heldout_requests}
    for k in hits:
        state.matched["texts"].add(_hid(k))
    if reason is None and hits:
        reason = "request_text"
    return reason


def _tally_turn(state: HarvestState, settings: HarvestSettings, row: Mapping[str, Any], spans: list) -> None:
    """One turn: its record's entries (Output values with their declared record ids, planning runs, parameter
    evidence) and its ``fw.command`` spans (execution arguments), unless the turn is held out."""
    stats = state.reads
    decl = settings.declarations
    (turn_result,) = _framework("fastworkflow", "TurnResult")
    try:
        result = turn_result.model_validate(json.loads(row["record_json"]))
        when_ns = _ns(datetime.datetime.fromisoformat(row["started_at"])) if row.get("started_at") else 0
    except (TypeError, ValueError) as exc:
        stats[f"turns_unreadable_{type(exc).__name__}"] += 1
        return
    outs = list(result.turn_output.command_outputs or ())
    turn_key, task_id = row["turn_key"], row.get("task_id")
    reason = _turn_exclusion(state, settings, row, outs, when_ns or None)
    stats[f"turns_excluded_{reason}" if reason else "turns_kept"] += 1
    unit, turn = _hid(task_id or f"trace:{turn_key}"), _hid("turn", turn_key)

    entries = []
    for o in outs:
        if o.is_ask_user:
            stats["entries_ask_user"] += 1
        elif o.framework:
            stats["entries_framework"] += 1
        elif o.command_response.success is not True:
            stats["entries_failed"] += 1
        elif not o.command_name:
            stats["entries_without_command_name"] += 1
        else:
            entries.append(o)
    _tally_spans(state, settings, spans, reason, unit)
    if reason:
        for o in entries:     # values seen only in excluded records are counted
            out = o.command_response.output
            for field, content in (out.items() if isinstance(out, Mapping) else ()):
                for value in _elements(content)[0]:
                    if settings.given(value):
                        state.excluded_keys[f"output:{o.command_name}.{field}"].add(_hid(_vkey(value)))
            if o.command_name in decl.planning_commands and isinstance(o.command_parameters, Mapping):
                for arg, raw in o.command_parameters.items():
                    for value in _elements(raw)[0]:
                        if settings.given(value):
                            state.excluded_keys[f"{o.command_name}.{arg}"].add(_hid(_vkey(value)))
                stats[f"calls_excluded_{reason}"] += 1
        return

    first_seen: dict[str, dict[str, int]] = defaultdict(dict)   # key id -> {"Cmd.field": first index}
    produced: dict[str, tuple[int, str]] = {}                   # vkey of an id or text value -> (index, "Cmd.field")
    padded: dict[int, dict[str, list]] = defaultdict(dict)      # index -> {"Cmd.field": [(padded, ntok, vkey id)]}
    for i, o in enumerate(entries):
        name, out = o.command_name, o.command_response.output
        if not isinstance(out, Mapping):
            if out is not None:
                stats["entries_output_not_an_object"] += 1
            continue
        ids = decl.ids_of(name)
        pairs = decl.pairs_of(name)
        for field, content in out.items():
            source = f"{name}.{field}"
            values, _ = _elements(content)
            uids = out.get(pairs[field]) if field in pairs else None
            markers = {m: out[m] for m in decl.markers_for(name, field)
                       if m in out and isinstance(out[m], type(content))
                       and (not isinstance(content, list) or len(out[m]) == len(content))}
            for j, value in enumerate(values):
                if not settings.given(value):
                    continue
                uid = (uids[j] if j < len(uids) else None) if isinstance(uids, list) else uids
                if field in ids and isinstance(value, (str, int)):
                    uid = value
                if isinstance(value, str) or (field in ids and isinstance(value, int)):
                    produced.setdefault(_vkey(value), (i, source))
                row_markers = {m: (mv[j] if isinstance(mv, list) else mv) for m, mv in markers.items()}
                entity = f"uid:{uid}" if isinstance(uid, (str, int)) and not isinstance(uid, bool) and settings.given(uid) \
                    else None
                state.add_output(source, value, unit, when_ns, entity, row_markers)
                kid = _key_id(value)
                if kid:
                    first_seen[kid].setdefault(source, i)
                if isinstance(value, str) and field not in ids:
                    pad, ntok = _padded(VD.match_key(value))
                    if ntok:
                        padded[i].setdefault(source, []).append((pad, ntok, _hid(_vkey(value))))
    # parameters found in an Output of the same call (equal or contained) or of an earlier one, and the
    # Output values a later step used (which field of which call the earlier call's parameters resolved to)
    for i, o in enumerate(entries):
        name, params = o.command_name, o.command_parameters
        if not isinstance(params, Mapping):
            continue
        for arg, raw in params.items():
            for value in _elements(raw)[0]:
                if isinstance(value, bool) or not settings.given(value):
                    continue
                hit = produced.get(_vkey(value))
                if hit is not None and hit[0] < i:
                    j, out_source = hit
                    state.used_uids.add(_hid(_vkey(value)))
                    state.handoffs[out_source][f"{name}.{arg}"].add(turn)
                    earlier = entries[j]
                    for p_name, p_raw in (earlier.command_parameters or {}).items() \
                            if isinstance(earlier.command_parameters, Mapping) else ():
                        if any(settings.given(v) for v in _elements(p_raw)[0]):
                            state.resolved[f"{earlier.command_name}.{p_name}"][out_source].add(turn)
        for arg, raw in params.items():
            param = f"{name}.{arg}"
            for value in _elements(raw)[0]:
                kid = _key_id(value) if settings.given(value) else None
                if not kid:
                    continue
                state.param_values[param].add(kid)
                for field, first in first_seen.get(kid, {}).items():
                    if first < i:
                        state.add_echo(param, field, kid, turn, unit, "earlier")
                    elif first == i and field.startswith(name + "."):
                        state.add_echo(param, field, kid, turn, unit, "same_call")
                if not isinstance(value, str) or i not in padded:
                    continue
                key = VD.match_key(value)
                frag, ntok = _padded(key)
                if not ntok or not _is_fragment(ntok, len(key) - 2, settings):
                    continue
                for field, rows in padded[i].items():
                    hits = {vid for pad, n, vid in rows if n > ntok and frag in pad}
                    if hits:
                        state.add_contained(param, field, kid, turn, unit, hits, ntok, len(key) - 2)
    _tally_planning_runs(state, settings, entries, first_seen, turn_key, unit, when_ns)


def _tally_spans(state: HarvestState, settings: HarvestSettings, spans: list, turn_reason: Optional[str],
                 unit: str) -> None:
    """The ``fw.command`` spans of one turn: arguments and statistics of execution commands' calls that
    validated and ran. A planning command's call is read from the turn record (its entry carries the run)."""
    stats = state.reads
    planning = settings.declarations.planning_commands
    for span in spans:
        stats["spans_read"] += 1
        try:
            attrs = json.loads(span["attributes"]) if isinstance(span["attributes"], str) else span["attributes"]
        except (TypeError, ValueError):
            attrs = None
        if not isinstance(attrs, dict):
            stats["spans_unparseable"] += 1
            continue
        command, params = span.get("command_name"), attrs.get("parameters")
        if span.get("status") != settings.ok_status or attrs.get("success") is not True:
            stats["spans_failed_or_refused"] += 1
            continue
        if not isinstance(params, dict) or not command:
            stats["spans_without_parameters"] += 1
            continue
        if command in planning:
            stats["spans_of_planning_commands_read_from_turn_records"] += 1
            continue
        reason = turn_reason or settings.exclude.reason(task_id=None, trace_id=None, span_id=span.get("span_id"),
                                                        started_ns=None)
        if reason == "span":
            state.matched["span_ids"].add(_hid(span.get("span_id")))
        for name, raw in params.items():
            values, element = _elements(raw)
            for value in values:
                if settings.redacted and isinstance(value, str) and settings.redacted in value:
                    stats["values_redacted_by_the_store"] += 1
                    continue
                if not settings.given(value):
                    stats["values_not_given"] += 1
                    continue
                if reason:
                    state.excluded_keys[f"{command}.{name}"].add(_hid(_vkey(value)))
                else:
                    state.add_argument(command, name, value, unit, span.get("start_ns") or 0, element=element)
        if reason:
            stats[f"calls_excluded_{reason}"] += 1
        else:
            state.add_call(command, params, settings)
            stats["spans_kept"] += 1


def _tally_planning_runs(state: HarvestState, settings: HarvestSettings, entries: list, first_seen: Mapping,
                         turn_key: str, unit: str, when_ns: int) -> None:
    """Planning runs of one turn (module note): per part (``sub_task``; None is the whole unsplit turn), each planning
    command's entry with the entries just before it that its steps call."""
    stats = state.reads
    decl = settings.declarations
    groups: dict[Any, list[int]] = defaultdict(list)
    for i, o in enumerate(entries):
        groups[o.sub_task].append(i)
    for sub_task, idx in groups.items():
        for pos, k in enumerate(idx):
            last = entries[k]
            name, params = last.command_name, last.command_parameters
            if name not in decl.planning_commands:
                continue
            if not isinstance(params, Mapping):
                stats["planning_entries_without_parameters"] += 1
                continue
            calls = None if decl.callees is None else decl.callees.get(name)
            steps = []
            for j in reversed(idx[:pos]):
                step = entries[j].command_name
                if step in decl.planning_commands and (calls is None or step not in calls):
                    break                                   # the previous planning run of this part
                if calls is not None and step not in calls:
                    stats["planning_entries_before_not_called"] += 1
                    continue                                # not a step of this command: its steps never call it
                steps.insert(0, j)
            if calls is None:
                stats["planning_runs_without_callees"] += 1
            stats["planning_runs"] += 1
            stats["planning_runs_single_part" if sub_task is None else "planning_runs_of_a_part"] += 1
            state.add_call(name, params, settings)
            choices = {}
            for c in settings.choices_of(name):
                if c in params and settings.given(params[c]):
                    level = settings.declared_choice(name, c, params[c])
                    if level is None:
                        stats["choice_values_not_declared"] += 1
                    else:
                        choices[c] = level
            run = {"cmd": name, "unit": _hid("run", turn_key, sub_task, k), "task": unit, "args": {},
                   "choices": choices, "passes": [], "earlier": []}
            step_keys: dict[str, set] = defaultdict(set)    # key id -> {"Cmd.param"}
            for j in steps:
                step = entries[j]
                if isinstance(step.command_parameters, Mapping):
                    for p, raw in step.command_parameters.items():
                        for value in _elements(raw)[0]:
                            kid = _key_id(value) if settings.given(value) else None
                            if kid:
                                step_keys[kid].add(f"{step.command_name}.{p}")
            start = steps[0] if steps else k
            for arg, raw in params.items():
                values, element = _elements(raw)
                given = [v for v in values if settings.given(v)]
                if not given:
                    continue
                run["args"][arg] = _hid(_vkey(raw)) if element else _key_id(given[0])
                for value in given:
                    state.add_argument(name, arg, value, unit, when_ns, conds=choices, element=element)
                    kid = _key_id(value)
                    for source in sorted(step_keys.get(kid, ())):
                        if [arg, source] not in run["passes"]:
                            run["passes"].append([arg, source])
                    for field, first in sorted(first_seen.get(kid, {}).items()):
                        if first < start and [arg, field] not in run["earlier"]:
                            run["earlier"].append([arg, field])
            state.runs.append(run)


# --- building the harvest -------------------------------------------------------------------------

@dataclasses.dataclass
class HarvestRun:
    """What one ``harvest_store`` call did and wrote. ``harvest`` holds recorded values; ``report``,
    ``statistics``, ``links`` and ``warnings`` hold counts, declared names and declared choice values only.
    ``warnings``: what the caller must show the person (a held-out input that matched nothing, an output directory git
    does not ignore, ...)."""
    harvest: Harvest
    links: VL.LinkSet
    report: dict
    paths: dict
    statistics: dict = dataclasses.field(default_factory=dict)
    warnings: list = dataclasses.field(default_factory=list)


LINK_OPTION_KEYS = {"values", "exclude"}
EXCLUDE_KEYS = {"fields", "marker", "unused_rows"}


def check_link_options(options: Mapping[str, Mapping[str, Any]]) -> None:
    """``ValueError`` naming an unknown key or value of *link_options* (module note)."""
    for key, opts in options.items():
        unknown = set(opts) - LINK_OPTION_KEYS
        if unknown:
            raise ValueError(f"link option {key!r}: unknown keys {sorted(unknown)} (known: {sorted(LINK_OPTION_KEYS)})")
        if opts.get("values", "all") not in ("all", "matched"):
            raise ValueError(f"link option {key!r}: values must be 'all' or 'matched'")
        bad = set(opts.get("exclude") or {}) - EXCLUDE_KEYS
        if bad:
            raise ValueError(f"link option {key!r}: unknown exclude keys {sorted(bad)} (known: {sorted(EXCLUDE_KEYS)})")
        marker = (opts.get("exclude") or {}).get("marker")
        if marker is not None and set(marker) != {"field", "values"}:
            raise ValueError(f"link option {key!r}: exclude.marker is {{'field': name, 'values': [...]}}")


def _options_of(link: VL.Link, options: Mapping[str, Mapping[str, Any]]) -> dict:
    """The options of *link*: those of its target, then those of its id (which win)."""
    merged = dict(options.get(link.target) or {})
    mine = options.get(link.id) or {}
    exclude = {**(merged.get("exclude") or {}), **(mine.get("exclude") or {})}
    merged.update(mine)
    if exclude:
        merged["exclude"] = exclude
    return merged


def _row_filter(state: HarvestState, link: VL.Link, opts: Mapping[str, Any], rules: VL.LinkRules):
    """``None`` when the link's source is excluded whole, else a function ``(vkey, record) -> why not``
    (None: keep) applying the link's options to its rows."""
    exclude = opts.get("exclude") or {}
    if link.source.startswith("output:") and link.source[len("output:"):] in set(exclude.get("fields") or ()):
        return None
    tests = []
    if link.rule == VL.CONTAINED and opts.get("values", "all") == "matched":
        param = link.via[len("argument:"):] if link.via else link.target
        field = link.source[len("output:"):]
        hits = set().union(*(e["hits"] for e in state.contained.get(param, {}).get(field, {}).values()
                             if VL.is_fragment(e, rules)))
        tests.append(lambda k, r, hits=hits: None if _hid(k) in hits else "link option: not matched by a fragment")
    if exclude.get("unused_rows") and link.source.startswith("output:"):     # rows of an Output carry record ids
        tests.append(lambda k, r: None if any(_hid(e) in state.used_uids for e in _entity_vkeys(r))
                     else "link option: row no later step used")
    marker = exclude.get("marker")
    if marker:
        drop = {str(v) for v in marker["values"]}
        tests.append(lambda k, r, m=marker["field"], drop=drop: "link option: row marker" if {
            str(v) for v in (r.get("markers") or {}).get(m, ())} & drop else None)

    def check(key, rec):
        for test in tests:
            why = test(key, rec)
            if why:
                return why
        return None
    return check


def _entity_vkeys(record: Mapping[str, Any]) -> list[str]:
    """The ``_vkey`` forms a row's record ids may have been used under (a text id, or an integer id written as text)."""
    out = []
    for e in record.get("entities", ()):
        uid = e[len("uid:"):]
        out.append(_vkey(uid))
        if uid.lstrip("-").isdigit():
            out.append(_vkey(int(uid)))
    return out


def _observations(state: HarvestState, sources: list[tuple], keep, dropped: Optional[Counter] = None
                  ) -> list[VD.Observation]:
    """The raw observations of the given sources: ``("argument:Cmd.arg", choice filter[, row filter])`` or
    ``("output:Cmd.field", None[, row filter])``; *keep(value)* filters raw values; a row filter
    (``_row_filter``) drops rows by the link's options, counted in *dropped*."""
    found = []
    for label, cond, *rest in sources:
        rows = rest[0] if rest else None
        kind, ref = label.split(":", 1)
        if kind == "argument":
            command, arg = ref.rsplit(".", 1)
            records = state.arguments.get(command, {}).get(arg, {})
        else:
            records = state.outputs.get(ref, {})
        for vkey, rec in records.items():
            if cond is not None:
                choice, level = cond
                if level not in rec.get("conds", {}).get(choice, ()):
                    continue
            why = rows(vkey, rec) if rows is not None else None
            if why:
                if dropped is not None:
                    dropped[why] += 1
                continue
            if not keep(rec["value"]):
                continue
            found.append(VD.Observation(rec["value"], frozenset(rec["units"]), rec["calls"], _iso(rec["last_ns"]),
                                        frozenset({label}), frozenset(rec.get("entities", ())), kind == "output"))
    return found


def _conventions_of(field: Any) -> Any:
    """The run's writing conventions as a field carries them (``fields.FieldSpec.conventions``), else the default."""
    from .conventions import ENGLISH   # noqa: PLC0415
    return getattr(field, "conventions", None) or ENGLISH


def _words(values: Iterable[Any], conventions: Any = None) -> dict:
    from .conventions import ENGLISH   # noqa: PLC0415
    counts = [len((conventions or ENGLISH).words(str(v))) for v in values]
    return {"mean": round(statistics.mean(counts), 2), "median": statistics.median(counts)} if counts else {}


def _slot_fields(declarations: Optional[Declarations], state: HarvestState) -> dict[str, list]:
    if declarations is not None and declarations.fields_by_command:
        return {c: [f for f in fs if f.is_slot] for c, fs in declarations.fields_by_command.items()}
    plain = dataclasses.make_dataclass("F", ["name"])
    return {c: [plain(a) for a in args] for c, args in state.arguments.items()}


def build_harvest(state: HarvestState, links: VL.LinkSet, *, declarations: Optional[Declarations] = None,
                  exclude_in_texts: Iterable[str] = (), min_text_len: int = 1,
                  dedup_rules: VD.DedupRules = VD.DedupRules(), previous: Optional[Harvest] = None,
                  link_options: Optional[Mapping[str, Mapping[str, Any]]] = None,
                  not_given: Optional[NotGiven] = None) -> tuple[Harvest, dict]:
    """The harvested file and its per-slot report, rebuilt from ALL tallies of *state*.

    Per slot argument: its own recorded values, plus the values of every APPLIED unconditional link to it;
    per choice argument a conditional link depends on (every one of them), per value of that choice the values recorded
    with that choice plus those of the links that hold for it. A value written (as whole words) in a held-out text is
    dropped; with *declarations*, a value the argument's own field refuses (``value_pool.coerced``) is dropped, only
    slot arguments are harvested, and case is folded in deduplication only where the field's declarations allow it
    (``value_dedup.case_rule``). Proposed links are never pooled. Then ``value_dedup.deduplicate``. The report holds
    counts and names only (choice values in its keys are declared members)."""
    from .value_pool import REFUSED as _REFUSED, coerced   # noqa: PLC0415  (value_pool needs pydantic; harvest's readers do not)

    ng = not_given if not_given is not None else _framework_not_given()
    index = _texts_index(exclude_in_texts)
    slots = _slot_fields(declarations, state)
    checked = declarations is not None and bool(declarations.fields_by_command)
    harvest = Harvest()
    report: dict = {}
    previous_keys = {}
    if previous is not None:
        for command, args in previous.arguments.items():
            for arg, seen in args.items():
                previous_keys[f"{command}.{arg}"] = {VD.match_key(s.value) for s in seen}
    totals: Counter = Counter()
    several: dict[str, list] = {}
    for command in sorted(slots):
        for field in slots[command]:
            target = f"{command}.{field.name}"
            dropped: Counter = Counter()
            rules = dataclasses.replace(dedup_rules, fold_case=dedup_rules.fold_case or (checked and VD.case_rule(field)))

            def keep(value, field=field, dropped=dropped):
                if _written_in(value, index, min_text_len, _conventions_of(field)):
                    dropped["written in a held-out text"] += 1
                    return False
                if checked:
                    read = coerced(field, value)
                    if read is _REFUSED:
                        dropped["refused by the field"] += 1
                        return False
                    if not is_given(read, ng) or (field.has_default and read == field.default):
                        dropped["not given or the default"] += 1
                        return False
                return True

            mine = links.for_target(target)
            filters = {l.id: _row_filter(state, l, _options_of(l, link_options or {}), links.rules) for l in mine}
            mine = [l for l in mine if filters[l.id] is not None]
            if len(mine) < len(links.for_target(target)):
                dropped["link option: source excluded"] += len(links.for_target(target)) - len(mine)
            plain = [(f"argument:{target}", None)] + [(l.source, None, filters[l.id]) for l in mine if not l.condition]
            observations = _observations(state, plain, keep, dropped)
            values, rep = VD.deduplicate(observations, rules, _conventions_of(field))
            for reason, n in dropped.items():
                rep.dropped[reason] += n
            entry = _slot_report(values, rep, previous_keys.get(target), _conventions_of(field))
            entry["case_folded"] = rules.fold_case
            if values:
                harvest.arguments.setdefault(command, {})[field.name] = [_seen(v) for v in values]
            report[target] = entry
            conditional = [l for l in mine if l.condition]
            entries = []
            for on in sorted({l.condition[0] for l in conditional}):
                levels = sorted({c for l in conditional if l.condition[0] == on for c in l.condition[1]})
                lists = {}
                for level in levels:
                    dropped.clear()
                    srcs = [(f"argument:{target}", (on, level))] + [
                        (l.source, None, filters[l.id]) for l in conditional
                        if l.condition[0] == on and level in l.condition[1]] + [
                        (l.source, None, filters[l.id]) for l in mine if not l.condition]
                    cvalues, crep = VD.deduplicate(_observations(state, srcs, keep, dropped), rules,
                                                   _conventions_of(field))
                    for reason, n in dropped.items():
                        crep.dropped[reason] += n
                    report[VL.slot_key(target, on, level)] = _slot_report(cvalues, crep, None, _conventions_of(field))
                    if cvalues:
                        lists[level] = [_seen(v) for v in cvalues]
                if lists:
                    entries.append({"on": on, "values": lists})
            if entries:
                harvest.conditional.setdefault(command, {})[field.name] = entries
                if len(entries) > 1:
                    several[target] = [e["on"] for e in entries]
            totals["slots"] += 1
            totals["slots_with_values"] += bool(values)
    # values that occur only in excluded records (what the exclusion removed)
    only: Counter = Counter()
    for slot, ids in state.excluded_keys.items():
        if slot.startswith("output:"):
            kept = {_hid(k) for k in state.outputs.get(slot[len("output:"):], {})}
        else:
            command, arg = slot.rsplit(".", 1)
            kept = {_hid(k) for k in state.arguments.get(command, {}).get(arg, {})}
        if ids - kept:
            only[slot] = len(ids - kept)
    harvest.only_in_excluded = dict(sorted(only.items()))
    harvest.stats = {"reads": dict(sorted(state.reads.items())), "turns_tallied": len(state.done),
                     "slots": dict(totals), "values_only_in_excluded": sum(only.values()),
                     "dropped": dict(sum((Counter(r["dedup"]["dropped"]) for r in report.values()), Counter())),
                     "links": len(links.links),
                     "conditional": {"slots_on_several_choices": len(several),
                                     "choices": {t: ons for t, ons in sorted(several.items())}}}
    return harvest, report


def _seen(v: VD.Value) -> Seen:
    return Seen(v.value, v.calls, v.weight, v.last_seen, tuple(v.variants), tuple(v.sources))


def _slot_report(values: list, rep: VD.DedupReport, before: Optional[set], conventions: Any = None) -> dict:
    """Counts only: never a value."""
    sources = Counter(s for v in values for s in v.sources)
    entry = {"distinct": len(values), "dedup": rep.to_dict(), "sources": dict(sorted(sources.items())),
             "variants": sum(len(v.variants) for v in values), "words": _words((v.value for v in values), conventions)}
    if before is not None:
        entry["new"] = sum(VD.match_key(v.value) not in before for v in values)
    return entry


# --- what recordings may supply to generation (counts only) ---------------------------------------------

@dataclasses.dataclass(frozen=True)
class StatisticsRules:
    """When a recorded statistic is used. With no rule set (None) a stated rate and choice weights are USED as soon as
    the recordings hold one call that shows them (bd fix-0iuo.23 round 8, owner rule: "required arguments are stated
    unless the workflow's recordings show a rate, in which case that recorded rate is used"; a recorded share is evidence
    and nothing here weighs it against a prior). That default is the owner's policy, not a neutral setting; whether
    recordings shape the targets at all is ``generate.Options.recorded_targets``. Whatever the rule, a recorded
    statistic never removes a declared level or zeroes a declared value in the generated set (``generate._answer_targets``:
    the rule of succession where a recorded rate or share would). A caller who wants more evidence sets a rule (a policy
    of the caller, recorded in its manifest; nothing here was fitted on a data set):

    * ``max_rate_se``: a stated rate is used when its standard error at the worst case (a rate of one half) is at most
      this, that is with at least ``ceil(0.25 / max_rate_se**2)`` calls. None: at least one call.
    * ``choice_prior``: choice weights are the recorded shares smoothed with this many pseudo-calls per declared choice
      (zero recordings give uniform weights). None: the recorded shares as they are (no smoothing) when there is at
      least one recorded call of a declared choice, else uniform weights with ``used`` False.
    * ``max_shape_noise_tvd`` with ``word_buckets`` (increasing upper word-count bounds, ``measures.word_buckets``): a
      word-count distribution is a value-shape reference when the expected total variation of a sample of n from its
      own distribution over B buckets is at most this: ``n >= ceil(B / (4 * max_shape_noise_tvd**2))``
      (``measures.min_reference_for``)."""
    max_rate_se: Optional[float] = None
    choice_prior: Optional[float] = None
    max_shape_noise_tvd: Optional[float] = None
    word_buckets: Optional[tuple] = None

    @property
    def min_rate_calls(self) -> int:
        """The calls a recorded stated rate needs before it is used: ``ceil(0.25 / max_rate_se**2)``, or 1 with no rule."""
        return 1 if self.max_rate_se is None else math.ceil(0.25 / self.max_rate_se ** 2)


def recorded_statistics(state: Optional[HarvestState], declarations: Declarations,
                        rules: StatisticsRules = StatisticsRules()) -> dict:
    """What recordings may supply to generation, per command and declared argument, from the kept
    (non-held-out) calls of *state* (None: day zero, no recordings):

    * ``stated_rate``: ``{calls, stated, rate, used, min_calls}``: how often the argument is stated (given and
      not its default). ``used`` with at least ``rules.min_rate_calls`` calls (one with no rule).
    * ``choice_weights`` (a choice): ``{calls, counts, weights, used, prior}`` over the declared choices; uniform and
      ``used`` when at least one call of a declared choice is recorded (smoothed by ``rules.choice_prior``).
    * ``shape`` (a text slot): ``{n, words, chars, used, min_values}``: ``words`` per bucket of *buckets* (bucket
      triples of ``measures.word_buckets``; default the ones of ``rules.word_buckets``), else per word count;
      ``used`` only under ``rules.max_shape_noise_tvd`` with enough values.

    Counts, declared choice values and bucket labels only: never a recorded value. ``excluded_calls``: the calls of
    held-out records left out, by rule in ``excluded_by_rule``."""
    from . import measures as M   # noqa: PLC0415

    bounds = M.word_buckets(rules.word_buckets) if rules.word_buckets else None
    if rules.max_shape_noise_tvd is not None and bounds is None:
        raise ValueError("StatisticsRules.max_shape_noise_tvd needs word buckets (StatisticsRules.word_buckets)")
    min_shape = M.min_reference_for(bounds, rules.max_shape_noise_tvd) if rules.max_shape_noise_tvd is not None else None
    by_rule = {k[len("calls_excluded_"):]: v for k, v in sorted((state.reads if state else {}).items())
               if k.startswith("calls_excluded_")}
    out: dict = {"day_zero": state is None,
                 "rules": {**dataclasses.asdict(rules), "min_rate_calls": rules.min_rate_calls,
                           "min_shape_values": min_shape, "word_buckets": [b[0] for b in bounds] if bounds else None},
                 "excluded_calls": sum(by_rule.values()), "excluded_by_rule": by_rule, "commands": {}}
    for command, fields in sorted(declarations.fields_by_command.items()):
        rec = (state.calls.get(command) if state else None) or {"calls": 0, "args": {}}
        n = rec["calls"]
        args = {}
        for field in fields:
            a = rec["args"].get(field.name) or {"given": 0, "stated": 0, "values": {}, "words": {}, "chars": {}}
            entry: dict = {"stated_rate": {"calls": n, "stated": a["stated"],
                                           "rate": round(a["stated"] / n, 4) if n else None,
                                           "used": n >= rules.min_rate_calls,
                                           "min_calls": rules.min_rate_calls}}
            if field.kind == "choice" and field.choices:
                counts = {str(c): 0 for c in field.choices}
                for key, k in a["values"].items():
                    value = str(json.loads(key))
                    if value in counts:
                        counts[value] += k
                total = sum(counts.values())
                prior = rules.choice_prior if rules.choice_prior is not None else 0.0
                denom = total + prior * len(counts)
                weights = {c: round((k + prior) / denom, 6) if denom else round(1 / len(counts), 6)
                           for c, k in counts.items()}
                entry["choice_weights"] = {
                    "calls": total, "counts": counts, "weights": weights, "used": denom > 0,
                    "prior": ("none: the recorded shares (uniform when nothing is recorded)" if rules.choice_prior is None
                              else f"{prior} pseudo-call(s) per declared choice")}
            if field.is_slot and field.kind == "text":
                words = Counter()
                for wc, k in a["words"].items():
                    words[M.bucket_label(int(wc), bounds) if bounds else str(wc)] += k
                chars = [int(c) for c, k in a["chars"].items() for _ in range(k)]
                m = sum(words.values())
                entry["shape"] = {"n": m, "words": ({b[0]: words.get(b[0], 0) for b in bounds} if bounds
                                                    else dict(sorted(words.items(), key=lambda kv: int(kv[0])))),
                                  "chars": M.distribution(chars), "used": min_shape is not None and m >= min_shape,
                                  "min_values": min_shape,
                                  **({} if m else {"reason": "no reference"})}
            args[field.name] = entry
        out["commands"][command] = {"calls": n, "arguments": args}
    return out


def _heldout_report(state: HarvestState, exclude: Exclusions, heldout: frozenset, reads: Mapping[str, int]
                    ) -> tuple[dict, list[str]]:
    """Held-out counts by rule, and a warning for each held-out input given that matched no record."""
    matched = {k: len(v) for k, v in state.matched.items()}
    excluded = {"turns": {k[len("turns_excluded_"):]: v for k, v in sorted(reads.items())
                          if k.startswith("turns_excluded_")},
                "calls": {k[len("calls_excluded_"):]: v for k, v in sorted(reads.items())
                          if k.startswith("calls_excluded_")}}
    given = {"tasks": len(exclude.tasks), "traces": len(exclude.traces | exclude.turn_keys),
             "span_ids": len(exclude.span_ids), "texts": len(heldout)}
    warnings = []
    for kind, n in given.items():
        if n and not matched.get(kind):
            warnings.append(f"held-out {kind}: {n} given, none matched a recorded record (check the held-out file "
                            f"and its keys)")
    if exclude.since or exclude.until:
        if not excluded["turns"].get("window"):
            warnings.append("held-out time window: given, no recorded turn fell in it")
    return {"given": given, "matched": {k: matched.get(k, 0) for k in given}, "excluded": excluded}, warnings


def harvest_store(store_path: str | Path, out_dir: str | Path, declarations: Declarations, *,
                  confirmations: Optional[Confirmations] = None, exclude: Exclusions = Exclusions(),
                  heldout_texts: Iterable[str] = (), min_text_len: int = 1,
                  not_given: Optional[NotGiven] = None,
                  link_rules: VL.LinkRules = VL.LinkRules(), dedup_rules: VD.DedupRules = VD.DedupRules(),
                  statistics_rules: StatisticsRules = StatisticsRules(),
                  link_execution_arguments: bool = False, full: bool = False, allow_empty: bool = False,
                  root: Optional[str | Path] = None, require_ignored: bool = False) -> HarvestRun:
    """The one step a generator calls: check the store (the framework's own store module), read what is new, derive the
    links, rebuild and write, into *out_dir* (inside *root* when given): ``harvested.json`` (the ``build_pool``
    harvested tier), ``harvest_state.json`` (tallies), ``harvest_links.json`` (every link with its evidence, for
    review), ``harvest_report.json`` (counts per slot, no value), ``recorded_statistics.json`` (``recorded_statistics``)
    and ``links.md`` (``value_links.render_markdown``: counts only), plus ``PRIVATE_MARKER_FILE``.

    *declarations*: the workflow (``workflow_declarations`` / ``declarations_from_signatures``). *confirmations*: link
    confirmations, rejections and options and confirmed id fields / pairs / markers (default: the ones the
    declarations were built with). *exclude* / *heldout_texts*: the held-out records and request texts (module note).
    *link_rules* / *dedup_rules* / *statistics_rules*: the caller's policies, neutral by default (no derived link
    applied, no near-duplicate merge, no statistic used). *link_execution_arguments*: also list as proposed the output links of
    execution commands' slot arguments. *full*: drop the state and read the whole store. The store is opened
    read-only. ``HarvestRun.warnings`` lists what the caller must show."""
    contract = store_contract()
    reader = StoreReader(store_path)
    if confirmations is not None:
        declarations = declarations.with_confirmations(confirmations)
    conf = declarations.confirmations
    check_link_options(conf.link_options)
    ng = not_given if not_given is not None else NotGiven.from_framework()
    heldout = list(heldout_texts)
    requests = frozenset(k for k in (request_key(t) for t in heldout) if k)
    settings = HarvestSettings(exclude, ng, declarations, link_rules.contained_min_tokens,
                               link_rules.contained_min_chars, frozenset(contract["terminal_turn_statuses"]),
                               contract["call_id_attribute"], contract["ok_status"], contract["parts_artifact"],
                               requests, contract["_redacted"])
    out = private_dir(out_dir, root=root)
    ignored = git_ignored(out)
    warnings = []
    if ignored is False:
        if require_ignored:
            raise PrivacyError(f"{out} holds recorded values and git does not ignore it")
        warnings.append("the output directory holds recorded values and git does not ignore it")
    state_path = out / STATE_FILE
    state = None
    if state_path.exists() and not full:
        try:
            state = HarvestState.from_json(state_path.read_text(encoding="utf-8"))
        except (ValueError, KeyError):
            warnings.append("the harvest state is of another version: the whole store is read again")
            state = None
        if state is not None and state.digest != settings.digest():
            warnings.append("settings changed since the last harvest: the whole store is read again")
            state = None
    incremental = state is not None
    state = state or HarvestState(settings.digest())
    view, read = _read_store(reader, state, settings)
    orphans = reader.spans_without_turn()
    if not read.get("turns_in_store") and not allow_empty:
        raise EmptyHarvestError(f"{store_path} (schema v{reader.schema_version}) holds no turn record: nothing to "
                                "harvest; is it the workflow's store?")
    if incremental and not read.get("turns_tallied") and not read.get("turns_open"):
        warnings.append("no new turn since the last harvest")
    if read.get("recordings_under_older_span_contract"):
        warnings.append(f"{read['recordings_under_older_span_contract']} turn(s) hold spans but none under the current "
                        f"span contract's names (no {contract['span']} span): recordings written under an older span "
                        "contract; re-record. The harvest continues without those recordings (execution arguments "
                        "come from spans; a store written before the rename is not read).")
    if orphans:
        warnings.append(f"{orphans} {contract['span']} span(s) have no turn record and were not read")
    planning = {r["cmd"] for r in view.runs}
    links = derive_store_links(view, declarations, link_rules=link_rules, confirmations=conf,
                               link_execution_arguments=link_execution_arguments)
    previous = None
    if (out / HARVESTED_FILE).exists():
        try:
            previous = Harvest.from_json((out / HARVESTED_FILE).read_text(encoding="utf-8"))
        except (ValueError, KeyError):
            warnings.append("the previous harvested file could not be read: every value counts as new")
    harvest, slots = build_harvest(view, links, declarations=declarations, exclude_in_texts=heldout,
                                   min_text_len=min_text_len, dedup_rules=dedup_rules, previous=previous,
                                   link_options=conf.link_options, not_given=ng)
    stats = recorded_statistics(view, declarations, statistics_rules)
    heldout_report, heldout_warnings = _heldout_report(view, exclude, requests, view.reads)
    heldout_report["values_written_in_heldout_texts"] = harvest.stats["dropped"].get("written in a held-out text", 0)
    heldout_report["values_only_in_excluded"] = harvest.stats["values_only_in_excluded"]
    warnings += heldout_warnings
    by_kind = Counter(f"{VL.link_kind(l.rule, l.source, l.mark)} {s}" for s, ls in
                      (("applied", links.links), ("proposed", links.proposed)) for l in ls)
    undeclared = sorted({c for c in view.calls} - set(declarations.fields_by_command))
    stat = Path(store_path).stat()
    report = {"store_schema": reader.schema_version,
              "framework": {k: v for k, v in contract.items() if not k.startswith("_")}, "incremental": incremental,
              "read": read, "spans_without_turn": orphans,
              "span_contract": {"name": contract["span"], "version": contract["span_contract_version"],
                                "recordings": ("older_contract" if read.get("recordings_under_older_span_contract")
                                               else "current_or_none"),
                                "reason": ("recordings written under an older span contract; re-record"
                                           if read.get("recordings_under_older_span_contract") else None)},
              "store": {"bytes": stat.st_size, "modified": _iso(int(stat.st_mtime * 1e9))},
              "warnings": warnings,
              "planning_runs": dict(sorted(Counter(r["cmd"] for r in view.runs).items())),
              "reads": dict(sorted(view.reads.items())), "turns_tallied": len(state.done),
              "declarations": dict(declarations.origin), "undeclared_commands_read": len(undeclared),
              "heldout": heldout_report,
              "rules": {"links": dataclasses.asdict(link_rules), "dedup": dataclasses.asdict(dedup_rules),
                        "statistics": dataclasses.asdict(statistics_rules), "min_text_len": min_text_len},
              "links": {"kept": len(links.links), "conditional": sum(bool(l.condition) for l in links.links),
                        "below_rules": len(links.below_rules), "rejected": len(links.rejected),
                        "unsupported": len(links.unsupported), "proposed": len(links.proposed),
                        "union": sum(l.mark == VL.UNION for l in links.links),
                        "ambiguous": sum(b.get("kind") == VL.AMBIGUOUS for b in links.below_rules),
                        "by_kind": dict(sorted(by_kind.items()))},
              "conditional": harvest.stats["conditional"],
              "proposed_id_fields": proposed_id_fields(view, declarations),
              "values_only_in_excluded": harvest.stats["values_only_in_excluded"],
              "not_given": ng.describe(),
              "privacy": {"marker": PRIVATE_MARKER_FILE, "git_ignored": ignored},
              "slots": slots}
    paths = {}
    for name, text in ((HARVESTED_FILE, harvest.to_json()), (STATE_FILE, state.to_json()),
                       (LINKS_FILE, links.to_json()),
                       (REPORT_FILE, json.dumps(report, indent=1, sort_keys=True, ensure_ascii=False)),
                       (STATISTICS_FILE, json.dumps(stats, indent=1, sort_keys=True, ensure_ascii=False)),
                       (LINKS_MD_FILE, VL.render_markdown(links, slots=slots, commands=sorted(planning) or None))):
        paths[name] = write_private(out, name, text)
    return HarvestRun(harvest, links, report, paths, stats, warnings)


def harvest_workflow(store_path: Optional[str | Path], workflow_folder: str | Path, out_dir: str | Path, *,
                     exclude: Exclusions = Exclusions(), heldout_texts: Iterable[str] = (), conventions: Any = None,
                     **options: Any) -> HarvestRun:
    """``harvest_store`` for a workflow folder: its ``workflow_declarations`` (with its confirmations file and the
    run's *conventions*) and its store (*store_path* None: ``default_store_path``). *options*: ``harvest_store``'s
    keyword arguments."""
    declarations = workflow_declarations(workflow_folder, conventions)
    store = Path(store_path) if store_path is not None else default_store_path(workflow_folder)
    return harvest_store(store, out_dir, declarations, exclude=exclude, heldout_texts=heldout_texts, **options)


def proposed_id_fields(state: HarvestState, declarations: Declarations) -> list[dict]:
    """Output fields whose values a later step of a turn passed verbatim as a parameter, that the workflow does
    not declare as id fields: proposals for the confirmations file (names and counts only)."""
    found = []
    for field, params in sorted(state.handoffs.items()):
        if field in declarations.id_fields:
            continue
        turns = set().union(*params.values()) if params else set()
        found.append({"field": field, "turns": len(turns), "used_by": sorted(params)})
    return found


def derive_store_links(state: HarvestState, declarations: Declarations, *,
                       link_rules: VL.LinkRules = VL.LinkRules(), confirmations: Optional[Confirmations] = None,
                       link_execution_arguments: bool = False) -> VL.LinkSet:
    """``value_links.derive_links`` over a harvest state, as ``harvest_store`` calls it (with
    ``build_harvest``, a caller can rebuild in memory with other confirmations)."""
    conf = confirmations or Confirmations()
    fields = declarations.fields_by_command
    slot_args = {c: [f.name for f in fs if f.is_slot] for c, fs in fields.items()} if fields else None
    choices = {c: sorted(f.name for f in fs if f.kind == "choice") for c, fs in fields.items()}
    choices = {c: a for c, a in choices.items() if a}
    declared = {f"{c}.{f.name}": list(f.sources) for c, fs in fields.items() for f in fs if f.is_slot and f.sources}
    planning = {r["cmd"] for r in state.runs}
    execution_targets = [f"{c}.{f.name}" for c, fs in fields.items() if c not in planning
                         for f in fs if f.is_slot] if link_execution_arguments else []
    ids = declarations.id_fields
    resolved = {p: {u: len(ts) for u, ts in us.items() if u in ids} for p, us in state.resolved.items()}
    pairs = {**{f: f for f in ids}, **declarations.pairs}
    return VL.derive_links(state.runs, state.echo, state.param_values, slot_args=slot_args, choice_args=choices,
                           declared=declared, execution_targets=execution_targets, callees=declarations.callees,
                           rules=link_rules, confirmed=conf.confirmed, rejected=conf.rejected,
                           contained=state.contained,
                           accepts=_field_accepts(state, fields, link_rules) if fields else None,
                           pairs=pairs, resolved={p: us for p, us in resolved.items() if us})


def _field_accepts(state: HarvestState, fields_by_command: Mapping[str, Any], rules: VL.LinkRules):
    """``accepts(target, source)`` for ``derive_links``: whether the target argument's own field takes at
    least ``rules.accept_share`` of the source's recorded values (None: no field or no value)."""
    from .value_pool import accepts   # noqa: PLC0415

    def check(target: str, source: str) -> Optional[bool]:
        command, arg = target.rsplit(".", 1)
        field = next((f for f in fields_by_command.get(command, ()) if f.name == arg), None)
        kind, ref = source.split(":", 1)
        if kind == "argument":
            c, a = ref.rsplit(".", 1)
            records = state.arguments.get(c, {}).get(a, {})
        else:
            records = state.outputs.get(ref, {})
        values = [r["value"] for r in records.values()]
        if field is None or not values:
            return None
        return sum(accepts(field, v) for v in values) / len(values) >= rules.accept_share
    return check


def harvested_conditional(fields: Iterable[Any], conditional: Mapping[str, tuple[str, Mapping[str, Iterable[Any]]]]
                          ) -> dict:
    """``Pool.conditional`` entries of the harvested tier: ``{argument: (choice, {value: [PoolValue]})}``
    from ``Harvest.conditional_for(command)``, every value checked against its field."""
    from .value_pool import HARVESTED, REFUSED as _REFUSED, PoolValue, coerced, plain as _plain   # noqa: PLC0415

    ng = _framework_not_given()
    by_name = {f.name: f for f in fields}
    found = {}
    for arg, (on, by_value) in conditional.items():
        field = by_name.get(arg)
        if field is None or not field.is_slot:
            continue
        lists = {}
        for level, values in by_value.items():
            kept = {}
            for value in values:
                read = coerced(field, value)
                if read is _REFUSED or not is_given(read, ng) or (field.has_default and read == field.default):
                    continue
                kept.setdefault(repr(_plain(read)), PoolValue(read, HARVESTED))
            if kept:
                lists[str(level)] = list(kept.values())
        if lists:
            found[arg] = (on, lists)
    return found
