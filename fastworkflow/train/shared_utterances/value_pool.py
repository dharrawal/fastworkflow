"""The values a slot is filled from, each with its source (bd fix-0iuo.2).

A new workflow has no recorded use, so the pool is built in tiers and works without the
``harvested`` one, which comes first when it exists (a real value wins over the same value
from another tier and is listed before it):

0. ``harvested``: values recorded from use, supplied by the caller once there are any.
1. ``declared``: the field's own pydantic ``examples``.
2. ``constraint``: values made from what a NUMBER or DATE field declares: numbers inside its bounds, dates (and times)
   inside its bounds or the window its declared examples span. Never text: a text field's ``pattern`` describes the
   shape a value must have, not a realistic value, so no value is sampled from it (the proposer's prompt carries it).
3. ``output``: the examples of an ``Output`` field of another command that feeds this input, as the field declares it
   (``from_command_output``); no name matching.
4. ``proposed``: values a model proposed for the field from its description (the caller
   supplies them: this module makes no model call).

A label built by filling a slot is right whatever the value is; the tiers decide only how
varied and how realistic the requests are. Every value is checked against the field before it is kept (its type, bounds
and, for a text field, its declared ``pattern`` matched against the WHOLE value, the runtime's rule), and keeps the first
tier that gave it. A value equal to the field's declared default is never kept (it would read as "not given"); a value
the runtime reads as "not given" by its own rule (its not-given text, marker or number: ``fill.given_value``, the
framework's ``is_given_value``) is skipped where the label is made (``fill.fill_phrasing``), so building a pool needs no
framework. What a field lacks is reported in ``Pool.notes``.
"""
from __future__ import annotations

import dataclasses
import datetime
import decimal
import json
import math
import random
from typing import Annotated, Any, Iterable, Mapping, Optional, Sequence

from pydantic import TypeAdapter, ValidationError

from .fields import DATE, DATETIME, FLOAT, INT, TEXT, FieldSpec

DECLARED, CONSTRAINT, OUTPUT, PROPOSED, HARVESTED = "declared", "constraint", "output", "proposed", "harvested"
#: The tier of a value taken from a jointly proposed record (``Pool.records``, ``value_proposals.suggest_records``).
RECORD = "proposed_record"
TIERS = (HARVESTED, DECLARED, CONSTRAINT, OUTPUT, PROPOSED)
#: ``Pool.notes`` identifier of per-choice lists ``merge_conditional`` did not add because the argument already depends
#: on another choice (``<identifier>:<that other choice>``).
CONDITIONAL_ON_OTHER_CHOICE = "conditional_lists_on_other_choice_not_used"
POOL_VERSION = 1


@dataclasses.dataclass(frozen=True)
class PoolValue:
    value: Any
    tier: str


@dataclasses.dataclass
class Pool:
    """``{argument name: [PoolValue, ...]}`` for the slot arguments of one command.

    ``conditional`` holds values that depend on a choice argument:
    ``{argument: (choice argument, {choice value: [PoolValue, ...]})}``. Such an argument is filled ONLY from the list of
    the choice value the request means (``effective_choice``): the stated value, or, when the choice is absent, its
    DEFAULT (``choice_defaults``), whose label the row will carry. With no list for that value the argument has no value
    for the pattern (the fill counts an empty pool and makes no row): a value proposed or declared for another choice
    value, or for no value at all, is never written under a label it does not belong to."""
    values: dict[str, list[PoolValue]]
    conditional: dict[str, tuple[str, dict[str, list[PoolValue]]]] = dataclasses.field(default_factory=dict)
    #: ``{argument: why}`` for a slot argument that can hold no value at all (its bounds leave none); not in ``to_json``.
    problems: dict[str, str] = dataclasses.field(default_factory=dict)
    #: ``{argument: [note, ...]}``: what the pool builder could not do or fell back to for an argument (no value at all,
    #: a regex sample used as a last resort, a one-sided bound or a date with no window, values refused by count); not in
    #: ``to_json``.
    notes: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    #: Coherent records proposed jointly for one command (``value_proposals.suggest_records``): ``[{argument:
    #: PoolValue}]``; a fill whose slots a record covers takes all of them from one record (``fill._choose``).
    records: list = dataclasses.field(default_factory=list)
    #: ``{choice argument: its declared default, as text}`` for the choice arguments that have one (``build_pool``).
    choice_defaults: dict[str, str] = dataclasses.field(default_factory=dict)

    def effective_choice(self, name: str, pattern: Any) -> Optional[tuple[str, Optional[str]]]:
        """``(choice, value)`` for an argument whose values depend on a choice (``conditional``): the value the pattern
        states, or the choice's default when the pattern leaves it absent (None when it has no default). None for an
        argument that depends on no choice, or with no pattern."""
        cond = self.conditional.get(name)
        if cond is None or pattern is None:
            return None
        on = cond[0]
        try:
            level = pattern[on]
        except KeyError:
            return None
        if level.state == "value":
            return on, str(level.value)
        return on, self.choice_defaults.get(on)

    def values_for(self, name: str, pattern: Any = None) -> list[PoolValue]:
        """The values to fill argument *name* of *pattern* from (see the class doc)."""
        effective = self.effective_choice(name, pattern)
        if effective is not None:
            _on, value = effective
            return list(self.conditional[name][1].get(value) or []) if value is not None else []
        return self.values.get(name) or []

    def condition_of(self, name: str, pattern: Any) -> Optional[str]:
        """``"<choice>=<value>"`` when *name* of *pattern* is filled from a conditional list (the stated value's, or the
        default's when the choice is absent), else None."""
        effective = self.effective_choice(name, pattern)
        if effective is None or effective[1] is None or not self.conditional[name][1].get(effective[1]):
            return None
        return f"{effective[0]}={effective[1]}"

    def thin(self) -> dict[str, int]:
        """The slot arguments with no value at all (0 each)."""
        return {name: 0 for name, found in self.values.items() if not found}

    def needs_proposals(self, fields: Sequence[FieldSpec]) -> dict[str, int]:
        """The slot arguments a caller asks the proposer for (``value_proposals.suggest_records``), each with 0: those
        with no value of their own beyond the field's DECLARED examples (and every per-choice example): declared examples
        are shown to the proposer as shape evidence and listed as values not to repeat, so they never make a field varied;
        a lone constraint value (a one-sided bound gives only the bound) is no variety either. Fields of *fields* that are
        not in the pool are not named. The rule has no threshold: one value of its own is enough to stop asking."""
        declared = {f.name: {repr(_plain(coerced(f, e))) for e in f.examples} for f in fields}
        out = {}
        for name, found in self.values.items():
            mine = declared.get(name, set())
            lone_bound = sum(v.tier == CONSTRAINT for v in found) == 1   # a bare bound (0 for ge=0) is no variety
            if not any(repr(_plain(v.value)) not in mine and not (lone_bound and v.tier == CONSTRAINT) for v in found):
                out[name] = 0
        return out

    def by_tier(self) -> dict[str, dict[str, int]]:
        return {name: {tier: sum(v.tier == tier for v in found) for tier in TIERS
                       if any(v.tier == tier for v in found)}
                for name, found in self.values.items()}

    def to_json(self) -> str:
        body = {"version": POOL_VERSION, "values": {
            name: [{"value": _plain(v.value), "tier": v.tier} for v in found]
            for name, found in self.values.items()}}
        if self.conditional:
            body["conditional"] = {name: {"on": on, "values": {
                choice: [{"value": _plain(v.value), "tier": v.tier} for v in found]
                for choice, found in by_value.items()}} for name, (on, by_value) in self.conditional.items()}
        return json.dumps(body, indent=1, sort_keys=True)


def plain(value: Any) -> Any:
    """*value* as JSON can hold it: a date or datetime as its ISO text, anything else as it is (the one such rule of the
    package; ``fill``, ``probe`` and ``harvest`` call it)."""
    return value.isoformat() if isinstance(value, (datetime.date, datetime.datetime, datetime.time)) else value


_plain = plain

#: What ``coerced`` answers for a value the field would not take (a public sentinel: ``fill``, ``harvest`` and
#: ``value_proposals`` compare with it).
REFUSED = object()
_REFUSED = REFUSED

def written_date_formats(field: FieldSpec) -> tuple[str, ...]:
    """The forms of the field's conventions (``FieldSpec.conventions``: ``Conventions.date_formats``, or
    ``datetime_formats()`` for a datetime field; only a form that reproduces an author's own example exactly is ever
    used, so the table decides what can be recognised, never what is written) that the field's declared TEXT examples
    are written in: the fewest forms that reproduce every example that any form reproduces exactly, each time the form
    reproducing the most examples not covered yet (the earlier in the list on a tie: an example such as "03/01/2025" that
    two forms read is ambiguous on its own). () for another kind or when no example is reproduced."""
    if field.kind not in (DATE, DATETIME):
        return ()
    examples = [e for e in field.examples if isinstance(e, str) and e.strip()]
    reads: dict[str, set] = {}
    conventions = field.conventions
    for fmt in (conventions.datetime_formats() if field.kind == DATETIME else conventions.date_formats):
        for i, e in enumerate(examples):
            try:
                if datetime.datetime.strptime(e, fmt).strftime(fmt) == e:
                    reads.setdefault(fmt, set()).add(i)
            except ValueError:
                continue
    left = set().union(*reads.values()) if reads else set()
    chosen: list[str] = []
    while left:
        best = max(reads, key=lambda f: len(reads[f] & left))      # max keeps the first on a tie
        chosen.append(best)
        left -= reads[best]
    return tuple(chosen)


def _read_written_date(field: FieldSpec, text: str) -> Any:
    """*text* read in one of the field's own written forms (``written_date_formats``), as a date (datetime for a datetime
    field), or ``_REFUSED``."""
    for fmt in written_date_formats(field):
        try:
            made = datetime.datetime.strptime(text, fmt)
        except ValueError:
            continue
        return made if field.kind == DATETIME else made.date()
    return _REFUSED


def coerced(field: FieldSpec, value: Any) -> Any:
    """*value* as the field itself reads it (``"20"`` is 20 for a number), or ``_REFUSED`` when the field would not take
    it: its type or bounds refuse it (pydantic's own validation), an empty text, or a text that does not match the field's
    declared ``pattern`` as a WHOLE (``re.fullmatch``: the runtime's rule, ``fastworkflow.parameters.rules
    .pattern_refusal``; pydantic's own pattern check only searches). Only a validation error means "not a value"; any
    other exception (an annotation pydantic cannot build a validator for) is raised. A date or datetime written in one
    of the field's own example forms (``written_date_formats``: "03/01/2025" when the examples write dates so) is read
    in that form."""
    annotation = Annotated[(field.annotation, *field.metadata)] if field.metadata else field.annotation
    try:
        read = TypeAdapter(annotation).validate_python(value)
    except (ValidationError, ValueError, TypeError):
        written = _read_written_date(field, value.strip()) if isinstance(value, str) else _REFUSED
        if written is _REFUSED:
            return _REFUSED
        try:
            read = TypeAdapter(annotation).validate_python(written)
        except (ValidationError, ValueError, TypeError):
            return _REFUSED
    if read is None or (field.kind == TEXT and not str(read).strip()):
        return _REFUSED
    if field.pattern and isinstance(read, str) and _pattern_refusal(field, read):
        return _REFUSED
    return read


def _pattern_refusal(field: FieldSpec, value: str) -> Optional[str]:
    """The framework's verdict on *value* against *field*'s declared pattern (``fastworkflow.parameters.rules
    .pattern_refusal``: the WHOLE value, a compiled pattern's flags kept), read from the field's own ``FieldInfo``; a spec
    built without one is given a ``FieldInfo`` that declares only its pattern."""
    from pydantic import Field   # noqa: PLC0415
    from .fields import framework_function   # noqa: PLC0415
    refusal = framework_function("fastworkflow.parameters.rules", "pattern_refusal")
    info = field.info if field.info is not None else Field(pattern=field.pattern)
    return refusal(field.name, info, value)


def accepts(field: FieldSpec, value: Any) -> bool:
    """Whether *value* is one the field itself would take."""
    return coerced(field, value) is not _REFUSED


def _example_values(field: FieldSpec) -> list[Any]:
    """The field's declared examples as the field reads them (refused ones left out)."""
    return [v for v in (coerced(field, e) for e in field.examples) if v is not _REFUSED]


def from_constraints(field: FieldSpec, rng: random.Random, count: int, *, notes: Optional[list] = None) -> list[Any]:
    """Values made from what a number or date field declares; [] when it declares nothing to make them from (and for a
    text field: see the module doc). What could not be made is appended to *notes*.

    *count*: how many values (the caller's, ``generate``: the fills one pattern can take). A number with both bounds gets
    values inside them. A number with ONE bound reaches as far past it as the field's farthest declared example; with no
    example the bound alone is the value (noted). A number with no bound gets none (its values come from examples,
    outputs, proposals or recordings). A date or datetime field gets days inside its declared bounds (``ge``/``le`` of
    dates), else inside the span of its declared examples; with neither, none (noted). A datetime value has a time of
    day (whole minutes)."""
    notes = notes if notes is not None else []
    if field.kind in (INT, FLOAT):
        if field.low is None and field.high is None:
            return []
        if field.bounds_problem:
            return []          # no value at all: ``build_pool`` reports it in ``Pool.problems``
        low, high = field.low, field.high
        if low is None or high is None:
            bound = low if low is not None else high
            examples = [float(v) for v in _example_values(field)]
            span = max((abs(e - bound) for e in examples), default=0)
            if not span:
                notes.append("one_bound_no_example")
            low, high = (bound, bound + span) if field.low is not None else (bound - span, bound)
        if field.kind == INT:
            low_i, high_i = math.ceil(low), math.floor(high)
            ends = [low_i, high_i]
            return _unique([*ends, *(rng.randint(low_i, high_i) for _ in range(count * 4))])[:count]
        low, high = float(low), float(high)
        step, digits = _float_grain(field)
        ends = [x for x, excl in ((low, field.low_exclusive), (high, field.high_exclusive)) if not excl
                and (step is None or _on_step(x, step))]

        def draw() -> float:
            x = rng.uniform(low, high)
            if step is not None:
                x = round(x / step) * step
            return round(x, digits) if digits is not None else x
        inside = (draw() for _ in range(count * 4))
        return _unique([*ends, *(x for x in inside if _within(field, x))])[:count]
    if field.kind in (DATE, DATETIME):
        window = _date_window(field)
        if window is None:
            notes.append("date_without_window")
            return []
        first, last = (_as_date(w) for w in window)
        days = (last - first).days
        made = []
        for _ in range(count):
            day = first + datetime.timedelta(days=rng.randrange(0, days + 1))
            if field.kind == DATETIME:
                made.append(datetime.datetime.combine(day, datetime.time(rng.randrange(24), rng.randrange(60))))
            else:
                made.append(day)
        return [v for v in _unique(made) if coerced(field, v) is not _REFUSED]
    return []


def _decimals(value: Any) -> int:
    """The decimal places a number is written with (its shortest round-trip text; 0 for a whole number)."""
    exponent = decimal.Decimal(repr(float(value))).normalize().as_tuple().exponent
    return max(0, -int(exponent))


def _float_grain(field: FieldSpec) -> tuple[Optional[float], Optional[int]]:
    """``(step, decimal places)`` of the values made for a float field, from its declarations (bd fix-0iuo.24 M6): a
    declared ``multiple_of`` is the step and its own decimal places the rounding; else a declared ``decimal_places``;
    else the most decimal places among its declared examples; else no step and no rounding (``(None, None)``)."""
    step = next((getattr(m, "multiple_of", None) for m in field.metadata if getattr(m, "multiple_of", None)), None)
    if step:
        return float(step), _decimals(step)
    places = next((getattr(m, "decimal_places", None) for m in field.metadata
                   if getattr(m, "decimal_places", None) is not None), None)
    if places is not None:
        return None, int(places)
    examples = _example_values(field)
    if examples:
        return None, max(_decimals(e) for e in examples)
    return None, None


def _on_step(x: float, step: float) -> bool:
    return math.isclose(round(x / step) * step, x, rel_tol=0, abs_tol=1e-9)


def _as_date(value: Any) -> datetime.date:
    return value.date() if isinstance(value, datetime.datetime) else value


def _date_window(field: FieldSpec) -> Optional[tuple]:
    """``(first, last)`` from the field's declared date bounds, else from the span of its declared examples; None."""
    if isinstance(field.low, datetime.date) and isinstance(field.high, datetime.date):
        return field.low, field.high
    days = [_as_date(v) for v in _example_values(field) if isinstance(v, datetime.date)]
    return (min(days), max(days)) if days else None


def _within(field: FieldSpec, x: float) -> bool:
    """Whether *x* is inside the field's declared bounds, each inclusive or exclusive as declared."""
    if field.low is not None and (x < field.low or (field.low_exclusive and x == field.low)):
        return False
    return not (field.high is not None and (x > field.high or (field.high_exclusive and x == field.high)))


def from_outputs(field: FieldSpec, outputs: Mapping[str, Any]) -> list[Any]:
    """Examples of the ``Output`` fields that feed *field*, as it declares them (``from_command_output``, read into
    ``FieldSpec.sources`` as ``"Context/command.output_field"``). *outputs* is ``{"Context/command": its
    Signature.Output model}``. An undeclared output is never used (no name matching)."""
    found: list[Any] = []
    for name, model in outputs.items():
        for out_name, info in (getattr(model, "model_fields", None) or {}).items():
            if f"{name}.{out_name}" not in field.sources:
                continue
            for example in info.examples or ():
                found.extend(example if isinstance(example, (list, tuple)) else [example])
    return found


def build_pool(fields: Sequence[FieldSpec], *, constraint_values: int, outputs: Optional[Mapping[str, Any]] = None,
               proposed: Optional[Mapping[str, Iterable[Any]]] = None,
               harvested: Optional[Mapping[str, Iterable[Any]]] = None, seed: int = 0) -> Pool:
    """The pool of every slot argument in *fields*. *proposed* and *harvested* are ``{argument name: values}`` from a
    model and from recorded use; both may be absent. *constraint_values*: how many values the constraint tier makes per
    field (``from_constraints``). A value equal to the field's declared default is never kept. A slot argument whose
    declared bounds leave no value gets an empty list and is named in ``Pool.problems``. Every argument left with no
    value is noted (``Pool.notes``, an identifier)."""
    pool: dict[str, list[PoolValue]] = {}
    problems: dict[str, str] = {}
    notes: dict[str, list[str]] = {}
    for field in fields:
        if not field.is_slot:
            continue
        rng = random.Random(f"{seed}:{field.name}")
        mine: list[str] = []
        tiers = ((HARVESTED, (harvested or {}).get(field.name, ())),
                 (DECLARED, field.examples),
                 (CONSTRAINT, from_constraints(field, rng, constraint_values, notes=mine)),
                 (OUTPUT, from_outputs(field, outputs or {})),
                 (PROPOSED, (proposed or {}).get(field.name, ())))
        kept = _keep_values(field, tiers)
        if not kept:
            mine.append("no_value")
        pool[field.name] = list(kept.values())
        if field.bounds_problem:
            problems[field.name] = field.bounds_problem
        if mine:
            notes[field.name] = mine
    defaults = {f.name: str(f.default) for f in fields if f.kind == "choice" and f.has_default and f.default is not None}
    return Pool(pool, declared_conditional(fields), problems=problems, notes=notes, choice_defaults=defaults)


def _keep_values(field: FieldSpec, tiers) -> dict[str, PoolValue]:
    kept: dict[str, PoolValue] = {}
    for tier, candidates in tiers:
        for value in candidates:
            value = coerced(field, value)
            if value is _REFUSED or (field.has_default and value == field.default):
                continue   # the default is what an absent argument is, never a value to write
            kept.setdefault(repr(_plain(value)), PoolValue(value, tier))
    return kept


def declared_conditional(fields: Sequence[FieldSpec]) -> dict[str, tuple[str, dict[str, list[PoolValue]]]]:
    """``Pool.conditional`` entries of the DECLARED tier from the fields' per-choice examples (``FieldSpec.examples_by``,
    bd fix-0iuo.16): ``{argument: (choice, {choice value: [PoolValue(value, "declared")]})}``, every value checked against
    its field like any pool value (a value the field refuses, or its declared default, is left out). {} for
    fields that declare none. ``build_pool`` puts them in the pool it returns; a caller that assembles the conditional
    lists itself adds proposed or harvested lists with ``merge_conditional``."""
    found: dict[str, tuple[str, dict[str, list[PoolValue]]]] = {}
    for field in fields:
        if not field.is_slot or not field.examples_by:
            continue
        on, entries = field.examples_by
        lists: dict[str, list[PoolValue]] = {}
        for choice_value, examples in entries:
            kept = _keep_values(field, ((DECLARED, examples),))
            if kept:
                lists[str(choice_value)] = list(kept.values())
        if lists:
            found[field.name] = (on, lists)
    return found


def merge_conditional(pool: Pool, lists: Mapping[str, tuple[str, Mapping[str, Sequence[PoolValue]]]]) -> Pool:
    """Add per-choice *lists* (``{argument: (choice, {choice value: [PoolValue]})}``) to *pool*'s conditional lists, in
    place, and return it. Each merged list is in tier order (``TIERS``: harvested, declared, constraint, output, proposed),
    each tier in the order it came, a value kept once with its first tier in that order. An argument already conditional
    on ANOTHER choice keeps its own condition (the added lists are not used for it, and ``Pool.notes`` says so:
    ``CONDITIONAL_ON_OTHER_CHOICE``)."""
    rank = {tier: i for i, tier in enumerate(TIERS)}
    for arg, (on, by_value) in lists.items():
        have = pool.conditional.get(arg)
        if have is not None and have[0] != on:     # counted, never silent (bd fix-0iuo.24 M15)
            pool.notes.setdefault(arg, []).append(f"{CONDITIONAL_ON_OTHER_CHOICE}:{on}")
            continue
        merged = {k: list(v) for k, v in (have[1] if have else {}).items()}
        for level, values in by_value.items():
            both = [*merged.get(str(level), ()), *values]
            ordered = sorted(range(len(both)), key=lambda i: (rank.get(both[i].tier, len(rank)), i))
            kept: dict[str, PoolValue] = {}
            for i in ordered:
                kept.setdefault(repr(_plain(both[i].value)), both[i])
            merged[str(level)] = list(kept.values())
        pool.conditional[arg] = (on, merged)
    return pool


def _unique(values: Iterable[Any]) -> list[Any]:
    seen: dict[str, Any] = {}
    for value in values:
        seen.setdefault(repr(value), value)
    return list(seen.values())
