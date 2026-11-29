"""The value patterns of a command, enumerated in code (bd fix-0iuo.1; round 11, bd fix-0iuo.25).

A pattern (an answer SHAPE of the command) says, for every argument, what one request does with it:

- a slot argument (text, number, date) is ``SLOT`` (the request writes a value; the generator
  fills it later from the value pool) or ``ABSENT`` (the request does not give it);
- a wording argument (a choice or a flag) is ``ABSENT`` or one of its values, which the
  request's wording must express.

``ABSENT`` is enumerated for every argument, required and optional alike (round 11): the framework asks the user for a
missing required value at run time, so "required argument not given" is an answer shape of every workflow. Such a row's
label is what the framework extractor's prompt tells it to return for an unmentioned argument
(``FieldSpec.extraction_default``, ``labels``); ``not_given_arguments`` names every absent argument on every row. A
required argument whose extraction default is None (a choice, a flag, a date) gives a null target, which is what the
prompt says; ``drop_null_required`` (a caller option, off by default) leaves those patterns out, and ``implied_sources``
makes such patterns available for rows that IMPLY a choice only. ``required_absent`` names the required arguments a
pattern holds absent (the writer is told to leave them unsaid; the plan gives such a pattern its minimum only).

A flag has three levels too: ``ABSENT`` (the request says nothing about it; the framework extractor's instruction for a
``bool`` is "True only when the request asks for it", so an unsaid flag is its default) and each of its two values written
in words. A value equal to the argument's default is NOT stated (``stated_names``: the framework's
``parameters.check.is_given_value``, the one definition of "stated" the generator uses everywhere).

A command with no argument gets one plain pattern (its rows are intent rows; their label holds no argument).

The plan is the FULL product of every argument's levels (``enumerate_patterns``), opened by the plainest pattern and
every single-argument variation of it. Only when the CALLER gives a budget (``max_patterns``,
``generate.Options.max_patterns``; one default, None: no budget) and a command's product exceeds it, the plan is the
plainest pattern and every single-argument variation (never cut), then a 2-wise cover, then a 3-wise cover (seeded
greedy passes over the level pairs, then triples, the earlier groups leave uncovered), cut at the budget; what was left
out is reported (``enumerate_patterns(report=)``: the patterns, the declared levels, level pairs and triples no kept
pattern holds). The same command and seed give the same patterns. How many phrasings each pattern gets is planned by the
driver (``generate.plan_phrasings``).
"""
from __future__ import annotations

import ast
import dataclasses
import itertools
import math
import random
import re
from typing import Any, Collection, Optional, Sequence

from .fields import CHOICE, FLAG, FieldSpec


ABSENT, SLOT, VALUE = "absent", "slot", "value"

@dataclasses.dataclass(frozen=True)
class Level:
    state: str            # ABSENT, SLOT or VALUE
    value: Any = None     # the choice or flag value, for VALUE

    def __repr__(self) -> str:
        return self.state if self.state != VALUE else f"={self.value!r}"


@dataclasses.dataclass(frozen=True)
class Pattern:
    levels: tuple[tuple[str, Level], ...]     # (argument name, level), in field order

    def __getitem__(self, name: str) -> Level:
        return dict(self.levels)[name]

    def stated(self) -> list[str]:
        return [name for name, level in self.levels if level.state != ABSENT]

    def key(self) -> str:
        """A stable text id of the pattern, for caches."""
        return "|".join(f"{name}{level!r}" if level.state == VALUE else f"{name}:{level.state}"
                        for name, level in self.levels)

    @staticmethod
    def from_key(key: str) -> "Pattern":
        """The pattern a ``key()`` was made from. Raises ``ValueError`` when the text is not a key
        or does not read back to the same key (a choice value that itself contains ``|name=``)."""
        levels, at = [], 0
        while at < len(key):
            head = re.compile(r"(\w+)(?::(absent|slot)(?:\||$)|=)").match(key, at)
            if not head:
                raise ValueError(f"not a pattern key: {key!r}")
            if head.group(2):
                levels.append((head.group(1), Level(head.group(2))))
                at = head.end()
                continue
            # a value runs to the first "|" after which the text parses; a value may itself hold "|"
            ends = [m.start() for m in _KEY_PART_BREAK.finditer(key, head.end())] + [len(key)]
            for end in ends:
                try:
                    value = ast.literal_eval(key[head.end():end])
                except (ValueError, SyntaxError):
                    continue
                levels.append((head.group(1), Level(VALUE, value)))
                at = end + 1
                break
            else:
                raise ValueError(f"not a pattern key: {key!r}")
        pattern = Pattern(tuple(levels))
        if pattern.key() != key:
            raise ValueError(f"pattern key does not read back: {key!r}")
        return pattern


#: Where one argument's part of a key ends: a ``|`` followed by the next ``name:state`` or ``name=``.
_KEY_PART_BREAK = re.compile(r"\|(?=\w+(?::(?:absent|slot)(?:\||$)|=))")


def levels_of(field: FieldSpec, *, held_absent: bool = False, drop_null_required: bool = False) -> list[Level]:
    """The levels one request can give *field*, ABSENT first: absent or a slot for a text, number or date argument;
    absent or each declared value for a choice; absent, True or False for a flag. Required and optional alike (round
    11). *held_absent*: the request never states it (the only level is ABSENT). *drop_null_required*: a required
    argument whose not-given value is None (``null_when_absent``: a choice, a flag, a date with no default) is never
    left out (an absent one has no value to train on)."""
    if held_absent or field.unsupported_reason:
        return [Level(ABSENT)]          # an argument no value can be written for is never stated (``plan_patterns`` reports it)
    if field.kind == FLAG:
        levels = [Level(ABSENT), Level(VALUE, True), Level(VALUE, False)]
    elif field.kind == CHOICE:
        levels = [Level(ABSENT), *(Level(VALUE, choice) for choice in field.choices)]
    else:
        levels = [Level(ABSENT), Level(SLOT)]
    if drop_null_required and field.null_when_absent:
        levels = levels[1:]
    return levels


def held_absent_names(fields: Sequence[FieldSpec]) -> set[str]:
    """The arguments no request states by default: the ones something other than the extractor decides
    (``classifier_decides``)."""
    return {f.name for f in fields if f.classifier_decides}


def required_absent(fields: Sequence[FieldSpec], pattern: Pattern) -> list[str]:
    """The REQUIRED arguments (``FieldSpec.required``) the extractor is asked for that *pattern* holds ABSENT (a
    classifier-decided one and one no value can be written for are not counted: no pattern states them): the "required
    argument not given" shapes. The writer is told to leave them unsaid (``generate.Options.required_not_given``), and
    the plan gives such a pattern its minimum only while the argument's target is every row (``generate.plan_phrasings``)."""
    levels = dict(pattern.levels)
    return [f.name for f in fields if f.required and f.asked and not f.classifier_decides and not f.unsupported_reason
            and f.name in levels and levels[f.name].state == ABSENT]


def missing_shapes(fields: Sequence[FieldSpec], patterns: Sequence[Pattern], *, sets: bool) -> list[str]:
    """The keys of the "missing shapes" among *patterns*: each way a required argument can be missing
    (``required_absent``), with every other argument in its plainest state: a required one at its first stated level
    (``levels_of`` order: the slot, the first declared value, True), an optional one at its first level (absent where
    it can be). *sets* False: one shape per required argument (it alone absent); True: one per nonempty SET of required
    arguments held absent together (``2**k - 1`` for *k*). A shape the plan does not hold (a budget of patterns,
    ``enumerate_patterns(max_patterns=)``) has no key here. Order: *patterns*' order."""
    held = held_absent_names(fields)
    plain = {}
    for f in fields:
        lv = levels_of(f, held_absent=f.name in held)
        stated_levels = [x for x in lv if x.state != ABSENT]
        plain[f.name] = stated_levels[0] if f.required and stated_levels else lv[0]
    out = []
    for p in patterns:
        gone = set(required_absent(fields, p))
        if not gone or (not sets and len(gone) > 1):
            continue
        if all(level == plain.get(name, level) for name, level in p.levels if name not in gone):
            out.append(p.key())
    return out


def _label(name: str, level: Level) -> str:
    return f"{name}={level.value!r}" if level.state == VALUE else f"{name}:{level.state}"


#: The strength of each cover group of a budgeted plan, in the order it is built (``enumerate_patterns``).
COVER_STRENGTHS = (2, 3)


def enumerate_patterns(fields: Sequence[FieldSpec], *, seed: int = 0, drop_null_required: bool = False,
                       max_patterns: Optional[int] = None, report: Optional[dict] = None) -> list[Pattern]:
    """The patterns to generate for a command with these *fields*; ``[Pattern(())]`` (one plain pattern) for a command
    with no argument. The ``classifier_decides`` arguments are held absent (a classifier answers them, the extractor is
    never asked). *drop_null_required*: leave out the patterns that leave absent a required argument whose not-given
    value is None (``FieldSpec.null_when_absent``).

    The plan opens with (1) the plainest pattern, every argument at its first level (``levels_of``: absent where it can
    be), and (2) every single-argument variation of it (each other level of each argument, every other argument plain).
    With no budget (*max_patterns* None, the ONE default here and in ``generate.Options``) or a product no larger than
    the budget, (3) the rest of the full product follows. Otherwise (3) is a seeded greedy 2-wise cover of the level
    pairs groups 1 and 2 leave uncovered and then a 3-wise cover of the level triples still uncovered
    (``COVER_STRENGTHS``, ``_cover``), cut at the budget; groups 1 and 2 are never cut, and when they alone exceed the
    budget the report says so (``budget_exceeded``, ``budget_exceeded_by``).

    *report* (a dict the caller passes): ``budget``, ``product`` (the whole product's size), ``kept``, ``left_out``
    (product - kept), ``strategy`` (``"product"`` or ``"covers"``), ``groups`` (``plain``, ``single``, ``two_wise``,
    ``three_wise``: patterns kept of each), ``budget_exceeded``, ``levels_not_in_plan``, ``pairs_not_in_plan`` and
    ``triples_not_in_plan_count`` (``"<arg>=<level>"`` / ``"<a> & <b>"`` labels of the declared levels and level pairs
    no kept pattern holds; ``pairs_not_in_plan_count``), ``required_absent_patterns`` (kept patterns holding a required
    argument absent), ``no_arguments`` and ``held_absent`` (the arguments no value can be written for,
    ``FieldSpec.unsupported_reason``, and the classifier-decided ones: absent in every pattern)."""
    out = report if report is not None else {}
    if max_patterns is not None and max_patterns < 1:
        raise ValueError(f"max_patterns must be at least 1 (or None: no budget), not {max_patterns!r}")
    if not fields:
        out.update(budget=max_patterns, product=1, kept=1, left_out=0, strategy="product", no_arguments=True,
                   held_absent={}, groups={"plain": 1, "single": 0, "two_wise": 0, "three_wise": 0},
                   budget_exceeded=False, budget_exceeded_by=0, levels_not_in_plan=[], pairs_not_in_plan=[],
                   pairs_not_in_plan_count=0, triples_not_in_plan_count=0, required_absent_patterns=0)
        return [Pattern(())]
    held = held_absent_names(fields)
    names = [field.name for field in fields]
    levels = [levels_of(field, held_absent=field.name in held, drop_null_required=drop_null_required)
              for field in fields]
    size = math.prod(len(lv) for lv in levels)
    plain = tuple(lv[0] for lv in levels)
    single = [plain[:k] + (level,) + plain[k + 1:] for k, lv in enumerate(levels) for level in lv[1:]]
    head = list(dict.fromkeys([plain, *single]))
    groups = {"plain": 1, "single": len(head) - 1, "two_wise": 0, "three_wise": 0}
    if max_patterns is None or size <= max_patterns:
        seen = set(head)
        rows, used = head + [r for r in itertools.product(*levels) if r not in seen], "product"
    else:
        rows, used = list(head), "covers"
        rng = random.Random(seed)
        for t, group in zip(COVER_STRENGTHS, ("two_wise", "three_wise")):
            if len(rows) >= max_patterns or t > len(levels):
                continue
            more = [r for r in _cover(levels, t, rng, covered=rows) if r not in set(rows)]
            more = more[:max(0, max_patterns - len(rows))]
            rows += more
            groups[group] = len(more)
    level_labels = {_label(n, lv) for n, lv_list in zip(names, levels) for lv in lv_list}
    have_levels = {_label(n, lv) for r in rows for n, lv in zip(names, r)}
    missing_pairs = sorted(f"{_label(names[i], a)} & {_label(names[j], b)}"
                           for i, a, j, b in _tuples(levels, 2) - _covered(rows, 2))
    missing_triples = len(_tuples(levels, 3) - _covered(rows, 3)) if len(levels) >= 3 else 0
    patterns = [Pattern(tuple(zip(names, row))) for row in rows]
    out.update(budget=max_patterns, product=size, kept=len(rows), left_out=size - len(rows), strategy=used,
               groups=groups, budget_exceeded=max_patterns is not None and len(head) > max_patterns,
               budget_exceeded_by=max(0, len(head) - max_patterns) if max_patterns is not None else 0,
               levels_not_in_plan=sorted(level_labels - have_levels), pairs_not_in_plan=missing_pairs,
               pairs_not_in_plan_count=len(missing_pairs), triples_not_in_plan_count=missing_triples,
               required_absent_patterns=sum(1 for p in patterns if required_absent(fields, p)), no_arguments=False,
               held_absent={**{n: "classifier_decides" for n in held},
                            **{f.name: f.unsupported_reason for f in fields if f.unsupported_reason}})
    return patterns


def _tuples(levels: Sequence[Sequence[Level]], t: int) -> set:
    """Every combination of *t* levels of *t* different arguments, as ``(i, level, j, level, ...)``."""
    out = set()
    for idx in itertools.combinations(range(len(levels)), t):
        for chosen in itertools.product(*(levels[i] for i in idx)):
            out.add(tuple(x for pair in zip(idx, chosen) for x in pair))
    return out


def _covered(rows: Sequence[tuple[Level, ...]], t: int) -> set:
    """The *t*-level combinations (``_tuples``' form) the *rows* hold."""
    if not rows:
        return set()
    n = len(rows[0])
    return {tuple(x for i in idx for x in (i, r[i])) for r in rows for idx in itertools.combinations(range(n), t)}


def _cover(levels: list[list[Level]], t: int, rng: random.Random,
           covered: Sequence[tuple[Level, ...]] = ()) -> list[tuple[Level, ...]]:
    """Rows over *levels* that hold every combination of *t* levels of *t* different arguments that no row of *covered*
    holds: a seeded greedy pass (each row is seeded by the smallest uncovered combination, so progress is certain; every
    other argument takes the level that covers the most uncovered combinations with the levels already set, a seeded
    choice among ties)."""
    n = len(levels)
    if t > n:
        return []
    uncovered = _tuples(levels, t) - _covered(list(covered), t)
    index = [{lv: k for k, lv in enumerate(lvs)} for lvs in levels]
    rows = []
    while uncovered:
        first = min(uncovered, key=lambda c: tuple((c[i], index[c[i]][c[i + 1]]) for i in range(0, len(c), 2)))
        row = {first[i]: first[i + 1] for i in range(0, len(first), 2)}
        order = [k for k in range(n) if k not in row]
        rng.shuffle(order)
        for k in order:
            def gain(level: Level) -> int:
                trial = {**row, k: level}
                return sum(tuple(x for i in idx for x in (i, trial[i])) in uncovered
                           for idx in itertools.combinations(sorted(trial), t) if k in idx)
            scores = [(gain(lv), lv) for lv in levels[k]]
            best = max(s for s, _ in scores)
            row[k] = rng.choice([lv for s, lv in scores if s == best])
        full = tuple(row[k] for k in range(n))
        uncovered -= _covered([full], t)
        rows.append(full)
    return rows


def stated_names(fields: Sequence[FieldSpec], pattern: Pattern) -> frozenset:
    """The arguments *pattern* states: a slot, or a choice or flag value that differs from the argument's default (the
    framework's ``parameters.check.is_given_value``: a value equal to the default is not a given value). The ONE
    definition of "stated" of the generator (targets, plan, realised rates)."""
    from .fields import framework_function   # noqa: PLC0415
    is_given = framework_function("fastworkflow.parameters.check", "is_given_value")
    by = {f.name: f for f in fields}
    out = set()
    for name, level in pattern.levels:
        if level.state == ABSENT:
            continue
        field = by.get(name)
        if level.state == VALUE and field is not None and field.has_default and not is_given(level.value, field.default):
            continue
        out.add(name)
    return frozenset(out)


def expected_arguments(fields: Sequence[FieldSpec], pattern: Pattern, values: dict[str, Any]) -> dict[str, Any]:
    """The arguments an extractor should return for a request written to *pattern* with the slot *values* filled in: the
    value where the request gives one, else what the framework extractor's prompt tells it to return for an unmentioned
    argument (``FieldSpec.extraction_default``, read by ``labels`` from the extractor's signature). Every argument is in
    the result; ``labels.target`` leaves out the ones the extractor is not asked for."""
    out = {}
    for field in fields:
        level = pattern[field.name]
        if level.state == SLOT:
            out[field.name] = values[field.name]
        elif level.state == VALUE:
            out[field.name] = level.value
        else:
            out[field.name] = field.extraction_default
    return out


def not_given_arguments(fields: Sequence[FieldSpec], pattern: Pattern) -> list[str]:
    """Every argument *pattern* leaves absent (with or without a default): the request does not state it, and its label
    is its extraction default. Recorded on every row (``fill.Row.not_given``) so a reader never has to recognise a marker
    or a default value."""
    return [f.name for f in fields if pattern[f.name].state == ABSENT]


def with_level(pattern: Pattern, name: str, level: Level) -> Pattern:
    """*pattern* with argument *name* at *level* (every other level unchanged)."""
    return Pattern(tuple((n, level if n == name else lv) for n, lv in pattern.levels))


@dataclasses.dataclass(frozen=True)
class ImpliedSource:
    """A pattern whose rows are written with a choice left out and labelled with a value of it (bd fix-0iuo.16).

    ``pattern``: the choice-ABSENT pattern the phrasings are written for (the writer is never told the choice's value, so it
    cannot write it). ``choice``: the choice argument. ``carriers``: the slot arguments of the pattern whose values have a
    per-choice list for the choice (``Pool.conditional``): a value drawn from one value's list carries that value.
    ``values``: the choice values a row may imply (each has a list for at least one carrier). ``sources``: the keys of the
    enumerated patterns this one was made from (the same pattern with the choice stated)."""
    pattern: Pattern
    choice: str
    carriers: tuple
    values: tuple
    sources: tuple = ()

    def stated(self, value: Any) -> Pattern:
        """The pattern a row implying *value* is labelled with: ``pattern`` with the choice at *value*."""
        return with_level(self.pattern, self.choice, Level(VALUE, value))


def implied_sources(fields: Sequence[FieldSpec], patterns: Sequence[Pattern],
                    conditional: dict[str, tuple[str, Collection[str]]]) -> list[ImpliedSource]:
    """The choice-absent twins of *patterns* that rows with an IMPLIED choice are built from, in first-seen order.

    A choice qualifies when it is a REQUIRED choice with no default (``FieldSpec.null_when_absent``: an absent one has no
    value to answer, so a row written with it absent is never usable as it stands, ``dataset.drops_null_required_choice``)
    and nothing else decides it (``classifier_decides``). A choice with a default is not: there an absent choice already
    means the default, and a row whose text is the absent pattern's but whose label is another value would contradict the
    absent rows that teach the default. For each pattern that states such a choice and has at least one SLOT argument
    with a per-choice list on it (*conditional*: ``{slot argument: (choice argument, the choice values that have a
    list)}``, ``phrasings.conditional_index`` of a pool or ``phrasings.declared_index`` of the fields), the twin is that
    pattern with the choice ABSENT; twins made from several patterns (they differ only in the choice's value) are one.
    The enumeration itself is untouched (``enumerate_patterns(drop_null_required=True)`` still never yields them), so the
    rows of every other pattern, and so a run with no implied rows, are as before."""
    by = {f.name: f for f in fields}
    found: dict[tuple[str, str], dict] = {}
    for pattern in patterns:
        levels = dict(pattern.levels)
        for name, level in pattern.levels:
            field = by.get(name)
            if field is None or field.kind != CHOICE or field.classifier_decides or not field.null_when_absent:
                continue
            if level.state != VALUE:
                continue
            carriers = sorted(slot for slot, (on, values) in conditional.items()
                              if on == name and values and levels.get(slot) is not None and levels[slot].state == SLOT)
            if not carriers:
                continue
            twin = with_level(pattern, name, Level(ABSENT))
            entry = found.setdefault((twin.key(), name), {"pattern": twin, "carriers": set(), "sources": []})
            entry["carriers"].update(carriers)
            entry["sources"].append(pattern.key())
    out = []
    for (_, name), entry in found.items():
        listed = {str(v) for slot in entry["carriers"] for v in conditional[slot][1]}
        values = tuple(c for c in by[name].choices if str(c) in listed)
        if values:
            out.append(ImpliedSource(entry["pattern"], name, tuple(sorted(entry["carriers"])), values,
                                     tuple(entry["sources"])))
    return out


def implied_report(fields: Sequence[FieldSpec], conditional: dict[str, tuple[str, Collection[str]]]) -> dict:
    """Why implied rows can or cannot be made for a command, for a run report: ``{"eligible": {choice: [carrier slot
    arguments]}, "not_eligible": {choice: why}, "lines": [...]}`` over EVERY choice argument (no name is special).

    A choice is eligible when it is a required choice with no default that nothing else decides (``implied_sources``) and
    at least one slot argument has a per-choice list for it in *conditional*. The reasons of the others say what an
    author could declare: a per-choice example list on a slot argument (``examples_by``: ``{"<choice>": {"<value>":
    [...]}}`` in that argument's ``json_schema_extra``), or nothing (a choice with a default, or one a classifier decides,
    is never implied). ``lines`` is one line per choice, and one line saying no choice is eligible when none is."""
    eligible: dict[str, list[str]] = {}
    why_not: dict[str, str] = {}
    for f in fields:
        if f.kind != CHOICE:
            continue
        if f.classifier_decides:
            why_not[f.name] = "a classifier decides it (classifier_decides)"
            continue
        if f.has_default or f.optional:
            why_not[f.name] = "it has a default (or is Optional): an absent one already means that value"
            continue
        carriers = sorted(slot for slot, (on, values) in conditional.items() if on == f.name and values)
        if carriers:
            eligible[f.name] = carriers
        else:
            why_not[f.name] = (f"no slot argument has per-choice values for it: declare examples_by "
                               f"{{\"{f.name}\": {{<value>: [...]}}}} on a slot argument whose values depend on it")
    lines = [f"implied rows possible for {c} (carried by {', '.join(s)})" for c, s in eligible.items()]
    lines += [f"no implied rows for {c}: {why}" for c, why in why_not.items()]
    if not eligible:
        lines.append("no choice argument is eligible for implied rows" if why_not
                     else "no choice argument: implied rows do not apply")
    return {"eligible": eligible, "not_eligible": why_not, "lines": lines}
