"""Part A: agent-format rows, built in code with exact labels and no model call (round 11, bd fix-0iuo.25).

An agent calls a command with the command word and its arguments in a typed form, and that text reaches the parameter
extraction model whenever the framework's code parsers do not bind it (``fastworkflow.parameters.fill
.fill_from_agent_text``: all-tag XML, plain ``name=value``, one positional value or the bare command name are bound in
code and never reach the model). The pilot of round 11 found three forms that do reach it; this module builds rows of
exactly those, for the patterns of a command, as many rows of each as the plan gives it (round 11 fix 1: the same
frequency rule as the written rows, ``generate.plan_phrasings``, and the per-command budget, ``generate.budget_plan``;
round 11G: a pattern that runs out of distinct texts, or whose rows the validation refuses, leaves its missing rows to
the other patterns of the command by the same re-plan as the written rows, ``generate.replan``, through ``Builder``):

- ``xml``: the command word and a tag per argument the pattern gives (``<name>value</name>``, the framework's own
  rendering of a tool argument, ``workflow_agent.fold_tool_kwargs``): a tag is missing for every argument the pattern
  holds absent, optional ones included;
- ``key_value``: ``name=value`` text that is not plain: the arguments the pattern gives as the framework writes them
  (``fold_tool_kwargs``), and every argument it holds absent written with an empty value;
- ``name_value``: ``name: value`` text (the first of ``Conventions.colon_marks``) with more than one argument, or a value
  of more than one word (``Conventions.words``).

Every candidate is handed to the framework's own parser (``fill_from_agent_text``); one the parser binds never reaches
the model and is not built (counted). The text keeps the leading command word, as the agent sends it; its training pair
is rendered with the framework's ``signatures.extraction_messages`` like every other row. The values come from the same
value pool as the other rows (a seeded draw, ``fill.choose``), so a row may carry a recorded value exactly as a filled
row may; the label is the pattern's, exact by construction, and goes through the command's own validation like a
filled row's (``fill.check_row``). These rows are EXTRACTION-VIEW ONLY (row ``kind`` ``agent``): the intent view never
holds them, and the manifest says so. No reader checks them: code is exact here.
"""
from __future__ import annotations

import collections
import hashlib
import math
from typing import Any, Mapping, Optional, Sequence

from .conventions import ENGLISH as ENGLISH_CONVENTIONS, Conventions
from .fields import FieldSpec, framework_function, not_given_for, unsupported_arguments
from .fill import Row, check_row, choose, given_value
from .patterns import ABSENT, SLOT, VALUE, Pattern, expected_arguments, not_given_arguments
from .value_pool import Pool, plain

#: The agent-text forms of part A, in the order they are built.
FORMS = ("xml", "key_value", "name_value")
#: The row kind of a part A row (``fill.Row.kind``; ``dataset.EXTRACTION_ONLY_KINDS``).
KIND = "agent"
NEEDED = "how an agent's tool arguments are written into the command text"
NEEDED_PARSER = "which agent texts the framework binds in code (they never reach the extraction model)"


def _fold_tool_kwargs():
    return framework_function("fastworkflow.agent.workflow_agent", "fold_tool_kwargs", NEEDED)


def value_text(value: Any) -> str:
    """*value* as the framework writes a tool argument into an XML command text (``fold_tool_kwargs``: text as it is,
    anything else its JSON form), read back from the framework's own output."""
    fold = _fold_tool_kwargs()
    text, _notes = fold("<a>a</a>", {"v": plain(value)})
    head = text.rfind("<v>")
    return text[head + 3:text.rfind("</v>")] if head >= 0 else ""


def _empty_key_value(name: str) -> str:
    """``name=`` with no value, as the framework writes the key of a ``name=value`` pair (``fold_tool_kwargs``)."""
    fold = _fold_tool_kwargs()
    marker = "\u0001"
    text, _notes = fold("", {name: marker})
    return text[:text.rfind(marker)].strip()


def candidates(word: str, fields: Sequence[FieldSpec], pattern: Pattern, values: dict,
               conventions: Conventions = ENGLISH_CONVENTIONS) -> dict[str, str]:
    """``{form: text}`` of the part A candidates of one pattern filled with *values* (``{argument: value}`` for every
    argument the pattern gives: a slot's pool value, a choice's or a flag's level), led by the command *word*."""
    fold = _fold_tool_kwargs()
    given = [(f.name, values[f.name]) for f in fields if f.name in values]
    absent = [f.name for f in fields if pattern[f.name].state == ABSENT and f.asked and not f.classifier_decides]
    out: dict[str, str] = {}
    if given:
        k0, v0 = given[0]
        out["xml"], _ = fold(f"{word} <{k0}>{value_text(v0)}</{k0}>", {k: plain(v) for k, v in given[1:]})
        kv, _ = fold(word, {k: plain(v) for k, v in given})
        if absent:
            kv = conventions.join(kv, conventions.word_separator.join(_empty_key_value(n) for n in absent))
        out["key_value"] = kv
        colon = conventions.colon_marks[:1]
        multi = len(given) > 1 or any(len(conventions.words(value_text(v))) > 1 for _k, v in given)
        if colon and multi:
            out["name_value"] = conventions.join(word, conventions.word_separator.join(
                f"{k}{colon} {value_text(v)}" for k, v in given))
    return out


def reaches_model(text: str, input_model: Any, command: str) -> bool:
    """Whether the framework's code parsers leave *text* to the extraction model (``fill_from_agent_text`` returns
    None for it)."""
    parse = framework_function("fastworkflow.parameters.fill", "fill_from_agent_text", NEEDED_PARSER)
    return parse(text, input_model, command) is None


def eligible(fields: Sequence[FieldSpec], pattern: Pattern) -> bool:
    """Whether a part A row can be planned for *pattern*: it gives at least one argument (a text with no argument has no
    agent form, ``candidates``) and no required argument of the command is one no value can be written for."""
    unsupported = unsupported_arguments(fields)
    if any(f.required and f.name in unsupported for f in fields):
        return False
    return any(level.state in (SLOT, VALUE) for _n, level in pattern.levels)


def draw_cycle(pool: Pool, slots: Sequence[str], pattern: Pattern) -> int:
    """After how many draws ``fill.choose`` repeats itself for *slots* of *pattern* (it walks each slot's values, or the
    jointly proposed records that cover the free slots, by the draw's number modulo their count): the least common
    multiple of those counts; 1 with no slot; 0 when a slot has no value (``choose`` gives None)."""
    if not slots:
        return 1
    free = [n for n in slots if pool.effective_choice(n, pattern) is None]
    lengths, covered = [], set()
    if len(free) > 1 and pool.records:
        covering = [r for r in pool.records if all(n in r for n in free)]
        if covering:
            lengths.append(len(covering))
            covered = set(free)
    for name in slots:
        if name not in covered:
            lengths.append(len(pool.values_for(name, pattern)))
    return 0 if not all(lengths) else math.lcm(*lengths)


class Builder:
    """The part A rows of one command, made lazily per pattern in one fixed order (round 11G), so a pattern can be asked
    for more rows later (``generate.replan``) and every row it gives is the one a single larger request would give.

    A pattern's rows: in each pass over its draws (``fill.choose``: one value per slot, ``draw_cycle`` draws before the
    values repeat; a pattern with no slot has one draw), each draw gives the first form, in the pattern's rotation
    through ``FORMS`` (a seeded start, then one step per row), whose text the pattern has not given and the framework's
    parser leaves to the extraction model; the next pass gives each draw's next form. So rows spread over values first,
    then over forms, and a pattern runs out only when every distinct text that reaches the model has been given
    (``exhausted``). A row the command's validation refuses is made (unusable for extraction, counted ``refused``) and
    does not count toward the rows asked; a validator that raised marks a row ``unvalidated``, as a filled row.

    ``record`` (counts only): ``{"planned", "candidates": {form: n}, "bound_in_code": {form: n}, "built": {form: n},
    "no_value", "not_built", "refused", "unvalidated", "rewritten"}``: ``planned``, the rows ``take`` was asked for;
    ``bound_in_code``, distinct texts the framework's parser binds (they never reach the model and are not built);
    ``no_value``, draws whose slot value the runtime reads as not given; ``not_built``, rows asked of a pattern that ran
    out (no distinct text left)."""

    def __init__(self, command: str, input_model: Any, fields: Sequence[FieldSpec], patterns: Sequence[Pattern],
                 pool: Pool, *, seed: int = 0, stand_ins: Optional[dict] = None, workflow: Any = None,
                 validate_rows: bool = True, conventions: Conventions = ENGLISH_CONVENTIONS):
        self.command, self.input_model, self.fields, self.pool, self.seed = command, input_model, fields, pool, seed
        self.stand_ins, self.workflow, self.validate_rows, self.conventions = stand_ins, workflow, validate_rows, conventions
        self.word = command.rpartition("/")[2]
        self.by = {f.name: f for f in fields}
        self.record = {"planned": 0, "candidates": collections.Counter(), "bound_in_code": collections.Counter(),
                       "built": collections.Counter(), "no_value": 0, "not_built": 0, "refused": 0, "unvalidated": 0,
                       "rewritten": 0}
        self.patterns = {p.key(): p for p in patterns if input_model is not None and eligible(fields, p)}
        self._streams: dict = {}
        self.usable: collections.Counter = collections.Counter()
        self.exhausted: set = set()

    def take(self, key: str, n: int) -> list[Row]:
        """The next rows of pattern *key* until *n* more usable ones are made (fewer when it runs out: then it is
        ``exhausted`` and the rows missing are counted ``not_built``); a pattern that is not eligible gives none."""
        if n <= 0 or key not in self.patterns:
            return []
        self.record["planned"] += n
        stream = self._streams.setdefault(key, self._rows(self.patterns[key]))
        out, usable = [], 0
        while usable < n:
            row = next(stream, None)
            if row is None:
                self.exhausted.add(key)
                break
            out.append(row)
            if not row.extraction_unusable:
                usable += 1
        self.usable[key] += usable
        self.record["not_built"] += n - usable
        return out

    def plain_record(self) -> dict:
        return _plain_record(self.record)

    def _rows(self, pattern: Pattern):
        record, by = self.record, self.by
        key = pattern.key()
        slots = [n for n, level in pattern.levels if level.state == SLOT]
        absent = {n for n, level in pattern.levels if level.state == ABSENT}
        cycle = draw_cycle(self.pool, slots, pattern)
        start = int(hashlib.sha256(f"{key}|agent forms".encode()).hexdigest()[:8], 16)
        seen, bound = set(), set()
        made = 0
        for turn in range(len(FORMS)):
            for j in range(cycle):
                chosen = choose(self.pool, slots, f"agent:{key}", j, self.seed, pattern) if slots else {}
                if chosen is None:
                    return
                if any(not given_value(by[n], chosen[n].value) for n in slots):
                    record["no_value"] += not turn
                    continue
                values = {n: chosen[n].value for n in slots}
                stated = {**values, **{n: level.value for n, level in pattern.levels if level.state == VALUE}}
                texts = candidates(self.word, self.fields, pattern, stated, self.conventions)
                at = (start + made) % len(FORMS)
                for form in FORMS[at:] + FORMS[:at]:
                    text = texts.get(form)
                    if text is None or text in seen or text in bound:
                        continue
                    record["candidates"][form] += 1
                    if not reaches_model(text, self.input_model, self.command):
                        record["bound_in_code"][form] += 1
                        bound.add(text)
                        continue
                    seen.add(text)
                    record["built"][form] += 1
                    made += 1
                    yield _row(self.command, self.input_model, self.fields, by, pattern, form, text, values, chosen,
                               absent, self.stand_ins, self.workflow, self.validate_rows, record)
                    break


def build(command: str, input_model: Any, fields: Sequence[FieldSpec], patterns: Sequence[Pattern], pool: Pool, *,
          quota: Mapping[str, int], seed: int = 0, stand_ins: Optional[dict] = None, workflow: Any = None,
          validate_rows: bool = True, conventions: Conventions = ENGLISH_CONVENTIONS) -> tuple[list[Row], dict]:
    """``(rows, record)``: the part A rows of each pattern, as many usable ones as its *quota* (``{pattern key: rows}``:
    the plan's, the SAME frequency rule as the written rows, ``generate.plan_phrasings`` and the per-command budget,
    ``generate.budget_plan``; a pattern not in it gets none), made by one ``Builder`` (its order and ``record``). Labels:
    ``patterns.expected_arguments`` of the drawn values (an absent argument its extraction default), checked by the
    command's own validation (``fill.check_row``, an absent argument at its runtime not-given value): a refusal marks
    the row unusable for extraction, a rewrite takes the validator's value, a validator that raised marks it
    ``unvalidated``, as a filled row."""
    builder = Builder(command, input_model, fields, patterns, pool, seed=seed, stand_ins=stand_ins, workflow=workflow,
                      validate_rows=validate_rows, conventions=conventions)
    rows = [r for p in patterns for r in builder.take(p.key(), quota.get(p.key(), 0))]
    return rows, builder.plain_record()


def _row(command, input_model, fields, by, pattern, form, text, values, chosen, absent, stand_ins, workflow,
         validate_rows, record) -> Row:
    """One part A row of *text*, its label checked by the command's validation (``build``)."""
    gold = {n: plain(v) for n, v in expected_arguments(fields, pattern, values).items()}
    unusable, unvalidated, rewritten = [], "", False
    if validate_rows:
        runtime = {**gold, **{n: plain(not_given_for(by[n])) for n in absent if n in by}}
        status, checked, reason = check_row(input_model, command, text, runtime, absent, stand_ins, workflow=workflow)
        gold = {**gold, **{k: v for k, v in checked.items() if k not in absent}}
        if status == "unvalidated":
            unvalidated = reason
            record["unvalidated"] += 1
        elif status == "dropped":
            unusable.append(f"refused: {reason}")
            record["refused"] += 1
        rewritten = status == "rewritten"
        record["rewritten"] += rewritten
    else:
        unvalidated = "not validated"
    return Row(text=text, command=command, arguments=gold, pattern_key=pattern.key(),
               phrasing_id=f"{command}:agent:{form}:{pattern.key()}", persona="",
               value_sources={n: v.tier for n, v in chosen.items()}, kind=KIND, rewritten=rewritten,
               style=form, not_given=list(not_given_arguments(fields, pattern)),
               extraction_unusable=unusable, unvalidated=unvalidated)


def _plain_record(record: dict) -> dict:
    return {k: dict(v) if isinstance(v, collections.Counter) else v for k, v in record.items()}
