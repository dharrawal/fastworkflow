"""Probe a pattern, and the values of a pool, with the command's own validation BEFORE any model call is paid for.

Each pattern is filled a few times from the pool and run through the real validation (``fill.check_row``: the
framework's one driver, with the workflow object the caller passes), twice: with no request text (what is wrong whatever
the wording is) and with a text that holds only the values (what is wrong with the values themselves).

Only an empty pool PRUNES a pattern (no row can be filled at all). Every other finding is about the LABEL, which only
extraction needs: such a pattern stays (its texts are still requests for the command, which intent detection learns
from), with ``Probe.intent_only`` saying why its rows will be unusable for extraction; ``probe_all`` counts them. A
caller that wants to spend no phrasing on such patterns passes ``prune_intent_only=True`` (they are then pruned, and
counted as such). A validator that RAISES (not a refusal) is reported as ``unvalidated``, never as a refusal, and never
prunes. No model call.
"""
from __future__ import annotations

import collections
import dataclasses
import random
from typing import Any, Optional, Sequence

from .conventions import ENGLISH as ENGLISH_CONVENTIONS
from .fields import FieldSpec, not_given_for
from .fill import check_row, choose, render_value
from .patterns import ABSENT, SLOT, VALUE, Pattern, expected_arguments
from .value_pool import Pool, PoolValue, plain as _plain



@dataclasses.dataclass
class Probe:
    keep: bool                                         # False only when no row can be filled (an empty pool), or pruned on request
    reason: str = ""                                   # why pruned, or why its rows are unusable for extraction
    text_sensitive: tuple = ()                         # arguments a wording-dependent rewrite changed
    detail: dict = dataclasses.field(default_factory=dict)
    #: The pattern's rows are requests for the command but their labels cannot train an extractor (``reason`` says why).
    intent_only: bool = False
    #: ``"<exception type>: <message>"`` when a validator raised on the probe's fills (nothing was checked).
    unvalidated: str = ""


def _changed(before: dict, after: dict) -> list[str]:
    return [k for k in before if after.get(k) != before.get(k)]


def _values_text(fields: Sequence[FieldSpec], values: dict, key: str) -> str:
    """The values alone as one text, joined by the fields' conventions (``Conventions.join``, the one tokeniser)."""
    by = {f.name: f for f in fields}
    conventions = next((f.conventions for f in fields), ENGLISH_CONVENTIONS)
    return conventions.join(*(render_value(by[n], v, random.Random(f"{key}:{n}"))[0] if n in by else str(_plain(v))
                              for n, v in values.items()))


def probe_pattern(input_model: Any, command: str, fields: Sequence[FieldSpec], pattern: Pattern, pool: Pool,
                  *, fills: int, seed: int = 0, value_forms: Optional[dict] = None,
                  stand_ins: Optional[dict] = None, workflow: Any = None) -> Probe:
    """What *pattern*'s rows will be: ``keep`` False only for an empty pool; ``intent_only`` (with ``reason``) when no
    fill gives a label the command's validation accepts as written, or the pattern cannot be labelled (a choice that describes the written value while the value is absent). *value_forms*:
    ``{text argument: choice argument}`` where the choice describes the written value itself (its form): a request
    cannot state such a choice without writing the value. *workflow*: passed to the framework's validation."""
    for arg, on in (value_forms or {}).items():
        if arg in dict(pattern.levels) and on in dict(pattern.levels) and pattern[on].state == VALUE and pattern[arg].state == ABSENT:
            return Probe(True, f"{on} describes the written value, but {arg} is absent", intent_only=True)
    slots = [n for n, level in pattern.levels if level.state == SLOT]
    absent = {n for n, level in pattern.levels if level.state == ABSENT}
    outcomes = {"empty": [], "values": []}
    for k in range(fills if slots else 1):
        chosen = choose(pool, slots, f"probe:{command}:{pattern.key()}", k, seed, pattern) if slots else {}
        if chosen is None:
            return Probe(False, "empty pool: " + next(n for n in slots if not pool.values_for(n, pattern)))
        values = {n: v.value for n, v in chosen.items()}
        gold = {n: _plain(v) for n, v in expected_arguments(fields, pattern, values).items()}
        for label, text in (("empty", ""), ("values", _values_text(fields, values, f"probe:{command}:{k}"))):
            status, after, why = check_row(input_model, command, text, dict(gold), absent, stand_ins, workflow=workflow)
            outcomes[label].append((status, _changed(gold, after), why))

    def always(label, status):
        return all(s == status for s, _, _ in outcomes[label])

    raised = next((why for label in outcomes for s, _, why in outcomes[label] if s == "unvalidated"), "")
    if raised:
        return Probe(True, detail=outcomes, unvalidated=raised)
    if always("empty", "dropped") and always("values", "dropped"):
        return Probe(True, "refused whatever the wording: " + outcomes["empty"][0][2], detail=outcomes, intent_only=True)
    if always("empty", "dropped"):      # refused only with no text: the command wants the value in the request (text sensitive)
        return Probe(True, text_sensitive=("(refusal without text)",), detail=outcomes)
    if always("empty", "rewritten"):
        args = sorted({a for _, c, _ in outcomes["empty"] for a in c})
        return Probe(True, "always rewritten whatever the wording: " + ", ".join(args), detail=outcomes,
                     intent_only=True)
    if always("values", "dropped"):
        return Probe(True, "refused with its values written: " + outcomes["values"][0][2], detail=outcomes,
                     intent_only=True)
    if always("values", "rewritten"):
        args = sorted({a for _, c, _ in outcomes["values"] for a in c})
        if any(a in absent for a in args):
            return Probe(True, "validator fills an argument the pattern leaves absent: "
                         + ", ".join(a for a in args if a in absent), detail=outcomes, intent_only=True)
        return Probe(True, text_sensitive=tuple(args), detail=outcomes)
    return Probe(True, detail=outcomes)


def probe_all(input_model: Any, command: str, fields: Sequence[FieldSpec], patterns: Sequence[Pattern], pool: Pool,
              *, fills: int, seed: int = 0, value_forms: Optional[dict] = None,
              stand_ins: Optional[dict] = None, workflow: Any = None) -> tuple[list[Pattern], dict[str, Probe], collections.Counter]:
    """``(kept patterns, {pattern key: Probe}, counts by reason)``. Kept: every pattern a row can be filled for, the
    intent-only ones included (counted ``intent only: <reason>``); an empty pool is always pruned. *fills*: the fills
    tried per pattern (the caller's fills per phrasing). A reason is made only of structured data (argument names and
    ``fill.refusal_reason``'s kind and field names, never a value or a message), so counts group on the whole reason:
    nothing is cut."""
    kept, probes, counts = [], {}, collections.Counter()
    for pattern in patterns:
        probe = probe_pattern(input_model, command, fields, pattern, pool, fills=fills, seed=seed, value_forms=value_forms,
                              stand_ins=stand_ins, workflow=workflow)
        probes[pattern.key()] = probe
        reason = probe.reason
        if probe.keep:
            kept.append(pattern)
            if probe.text_sensitive:
                counts["kept, text sensitive"] += 1
            if probe.intent_only:
                counts["intent only: " + reason] += 1
            if probe.unvalidated:
                counts["unvalidated (validator raised): " + probe.unvalidated.split(":", 1)[0]] += 1
        else:
            counts["pruned: " + reason] += 1
    return kept, probes, counts


def stand_ins_for(fields: Sequence[FieldSpec], pool: Pool) -> dict:
    """A value each required argument accepts, to validate one argument without another one's refusal hiding it: the first
    value of its pool, or its first choice."""
    out = {}
    for f in fields:
        if f.is_slot and pool.values.get(f.name):
            out[f.name] = pool.values[f.name][0].value
        elif f.kind == "choice" and f.choices and not f.has_default:
            out[f.name] = f.choices[0]
    return out


def valid_values(input_model: Any, command: str, fields: Sequence[FieldSpec], field: FieldSpec,
                 values: Sequence[PoolValue], *, given: Optional[dict] = None,
                 stand_ins: Optional[dict] = None, workflow: Any = None) -> tuple[list[PoolValue], list[tuple[Any, str]]]:
    """``(kept, refused)``: the pool values the command itself accepts for *field* untouched (a value a validator
    refuses, or rewrites into another value or changes *given* arguments because of its shape, is dropped).
    *given* is the argument values that go with it (a choice a conditional value depends on); every other
    argument is left absent (holding the framework's not-given value), and a refusal that names only those is not held
    against the value. A value whose validation RAISED (not a refusal) is kept: nothing was checked, so nothing is held
    against it."""
    given = given or {}
    absent = {f.name for f in fields} - {field.name} - set(given)
    kept, refused = [], []
    for pv in values:
        gold = {f.name: _plain(not_given_for(f)) for f in fields}
        gold.update(given)
        gold[field.name] = _plain(pv.value)
        status, after, reason = check_row(input_model, command, render_value(field, pv.value, random.Random(0))[0],
                                          gold, absent, stand_ins, workflow=workflow)
        if status == "unvalidated":
            kept.append(pv)
            continue
        bad = status == "dropped" or (status == "rewritten" and any(
            k in after and after[k] != gold[k] for k in [field.name, *given]))
        if bad:
            refused.append((pv.value, reason or "rewritten: " + ", ".join(_changed(gold, after))))
        else:
            kept.append(pv)
    return kept, refused
