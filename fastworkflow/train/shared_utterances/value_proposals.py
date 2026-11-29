"""The value pool's model tier: values a model proposes for arguments (bd fix-0iuo.2, made generic in fix-0iuo.23).

A new workflow often declares no examples, and a free-text argument cannot be made from its type or a pattern. The caller gives the model as ``complete(prompt) -> text``; this module makes no call of its own
and keeps the answers in a JSON cache keyed by the whole prompt, so a second run asks only for what changed.

- ``suggest_records``: records of values for a command's thin slot arguments, proposed TOGETHER so the values of one
  request belong together;
- ``suggest_conditional``: values for one argument when a choice argument has one value (the author's ``examples_by``
  names the choice);
- ``find_dependencies``: a model's reading of which text argument's kind or form a choice argument decides (only when
  the caller asks for it: ``generate.Options.dependency_proposals``).

What a prompt holds: the fixed instructions of the caller's ``instructions.Instructions`` object, and only what the
workflow declares, read at run time: the command's name and description, the WORKFLOW CONTEXT (the commands beside it in
its contexts and what they do, ``WorkflowContext``, so values fit the workflow and not a domain the model guesses), each
argument's description, type, choices, pattern and DECLARED examples (``FieldSpec.examples`` and ``examples_by``, never a
pool value: a value harvested from recorded use cannot reach a model through this module).

Declared examples are shown as evidence of SHAPE and listed as values NOT to repeat; a proposed value equal to a declared
example of its field is refused in code (``repeats_declared_example``), and so is a record all of whose values are (bd fix-0iuo.23
round 3: a slot whose kept values were all declared examples). An answer with no readable JSON in it is never cached (the
next run asks again); a well-formed empty array is cached. The cache holds the RAW answer, so the checks of this
module apply again to a cached answer when they change. A cache file is written atomically (``jsonfiles.merge_write``).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from .fields import FieldSpec
from .instructions import ENGLISH, Instructions, fill as _fill
from .jsonfiles import first_json, merge_write, read_json_file
from .value_pool import REFUSED as _REFUSED, coerced

RECORDS_PROMPT_VERSION = 2
CONDITIONAL_PROMPT_VERSION = 3
DEPENDENCY_PROMPT_VERSION = 6


@dataclasses.dataclass(frozen=True)
class WorkflowContext:
    """What the workflow says around one command, for the proposer: ``siblings`` (``(name, description)`` of the other
    commands of the command's contexts, in name order). Taken at run time from the workflow (``generate``)."""
    siblings: tuple = ()


@dataclasses.dataclass(frozen=True)
class ProposalSettings:
    """The caller's settings of the proposer (``generate.Options``): *count* values or records asked per call,
    *examples_shown* (None: every declared example is shown), *instructions*."""
    count: int
    examples_shown: Optional[int] = None
    instructions: Instructions = ENGLISH


def _shown(values: Sequence[Any], limit: Optional[int]) -> list[str]:
    out = [str(v) for v in values]
    return out if limit is None else out[:max(0, limit)]


def _listed(values: Sequence[str], ins: Instructions = ENGLISH) -> str:
    return "\n".join(_fill(ins.listed_value, value=json.dumps(v, ensure_ascii=False)) for v in values)


def declared_values(field: FieldSpec) -> list[str]:
    """Every value *field* declares (its ``examples`` and every per-choice ``examples_by`` list), as text, in order."""
    out = [*map(str, field.examples)]
    if field.examples_by:
        out += [str(e) for _v, es in field.examples_by[1] for e in es]
    return list(dict.fromkeys(v for v in out if v.strip()))


def described_as(command_doc: str, ins: Instructions = ENGLISH) -> str:
    """The prompt line that says what the command does, or "" when it has no description."""
    text = " ".join((command_doc or "").split())
    return _fill(ins.described_line, doc=text) if text else ""


def context_block(context: WorkflowContext, ins: Instructions = ENGLISH) -> str:
    """The workflow context block (``Instructions.workflow_context``), or "" when the command has no sibling."""
    if not context.siblings:
        return ""
    lines = "\n".join(_fill(ins.sibling_line, name=n, doc=" ".join((d or "").split()) or ins.no_description)
                      for n, d in context.siblings)
    return "\n" + _fill(ins.workflow_context, siblings=lines) + "\n"


def pattern_line(field: FieldSpec, ins: Instructions = ENGLISH) -> str:
    """The line that states a text field's declared pattern as a whole-value constraint, or "" when it has none."""
    return _fill(ins.proposal_pattern, pattern=field.pattern) if field.pattern else ""


def _rest(others: Sequence[FieldSpec], skip: set, ins: Instructions) -> str:
    return "\n".join(_fill(ins.proposal_other_line, name=o.name, description=o.description)
                     for o in others if o.name not in skip) or _fill(ins.list_item, text=ins.none_listed)


def _not_repeat(field: FieldSpec, ins: Instructions) -> str:
    declared = declared_values(field)
    return _fill(ins.proposal_not_repeat, values=", ".join(json.dumps(v, ensure_ascii=False) for v in declared)) \
        if declared else ""


def _is_declared(field: FieldSpec, value: Any) -> bool:
    """Whether *value* (as its field reads it) equals one of the field's declared values (as the field reads them)."""
    mine = {repr(coerced(field, v)) for v in declared_values(field)}
    return repr(value) in mine


def _keep(field: FieldSpec, raw: Sequence[Any]) -> tuple[list[Any], dict]:
    """``(kept, refused counts)``: the proposed values the field itself accepts (type, bounds, the WHOLE pattern:
    ``value_pool.coerced``) that are neither its declared default nor one of its declared values. Refusals are counted by
    reason (``refused_by_field``, ``is_the_default``, ``repeats_declared_example``)."""
    kept, refused = [], {"refused_by_field": 0, "is_the_default": 0, "repeats_declared_example": 0}
    for value in raw:
        read = coerced(field, value.strip() if isinstance(value, str) else value)
        if read is _REFUSED:
            refused["refused_by_field"] += 1
        elif field.has_default and read == field.default:
            refused["is_the_default"] += 1
        elif _is_declared(field, read):
            refused["repeats_declared_example"] += 1
        elif read not in kept:
            kept.append(read)
    return kept, refused


def records_prompt(command: str, command_doc: str, fields: Sequence[FieldSpec], others: Sequence[FieldSpec],
                   context: WorkflowContext, settings: ProposalSettings) -> str:
    """The joint proposal prompt: *count* records, each one request's values for every argument of *fields* TOGETHER.
    Each argument's description, type, choices, declared pattern and declared examples (shape evidence, and the list of
    values not to repeat) are shown; the workflow context (``context_block``) says what the workflow is about."""
    ins = settings.instructions
    blocks = []
    for f in fields:
        choices = _fill(ins.proposal_choices, values=", ".join(json.dumps(str(c), ensure_ascii=False)
                                                               for c in f.choices)) if f.choices else ""
        shown = _shown(f.examples, settings.examples_shown)
        examples = _fill(ins.proposal_examples, listed=_listed(shown, ins)) if shown else ""
        blocks.append(_fill(ins.proposal_argument, name=f.name, kind=ins.kind(f.kind), description=f.description,
                            choices=choices, pattern=pattern_line(f, ins), examples=examples) + _not_repeat(f, ins))
    keys = ", ".join(json.dumps(f.name) for f in fields)
    return _fill(ins.records_prompt, intro=_fill(ins.proposal_intro), command_line=_fill(ins.command_line, command=command),
                 described_line=described_as(command_doc, ins), context=context_block(context, ins),
                 blocks="\n".join(blocks), rest=_rest(others, {f.name for f in fields}, ins),
                 count=settings.count, keys=keys)


def suggest_records(command: str, command_doc: str, fields: Sequence[FieldSpec], others: Sequence[FieldSpec], *,
                    complete: Callable[[str], str], model: str, settings: ProposalSettings,
                    context: WorkflowContext = WorkflowContext(),
                    cache_path: Optional[Path] = None) -> tuple[list[dict], dict]:
    """``(records, record)``: proposed records ``{argument: value}`` over *fields*, each value accepted by its field
    (``_keep``: type, bounds, whole pattern). A value equal to its field's default means "not given": that field is left
    out of the record (``values_left_at_default``, counted; a record of a request that leaves an optional argument out
    is a real record, bd fix-0iuo.23 round 7), and a record left with no value is dropped (``is_the_default``). A record
    with a value its field refuses, or a missing or extra key, is dropped whole (its other values were written to go
    with it); so is a record ALL of whose given values are declared values (``repeats_declared_example``: nothing new).
    The counters named ``values_*`` count values of KEPT records, not refusals. A declared value beside new ones is kept with its
    record (a record's values belong together, and one field may have few realistic values) and counted
    (``values_repeating_declared_example``); the realised share of declared values per slot is reported by the driver.
    The drops are counted by reason in ``record["refused"]`` (``not_a_record``, ``duplicate``, and ``_keep``'s reasons). An unreadable
    answer is not cached (``unreadable``)."""
    prompt = records_prompt(command, command_doc, fields, others, context, settings)
    key = hashlib.sha256(f"rec{RECORDS_PROMPT_VERSION}|{model}|{prompt}".encode()).hexdigest()[:20]
    cache = read_json_file(cache_path) if cache_path else {}
    asked = not (key in cache and "answer" in cache[key])
    found = first_json(complete(prompt), list) if asked else cache[key]["answer"]   # the RAW answer: rules re-apply
    meta = {"command": command, "fields": [f.name for f in fields], "model": model, "asked_for": settings.count}
    if found is None:
        return [], {**meta, "records": [], "refused": {}, "unreadable": True, "asked": True}
    by = {f.name: f for f in fields}
    kept: list[dict] = []
    refused = {"not_a_record": 0, "duplicate": 0, "refused_by_field": 0, "is_the_default": 0,
               "repeats_declared_example": 0, "values_repeating_declared_example": 0, "values_left_at_default": 0}
    for item in found:
        if not isinstance(item, dict) or set(item) != set(by):
            refused["not_a_record"] += 1
            continue
        values, why, repeats, defaults = {}, None, 0, 0
        for name, raw in item.items():
            field = by[name]
            read = coerced(field, raw.strip() if isinstance(raw, str) else raw)
            if read is not _REFUSED and field.has_default and read == field.default:
                defaults += 1                  # the default means "not given": the field is left out of the record
                continue
            if read is not _REFUSED and _is_declared(field, read):
                values[name] = read            # a declared value inside a record: kept with the record, counted
                repeats += 1
                continue
            ok, bad = _keep(field, [raw])
            if not ok:
                why = next(k for k, n in bad.items() if n)
                break
            values[name] = ok[0]
        if why is None and not values:
            why = "is_the_default"             # every field at its default: the record gives no value
        if why is None and repeats == len(values):
            why = "repeats_declared_example"   # every value the record gives is a declared one: nothing new
        if why is not None:
            refused[why] += 1
            continue
        if repeats:
            refused["values_repeating_declared_example"] += repeats
        if defaults:
            refused["values_left_at_default"] += defaults
        if values in kept:
            refused["duplicate"] += 1
            continue
        kept.append(values)
    record = {**meta, "records": kept, "refused": refused, "answer": found}
    if cache_path and asked:
        merge_write(cache_path, key, record)
    return kept, {**record, "asked": asked}


# --- values that depend on a choice argument ---------------------------------------------------------------------

def dependency_prompt(command: str, command_doc: str, fields: Sequence[FieldSpec], context: WorkflowContext,
                      ins: Instructions = ENGLISH) -> str:
    """The prompt that asks which choice decides the kind of each text argument."""
    texts = [f for f in fields if f.kind == "text" and not f.pattern and not f.classifier_decides]
    choices = [f for f in fields if f.kind == "choice" and not f.classifier_decides]
    text_block = "\n".join(_fill(ins.dependency_text_line, name=f.name, description=f.description) for f in texts) \
        or _fill(ins.list_item, text=ins.none_listed)
    choice_block = "\n".join(_fill(ins.dependency_choice_line, name=f.name, description=f.description,
                                   values=", ".join(map(str, f.choices))) for f in choices) \
        or _fill(ins.list_item, text=ins.none_listed)
    return _fill(ins.dependency_prompt, command_line=_fill(ins.command_line, command=command),
                 described_line=described_as(command_doc, ins), context=context_block(context, ins),
                 texts=text_block, choices=choice_block)


def parse_dependencies(text: str, fields: Sequence[FieldSpec]) -> dict[str, str]:
    """``{text argument: choice argument}`` from the model's answer, keeping only pairs that name real fields of those
    kinds; anything else, and null, is dropped (no dependency)."""
    found = first_json(text, dict) or {}
    texts = {f.name for f in fields if f.kind == "text" and not f.pattern and not f.classifier_decides}
    choices = {f.name for f in fields if f.kind == "choice" and not f.classifier_decides}
    if not isinstance(found, dict):
        return {}
    out = {}
    for k, v in found.items():
        on = v.get("on") if isinstance(v, dict) else v
        if k in texts and isinstance(on, str) and on in choices:
            out[k] = on
    return out


def parse_value_forms(text: str, fields: Sequence[FieldSpec]) -> dict[str, str]:
    """``{text argument: choice argument}`` for the dependencies the model says describe the written value itself."""
    found = first_json(text, dict) or {}
    deps = parse_dependencies(text, fields)
    return {k: on for k, on in deps.items()
            if isinstance(found.get(k), dict) and found[k].get("describes_the_written_value") is True}


def find_dependencies(command: str, command_doc: str, fields: Sequence[FieldSpec], *,
                      complete: Callable[[str], str], model: str, context: WorkflowContext = WorkflowContext(),
                      ins: Instructions = ENGLISH, cache_path: Optional[Path] = None) -> tuple[dict, dict]:
    """``(dependencies, record)``: which text arguments' values depend on which choice argument, as a model reads the
    declarations. One model call per command, cached by the prompt. The cache holds the RAW answer (its ``answer``) and
    the answer is parsed on every read (``parse_dependencies``, ``parse_value_forms``), so a changed parser applies to
    a cached answer too (bd fix-0iuo.24 M14). ``record["value_forms"]`` is the subset whose choice describes the
    written value itself (its form)."""
    prompt = dependency_prompt(command, command_doc, fields, context, ins)
    key = hashlib.sha256(f"dep{DEPENDENCY_PROMPT_VERSION}|{model}|{prompt}".encode()).hexdigest()[:20]
    cache = read_json_file(cache_path) if cache_path else {}
    has_pair = any(f.kind == "text" and not f.pattern and not f.classifier_decides for f in fields) and \
        any(f.kind == "choice" and not f.classifier_decides for f in fields)
    asked = has_pair and not (key in cache and "answer" in cache[key])
    answer = (complete(prompt) if asked else cache[key]["answer"]) if has_pair else ""
    deps = parse_dependencies(answer, fields) if has_pair else {}
    forms = parse_value_forms(answer, fields) if has_pair else {}
    record = {"command": command, "model": model, "dependencies": deps, "value_forms": forms}
    if has_pair and first_json(answer, dict) is None:     # no JSON object: not an answer, never cached
        return deps, {**record, "unreadable": True, "asked": asked}
    if cache_path and asked:
        merge_write(cache_path, key, {"command": command, "model": model, "answer": answer})
    return deps, {**record, "asked": asked}


def conditional_prompt(command: str, command_doc: str, field: FieldSpec, on: FieldSpec, choice_value: str,
                       others: Sequence[FieldSpec], context: WorkflowContext, settings: ProposalSettings) -> str:
    """The per-choice proposal prompt. When *field* declares examples for this choice value (``examples_by``) those are
    shown as shape evidence; otherwise its general examples, as a guide to shape only (they may be of another kind). Every
    declared value is listed as not to repeat; a declared pattern is a whole-value constraint."""
    ins = settings.instructions
    meaning = dict(on.meanings).get(str(choice_value), "")
    by_choice = _shown(field.examples_for(on.name, choice_value), settings.examples_shown)
    general = _shown(field.examples, settings.examples_shown)
    if by_choice:
        examples, vary = _fill(ins.conditional_choice_examples, on=on.name, value=choice_value,
                               listed=_listed(by_choice, ins)), _fill(ins.conditional_vary_like)
    elif general:
        examples, vary = _fill(ins.conditional_general_examples, listed=_listed(general, ins)), \
            _fill(ins.conditional_vary_kind)
    else:
        examples, vary = "", _fill(ins.conditional_vary_free)
    return _fill(ins.conditional_prompt, intro=_fill(ins.proposal_intro),
                 command_line=_fill(ins.command_line, command=command), described_line=described_as(command_doc, ins),
                 context=context_block(context, ins), name=field.name, kind=ins.kind(field.kind),
                 description=field.description,
                 pattern=pattern_line(field, ins), examples=examples, not_repeat=_not_repeat(field, ins), on=on.name,
                 value=choice_value, meant=_fill(ins.conditional_meant, meaning=meaning) if meaning else "",
                 on_description=on.description, choices=", ".join(map(str, on.choices)),
                 rest=_rest(others, {field.name}, ins), count=settings.count, vary=vary)


def suggest_conditional(command: str, command_doc: str, field: FieldSpec, on: FieldSpec, choice_value: str,
                        others: Sequence[FieldSpec], *, complete: Callable[[str], str], model: str,
                        settings: ProposalSettings, context: WorkflowContext = WorkflowContext(),
                        cache_path: Optional[Path] = None) -> tuple[list[Any], dict]:
    """``(values, record)`` proposed for *field* when the choice *on* has *choice_value* (``_keep``: refusals counted by
    reason in ``record["refused"]``); cached by prompt. An unreadable answer is not cached (``unreadable``)."""
    prompt = conditional_prompt(command, command_doc, field, on, choice_value, others, context, settings)
    key = hashlib.sha256(f"cond{CONDITIONAL_PROMPT_VERSION}|{model}|{prompt}".encode()).hexdigest()[:20]
    cache = read_json_file(cache_path) if cache_path else {}
    asked = not (key in cache and "answer" in cache[key])
    record = {"command": command, "field": field.name, "on": on.name, "choice_value": str(choice_value), "model": model}
    found = first_json(complete(prompt), list) if asked else cache[key]["answer"]   # the RAW answer: rules re-apply
    if found is None or (found and not any(isinstance(v, (str, int, float)) and not isinstance(v, bool)
                                           for v in found)):
        return [], {**record, "values": [], "refused": {}, "unreadable": True, "asked": True}
    kept, refused = _keep(field, found)
    record = {**record, "values": kept, "refused": refused, "answer": found,
              **({"empty_answer": True} if not found else {})}
    if cache_path and asked:
        merge_write(cache_path, key, record)
    return kept, {**record, "asked": asked}
