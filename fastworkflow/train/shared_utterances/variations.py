"""Style variations of rows that passed: an additional, UNCHECKED step for the intent view only (round 11, bd
fix-0iuo.25, owner's decision of 2026-11-25).

A row that passed every check of the run (the code check, the reader, the command's validation and the command check's
intent action) can be written again in the voice of other users. What is rewritten is the row's PHRASING, its slots
kept as written (``{name}``): the variation is filled with the row's own written values (``fill.Row.written``), so no
value (a recorded one included) ever reaches the prompt. A variation gets NO code check, NO reader and NO command check:
its rows are kind ``persona``, which is an intent-only kind (``dataset.INTENT_ONLY_KINDS``): they go to the intent view
and never to the extraction rows or pairs, and the manifest records them as unchecked, intent-only rows. The only test a
variation passes is the shape of its slots (``phrasings.slot_problem``: each slot of its pattern once, no other) and
that it differs from the phrasing it varies: a fill needs the first, and the second is no variation.

The personas are the framework's own (``fastworkflow.train.personas.persona_source_for_workflow``: the workflow's
``personas.json``, the file the framework's env setting names, else the framework's PersonaHub draw), drawn per command
by the framework's ``PersonaSource.select`` with the run's seed: never copied here.

How many variations each passed row gets is the caller's SIZE policy (``generate.Options.persona_variations``, default
1, its basis in ``report.SETTING_BASIS``); the
requests of one command are asked in batches of ``generate.Options.variation_batch_size`` (requests of several patterns
share a call; each keeps its own pattern's slots). The prompt's sentences are ``Instructions.variation_*``. The caller
gives the model as ``complete(prompt) -> text``. Results are cached per REQUEST (round 11J, the owner's decision of
2026-11-26, as the readers'): under ``item_key`` (the prompt template's version, the model and the prompt that asks that
one variation: the command, its description, the phrasing, its slots and the persona), which no batch neighbour enters;
only the requests with no result are batched (``vary``).
"""
from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path
from typing import Callable, Optional, Sequence

from .instructions import ENGLISH, Instructions, fill as _fill
from .jsonfiles import first_json
from .phrasings import JsonCache, Phrasing, slot_problem
from .patterns import ABSENT, SLOT, Pattern

PROMPT_VERSION = 2
#: Refusal reasons of a variation (identifiers, counted).
NO_JSON, WRONG_COUNT, NOT_A_STRING, SAME_TEXT = "no_json_array", "wrong_count", "not_a_string", "same_as_original"
#: Requests with no result: their own prompt was refused by the caller, or the caller stopped the step (its budget).
REFUSED_PROMPT, STOPPED = "prompt_refused", "stopped"


def personas_for(workflow_folder: Path, count: int, seed: int, command: str) -> tuple[list[str], dict]:
    """``(persona texts, record)``: *count* personas for *command*, drawn by the framework's persona machinery
    (``persona_source_for_workflow(folder).select(count, seed, command)``). ``record``: the source's name, its
    fingerprint and pool size, never a persona text."""
    from fastworkflow.train.personas import persona_source_for_workflow   # noqa: PLC0415
    source = persona_source_for_workflow(str(workflow_folder))
    selection = source.select(count, seed, command)
    return list(selection.personas), {"source": selection.source, "fingerprint": selection.fingerprint,
                                      "pool_size": selection.pool_size, "drawn": len(selection.personas)}


@dataclasses.dataclass(frozen=True)
class Asked:
    """One variation to write: the phrasing it varies, the pattern that phrasing was written for, and the persona."""
    phrasing: Phrasing
    persona: str
    pattern: Pattern


def _slots(pattern: Pattern) -> list[str]:
    return [n for n, level in pattern.levels if level.state == SLOT]


def prompt_for(command: str, doc: str, asked: Sequence[Asked], ins: Instructions = ENGLISH) -> str:
    """The prompt that asks one variation per item of *asked* (requests of one command, of any of its patterns)."""
    numbered = "\n".join(_fill(ins.variation_line, n=i + 1, label=ins.voice_label, persona=a.persona,
                               text=a.phrasing.text) for i, a in enumerate(asked))
    first_slot = next((s for a in asked for s in _slots(a.pattern)), None)
    return _fill(ins.variation_prompt, command_line=_fill(ins.command_line, command=command),
                 described_line=_fill(ins.described_line, doc=" ".join((doc or "").split()) or ins.no_description),
                 slot_example="{" + first_slot + "}" if first_slot else "{...}", numbered=numbered, count=len(asked))


def item_key(model: str, command: str, doc: str, item: Asked, ins: Instructions = ENGLISH) -> str:
    """The cache key of one variation's result: the prompt template's version, the model and the whole prompt that asks
    for that one variation (``prompt_for`` with *item* alone: the command, its description, the phrasing, its slots, the
    persona, one line asked). No batch neighbour, order or cache state enters it."""
    prompt = prompt_for(command, doc, [item], ins)
    return hashlib.sha256(f"{PROMPT_VERSION}|item|{model}|{prompt}".encode()).hexdigest()[:24]


def batch_results(command: str, batch: Sequence[Asked], texts: Optional[list]) -> list[dict]:
    """One result per item of *batch* from the batch's answer *texts* (the JSON array it answered, None when no ask gave
    one): the entry at the item's position (``answer``), or ``missing`` with why (``no_json_array``; ``wrong_count``
    when the array has no entry at that position). An array longer or shorter than the batch is read by position (the
    one rule, also for a cache written per batch before round 11J); entries past the batch are not read."""
    out = []
    for j, item in enumerate(batch):
        result = {"command": command, "phrasing": item.phrasing.text}
        if texts is None:
            result["missing"] = NO_JSON
        elif j >= len(texts):
            result["missing"] = WRONG_COUNT
        else:
            result["answer"] = texts[j]
        out.append(result)
    return out


def vary(command: str, doc: str, asked: Sequence[Asked], *, complete: Callable[[str], str], model: str,
         cache: Optional[JsonCache] = None, ins: Instructions = ENGLISH, max_attempts: int = 1, batch_size: int = 1,
         refusals: tuple = (), stops: tuple = ()) -> tuple[list[tuple[Asked, Phrasing]], dict]:
    """``([(asked item, variation)], record)``: one phrasing per item of *asked* that the model wrote, that keeps its
    pattern's slots exactly (``phrasings.slot_problem``) and that differs from the phrasing it varies; its id is the
    varied phrasing's with ``:v`` and the item's position in *asked*, its ``persona`` the persona.

    Results per REQUEST (round 11J): every item is looked up under ``item_key`` first; only the items with no result are
    asked, ONE per key (two items with the same key take one result), in *asked* order, *batch_size* per call, so an
    added item is asked alone with the other new ones. A result is the model's entry for that item (``answer``), or
    ``missing`` with why (``no_json_array``: no answer of the batch was a JSON array after *max_attempts* asks;
    ``wrong_count``: the array had no entry at the item's position), cached as soon as its call is read, so a rerun asks
    nothing it asked before. *refusals*: exception types *complete* raises for a prompt the caller will not send: a
    refused batch of several items is asked again one item per call, and an item whose own prompt is refused counts
    ``prompt_refused`` (not cached). *stops*: exception types that end the step (every item still without a result
    counts ``stopped``). ``record``: ``asked``, ``kept``, ``refused`` (reason identifier -> count), ``calls`` (model
    calls answered), ``cached`` (keys answered by the cache)."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    record = {"asked": len(asked), "kept": 0, "refused": {}, "calls": 0, "cached": 0}
    refused: dict[str, int] = record["refused"]
    keys = [item_key(model, command, doc, a, ins) for a in asked]
    results: dict[str, dict] = {}
    open_: list[int] = []
    open_keys: set = set()
    for i, key in enumerate(keys):
        if key in results or key in open_keys:
            continue
        hit = cache.get(key) if cache else None
        if hit is not None:
            results[key] = hit
            record["cached"] += 1
        else:
            open_.append(i)
            open_keys.add(key)
    refused_keys: set = set()

    def ask(indices: list[int]) -> None:
        batch = [asked[i] for i in indices]
        texts = None
        try:
            for _attempt in range(max(1, max_attempts)):
                found = first_json(complete(prompt_for(command, doc, batch, ins)), list)
                record["calls"] += 1
                if found is not None:
                    texts = found
                    break
        except refusals:
            if len(indices) > 1:
                for i in indices:
                    ask([i])
            else:
                refused_keys.add(keys[indices[0]])
            return
        if texts is not None and len(texts) > len(batch):
            refused[WRONG_COUNT] = refused.get(WRONG_COUNT, 0) + len(texts) - len(batch)
        for i, result in zip(indices, batch_results(command, batch, texts)):
            results[keys[i]] = result
            if cache:
                cache.set(keys[i], result)

    for start in range(0, len(open_), batch_size):
        try:
            ask(open_[start:start + batch_size])
        except stops:
            break
    out: list[tuple[Asked, Phrasing]] = []
    for i, item in enumerate(asked):
        key = keys[i]
        if key in refused_keys:
            refused[REFUSED_PROMPT] = refused.get(REFUSED_PROMPT, 0) + 1
            continue
        result = results.get(key)
        if result is None:
            refused[STOPPED] = refused.get(STOPPED, 0) + 1
            continue
        if "missing" in result:
            refused[result["missing"]] = refused.get(result["missing"], 0) + 1
            continue
        text = result["answer"]
        if not isinstance(text, str):
            refused[NOT_A_STRING] = refused.get(NOT_A_STRING, 0) + 1
            continue
        text = " ".join(text.split())
        absent = [n for n, level in item.pattern.levels if level.state == ABSENT]
        problem = slot_problem(text, _slots(item.pattern), absent)
        if problem is None and text == item.phrasing.text:
            problem = SAME_TEXT
        if problem:
            refused[problem] = refused.get(problem, 0) + 1
            continue
        out.append((item, dataclasses.replace(item.phrasing, id=f"{item.phrasing.id}:v{i}", text=text,
                                              persona=item.persona)))
    record["kept"] = len(out)
    return out, record


def filled(template: str, written: dict) -> str:
    """*template* filled with a row's written values (``fill.render``: the values exactly as the row wrote them)."""
    from .fill import render   # noqa: PLC0415
    return render(template, written)
