"""Blind check of phrasings: does the wording say what the pattern says? (bd fix-0iuo.4, made generic in fix-0iuo.23)

Round 11 (bd fix-0iuo.25): the blind reader is the second step of a row's verification, the LLM reader of what code
cannot judge: a choice or a flag carried by wording, and an argument the pattern holds absent. A value the pattern GIVES
is judged by the code check (``verify.code_check``), so ``verdict`` never compares a given slot's reading (it is still
asked: the prompt is the same for every request).

A second model call reads a phrasing (its slots filled with one sample) WITHOUT being told the pattern, and answers for
each choice and flag argument which value the text expresses (or JSON ``null``), and for each other argument the words of
the request that refer to it and the VALUE a program should receive for it from this request (``null`` when the request
leaves it to be asked). Reading a value, as the extractor does, is what catches a request that writes a value for an
argument its pattern holds absent (a value written in words, a sum, a description of one); no word list of this package
decides what a reference is. A phrasing is kept
only when every answer agrees with its pattern. The check is per phrasing, never per filled row, and its readings are
cached under a key that holds every input of the reading (``item_key``: the model id, the reader id and a digest of the
rendered prompt for that one request), so a changed description, argument, prompt template or reader asks again, and a
refill after a pool change asks nothing. The caller supplies the model as ``complete(prompt) -> text``; no call is made
here.

Agreement rule: a choice or flag whose pattern value is the argument's default may be answered ``null`` too (the request
then has the same arguments); an absent argument must be ``null`` or its default; a given slot is not compared. A choice the phrasing was told to leave
unwritten (``BlindItem.implied``, bd fix-0iuo.16) may be answered ``null`` or its value, never another value
(``expected``). Arguments named in ``BlindItem.unchecked`` (an argument the phrasing was free to state, for an intent-only
phrasing, ``phrasings.Phrasing.intent_only``) are asked but never compared.

ONE answer shape for every argument and both readers (bd fix-0iuo.23 round 7): ``{"words": <the request's words that
settle it>, "value": <its value or null>}`` (``Instructions.blind_slot``, ``blind_choice``, ``blind_flag``): with two
shapes in one JSON object a reader may write one shape for every argument, and a strict parser then discards the reading.
The parser (``read_entry``) is tolerant only
where the entry can mean one thing: an object with a ``"value"`` key (other keys ignored: only the value is compared) or a
bare scalar or ``null`` in place of the object (the value without its words; the words are never compared). An entry that
is a list, an object with no ``"value"``, an object whose value is a list or object, or an argument left out is not read;
for a flag, only JSON's own literals are a value. A request one of whose entries is not read has NO reading: a parse
failure, counted (``stats["parse_failures"]``), asked again up to *max_attempts* times, then ``unanswered``, which
``verdict`` returns as ``{"ok": False, "unanswered": True}``: never a misreading (``mismatches`` is empty). The
unanswered result is cached for that request like a reading (round 11J: results per request, ``check``).

A prompt the caller refuses to send (*refusals*, such as a prompt holding a private value) degrades per request, not per
stage: a refused batch is asked again one request per call, so only a request whose own prompt is refused stays unread,
with the verdict ``{"ok": False, "refused": True}`` (``stats["refused_batches"]``, ``stats["refused_items"]``).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import unicodedata
from typing import Callable, Iterable, Optional, Sequence

from .fields import CHOICE, FLAG, FieldSpec
from .jsonfiles import first_json
from .patterns import ABSENT, SLOT, Pattern
from .instructions import ENGLISH, Instructions, fill as _fill
from .phrasings import JsonCache

PROMPT_VERSION = 8
#: The internal answer of an argument the request does not settle (the reader's JSON ``null``).
NOT_STATED = "not stated"
#: The internal answer of an argument the reader's object left out ("missing" in a verdict).
MISSING = "missing"


@dataclasses.dataclass(frozen=True)
class BlindItem:
    id: str
    template: str          # the phrasing with its slots
    text: str              # filled with one sample, what the model reads (and part of the cache key)
    pattern: Pattern
    #: The choice arguments the phrasing leaves unwritten (``phrasings.Phrasing.implied``): read by ``verdict``, never shown.
    implied: tuple = dataclasses.field(default=(), compare=False)
    #: Arguments the phrasing was free to state (``phrasings.Phrasing.free``): asked, never compared.
    unchecked: tuple = dataclasses.field(default=(), compare=False)


def _norm_text(value) -> str:
    return unicodedata.normalize("NFKC", str(value)).casefold()


def _questions(fields: Sequence[FieldSpec], confirm: bool, ins: Instructions) -> str:
    lines = []
    for field in fields:
        meanings = ""
        if field.meanings and field.kind == CHOICE:
            meanings = _fill(ins.blind_meanings, meanings=ins.pair_separator.join(
                _fill(ins.meaning_pair, value=v, meaning=m) for v, m in field.meanings))
        if field.kind == CHOICE and field.words:
            meanings += _fill(ins.blind_words, words=ins.pair_separator.join(
                _fill(ins.meaning_pair, value=v, meaning=", ".join(json.dumps(w, ensure_ascii=False) for w in words))
                for v, words in field.words if words))
        if field.kind == CHOICE:
            lines.append(_fill(ins.blind_choice, name=field.name, description=field.description, meanings=meanings,
                               values=", ".join(json.dumps(str(c), ensure_ascii=False) for c in field.choices),
                               shape=_fill(ins.blind_choice_shape)))
        elif field.kind == FLAG:
            lines.append(_fill(ins.blind_flag, name=field.name, description=field.description,
                               shape=_fill(ins.blind_flag_shape)))
        else:
            lines.append(_fill(ins.blind_slot, name=field.name, description=field.description))
    return "\n".join(lines)


def prompt_for(command: str, doc: str, fields: Sequence[FieldSpec], items: Sequence[BlindItem],
               ins: Instructions = ENGLISH, confirm: bool = False) -> str:
    """The reader's prompt for *items* (``Instructions.blind_prompt``; *confirm*: the second reader's
    ``blind_prompt_confirm``, which makes the reader copy the words that decide each argument before it answers)."""
    numbered = "\n".join(_fill(ins.numbered_item, n=i + 1, text=item.text) for i, item in enumerate(items))
    return _fill(ins.blind_prompt_confirm if confirm else ins.blind_prompt, command=command,
                 doc=" ".join((doc or "").split()), questions=_questions(fields, confirm, ins), numbered=numbered)


def reading_prompt(command: str, doc: str, fields: Sequence[FieldSpec], text: str, reader: str = "a",
                   ins: Instructions = ENGLISH) -> str:
    """The prompt *reader* would be given for the one request *text*: what a reading's cache key digests."""
    item = BlindItem("key", text, text, Pattern(()))
    return prompt_for(command, doc, fields, [item], ins, confirm=reader == "b")


class _Unreadable(ValueError):
    """One argument's entry is not in the asked shape."""


def _flag_answer(value) -> str:
    if value is None:
        return NOT_STATED
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str) and value.strip().casefold() in ("true", "false"):   # JSON's own literals, quoted
        return value.strip().casefold()
    raise _Unreadable(f"flag answer {value!r}")


def _choice_answer(value) -> str:
    if value is None:
        return NOT_STATED
    if isinstance(value, (str, int, float)) and not isinstance(value, bool):
        return _norm_text(str(value).strip())
    raise _Unreadable(f"choice answer {value!r}")


def _slot_answer(value) -> str:
    """A slot's value as text. A JSON boolean is no value of a slot (the asked shape is text or ``null``): it is not
    read (``_Unreadable``: a parse failure, counted and asked again like any unreadable entry; bd fix-0iuo.24 M21)."""
    if value is None:
        return NOT_STATED
    if isinstance(value, (dict, list, bool)):
        raise _Unreadable(f"slot value {value!r}")
    text = " ".join(str(value).split())
    return text if text else NOT_STATED


def _entry_value(value):
    """The value of one argument's entry: the ``"value"`` of the asked object ``{"words", "value"}`` (other keys are not
    read), or the entry itself when it is a bare scalar or ``null`` (the value without its words: the words are never
    compared, so it means the same). Raises ``_Unreadable`` for a list, an object without ``"value"``, or an object
    whose ``"words"`` is not text."""
    if isinstance(value, dict):
        if "value" not in value or not isinstance(value.get("words", ""), (str, type(None))):
            raise _Unreadable(f"answer object {value!r}")
        return value["value"]
    if isinstance(value, list):
        raise _Unreadable(f"answer list {value!r}")
    return value


def read_entry(field: FieldSpec, value, confirm: bool = False) -> str:
    """One argument's entry of a reading in the internal form ``verdict`` reads: ``NOT_STATED``, a choice value or
    ``"true"``/``"false"`` (case folded), or the words that state a slot's value. Raises ``ValueError`` when the entry
    cannot be read (``_entry_value``; a flag's value must be a JSON literal, a choice's a scalar, a slot's not a list or
    object). Both readers ask the same shape; *confirm* is accepted for callers and changes nothing."""
    given = _entry_value(value)
    if field.kind == FLAG:
        return _flag_answer(given)
    if field.kind == CHOICE:
        return _choice_answer(given)
    return _slot_answer(given)


def parse_answers(raw: str, count: int, fields: Sequence[FieldSpec], reader: str = "a") -> dict[int, dict[str, str]]:
    """``{index (0-based): {argument: internal answer}}`` (``read_entry``) for the requests the answer reads cleanly.
    The answer is the first JSON object in *raw* (``jsonfiles.first_json``: decoded where it starts, never a greedy
    match); a request whose entry is missing, is not an object, lacks one of *fields* or has one entry ``read_entry``
    cannot read is left out (the caller counts it as a parse failure)."""
    found = first_json(raw, dict) or {}
    out: dict[int, dict[str, str]] = {}
    for key, value in found.items():
        if not (str(key).isdigit() and 1 <= int(key) <= count and isinstance(value, dict)):
            continue
        try:
            out[int(key) - 1] = {f.name: read_entry(f, value[f.name]) for f in fields}
        except (KeyError, _Unreadable):
            continue
    return out


def expected(field: FieldSpec, pattern: Pattern, implied: bool = False) -> set[str]:
    """The answers that agree with *pattern* for *field* (a slot argument: ``given``/``not stated``; its value is
    compared in ``verdict``).

    *implied* (a choice the phrasing was told to leave unwritten, bd fix-0iuo.16): ``null`` agrees as well as the
    pattern's value. A reader who reads ANOTHER value from the request means the request implies the wrong value."""
    level = pattern[field.name]
    if field.is_slot:
        return {"given"} if level.state == SLOT else {NOT_STATED}
    if level.state == ABSENT:     # a request that gives no value reads as the default value too
        return {NOT_STATED, _norm_text(field.default)} if field.has_default else {NOT_STATED}
    ok = {_norm_text(level.value)}
    if (field.has_default and level.value == field.default) or (implied and field.kind == CHOICE):
        ok.add(NOT_STATED)
    return ok


def _norm(value) -> str:
    return re.sub(r"\W+", " ", _norm_text(value)).strip()


def verdict(fields: Sequence[FieldSpec], pattern: Pattern, answers: Optional[dict[str, str]],
            implied: Iterable[str] = (), unchecked: Iterable[str] = ()) -> dict:
    """``{"ok", "mismatches": [{argument, expected, answered, slot}], "answers"}``; no answers (None) is not ok and is
    ``unanswered`` with no mismatch: the reader said nothing, so nothing was read differently.

    Choices and flags are checked one by one (``expected``). A slot the pattern holds absent must be read with no value
    (``null``) or as an echo of its default; a slot the pattern gives is not compared (the code check judges it,
    ``verify.code_check``). *implied*: the choice arguments the phrasing leaves unwritten (``expected``). *unchecked*:
    arguments never compared."""
    if answers is None:      # no reading at all: never a misreading (``unanswered``)
        return {"ok": False, "answers": None, "unanswered": True, "mismatches": []}
    bad = []
    skip = set(unchecked)
    implied = set(implied)
    for field in fields:
        if field.name in skip:
            continue
        got = answers.get(field.name, MISSING)
        if field.is_slot:
            if pattern[field.name].state == SLOT:
                continue                # a given value: the code check's
            if field.has_default and _norm(got) == _norm(field.default) and got != NOT_STATED:
                got = NOT_STATED          # the reader echoes the default for an argument the request does not give
            if got not in (NOT_STATED, MISSING):
                bad.append({"argument": field.name, "expected": [NOT_STATED], "answered": got, "slot": True})
            continue
        want = expected(field, pattern, field.name in implied)
        if _norm_text(got) not in want and got not in want:
            bad.append({"argument": field.name, "expected": sorted(want), "answered": got, "slot": False})
    return {"ok": not bad, "mismatches": bad, "answers": answers}


def item_key(model: str, prompt: str, reader: str = "a") -> str:
    """The cache key of one reading: the model id, the reader id and the whole prompt that reader is given for the one
    request (``reading_prompt``: the command, its description, every argument question, the template, the text). Any
    change to one of them is another key."""
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    return hashlib.sha256(f"{PROMPT_VERSION}|{model}|{reader}|{digest}".encode()).hexdigest()[:24]


def reading_key(model: str, command: str, doc: str, fields: Sequence[FieldSpec], text: str, reader: str = "a",
                ins: Instructions = ENGLISH) -> str:
    """``item_key`` of the reading of *text* by *reader*."""
    return item_key(model, reading_prompt(command, doc, fields, text, reader, ins), reader)


def misread_declared_word(fields: Sequence[FieldSpec]) -> Callable[["BlindItem", dict], bool]:
    """A ``check(reread=)`` rule (bd fix-0iuo.16): a cached reading is asked again when it disagrees with its pattern on
    a choice argument that declares words AND the request writes one of that argument's declared words."""
    by = {f.name: f for f in fields if f.kind == CHOICE and f.words}
    declared = {name: tuple(w for v, words in f.words for w in words) for name, f in by.items()}

    def rule(item: "BlindItem", answers: dict) -> bool:
        if not by:
            return False
        found = verdict(fields, item.pattern, answers, implied=item.implied, unchecked=item.unchecked)
        failed = {m["argument"] for m in found["mismatches"] if not m["slot"]} & set(by)
        from .phrasings import writes_any   # noqa: PLC0415
        return any(writes_any(item.text, declared[name]) for name in failed)
    return rule


def check(command: str, doc: str, fields: Sequence[FieldSpec], items: Sequence[BlindItem], *,
          complete: Callable[[str], str], model: str, cache: Optional[JsonCache] = None,
          batch_size: int = 1, reader: str = "a", max_attempts: int = 1,
          reread: Optional[Callable[[BlindItem, dict], bool]] = None,
          ins: Instructions = ENGLISH, refusals: tuple = (), stops: tuple = ()) -> tuple[dict[str, dict], dict]:
    """``({item id: verdict}, stats)``; ``stats`` counts ``calls``, ``cached``, ``parse_failures`` (requests a call's
    answer did not read cleanly, over every attempt), ``unanswered`` (requests with no clean reading after
    *max_attempts* asks), ``refused_batches`` and ``refused_items`` (see *refusals*), ``stopped`` (see *stops*) and
    ``reread`` when *reread* is given. *model*: the id of the model behind *complete*, used only in the cache key.
    *stops*: exception types *complete* raises when the reading must end (the caller's budget): every request still
    without a reading then gets the verdict ``{"ok": False, "stopped": <the exception's reason or class name>}``, and
    every request read before keeps its verdict (round 11, bd fix-0iuo.25: a caller reads a whole command's requests in
    one ``check``, so a stop must not cost the readings already made).
    *reread*: ``(item, cached answers) -> bool``; a cached reading it says yes to is asked again and replaced, unless the
    reading was itself made with the declared words shown (its record says ``words_shown``). *batch_size*: requests read
    in one call (default 1: each request read alone, as the runtime reads one request; a caller option). *max_attempts*:
    asks of a batch whose answer does not read (default 1: no second ask; a caller option). *ins*: the instructions.
    *refusals*: exception types *complete* raises for a prompt the caller will not send (the generator's private-value
    check): a refused batch of several requests is asked again one request per call, and a request whose own prompt is
    refused gets the verdict ``{"ok": False, "refused": True}``; any other exception propagates.

    Results are cached per REQUEST (round 11J, the owner's decision of 2026-11-26): a request's result is cached under
    ``reading_key`` (the model, the reader, the prompt template's version and the prompt that reads that one request),
    which no batch neighbour, order or cache state enters. A result is a reading, or ``unanswered`` (no clean reading
    after *max_attempts* asks: ``{"answers": None, "unanswered": True}``), so a rerun asks nothing it asked before. Every
    request is looked up first; only the requests with no result are asked, ONE per key (two requests with the same key
    take one reading), in item order, *batch_size* per call: adding a request asks that request alone, and a batch's
    prompt is built from the requests it asks only. A retry shows only the members still unread. Every result is cached
    as soon as its call is read. A refused or stopped request has no result and is not cached."""
    if max_attempts < 1 or batch_size < 1:
        raise ValueError(f"max_attempts and batch_size must be at least 1, got {max_attempts}, {batch_size}")
    refusals = tuple(refusals)
    stops = tuple(stops)
    stats = {"calls": 0, "cached": 0, "parse_failures": 0, "unanswered": 0,
             **({"refused_batches": 0, "refused_items": 0} if refusals else {}),
             **({"stopped": 0} if stops else {}),
             **({"reread": 0} if reread is not None else {})}
    by_key: dict[str, Optional[dict]] = {}          # key -> the result (answers or None when unanswered)
    refused: set = set()
    stopped: dict[str, str] = {}
    keys = {item.id: reading_key(model, command, doc, fields, item.text, reader, ins) for item in items}
    open_items: list = []                           # one request per key with no result, in item order
    open_keys: set = set()
    for item in items:
        key = keys[item.id]
        if key in by_key or key in open_keys:
            continue
        hit = cache.get(key) if cache else None
        if hit is not None and hit.get("answers") is not None and reread is not None and not hit.get("words_shown") \
                and reread(item, hit["answers"]):
            stats["reread"] += 1
            hit = None
        if hit is not None:
            by_key[key] = hit.get("answers")
            stats["cached"] += 1
        else:
            open_items.append(item)
            open_keys.add(key)

    def record(item: BlindItem, answers: Optional[dict]) -> dict:
        out = {"command": command, "template": item.template, "text": item.text, "reader": reader, "answers": answers}
        if answers is None:
            out["unanswered"] = True
        elif any(f.kind == CHOICE and f.words for f in fields):
            out["words_shown"] = True      # read with the declared words shown: never asked again by *reread*
        return out

    def ask(shown: list) -> None:
        """Read *shown* (requests with no result), *max_attempts* asks at most; a refusal of a batch of several asks
        each member alone, and a refusal of one member's own prompt marks it refused."""
        unread = list(shown)
        for _attempt in range(max_attempts):
            if not unread:
                break
            try:
                raw = complete(prompt_for(command, doc, fields, unread, ins, confirm=reader == "b"))
            except refusals:
                if len(unread) > 1:
                    stats["refused_batches"] += 1
                    for item in unread:
                        ask([item])
                else:
                    refused.add(keys[unread[0].id])
                    stats["refused_items"] += 1
                return
            found = parse_answers(raw, len(unread), fields, reader)
            stats["calls"] += 1
            still = []
            for index, item in enumerate(unread):
                if index not in found:
                    stats["parse_failures"] += 1
                    still.append(item)
                    continue
                by_key[keys[item.id]] = found[index]
                if cache:
                    cache.set(keys[item.id], record(item, found[index]))
            unread = still
        for item in unread:
            by_key[keys[item.id]] = None
            stats["unanswered"] += 1
            if cache:
                cache.set(keys[item.id], record(item, None))

    for start in range(0, len(open_items), batch_size):
        try:
            ask(open_items[start:start + batch_size])
        except stops as stop:
            reason = str(getattr(stop, "reason", "") or type(stop).__name__)
            for item in open_items:
                if keys[item.id] not in by_key and keys[item.id] not in refused:
                    stopped[keys[item.id]] = reason
            break
    out = {}
    for item in items:
        key = keys[item.id]
        if key in stopped:
            out[item.id] = {"ok": False, "answers": None, "stopped": stopped[key], "mismatches": []}
            if stops:
                stats["stopped"] += 1
        elif key in refused:
            out[item.id] = {"ok": False, "answers": None, "refused": True, "mismatches": []}
        else:
            out[item.id] = verdict(fields, item.pattern, by_key.get(key), item.implied, item.unchecked)
    return out, stats
