"""Stage 3 of the shared set: phrasings with named slots for one command and one pattern (bd fix-0iuo.3, made generic in
fix-0iuo.23).

A model writes N requests for a command that follow one pattern: the slot arguments of the pattern are written as named
slots (``{title}``), and a choice or a flag is carried by the wording alone. An argument the pattern leaves absent is not
mentioned. The text is parsed and validated in code (every slot exactly once, no other slot, nothing empty or repeated); a
refused phrasing is counted with its reason (an identifier, never text). The caller gives the model as
``complete(prompt) -> text`` and the model's id (used only in cache keys); this module makes no call of its own, imports
no model stack, and keeps answers in a JSON cache keyed by the whole prompt, so a re-run asks nothing twice.

What a prompt holds (``prompt_for``): the fixed instructions about the FORM of the task, all of them from the caller's
``instructions.Instructions`` object (no sentence is written here), and, as content, only what the workflow being
generated for declares: the command's name and docstring, each argument's name, type, description, values, meanings and
declared examples, the command's seed utterances, its splitter's sub-task examples (``register.splitter_examples``). ONE
seed utterance is shown per call (``choose_example``, round 11): the writer follows its sentence shape. A command with no arguments gets a prompt too, and so does a REQUIRED argument the extractor cannot
label (``FieldSpec.unsupported_reason``): it is written freely in plain words and every such phrasing is
``Phrasing.intent_only`` (usable for intent rows, never for extraction labels).

A slot argument that declares ``examples`` gets ONE of them shown in the prompt (``slot_example``); the request must still
write the slot, and a request that writes the shown example is refused.

The ``subtask`` variant (requests in the register of the agent path) is told the register as MEASURED on the sub-task
examples it is shown (``register.register_profile``); each of its lines names one shown example whose sentence shape to
follow. A request that writes a word of the shown examples that the rest of the prompt does not write is refused
(``style_leaks``), so a style example's domain never reaches a request.

Distractor clauses (``write_distractors``): sentences in the workflow's own register that mention one other value as the
slot ``{value}`` and state no value of the command (``distractor_problem``), for ``fill`` to put beside a request.
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import random
import re
import threading
import unicodedata
from pathlib import Path
from typing import Any, Callable, Collection, Optional, Sequence

from .conventions import ENGLISH as ENGLISH_CONVENTIONS, Conventions
from .fields import CHOICE, FLAG, FieldSpec
from .instructions import ENGLISH, Instructions, fill as _fill
from .jsonfiles import first_json, read_json_file, write_atomic
from .patterns import ABSENT, SLOT, VALUE, Pattern

PROMPT_VERSION = 6
#: Phrasings asked per pattern in one call when the caller gives no count (``phrase(count=)``; the driver plans counts
#: per pattern, ``generate.plan_phrasings``).
DEFAULT_COUNT = 6

#: Refusal reasons (identifiers, counted in the manifest; never a text of the request).
EMPTY, SLOT_FOR_ABSENT, UNKNOWN_SLOT, REPEATED_SLOT, MISSING_SLOT, BRACES_LEFT = (
    "empty", "slot_for_absent_argument", "unknown_slot", "repeated_slot", "missing_slot", "braces_left_over")
AFTER_NAME_NOT_LAST, EXAMPLE_COPIED, STYLE_WORD_COPIED = (
    "after_command_name_slot_not_last", "example_value_copied", "style_example_word_copied")
DUPLICATE, MORE_THAN_ASKED, NO_JSON, IMPOSSIBLE, NOT_A_STRING = (
    "duplicate", "more_than_asked", "no_json_array", "impossible", "not_a_string")
#: Refusals of an ANSWER, not of a written request (its "text" is the raw answer or the writer's reason): never shown to
#: a writer as a rejected attempt (``generate``'s writer-stage regeneration).
PARSE_REFUSALS = frozenset({NO_JSON, NOT_A_STRING, IMPOSSIBLE, MORE_THAN_ASKED})
#: Kinds of scaffolding ``scaffolding_problem`` refuses (``scaffolding:<kind>``; the manifest counts each).
SCAFFOLD_KINDS = ("argument_label", "argument_identifier", "description_label", "state_word", "instruction_label",
                  "placeholder", "command_identifier")
#: The one slot a distractor clause holds: where ``fill`` writes a value that is NOT an argument value of the row.
DISTRACTOR_SLOT = "value"
DISTRACTOR_PROMPT_VERSION = 2
DISTRACTOR_STATES_VALUE, DISTRACTOR_SLOT_COUNT = "states_a_value_of_the_command", "not_exactly_one_value_slot"


def _normal(text) -> str:
    from .workflow_vocabulary import normal   # noqa: PLC0415  (one normalisation for the package)
    return normal(text)


def _text_words(text) -> list[str]:
    from .workflow_vocabulary import text_words   # noqa: PLC0415
    return text_words(text)


def seeds_write_typed_form(seeds: Sequence[str], names: Sequence[str],
                           conventions: Conventions = ENGLISH_CONVENTIONS) -> bool:
    """Whether one of *seeds* writes an argument as ``name: value`` (an argument name of *names*, as a whole word,
    followed by a colon mark of *conventions*, ``Conventions.colon_marks``): the workflow's own evidence that its users
    type that form."""
    if not conventions.colon_marks:
        return False
    colon = "[" + re.escape(conventions.colon_marks) + "]"
    return any(re.search(rf"(?<!\w){re.escape(n)}\s*{colon}", s) for s in seeds for n in names)


@dataclasses.dataclass(frozen=True)
class Phrasing:
    id: str
    text: str                  # with the pattern's slots written as {name}
    persona: str
    style: str                 # the form the line asked for
    variant: str = "seeds"     # "seeds" or "subtask"
    regenerated: bool = False  # written by the one regeneration attempt after a failed check
    #: The choice arguments this phrasing leaves unwritten (only rows built by ``fill.fill_implied`` have any).
    implied: tuple = ()
    #: ``((choice argument, word), ...)``: the word this phrasing was told to write for a choice value.
    choice_words: tuple = ()
    #: The arguments this phrasing was free to state in plain words (``free_arguments``). The blind check does not
    #: compare them (``blind_check.BlindItem.unchecked``).
    free: tuple = ()
    #: True when ``free`` is not empty: a row filled from it is usable for INTENT only.
    intent_only: bool = False


#: The phrasing variants: day zero (seed utterances) and the register of the agent path (sub-task texts).
SEEDS, SUBTASK = "seeds", "subtask"


def command_fingerprint(command: str, doc: str, fields: Sequence[FieldSpec], seeds: Sequence[str], *,
                        examples_by: bool = True) -> str:
    """A digest of what the prompts of a command are built from (its fields, seeds and docstring). *examples_by* False
    leaves the per-choice examples out (they reach a prompt only through the one example shown for a slot, which the
    prompt text itself carries)."""
    spec = [[f.name, f.kind, f.required, repr(f.default), list(map(str, f.choices)), f.description, f.pattern,
             f.classifier_decides, list(f.meanings)]
            + ([{"words": [[v, list(w)] for v, w in f.words],
                 "examples_by": [f.examples_by[0], [[v, list(e)] for v, e in f.examples_by[1]]] if f.examples_by else []}]
               if (f.words or (examples_by and f.examples_by)) else [])
            for f in fields]
    blob = json.dumps([command, " ".join((doc or "").split()), spec, list(seeds)], sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def cache_keys(model: str, command: str, doc: str, fields: Sequence[FieldSpec], seeds: Sequence[str], pattern_key: str,
               prompt: str, round: int = 0, first: int = 0) -> list[str]:
    """The cache keys a phrasing prompt is looked up under, in order (each digests the model id, the command's
    declarations, the pattern, the WHOLE prompt, the *round* of the pattern it is asked in and the *first* line of a part
    of a split request): the key with the whole declaration, then the key without the per-choice examples, under which
    a new answer is stored. One key when the command declares no per-choice examples."""
    full = fingerprint(model, command_fingerprint(command, doc, fields, seeds), pattern_key, prompt, round, first)
    shown = fingerprint(model, command_fingerprint(command, doc, fields, seeds, examples_by=False), pattern_key, prompt,
                        round, first)
    return [full] if full == shown else [full, shown]


# --- the argument block ----------------------------------------------------------------------------------------------

def free_arguments(fields: Sequence[FieldSpec], pattern: Pattern) -> tuple:
    """The REQUIRED arguments the extractor cannot label (``FieldSpec.unsupported_reason``) that *pattern* holds absent:
    a request for the command carries them, so a phrasing may state them in plain words. A phrasing with any is
    ``intent_only``."""
    return tuple(f.name for f in fields
                 if f.unsupported_reason and _state(pattern, f.name) == ABSENT and f.required)


def _listed_choices(field: FieldSpec, cap: Optional[int]) -> tuple[list, int]:
    values = list(field.choices)
    if cap is None or len(values) <= cap:
        return values, 0
    return values[:cap], len(values) - cap


def _json_bool(value: Any) -> str:
    return "true" if value else "false"


#: How the writer is told a given choice or flag value (``WriterSettings.value_wording``, round 12, bd fix-0iuo.28):
#: ``plain`` (the value and a rule that refers to the description above), ``explicit`` (the value with its declared
#: meaning, the argument's description, written into the rule; it must be unmistakable in the request's own words, and a
#: flag at its default must invite no opposite reading).
VALUE_WORDING_RULES = ("plain", "explicit")


def _describe_value(field: FieldSpec, value: Any, ins: Instructions, wording: str = "plain") -> str:
    description = " ".join((field.description or "").split()) or ins.no_description
    if field.kind == FLAG:
        if field.has_default and bool(value) == bool(field.default):
            if wording == "explicit":
                opposite = _fill(ins.flag_opposite_of_true if value else ins.flag_opposite_of_false,
                                 description=description)
                return _fill(ins.flag_default_explicit, value=_json_bool(value), opposite=opposite)
            return _fill(ins.flag_default_value, value=_json_bool(value))
        if wording == "explicit":
            return _fill(ins.flag_true_explicit if value else ins.flag_false_explicit, description=description)
        return _fill(ins.flag_true) if value else _fill(ins.flag_false)
    meaning = dict(field.meanings).get(str(value))
    meant = _fill(ins.choice_meant, meaning=meaning) if meaning else ""
    if wording == "explicit":
        return _fill(ins.choice_value_explicit, value=value, meant=meant, name=field.name, description=description)
    return _fill(ins.choice_value, value=value, meant=meant, name=field.name)




def slot_example(field: FieldSpec, pattern: Optional[Pattern] = None) -> Optional[str]:
    """The one declared example of *field* the writer is shown for its slot: the longest (the first of equal length), as
    text; None when the field declares none. When *pattern* fixes the choice that the field's ``examples_by`` names to a
    value that has examples, the longest of THOSE; otherwise of ``FieldSpec.examples``."""
    examples = ()
    if pattern is not None and field.examples_by:
        on = field.examples_by[0]
        level = _level(pattern, on)
        if level is not None and level.state == VALUE:
            examples = field.examples_for(on, level.value)
    examples = [str(e) for e in (examples or field.examples) if str(e).strip()]
    return max(examples, key=len) if examples else None


def shown_examples(fields: Sequence[FieldSpec], pattern: Pattern) -> dict[str, str]:
    """``{slot argument: the example shown for it}`` for the slot arguments of *pattern* that declare examples."""
    out = {}
    for field in fields:
        if pattern[field.name].state == SLOT:
            example = slot_example(field, pattern)
            if example is not None:
                out[field.name] = example
    return out


#: What the writer is told about an argument its pattern leaves absent (``WriterSettings.absent_arguments``): ``hidden``
#: (round 6's rule: nothing, no instruction about an absent argument can reach a request), ``named`` (one line names
#: the arguments the request gives no value for, with their descriptions: a writer not told of an absent argument may
#: state it anyway, which the blind reader then refuses).
ABSENT_ARGUMENT_RULES = ("hidden", "named")


def _absent_line(fields: Sequence[FieldSpec], pattern: Pattern, ins: Instructions, free: Sequence[str],
                 only: Optional[Collection[str]] = None) -> str:
    """The ``named`` rule's line: every asked argument the pattern holds absent (not a free one, not one a classifier
    decides), by name and description; *only* (a set of names): just those of them (the required arguments a coverage
    pattern holds absent, ``WriterSettings.unsaid``); "" when there is none."""
    names = [f for f in fields if _state(pattern, f.name) == ABSENT and f.name not in free and not f.classifier_decides
             and (only is None or f.name in only)]
    if not names:
        return ""
    return _fill(ins.absent_arguments_line, arguments=ins.pair_separator.join(
        _fill(ins.absent_argument_item, name=f.name, description=f.description or ins.no_description) for f in names))


def _arguments_block(fields: Sequence[FieldSpec], pattern: Pattern, ins: Instructions, dependencies: Optional[dict],
                     lines_plan: Sequence[dict], max_listed_choices: Optional[int], free: Sequence[str],
                     absent_arguments: str = "hidden", unsaid: Collection[str] = (),
                     value_wording: str = "plain") -> str:
    """The arguments THIS request states, each with what the request must do with it. An argument the pattern holds
    absent is not shown at all (its name, description, values and any rule about leaving it out): the writer is given
    only what the row states, so no instruction about an absent argument can reach a request. That a request writes no
    value for an argument it does not know of is checked by the blind reader, which reads every argument
    (``blind_check``). The one exception is a free argument (``free_arguments``): the request carries it in plain words,
    so it is shown with that rule. *unsaid* (``WriterSettings.unsaid``, bd fix-0iuo.23 round 9): arguments the pattern
    holds absent that the request must leave unsaid, named in the ``named`` rule's line even under ``hidden``: the
    required arguments a "required argument not given" coverage pattern holds absent (no other pattern holds one)."""
    lines = []
    for field in fields:
        level = pattern[field.name]
        if level.state == ABSENT and field.name not in free:
            continue                      # the row does not state it: the writer is never told about it
        choices = ""
        if field.choices:
            listed, more = _listed_choices(field, max_listed_choices)
            choices = _fill(ins.choices_listed, values=", ".join(map(str, listed))) + (
                _fill(ins.choices_more, more=more) if more else "")
        head = _fill(ins.argument_head, name=field.name, kind=ins.kind(field.kind), choices=choices,
                     description=field.description)
        if field.meanings and field.kind == CHOICE:
            listed, _ = _listed_choices(field, max_listed_choices)
            shown = [(v, m) for v, m in field.meanings if v in {str(x) for x in listed}]
            if shown:
                head += _fill(ins.meanings_line, meanings=ins.pair_separator.join(
                    _fill(ins.meaning_pair, value=v, meaning=m) for v, m in shown))
        if level.state == SLOT:
            notes = ""
            on = (dependencies or {}).get(field.name)
            if on and pattern[on].state == VALUE:
                notes += _fill(ins.slot_kind_note, value=pattern[on].value, on=on)
            example = slot_example(field, pattern)
            if example is not None:
                notes += _fill(ins.slot_example_note, example=json.dumps(example, ensure_ascii=False), name=field.name)
            if field.after_command_name:
                notes += _fill(ins.slot_last_note)
            lines.append(head + _fill(ins.slot_rule_line, label=ins.request_label, name=field.name, notes=notes))
        elif level.state == VALUE:
            lines.append(head + _fill(ins.value_rule_line, label=ins.request_label,
                                      rule=_describe_value(field, level.value, ins, value_wording),
                                      note=_choice_word_note(field, level.value, lines_plan, ins)))
        else:                             # a free argument (the only absent one shown)
            lines.append(head + _fill(ins.value_rule_line, label=ins.request_label,
                                      rule=_fill(ins.free_rule, word=ins.free_word), note=""))
    absent = _absent_line(fields, pattern, ins, free) if absent_arguments == "named" else \
        (_absent_line(fields, pattern, ins, free, only=set(unsaid)) if unsaid else "")
    if not lines:
        return _fill(ins.no_arguments) + absent
    return "\n".join(lines) + absent


# --- how users say a choice value (bd fix-0iuo.16) -------------------------------------------------------------------

def choice_options(field: FieldSpec, value: Any) -> tuple:
    """The words a request may write for choice *value*: the value's own name and its declared words (``FieldSpec.words``),
    in that order, a repeat (by ``workflow_vocabulary.normal``) once; () when the value declares no word."""
    words = field.words_for(value)
    if not words:
        return ()
    out, seen = [], set()
    for w in (str(value), *words):
        if _normal(w) not in seen:
            seen.add(_normal(w))
            out.append(w)
    return tuple(out)


def omitted_words(field: FieldSpec, value: Any) -> tuple:
    """What a request that leaves *value* unwritten may not write: the value's own name (``_`` or ``-`` read as a space
    too) and its declared words, normalised (``workflow_vocabulary.normal``), sorted. No inflected form is added."""
    found = set()
    for w in (str(value), *field.words_for(value)):
        for form in {w, re.sub(r"[_\-]+", " ", w)}:
            form = " ".join(_normal(form).split())
            if form:
                found.add(form)
    return tuple(sorted(found))


def writes_any(text: str, words: Sequence[str]) -> bool:
    """Whether *text* writes one of *words* outside its slots: whole words (Unicode ``\\w`` boundaries), compared
    normalised (``workflow_vocabulary.normal``), any run of spaces."""
    bare = _normal(_SLOT.sub(" ", text))
    for word in words:
        parts = _normal(word).split()
        body = r"\s+".join(re.escape(w) for w in parts)
        if body and re.search(rf"(?<!\w){body}(?!\w)", bare):
            return True
    return False


def conditional_index(pool: Any) -> dict[str, tuple[str, frozenset]]:
    """``{slot argument: (choice argument, the choice values that have a per-choice list)}`` of a ``value_pool.Pool``: names
    only, never a value."""
    return {arg: (on, frozenset(str(v) for v, found in by_value.items() if found))
            for arg, (on, by_value) in sorted(pool.conditional.items())}


def _level(pattern: Pattern, name: str):
    try:
        return pattern[name]
    except KeyError:
        return None


def _state(pattern: Pattern, name: str) -> Optional[str]:
    level = _level(pattern, name)
    return level.state if level is not None else None


def _rank(key: str) -> int:
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def choice_word_plan(fields: Sequence[FieldSpec], pattern: Pattern, count: int, first: int = 0) -> list[dict]:
    """For each of *count* phrasings, ``{"words": {choice: word}}``: for each choice value of *pattern* with declared
    words, every line is given ONE of ``choice_options`` in turn from a seeded start (seeded by the pattern, so the prompt
    and its cache key are stable). Each choice field gets its own plan, so several choice fields of one command combine.
    *first*: the number of the first line (a later round of the same pattern goes on where the earlier one stopped)."""
    plan = [{"words": {}} for _ in range(count)]
    key = pattern.key()
    for field in fields:
        level = _level(pattern, field.name)
        options = choice_options(field, level.value) if level is not None and level.state == VALUE \
            and field.kind == CHOICE else ()
        if not options:
            continue
        start = _rank(f"{key}|{field.name}|words")
        for i in range(count):
            plan[i]["words"][field.name] = options[(start + first + i) % len(options)]
    return plan


def _line_note(entry: dict, ins: Instructions) -> str:
    """What one numbered line adds for its choice words (``choice_word_plan``); "" when nothing."""
    return "".join(ins.pair_separator + _fill(ins.line_call_word, name=arg, word=word)
                   for arg, word in sorted(entry["words"].items()))


def _choice_word_note(field: FieldSpec, value: Any, lines_plan: Sequence[dict], ins: Instructions) -> str:
    """What the argument block adds for a choice value with declared words; "" otherwise."""
    if not any(field.name in e["words"] for e in lines_plan):
        return ""
    listed = ", ".join(json.dumps(w, ensure_ascii=False) for w in choice_options(field, value))
    return _fill(ins.choice_words_note, words=listed, name=field.name)


def _pick(items: Sequence[str], key: str, index: int) -> str:
    offset = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    return items[(offset + index) % len(items)]


def line_forms(pattern_key: str, count: int, variant: str = SEEDS, style_count: int = 0, typed: bool = False,
               ins: Instructions = ENGLISH, first: int = 0, *, example: bool = True) -> list[str]:
    """The form of each line 0..count-1 (round 11: one seed per call, so no line names another example): a ``seeds``
    line follows the shown example request's sentence shape (``Instructions.seed_form``; ``seed_free_form`` when the
    command has no example, *example* False); *typed* (the workflow's own seeds write ``name: value``) alternates the
    typed form with it, seeded by the pattern. A ``subtask`` line follows one of the *style_count* shown sub-task
    examples (``Instructions.subtask_form``), or ``subtask_free_form`` when none is shown. *first*: the number of the
    first line (``choice_word_plan``)."""
    if variant == SUBTASK:
        if not style_count:
            return [ins.subtask_free_form for _ in range(count)]
        forms_ = [_fill(ins.subtask_form, k=k + 1) for k in range(style_count)]
        return [_pick(forms_, pattern_key + "t", first + i) for i in range(count)]
    base = (ins.seed_form,) if example else (ins.seed_free_form,)
    styles = (*base, ins.typed_form) if typed else base
    return [_pick(styles, pattern_key + "s", first + i) for i in range(count)]


@dataclasses.dataclass(frozen=True)
class Example:
    """The ONE example request a writer's call is shown (``choose_example``): ``text``; ``source`` ``seed`` (one of the
    command's seed utterances, ``index`` its position) or ``description`` (the first sentence of its docstring, when it
    has no seed); ``leave_out``: the words of it that write an argument the pattern holds absent (the writer is told to
    leave them out; empty when the example writes none)."""
    text: str
    source: str = "seed"
    index: int = -1
    leave_out: tuple = ()


def first_sentence(doc: str, conventions: Conventions = ENGLISH_CONVENTIONS) -> str:
    """The first sentence of *doc*: up to and including the first sentence end mark (``Conventions.sentence_end_marks``)
    that ends the text or is followed by a space; the whole text when there is none; "" for no text."""
    text = " ".join((doc or "").split())
    marks = conventions.sentence_end_marks
    if not text or not marks:
        return text
    found = re.search(rf"[{re.escape(marks)}](?=\s|$)", text)
    return text[:found.end()] if found else text


def absent_words(text: str, fields: Sequence[FieldSpec], pattern: Pattern, pool_values: dict) -> tuple:
    """What *text* writes of an argument *pattern* holds absent, judged in code: the argument's declared name or the
    framework's words for it (``embedding_head.humanise``), and, for a slot, any value of *pool_values* (``{argument:
    [values]}``), for a choice, its declared values and their words (found as whole words, compared normalised by the
    package's one rule, ``writes_any``), each as declared or as the pool holds it. Sorted, each once."""
    humanise = _humanise()
    found = set()
    for field in fields:
        if _state(pattern, field.name) != ABSENT:
            continue
        candidates = [field.name, humanise(field.name)]
        if field.is_slot:
            candidates += [str(v) for v in pool_values.get(field.name, ())]
        elif field.kind == CHOICE:
            candidates += [str(v) for v in field.choices] + [w for _v, ws in field.words for w in ws]
        for word in dict.fromkeys(c for c in candidates if str(c).strip()):
            if writes_any(text, [word]):
                found.add(str(word))
    return tuple(sorted(found))


def choose_example(fields: Sequence[FieldSpec], pattern: Pattern, seeds: Sequence[str], doc: str,
                   pool_values: dict, used: dict, conventions: Conventions = ENGLISH_CONVENTIONS) -> Optional[Example]:
    """The example request ONE writer's call is shown for *pattern* (round 11): a seed utterance, preferring one that
    writes no argument the pattern holds absent (``absent_words``), and among those the least used so far (*used*:
    ``{seed index: calls}``, updated here; ties by order), so unused seeds come first and the seeds rotate. When every
    seed writes such an argument, the one that writes the fewest such words (then the least used) is shown with those
    words to leave out (``Example.leave_out``). With no seed, the first sentence of the docstring (``first_sentence``),
    with its words to leave out the same way; None when there is neither."""
    if not seeds:
        text = first_sentence(doc, conventions)
        return Example(text, "description", -1, absent_words(text, fields, pattern, pool_values)) if text else None
    words = [absent_words(s, fields, pattern, pool_values) for s in seeds]
    best = min(range(len(seeds)), key=lambda i: (len(words[i]), used.get(i, 0), i))
    used[best] = used.get(best, 0) + 1
    return Example(seeds[best], "seed", best, words[best])


def style_sample(texts: Sequence[str], key: str, limit: Optional[int] = None) -> list[str]:
    """The style examples shown for one pattern (*key*): a seeded order of the distinct *texts*, at most *limit* (None:
    all of them)."""
    unique = sorted(set(texts))
    random.Random(key + "|style").shuffle(unique)
    return unique if limit is None else unique[:limit]


def _style_input(style_examples: Any) -> tuple[tuple, str]:
    """``(texts, source)`` of what a caller passes as style examples: a ``register.SplitterExamples`` (its own source)
    or plain texts (source ``workflow``)."""
    texts = getattr(style_examples, "texts", style_examples) or ()
    return tuple(texts), getattr(style_examples, "source", None) or "workflow"


#: What counts as a sub-task example's words leaking into a request (``WriterSettings.style_leak``, ``style_only_words``).
#: ``example_content``: a word that exactly ONE shown example writes and that neither the writer's prompt nor any public
#: text of the workflow (``WriterSettings.public_words``) writes, i.e. content of one example (its names, values, codes)
#: and never the register those examples share or the workflow's own vocabulary; ``prompt``: any word of a shown example
#: the writer's prompt does not write (the rule up to round 6; it also refuses the workflow's own vocabulary when the
#: prompt does not happen to write it); ``off`` (the default, neutral: bd fix-0iuo.24 G5): no check, so a writer's
#: request is never refused for a word it shares with a splitter example.
STYLE_LEAK_RULES = ("example_content", "prompt", "off")


@dataclasses.dataclass(frozen=True)
class WriterSettings:
    """The caller's settings of the writer's prompt (``generate.Options``): *max_listed_choices* (None: every value of a
    choice is listed), *style_examples_shown* (None: every splitter example is shown), *instructions*, *style_leak* (one
    of ``STYLE_LEAK_RULES``) and *public_words* (the words of every public text of the run: the workflow's declarations,
    splitter examples excluded, and the instructions; ``generate`` derives them), read by the ``example_content`` rule."""
    max_listed_choices: Optional[int] = None
    style_examples_shown: Optional[int] = None
    instructions: Instructions = ENGLISH
    style_leak: str = "off"
    public_words: frozenset = frozenset()
    absent_arguments: str = "hidden"
    #: Arguments held absent that THIS prompt names as unsaid whatever ``absent_arguments`` says (``_arguments_block``);
    #: ``generate`` sets it per pattern for the "required argument not given" coverage patterns only.
    unsaid: tuple = ()
    #: How a given choice or flag value is told (``VALUE_WORDING_RULES``).
    value_wording: str = "plain"

    def __post_init__(self):
        if self.style_leak not in STYLE_LEAK_RULES:
            raise ValueError(f"style_leak must be one of {STYLE_LEAK_RULES}, not {self.style_leak!r}")
        if self.absent_arguments not in ABSENT_ARGUMENT_RULES:
            raise ValueError(f"absent_arguments must be one of {ABSENT_ARGUMENT_RULES}, not {self.absent_arguments!r}")
        if self.value_wording not in VALUE_WORDING_RULES:
            raise ValueError(f"value_wording must be one of {VALUE_WORDING_RULES}, not {self.value_wording!r}")


def example_block(example: Optional[Example], ins: Instructions = ENGLISH) -> str:
    """The example request as the writer's prompt shows it (an ``Instructions.list_item``), with the words to leave out
    (``Instructions.example_leave_out``) when it writes an argument the pattern holds absent; ``no_seeds`` when there is
    no example."""
    if example is None:
        return _fill(ins.list_item, text=ins.no_seeds)
    out = _fill(ins.list_item, text=example.text)
    if example.leave_out:
        out += _fill(ins.example_leave_out, words=ins.pair_separator.join(
            json.dumps(w, ensure_ascii=False) for w in example.leave_out))
    return out


def prompt_for(command: str, doc: str, fields: Sequence[FieldSpec], pattern: Pattern,
               example: Optional[Example] = None, count: int = DEFAULT_COUNT, variant: str = SEEDS,
               dependencies: Optional[dict] = None, avoid: Sequence[dict] = (), style_examples: Any = (), *,
               typed: bool = False, settings: WriterSettings = WriterSettings(), first: int = 0) -> str:
    """The writer's prompt for ONE pattern, shown ONE example request (*example*, ``choose_example``). *avoid*: ``[{"text", "reason"}]`` earlier phrasings of this pattern a reader rejected (the
    regeneration). *first*: the number of its first line (``assignments``; a later round of the same pattern goes on
    where the earlier one stopped). A later round is asked with this same prompt and shown nothing of the earlier
    round: a repeat of an earlier phrasing is removed in code by the caller. *style_examples* (``subtask`` variant only): sub-task texts of the workflow's splitter
    (``register.splitter_examples``); a seeded sample is shown, the register measured on it is stated, and each line
    follows one of them."""
    ins = settings.instructions
    texts, _source = _style_input(style_examples)
    shown_style = style_sample(texts, pattern.key(), settings.style_examples_shown) \
        if (variant == SUBTASK and texts) else []
    plan = line_forms(pattern.key(), count, variant, len(shown_style), typed, ins, first, example=example is not None)
    lines_plan = choice_word_plan(fields, pattern, count, first)
    free = free_arguments(fields, pattern)
    slots = [n for n, level in pattern.levels if level.state == SLOT]
    seed_block = example_block(example, ins)
    slot_rule = _fill(ins.slot_rule_with_slots, slots=", ".join("{" + s + "}" for s in slots)) if slots \
        else _fill(ins.slot_rule_no_slots)
    again = _fill(ins.rejected_attempts, attempts="\n".join(
        _fill(ins.rejected_attempt_line, text=a["text"], reason=a["reason"]) for a in avoid)) if avoid else ""
    arguments = _arguments_block(fields, pattern, ins, dependencies, lines_plan, settings.max_listed_choices, free,
                                 settings.absent_arguments, settings.unsaid, settings.value_wording)
    doc_line = " ".join((doc or "").split()) or ins.no_description
    common = dict(command_line=_fill(ins.command_line, command=command),
                  described_line=_fill(ins.described_line, doc=doc_line), arguments=arguments, slot_rule=slot_rule,
                  seeds=seed_block, again=again, count=count, rules=_fill(ins.writer_rules, impossible=ins.impossible_key),
                  answer=_fill(ins.writer_answer, count=count))
    if variant == SUBTASK:
        from .register import register_description, register_profile   # noqa: PLC0415
        style = register = leak_rule = ""
        if shown_style:
            style = _fill(ins.subtask_style_block, whose=ins.subtask_whose_workflow,
                          examples="\n".join(_fill(ins.style_example_line, k=k + 1, text=s)
                                             for k, s in enumerate(shown_style)))
            register = "\n\n" + register_description(register_profile(shown_style, ins.conventions), ins)
            leak_rule = {"example_content": _fill(ins.subtask_leak_rule), "prompt": _fill(ins.subtask_leak_rule_prompt),
                         "off": ""}[settings.style_leak]
        numbered = "\n".join(_fill(ins.numbered_item, n=i + 1, text=_fill(ins.numbered_form, label=ins.form_label,
                                                                          form=form) + _line_note(lines_plan[i], ins))
                             for i, form in enumerate(plan))
        return _fill(ins.subtask_prompt, style=style, register=register, leak_rule=leak_rule, numbered=numbered,
                     **common)
    numbered = "\n".join(_fill(ins.numbered_item, n=i + 1, text=_fill(ins.numbered_form, label=ins.form_label, form=form)
                                                                   + _line_note(lines_plan[i], ins))
                         for i, form in enumerate(plan))
    return _fill(ins.writer_prompt, numbered=numbered, **common)


# --- the checks of a written text --------------------------------------------------------------------------------------

_SLOT = re.compile(r"\{([^{}]*)\}")

# --- the prompt's own scaffolding, refused in a request (bd fix-0iuo.23 rounds 2 and 3) ------------------------------
#
# A writer sometimes copies the instructions it was given into a request ("order_id: absent", "(no arguments)",
# "<unspecified>", "Typed call: ...", "Update my address1 to ..."). No word list decides that: the tokens are built at run
# time from the prompt the writer was shown, the instructions object in use and the workflow (``scaffold_for``), and
# ``scaffolding_problem`` refuses a request that writes one, by kind.


@dataclasses.dataclass(frozen=True)
class Scaffold:
    """What a request may not write because it is the writer's prompt, not a user's words (``scaffold_for``)."""
    names: tuple = ()          # the command's argument names
    identifiers: tuple = ()    # argument names that are no ordinary word of the workflow's own texts
    descriptions: tuple = ()   # argument descriptions (two words or more), refused as a label
    states: tuple = ()         # the state words the prompt itself writes (``Instructions.free_word``, when shown)
    labels: tuple = ()         # instruction labels (``Instructions.labels``) and the form labels of the line plan
    fixed_words: frozenset = frozenset()   # words of the prompt that no workflow text supplied
    commands: tuple = ()       # the workflow's command names in identifier form (``_command_identifiers``)
    typed: bool = False        # the workflow's seeds write ``name: value``: an argument name as a label is allowed
    #: The marks that make an argument name a label (``Conventions.colon_marks`` and ``assignment_marks``) and the state
    #: word window (``Conventions.state_word_window``), from the instructions' conventions (``scaffold_for``).
    label_marks: str = ENGLISH_CONVENTIONS.colon_marks + ENGLISH_CONVENTIONS.assignment_marks
    colon_marks: str = ENGLISH_CONVENTIONS.colon_marks
    state_window: int = ENGLISH_CONVENTIONS.state_word_window


def _is_identifier(name: str, words: set) -> bool:
    """Whether argument *name* is an identifier rather than an ordinary word of the workflow: it is not one of *words*
    (the words of the workflow's own texts: its description, seeds, field descriptions, values and examples). No mark of
    the name decides it (bd fix-0iuo.24 M10)."""
    return _normal(name) not in words


def _humanise():
    """The framework's rule for a command name as words (``fastworkflow.train.embedding_head.humanise``)."""
    from .fields import framework_function   # noqa: PLC0415
    return framework_function("fastworkflow.train.embedding_head", "humanise")


def _command_identifiers(command_names: Sequence[str]) -> set:
    """The workflow's command names a request may not write as whole tokens: a qualified name (``/``, the framework's
    qualifier) and a leaf the framework writes differently as words (``_humanise``: the leaf is an identifier form)."""
    humanise = _humanise()
    out = set()
    for name in command_names:
        if "/" in name:
            out.add(name)
        leaf = name.rpartition("/")[2]
        if humanise(leaf) != leaf:
            out.add(leaf)
    return out


def scaffold_for(prompt: str, fields: Sequence[FieldSpec], workflow_texts: Sequence[str] = (),
                 command_names: Sequence[str] = (), labels: Sequence[str] = (), typed: bool = False,
                 ins: Instructions = ENGLISH) -> Scaffold:
    """The scaffolding of one writer's prompt. *workflow_texts*: every text of the prompt the workflow supplied
    (descriptions, seeds, examples, values, personas, style examples): a word written there is the workflow's, never
    scaffolding. *command_names*: the workflow's qualified command names. *labels*: the line plan's form labels."""
    supplied = {w for t in workflow_texts for w in _text_words(t)}
    supplied |= {w for f in fields for w in _text_words(" ".join([f.description, *map(str, f.choices),
                                                                    *map(str, f.examples)]))}
    placeholders = {w for t in ins.placeholders() for w in _text_words(t)}
    fixed = frozenset({w for w in _text_words(_SLOT.sub(" ", prompt)) if w not in supplied} | placeholders)
    idents = _command_identifiers(command_names)
    conventions = ins.conventions
    inside = re.escape(conventions.comma_marks + "".join(conventions.apostrophe_marks) + "-")
    descriptions = []
    for f in fields:
        head = re.split(rf"[^\w\s{inside}]", " ".join((f.description or "").split()), maxsplit=1)[0].strip()
        if len(conventions.words(head)) >= conventions.description_label_min_words:
            descriptions.append(head)
    prompt_words = set(_text_words(_SLOT.sub(" ", prompt)))
    states = tuple(w for w in (ins.free_word,) if w and set(_text_words(w)) <= prompt_words)
    return Scaffold(names=tuple(f.name for f in fields),
                    identifiers=tuple(f.name for f in fields if _is_identifier(f.name, supplied)),
                    descriptions=tuple(dict.fromkeys(descriptions)), states=states,
                    labels=tuple(dict.fromkeys([*ins.labels(), *labels])), fixed_words=fixed,
                    commands=tuple(sorted(idents, key=len, reverse=True)), typed=typed,
                    label_marks=conventions.colon_marks + conventions.assignment_marks,
                    colon_marks=conventions.colon_marks, state_window=conventions.state_word_window)


def _is_placeholder(segment: str) -> bool:
    """The framework's own template-token verdict (``fastworkflow.parameters.rules.placeholder_like``)."""
    from .fields import framework_function   # noqa: PLC0415
    return bool(framework_function("fastworkflow.parameters.rules", "placeholder_like")(segment))


#: A segment edge: the start or end of the text, or a mark that is neither a word character nor a space (any script).
_EDGE_BEFORE = r"(?:^|[^\w\s]\s*)"
_EDGE_AFTER = r"(?:\s*[^\w\s]|\s*$)"


def scaffolding_problem(text: str, scaffold: Optional[Scaffold]) -> Optional[str]:
    """``"scaffolding:<kind>"`` (one of ``SCAFFOLD_KINDS``) when *text* (slots removed) writes its prompt's scaffolding,
    else None: an argument name followed by a colon or assignment mark (``Scaffold.label_marks``), an argument name that
    is an identifier (``Scaffold.identifiers``) anywhere as a whole token, or an argument description followed by a
    colon mark (all three allowed when the workflow's seeds write ``name: value``); a state word within
    ``Scaffold.state_window`` words of an argument name; an instruction label followed by a colon mark or standing alone
    between marks; a bracketed template token (the framework's verdict) or a
    parenthesised run of only the prompt's own fixed words; a workflow command name in identifier form as a whole
    token."""
    if scaffold is None:
        return None
    bare = unicodedata.normalize("NFKC", _SLOT.sub(" ", text))
    label = "[" + re.escape(scaffold.label_marks) + "]" if scaffold.label_marks else r"(?!)"
    colon = "[" + re.escape(scaffold.colon_marks) + "]" if scaffold.colon_marks else r"(?!)"
    if not scaffold.typed:
        for name in scaffold.names:
            if re.search(rf"(?<!\w){re.escape(name)}\s*{label}", bare, re.I):
                return "scaffolding:argument_label"
        for name in scaffold.identifiers:
            if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", bare, re.I):
                return "scaffolding:argument_identifier"
        for head in scaffold.descriptions:
            body = r"\s+".join(map(re.escape, head.split()))
            if re.search(rf"(?<!\w){body}\s*{colon}", bare, re.I):
                return "scaffolding:description_label"
    words = re.findall(r"\w+", bare.casefold())
    states = {s.casefold() for s in scaffold.states}
    names = {n.casefold() for n in scaffold.names}
    humanise = _humanise()
    spaced = {humanise(n).casefold() for n in scaffold.names}
    k = scaffold.state_window
    for i, w in enumerate(words):
        if w in states:
            near = " ".join(words[max(0, i - k):i + k + 1])
            if any(n in names for n in words[max(0, i - k):i + k + 1]) or any(
                    re.search(rf"(?<!\w){re.escape(sp)}(?!\w)", near) for sp in spaced if " " in sp):
                return "scaffolding:state_word"
    for label_text in scaffold.labels:
        name = r"\s+".join(map(re.escape, label_text.split()))
        if re.search(rf"(?<![\w-]){name}\s*{colon}", bare, re.I) or \
                re.search(rf"{_EDGE_BEFORE}{name}{_EDGE_AFTER}", bare, re.I):
            return "scaffolding:instruction_label"
    for match in re.finditer(r"<[^<>]*>|\{[^{}]*\}", bare):
        if _is_placeholder(match.group(0)):
            return "scaffolding:placeholder"
    for match in re.finditer(r"\(([^()]*)\)", bare):
        inner = _text_words(match.group(1))
        if inner and all(w in scaffold.fixed_words for w in inner):
            return "scaffolding:placeholder"
    for ident in scaffold.commands:
        if re.search(rf"(?<![\w/]){re.escape(ident)}(?![\w/])", bare, re.I):
            return "scaffolding:command_identifier"
    return None


def _after_command_name_not_last(text: str, last: Sequence[str]) -> bool:
    """Whether a slot of an argument the runtime fills from the text AFTER the command name
    (``FieldSpec.after_command_name``) is followed by another slot."""
    order = _SLOT.findall(text)
    return any(s in order and order.index(s) != len(order) - 1 for s in last)


def slot_problem(text: str, slots: Sequence[str], absent: Sequence[str]) -> Optional[str]:
    """Why the braces of *text* do not fit a pattern with these *slots* and *absent* arguments (each slot exactly once,
    no other slot, no brace left over), or None: what a fill needs (``fill.fill_phrasing`` refuses such a phrasing)."""
    found_slots = _SLOT.findall(text)
    if not text:
        return EMPTY
    if any(s in absent for s in found_slots):
        return SLOT_FOR_ABSENT
    if any(s not in slots for s in found_slots):
        return UNKNOWN_SLOT
    if any(found_slots.count(s) > 1 for s in slots):
        return REPEATED_SLOT
    if any(s not in found_slots for s in slots):
        return MISSING_SLOT
    if "{" in _SLOT.sub("", text) or "}" in _SLOT.sub("", text):
        return BRACES_LEFT
    return None


def _writes_example(text: str, examples: Sequence[str]) -> bool:
    """Whether *text* writes one of the example values the writer was shown (as written, whole words), outside a slot."""
    bare = _SLOT.sub(" ", text)
    return any(e.strip() and re.search(rf"(?<!\w){re.escape(e)}(?!\w)", bare) for e in examples)


def style_only_words(style_examples: Sequence[str], allowed_texts: Sequence[str], *, allowed_words: frozenset = frozenset(),
                     single_example: bool = False) -> frozenset:
    """The words (``workflow_vocabulary.text_words``) of *style_examples* that none of *allowed_texts* writes and that
    are not in *allowed_words*: the words a writer could only have taken from the style examples. *allowed_texts*: the
    rest of the prompt, so no stop-word list is needed: a word the instructions or the declarations use is allowed.
    *single_example*: only the words exactly one of *style_examples* writes (a word several examples share is their
    register, not one example's content)."""
    allowed = {w for t in allowed_texts for w in _text_words(t)} | set(allowed_words)
    per = [set(_text_words(t)) for t in style_examples]
    counts = collections.Counter(w for words in per for w in words)
    return frozenset(w for words in per for w in words
                     if w not in allowed and (not single_example or counts[w] == 1))


def style_leaks(text: str, style_only: frozenset) -> tuple:
    """The words of *text* (slots removed) that are in *style_only* (``style_only_words``), sorted. () when none."""
    if not style_only:
        return ()
    return tuple(sorted({w for w in _text_words(_SLOT.sub(" ", text)) if w in style_only}))


def text_problem(text: str, slots: Sequence[str], absent: Sequence[str], *, shown: Sequence[str] = (), style_only: frozenset = frozenset(),
                 after_command_name: Sequence[str] = (), scaffold: Optional[Scaffold] = None) -> Optional[str]:
    """Why *text* is not an acceptable phrasing for a pattern with these *slots* and *absent* arguments, or None. The one
    rule set, applied to a fresh answer and again to a cached one. *shown*: the example
    values the writer was shown. *style_only*: the words only the style examples write (``style_only_words``).
    *after_command_name*: the arguments whose slot must be the last one. *scaffold*: ``scaffolding_problem``."""
    problem = slot_problem(text, slots, absent)
    if problem:
        return problem
    if (problem := scaffolding_problem(text, scaffold)):
        return problem
    if after_command_name and _after_command_name_not_last(text, after_command_name):
        return AFTER_NAME_NOT_LAST
    if shown and _writes_example(text, shown):
        return EXAMPLE_COPIED
    if style_only and style_leaks(text, style_only):
        return STYLE_WORD_COPIED
    return None


def implied_words(fields: Sequence[FieldSpec], pattern: Pattern, implied: Sequence[str]) -> tuple:
    """The words a phrasing whose *implied* choices are left unwritten may not write (``omitted_words`` of each)."""
    by = {f.name: f for f in fields}
    return tuple(w for name in implied if name in by and _state(pattern, name) == VALUE
                 for w in omitted_words(by[name], pattern[name].value))


def parse_phrasings(raw: str, pattern: Pattern, count: int, *, impossible_key: str = ENGLISH.impossible_key,
                    **rules) -> tuple[list[tuple[int, str]], list[dict]]:
    """``(kept, refused)``: ``kept`` is ``[(index in the answer, text)]``; ``refused`` is ``[{"text", "reason"}]``
    (reasons: the identifiers of this module and ``text_problem``'s). The answer is the first complete JSON array in *raw*
    that holds a string or an object (``jsonfiles.first_json``). *rules*: ``text_problem``'s keyword arguments."""
    found = first_json(raw, list, accept=lambda items: any(isinstance(i, (str, dict)) for i in items)) or []
    if not found:
        return [], [{"text": raw or "", "reason": NO_JSON}]
    slots = [n for n, level in pattern.levels if level.state == SLOT]
    absent = {n for n, level in pattern.levels if level.state == ABSENT}
    kept, refused, seen = [], [], set()
    for index, item in enumerate(found):
        if isinstance(item, dict) and isinstance(item.get(impossible_key), str):
            refused.append({"text": "", "reason": IMPOSSIBLE, "why": item[impossible_key]})
            continue
        if not isinstance(item, str):
            refused.append({"text": str(item), "reason": NOT_A_STRING})
            continue
        text = " ".join(item.split())
        reason = text_problem(text, slots, absent, **rules)
        if reason is None and _normal(text) in seen:
            reason = DUPLICATE
        if reason:
            refused.append({"text": text, "reason": reason, "index": index})
            continue
        seen.add(_normal(text))
        kept.append((index, text))
    if len(found) > count:
        refused.extend({"text": text, "reason": MORE_THAN_ASKED, "index": index} for index, text in kept[count:])
        kept = kept[:count]
    return kept, refused


def fingerprint(model: str, command_fp: str, pattern_key: str, prompt: str, round: int = 0, first: int = 0) -> str:
    """The cache key of one writer's answer. *round* (0: the first round of the pattern) is part of it from round 1 on,
    so a later round whose prompt happens to equal an earlier round's is a new ask, not the earlier answer replayed;
    *first* (0: a request's first line) likewise, so two parts of a split request whose prompts happen to read the same
    are two asks (round 11H)."""
    tail = (f"|round {round}" if round else "") + (f"|first {first}" if first else "")
    return hashlib.sha256(f"{PROMPT_VERSION}|{model}|{command_fp}|{pattern_key}|{prompt}{tail}".encode()).hexdigest()[:24]


class JsonCache:
    """A JSON file of records, loaded once, written atomically every *flush_every* writes and on ``flush``.
    Safe to share between threads."""

    def __init__(self, path: Optional[Path], flush_every: int = 25):
        self.path, self.flush_every, self._lock, self._pending = path, flush_every, threading.Lock(), 0
        self.data: dict = read_json_file(Path(path)) if path else {}     # a corrupted file names itself (CacheFileError)

    def get(self, key: str):
        return self.data.get(key)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self.data[key] = value
            self._pending += 1
            if self._pending >= self.flush_every:
                self._write()

    def flush(self) -> None:
        with self._lock:
            self._write()

    def _write(self) -> None:
        self._pending = 0
        if self.path:
            write_atomic(Path(self.path), self.data)


def _phrasing_of(record: dict) -> Phrasing:
    """A cached phrasing record as a ``Phrasing`` (its JSON lists read back as tuples)."""
    return Phrasing(**{**record, "implied": tuple(record.get("implied", ())),
                       "choice_words": tuple(tuple(p) for p in record.get("choice_words", ())),
                       "free": tuple(record.get("free", ())), "intent_only": bool(record.get("intent_only", False))})


def _ask(complete: Callable[[str], str], prompt: str, max_attempts: int, parse: Callable[[str], tuple]) -> tuple:
    """``(kept, refused, parse_failures)``: *prompt* asked until its answer parses (*max_attempts* asks at most)."""
    if max_attempts < 1:
        raise ValueError(f"max_attempts must be at least 1, got {max_attempts}")
    failures = 0
    kept, refused = [], []
    for _attempt in range(max_attempts):    # an empty or unreadable answer is asked again, and never cached
        kept, refused = parse(complete(prompt))
        if kept or any(r["reason"] != NO_JSON for r in refused):
            break
        failures += 1
    return kept, refused, failures


def _answer_index(record: dict, short: str) -> Optional[int]:
    """The line of the writer's answer a cached phrasing or refusal record came from: a refusal's ``index`` (recorded
    from round 11G on, ``parse_phrasings``), else the number a first-round phrasing id ends in
    (``<command>:<digest>:<short><index>``); None when neither says (a refusal cached before round 11G)."""
    if isinstance(record.get("index"), int):
        return record["index"]
    found = re.search(r":" + re.escape(short) + r"(\d+)$", str(record.get("id", "")))
    return int(found.group(1)) if found else None


def _served_from_longer(cache, keys_of: Callable[[int], list], count: int, longer: int, short: str) -> Optional[dict]:
    """The cached answer to the SAME first-round prompt asked for *longer* lines (``keys_of(longer)``), cut to its first
    *count* lines, or None when the cache holds none (``phrase(longer=)``). A line of a writer's prompt depends only on
    its number (``line_forms``, ``choice_word_plan``), so the first *count* lines of the longer prompt are the lines of
    the shorter one; the phrasings and refusals of lines from *count* on are left out, and a refusal whose line is not
    recorded (cached before round 11G) is left out and counted (``refusals_unplaced``)."""
    hit = next((h for k in keys_of(longer) if (h := cache.get(k)) is not None), None)
    if hit is None:
        return None
    phrasings = [p for p in hit["phrasings"] if (i := _answer_index(p, short)) is not None and i < count]
    placed = [(r, _answer_index(r, short)) for r in hit.get("refused", ())]
    refused = [r for r, i in placed if i is not None and i < count]
    return {**hit, "phrasings": phrasings, "refused": refused, "served_from": longer,
            "refusals_unplaced": sum(1 for _r, i in placed if i is None)}


def _make(command: str, doc: str, fields, pattern, seeds, *, complete, model, cache, count, variant,
          example: Optional[Example] = None, dependencies=None, avoid=(), tag="", style_examples=(), max_attempts=1,
          typed=False, command_names=(), settings: WriterSettings = WriterSettings(), first: int = 0,
          round: int = 0, longer: Optional[int] = None) -> tuple[list[Phrasing], dict]:
    ins = settings.instructions
    prompt = prompt_for(command, doc, fields, pattern, example, count, variant, dependencies, avoid,
                        style_examples, typed=typed, settings=settings, first=first)
    texts, source = _style_input(style_examples)
    shown_style = style_sample(texts, pattern.key(), settings.style_examples_shown) \
        if (variant == SUBTASK and texts) else []
    plan = line_forms(pattern.key(), count, variant, len(shown_style), typed, ins, first, example=example is not None)
    lines_plan = choice_word_plan(fields, pattern, count, first)
    free = free_arguments(fields, pattern)
    style_only = frozenset()
    if shown_style and settings.style_leak != "off":
        bare = prompt_for(command, doc, fields, pattern, example, count, variant, dependencies, avoid, (),
                          typed=typed, settings=settings, first=first)
        content = settings.style_leak == "example_content"
        style_only = style_only_words(shown_style, [bare], single_example=content,
                                      allowed_words=settings.public_words if content else frozenset())
    workflow_texts = [doc or "", *seeds, *texts,
                      *(w for f in fields for _v, ws in f.words for w in ws),
                      *(m for f in fields for _v, m in f.meanings),
                      *(str(e) for f in fields if f.examples_by for _v, es in f.examples_by[1] for e in es)]
    form_heads = [h for h in (ins.label_head(form) for form in plan) if h]
    scaffold = scaffold_for(prompt, fields, workflow_texts, command_names, labels=form_heads, typed=typed, ins=ins)
    rules = dict(shown=tuple(shown_examples(fields, pattern).values()),
                 style_only=style_only, after_command_name=tuple(f.name for f in fields if f.after_command_name),
                 scaffold=scaffold)

    def extra(i: int) -> dict:
        if i >= len(lines_plan):
            return {}
        e = lines_plan[i]
        return {**({"choice_words": [[a, w] for a, w in sorted(e["words"].items())]} if e["words"] else {}),
                **({"free": list(free), "intent_only": True} if free else {})}
    cfp = command_fingerprint(command, doc, fields, seeds, examples_by=False)
    keys = cache_keys(model, command, doc, fields, seeds, pattern.key(), prompt, round, first)
    key = keys[-1]                       # a new answer is stored under the key of what the prompt shows
    cached = next((hit for k in keys if (hit := cache.get(k)) is not None), None) if cache else None
    short = {SEEDS: "s", SUBTASK: "t"}[variant] + tag
    if cached is None and cache and longer is not None and longer > count and not avoid and not round and not first:
        cached = _served_from_longer(cache, lambda n: cache_keys(
            model, command, doc, fields, seeds, pattern.key(),
            prompt_for(command, doc, fields, pattern, example, n, variant, dependencies, avoid, style_examples,
                       typed=typed, settings=settings, first=first), round), count, longer, short)
    asked = cached is None
    failures = 0
    if asked:
        kept, refused, failures = _ask(complete, prompt, max_attempts,
                                       lambda raw: parse_phrasings(raw, pattern, count, impossible_key=ins.impossible_key,
                                                                   **rules))
        digest = hashlib.sha256(pattern.key().encode()).hexdigest()[:8]
        cached = {"command": command, "pattern_key": pattern.key(), "model": model, "command_fp": cfp,
                  "variant": variant, "regenerated": bool(avoid),
                  "phrasings": [{"id": f"{command}:{digest}:{short}{first + i}", "text": text,
                                 "persona": "", "style": plan[i] if i < len(plan) else "",
                                 "variant": variant, "regenerated": bool(avoid), **extra(i)}
                                for i, text in kept],
                  "refused": refused}
        if cache and (kept or any(r["reason"] != NO_JSON for r in refused)):
            cache.set(key, cached)
    else:      # rules added after the answer was cached still apply to it
        slots = [n for n, level in pattern.levels if level.state == SLOT]
        absent = [n for n, level in pattern.levels if level.state == ABSENT]
        problems = {p["text"]: text_problem(p["text"], slots, absent, **rules) for p in cached["phrasings"]}
        good = [p for p in cached["phrasings"] if problems[p["text"]] is None]
        if len(good) != len(cached["phrasings"]):
            bad = [{"text": p["text"], "reason": problems[p["text"]], "index": _answer_index(p, short)}
                   for p in cached["phrasings"] if problems[p["text"]] is not None]
            cached = {**cached, "phrasings": good, "refused": [*cached["refused"], *bad]}
    leaks = sum(1 for r in cached["refused"] if r.get("reason") == STYLE_WORD_COPIED)
    report = {"register": {"variant": variant, "style_source": source if shown_style else "none",
                           "style_examples": len(shown_style)},
              "example": None if example is None else {"source": example.source, "index": example.index,
                                                       "leave_out": len(example.leave_out)},
              "style_leaks": leaks, "parse_failures": failures, "free": list(free),
              "undescribed": not " ".join((doc or "").split())}
    return [_phrasing_of(p) for p in cached["phrasings"]], {**cached, "asked": asked, **report}


def phrase(command: str, doc: str, fields: Sequence[FieldSpec], pattern: Pattern, seeds: Sequence[str], *,
           complete: Callable[[str], str], model: str, cache: Optional[JsonCache] = None,
           example: Optional[Example] = None, count: int = DEFAULT_COUNT, variant: str = SEEDS,
           dependencies: Optional[dict] = None, style_examples: Any = (), max_attempts: int = 1, typed: bool = False,
           command_names: Sequence[str] = (), settings: WriterSettings = WriterSettings(), first: int = 0,
           tag: str = "", round: int = 0, longer: Optional[int] = None) -> tuple[list[Phrasing], dict]:
    """``(phrasings, record)`` for one command and pattern. ``record`` has ``refused`` (each with a reason identifier),
    ``asked`` (False when it came from the cache), ``register`` (``variant``, ``style_source``, ``style_examples``
    shown), ``example`` (the shown example's source, index and how many words it was told to leave out), ``style_leaks``, ``parse_failures`` (asks whose answer did not parse), ``free`` and ``undescribed``.
    *longer* (round 11G; first round only): a larger count the same prompt may have been asked for before (the plan
    without the per-command budget): when the cache holds no answer for *count* lines but one for *longer* lines, its
    first *count* lines serve, with no call (``_served_from_longer``; ``record["served_from"]``), so a smaller budget
    after a larger one costs no writer call.
    *example*: the ONE example request shown (``choose_example``; *seeds* are the command's seeds, digested into the
    cache key). *variant*: ``seeds`` or ``subtask``. *model*: the id of the model behind *complete*, used only in cache keys.
    *max_attempts*: how many times the writer is asked when its answer is empty or unreadable. *typed*: also ask for the
    typed form (only when the workflow's seeds write it). *command_names*: the workflow's qualified command names,
    refused in a request in identifier form (``scaffolding_problem``). *settings*: ``WriterSettings``. *first*, *tag*,
    *round*: a later round of the same pattern (``generate``'s stated-rate top-up), asked with the same prompt builder
    and shown nothing of the earlier round: the number of its first line, the id tag of its phrasings (ids never collide
    with an earlier round's) and the round's number (part of the cache key). The caller removes a phrasing that repeats
    an earlier round's. A part of a split request (round 11H, ``generate.ask_halving``) is asked with *first* set to its
    first line: its lines are the unsplit request's lines from there (``line_forms``, ``choice_word_plan``), its prompt is
    its own cache entry, and a phrasing's id ends in its line's number in the unsplit request (``first`` + its index in
    the answer), so the parts' ids never collide."""
    return _make(command, doc, fields, pattern, seeds, complete=complete, model=model, cache=cache, example=example,
                 count=count, variant=variant, dependencies=dependencies, style_examples=style_examples,
                 max_attempts=max_attempts, typed=typed, command_names=command_names, settings=settings,
                 first=first, tag=tag, round=round, longer=longer)


def regenerate(command: str, doc: str, fields: Sequence[FieldSpec], pattern: Pattern, seeds: Sequence[str],
               failures: Sequence[dict], *, complete: Callable[[str], str], model: str,
               cache: Optional[JsonCache] = None, example: Optional[Example] = None, variant: str = SEEDS,
               dependencies: Optional[dict] = None, count: int, style_examples: Any = (),
               max_attempts: int = 1, typed: bool = False, command_names: Sequence[str] = (),
               settings: WriterSettings = WriterSettings(), tag: str = "", round: int = 0,
               first: int = 0) -> tuple[list[Phrasing], dict]:
    """A regeneration of a pattern (``generate``'s coverage loop): *count* new phrasings (round 11G: the caller's
    shortfall, ``generate.writer_count``, whatever the number of *failures*), told which earlier ones were rejected and
    why (*failures*: ``[{"text", "reason"}]``, possibly none). Its phrasings carry ``regenerated=True`` and the id tag
    ``g`` (*tag* adds the attempt: ids never collide). *first*: the number of the first line, for a part of a split
    request (``generate.ask_halving``)."""
    if count < 1:
        raise ValueError(f"count must be at least 1, got {count}")
    return _make(command, doc, fields, pattern, seeds, complete=complete, model=model, cache=cache, example=example,
                 count=count, variant=variant, dependencies=dependencies, avoid=tuple(failures), tag="g" + tag,
                 style_examples=style_examples, max_attempts=max_attempts, typed=typed, command_names=command_names,
                 settings=settings, round=round, first=first)


# --- distractor clauses written per workflow (for ``fill``) --------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Distractor:
    """A clause that may stand beside a request for ``command``: ``text`` holds the slot ``{value}`` exactly once, where
    ``fill`` writes a value that is not an argument value of the row; the clause states no value of the command
    (``distractor_problem``). ``variant``: the register it was written in (``seeds`` or ``subtask``)."""
    id: str
    command: str
    text: str
    variant: str = SEEDS


def forbidden_values(fields: Sequence[FieldSpec], extra: Sequence[Any] = ()) -> tuple:
    """The values a distractor clause for a command with *fields* may not write: every declared example (and per-choice
    example), choice value, declared choice word and text default, and *extra* (the caller's pool values), as text,
    deduplicated, in order."""
    out = []
    for f in fields:
        out += [*f.examples, *(e for _, es in (f.examples_by[1] if f.examples_by else ()) for e in es),
                *f.choices, *(w for _, ws in f.words for w in ws)]
        if f.has_default and isinstance(f.default, str):
            out.append(f.default)
    out += list(extra)
    return tuple(dict.fromkeys(str(v) for v in out if str(v).strip()))


def distractor_problem(text: str, forbidden: Sequence[Any] = ()) -> Optional[str]:
    """Why *text* is not a usable distractor clause, or None: empty; not exactly one ``{value}`` slot; another slot or a
    brace left over; or it writes one of *forbidden* (``forbidden_values``; whole words, compared normalised)."""
    if not text or not text.strip():
        return EMPTY
    found = _SLOT.findall(text)
    if found.count(DISTRACTOR_SLOT) != 1:
        return DISTRACTOR_SLOT_COUNT
    if any(s != DISTRACTOR_SLOT for s in found):
        return UNKNOWN_SLOT
    if "{" in _SLOT.sub("", text) or "}" in _SLOT.sub("", text):
        return BRACES_LEFT
    if forbidden and writes_any(text, [str(v) for v in forbidden]):
        return DISTRACTOR_STATES_VALUE
    return None


def distractor_prompt(command: str, doc: str, fields: Sequence[FieldSpec], seeds: Sequence[str], *,
                      count: int = DEFAULT_COUNT, variant: str = SEEDS, style_examples: Any = (),
                      settings: WriterSettings = WriterSettings()) -> str:
    """The prompt for *count* distractor clauses of *command*: its name, docstring, argument names and descriptions and
    seeds (for vocabulary), and, for ``subtask``, the workflow's sub-task examples and the register measured on them."""
    from .register import register_description, register_profile   # noqa: PLC0415
    ins = settings.instructions
    texts, _source = _style_input(style_examples)
    shown = style_sample(texts, f"{command}|distractor", settings.style_examples_shown) \
        if variant == SUBTASK and texts else []
    arguments = "\n".join(_fill(ins.distractor_argument_line, name=f.name, kind=ins.kind(f.kind), description=f.description)
                          for f in fields) or _fill(ins.list_item, text=ins.none_listed)
    seed_block = "\n".join(_fill(ins.list_item, text=s) for s in seeds) or _fill(ins.list_item, text=ins.no_seeds)
    style = ""
    if shown:
        style = _fill(ins.distractor_style, whose=ins.subtask_whose_workflow,
                      examples="\n".join(_fill(ins.style_example_line, k=k + 1, text=s) for k, s in enumerate(shown)),
                      register=register_description(register_profile(shown, ins.conventions), ins))
    return _fill(ins.distractor_prompt, command_line=_fill(ins.command_line, command=command),
                 described_line=_fill(ins.described_line, doc=" ".join((doc or "").split()) or ins.no_description),
                 arguments=arguments, seeds=seed_block, style=style, count=count, slot=DISTRACTOR_SLOT)


def write_distractors(command: str, doc: str, fields: Sequence[FieldSpec], seeds: Sequence[str], *,
                      complete: Callable[[str], str], model: str, cache: Optional[JsonCache] = None,
                      count: int = DEFAULT_COUNT, variant: str = SEEDS, style_examples: Any = (),
                      forbidden: Sequence[Any] = (),
                      max_attempts: int = 1, settings: WriterSettings = WriterSettings()) -> tuple[list[Distractor], dict]:
    """``(distractors, record)`` for *command*: clauses in the workflow's own register (``distractor_prompt``) that each
    hold ``{value}`` once and state none of the command's values (``distractor_problem`` with ``forbidden_values(fields,
    forbidden)``). A ``subtask`` clause that writes a word only the style examples write is refused too. ``record``:
    ``asked``, ``refused`` (``{"text", "reason"}``), ``parse_failures``, ``style_leaks``. Cached under the model id and
    the whole prompt; the checks run again on a cached answer. *model*: used only in the cache key."""
    prompt = distractor_prompt(command, doc, fields, seeds, count=count, variant=variant, style_examples=style_examples,
                               settings=settings)
    banned = forbidden_values(fields, forbidden)
    texts, _source = _style_input(style_examples)
    shown = style_sample(texts, f"{command}|distractor", settings.style_examples_shown) \
        if variant == SUBTASK and texts else []
    style_only = frozenset()
    if shown and settings.style_leak != "off":      # the writer's own rule (``WriterSettings.style_leak``, bd 24 M8)
        content = settings.style_leak == "example_content"
        style_only = style_only_words(shown, [distractor_prompt(command, doc, fields, seeds, count=count,
                                                                variant=variant, settings=settings)],
                                      single_example=content,
                                      allowed_words=settings.public_words if content else frozenset())

    def problem(text: str) -> Optional[str]:
        reason = distractor_problem(text, banned)
        if reason is None and style_only and style_leaks(text, style_only):
            reason = STYLE_WORD_COPIED
        return reason

    def parse(raw: str) -> tuple:
        found = first_json(raw, list, accept=lambda items: any(isinstance(i, str) for i in items)) or []
        if not found:
            return [], [{"text": raw or "", "reason": NO_JSON}]
        kept, refused, seen = [], [], set()
        refused.extend({"text": str(item), "reason": MORE_THAN_ASKED} for item in found[count:])
        for index, item in enumerate(found[:count]):
            if not isinstance(item, str):
                refused.append({"text": str(item), "reason": NOT_A_STRING})
                continue
            text = " ".join(item.split())
            reason = problem(text) or (DUPLICATE if _normal(text) in seen else None)
            if reason:
                refused.append({"text": text, "reason": reason})
                continue
            seen.add(_normal(text))
            kept.append((index, text))
        return kept, refused

    key = hashlib.sha256(f"distractor|{DISTRACTOR_PROMPT_VERSION}|{model}|{prompt}".encode()).hexdigest()[:24]
    cached = cache.get(key) if cache else None
    asked = cached is None
    failures = 0
    if asked:
        kept, refused, failures = _ask(complete, prompt, max_attempts, parse)
        cached = {"command": command, "model": model, "variant": variant,
                  "distractors": [{"id": f"{command}:d{variant[0]}{i}", "text": t} for i, t in kept], "refused": refused}
        if cache and (kept or any(r["reason"] != NO_JSON for r in refused)):
            cache.set(key, cached)
    good, bad = [], []
    for d in cached["distractors"]:
        reason = problem(d["text"])
        (bad.append({"text": d["text"], "reason": reason}) if reason else good.append(d))
    refused = [*cached["refused"], *([] if asked else bad)]
    leaks = sum(1 for r in refused if r.get("reason") == STYLE_WORD_COPIED)
    return ([Distractor(d["id"], command, d["text"], variant) for d in good],
            {"asked": asked, "refused": refused, "parse_failures": failures, "style_leaks": leaks})
