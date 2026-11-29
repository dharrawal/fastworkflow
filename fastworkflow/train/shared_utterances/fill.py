"""Stage 4 of the shared set: filled rows with gold labels, made in code (bd fix-0iuo.4).

A cached phrasing (``phrasings.py``) has named slots. Here each slot is filled from the value pool
with a seeded RNG, so the label of a string or number argument is known by construction
(``patterns.expected_arguments``: an absent argument holds the framework's own not-given value). Every row's gold
arguments then go through the command's real validation, the framework's one driver
(``fastworkflow.parameters.validate``; ``fields.FrameworkContractMissing`` when the running framework lacks it, never a
fallback), with the workflow object the caller passes. What the validation says is recorded ON the row, never used to
drop a row that is still a request for the command:

- a value it rewrites becomes the gold label (row marked ``rewritten``);
- a refusal keeps the row for intent detection and makes it unusable for extraction (``extraction_unusable`` holds the
  reason);
- a validator that RAISES (not a refusal: it could not run here, for example it needs a workflow) keeps the row marked
  ``unvalidated`` with the exception type (each view decides whether to keep it).

Distractor rows (an unrelated clause that names another value and must not be extracted) are made only from clause
phrasings the caller supplies for this workflow (``SideValue``, ``distractor_phrasings``); none are built in.
No model call here.
"""
from __future__ import annotations

import collections
import dataclasses
import datetime
import random
import re
from typing import Any, Optional, Sequence

from .conventions import ENGLISH as ENGLISH_CONVENTIONS, Conventions
from .fields import (DATE, DATETIME, FLOAT, INT, TEXT, FieldSpec, framework_function, ignore_words_only,
                     not_given_for, strip_ignore_words, unsupported_arguments)
from .patterns import ABSENT, SLOT, ImpliedSource, Pattern, expected_arguments, not_given_arguments
from .phrasings import Phrasing, implied_words, omitted_words, slot_problem, writes_any
from .report import REFUSED_ROWS
from .value_pool import REFUSED, Pool, PoolValue, coerced, plain, written_date_formats

#: Fills of one phrasing (``fill_phrasing``) when the caller gives none (``generate.Options.fills``).
FILLS_DEFAULT = 3


@dataclasses.dataclass(frozen=True)
class SideValue:
    """A value for a distractor clause: ``value``, the ``argument`` and ``kind`` it is a value of, and its ``source``
    (``"command.argument"``)."""
    value: Any
    argument: str
    kind: str
    source: str


@dataclasses.dataclass
class Row:
    text: str
    command: str
    arguments: dict
    pattern_key: str
    phrasing_id: str
    persona: str
    value_sources: dict
    kind: str = "plain"
    rewritten: bool = False
    blind_check: Optional[dict] = None
    rewrites: dict = dataclasses.field(default_factory=dict)   # argument -> {from, to}, for a rewritten row
    style: str = "seeds"                                       # "seeds" (day zero) or "recorded" (style examples)
    conditioned_on: dict = dataclasses.field(default_factory=dict)   # argument -> "choice=value" its value was drawn for
    distractor: Optional[dict] = None                          # {"clause", "value", "source"} of a distractor row
    #: The choice arguments whose value the label holds but the text writes no word for (bd fix-0iuo.16): understood from
    #: a value drawn from that choice value's own list. Written to JSON only when there is one (rows as before otherwise).
    implied: list = dataclasses.field(default_factory=list)
    #: For a row built by ``fill_implied`` (bd fix-0iuo.16): the key of the choice-ABSENT pattern its phrasing was
    #: written for; ``pattern_key`` is then that pattern with the choice at the row's value, which the gold holds. Written
    #: to JSON only when set (rows as before otherwise).
    phrased_as: str = ""
    #: Every argument the text leaves absent (``patterns.not_given_arguments``): its gold is its extraction default
    #: (``labels``). Always written to JSON.
    not_given: list = dataclasses.field(default_factory=list)
    #: Why the row's label cannot train an extractor while its text is still a request for the command (a refusal of the
    #: command's validation, a required argument no value can be written for, a
    #: value that is only ignore words, a reason the caller passed): the intent view keeps it, the extraction view does
    #: not. Written to JSON only when there is one.
    extraction_unusable: list = dataclasses.field(default_factory=list)
    #: ``"<exception type>: <message>"`` when a validator RAISED on the row (it could not run here): its label was not
    #: checked. Written to JSON only when set.
    unvalidated: str = ""
    #: ``{slot argument: format name}`` for a value rendered in a form other than its text (``render_value``): which form
    #: of a date, a number. Written to JSON only when there is one.
    value_formats: dict = dataclasses.field(default_factory=dict)
    #: ``{slot argument: the value as the text writes it}`` (its rendered form, quote marks included): what the code
    #: check looks for (``verify.code_check``) and what a style variation is filled with (``variations``). Written to
    #: JSON only when there is one.
    written: dict = dataclasses.field(default_factory=dict)

    def to_json(self) -> dict:
        out = dataclasses.asdict(self)
        for key in ("implied", "phrased_as", "extraction_unusable", "unvalidated", "value_formats", "written"):
            if not out[key]:
                del out[key]
        return out


#: A value as JSON holds it (``value_pool.plain``, the package's one rule).
_plain = plain


# ---------------------------------------------------------------- how a value is written (bd fix-0iuo.23)
#
# A date, a datetime or a number has no single form "users write". The forms a request writes are taken from the field's
# DECLARED examples when they are written as text (an example "03/01/2024" shows the form month/day/year); with none,
# the value is written in one neutral canonical form, and the row says which (``Row.value_formats``).

#: The canonical forms used when no declared example shows one (ISO 8601; a datetime to the minute).
CANONICAL_DATE, CANONICAL_DATETIME = "iso", "iso minutes"


def _text_examples(field: FieldSpec) -> list[str]:
    return [e for e in field.examples if isinstance(e, str) and e.strip()]


def value_formats(field: FieldSpec) -> tuple[str, ...]:
    """The forms a value of *field* is written in: for a date or datetime, the forms of the field's conventions
    (``FieldSpec.conventions``: ``Conventions.date_formats`` / ``datetime_formats()``) that reproduce at least one of its
    declared text examples exactly (``written_date_formats``), else the canonical form; for a number,
    ``"grouped<G><D>"`` (thousands separated by the mark ``G``, decimals after ``D``: ``Conventions.number_marks_written``)
    for each pair of
    marks a declared text example writes ("1,200.50", "1.200,50", "1 200"), and ``"trailing zero<D>"`` (a whole float
    written with the decimal mark ``D`` and zeros, "12.0", "12,0"; ``D`` one of the conventions' decimal marks) when one
    does, else the plain form; () for any other kind (its value is its text). The marks of a form are read back from
    ``number_forms``, never sliced out of its name (a mark may be longer than one character)."""
    if field.kind in (DATE, DATETIME):
        found = written_date_formats(field)
        return found or ((CANONICAL_DATETIME,) if field.kind == DATETIME else (CANONICAL_DATE,))
    if field.kind in (INT, FLOAT):
        return tuple(number_forms(field)) or ("plain",)
    return ()


def number_forms(field: FieldSpec) -> dict[str, tuple[str, Optional[str]]]:
    """``{form name: (group mark or "", decimal mark)}`` of the number forms *field*'s declared text examples write
    (``value_formats``), in the order of its conventions' ``number_marks_written``: ``grouped<G><D>`` with ``(G, D)``,
    ``trailing zero<D>`` with ``("", D)`` (a float only). {} for a field that is not a number or writes neither."""
    if field.kind not in (INT, FLOAT):
        return {}
    examples = _text_examples(field)
    pairs = field.conventions.number_marks_written
    out: dict[str, tuple[str, Optional[str]]] = {}
    for group, decimal in pairs:
        shape = rf"[-+]?\d{{1,3}}(?:{re.escape(group)}\d{{3}})+(?:{re.escape(decimal)}\d+)?"
        if any(re.fullmatch(shape, e.strip()) for e in examples):
            out.setdefault(f"grouped{group}{decimal}", (group, decimal))
    if field.kind == FLOAT:
        for decimal in dict.fromkeys(d for _g, d in pairs):
            if any(re.fullmatch(rf"[-+]?\d+{re.escape(decimal)}0+", e.strip()) for e in examples):
                out.setdefault(f"trailing zero{decimal}", ("", decimal))
    return out


def render_value(field: FieldSpec, value: Any, rng: random.Random) -> tuple[str, Optional[str]]:
    """``(text, format name or None)``: *value* written in one of ``value_formats(field)`` (a seeded choice from *rng*
    when there are several). A whole float is written without ".0" unless a declared example writes it so; a datetime in
    the canonical form is ``YYYY-MM-DD HH:MM``. Text and other kinds: ``(str(value), None)``."""
    forms = value_formats(field)
    if not forms or isinstance(value, bool):
        return str(_plain(value)), None
    form = forms[0] if len(forms) == 1 else rng.choice(forms)
    if field.kind in (DATE, DATETIME) and isinstance(value, datetime.date):
        if form == CANONICAL_DATE:
            return value.isoformat(), form
        if form == CANONICAL_DATETIME:
            return value.isoformat(sep=" ", timespec="minutes"), form
        return value.strftime(form), form
    if field.kind in (INT, FLOAT) and isinstance(value, (int, float)):
        group, decimal = number_forms(field).get(form, ("", None))
        whole = float(value).is_integer()
        if field.kind == FLOAT and whole and not (decimal is not None and not group):
            value = int(value)            # a whole float keeps its zeros only in a "trailing zero" form
        if group:
            text = f"{value:,}" if isinstance(value, int) else f"{value:,.{_decimals(value)}f}"
            text = text.translate({ord(","): "\0", ord("."): "\1"}).replace("\0", group).replace("\1", decimal)
        elif isinstance(value, float):
            text = repr(value) if decimal is None else repr(value).replace(".", "\1").replace("\1", decimal)
        else:
            text = str(value)
        return text, form
    return str(_plain(value)), None


def _decimals(value: float) -> int:
    text = repr(value)
    return len(text.split(".")[1]) if "." in text and "e" not in text else 0


def _example_order(values: Sequence[PoolValue], order: list[int], fills: int, share: float,
                   declared: set) -> list[int]:
    """*order* (the seeded shuffle) re-arranged so that of the first *fills* places at most ``floor(fills * share)`` hold
    a declared example value (*declared*: their ``repr``), the other values next, the remaining examples last; unchanged
    when the slot has no value that is not a declared example (then examples are all it has)."""
    examples = [i for i in order if repr(_plain(values[i].value)) in declared]
    others = [i for i in order if repr(_plain(values[i].value)) not in declared]
    if not others or not examples:
        return order
    allowed = min(len(examples), int(fills * share))
    return [*examples[:allowed], *others, *examples[allowed:]]


def choose(pool: Pool, names: Sequence[str], phrasing_id: str, k: int, seed: int,
            pattern: Any = None, *, fills: int = FILLS_DEFAULT, example_share: Optional[float] = None,
            declared: Optional[dict] = None) -> Optional[dict[str, PoolValue]]:
    """One value per slot for fill number *k*. When two or more slots that depend on no choice are all covered by a
    jointly proposed record (``Pool.records``), they take that record's values together (a seeded record per fill), so
    the values of one row belong together. Every other slot walks its own seeded order of the pool, so fills differ;
    two independently drawn slots of one row never get the same value. A slot whose values depend on a choice
    (``Pool.conditional``) is drawn from the list of the *pattern*'s value for that choice. None when a slot has no value.

    *example_share* (None, the default: the plain seeded shuffle, examples drawn like any value): at most this share of a
    slot's *fills* draws of one phrasing are declared example values (*declared*: ``{slot: {repr of a declared
    value}}``), when the slot has other values (``_example_order``)."""
    chosen: dict[str, PoolValue] = {}
    free = [n for n in names if pool.effective_choice(n, pattern) is None]
    if len(free) > 1 and pool.records:
        covering = [r for r in pool.records if all(n in r for n in free)]
        if covering:
            order = list(range(len(covering)))
            random.Random(f"{seed}:{phrasing_id}:records").shuffle(order)
            chosen.update({n: covering[order[k % len(order)]][n] for n in free})
    for name in names:
        if name in chosen:
            continue
        values = pool.values_for(name, pattern)
        if not values:
            return None
        order = list(range(len(values)))
        random.Random(f"{seed}:{phrasing_id}:{name}").shuffle(order)
        if example_share is not None and declared and declared.get(name):
            order = _example_order(values, order, fills, example_share, declared[name])
        for step in range(len(values)):
            candidate = values[order[(k + step) % len(order)]]
            if all(_plain(candidate.value) != _plain(other.value) for other in chosen.values()):
                chosen[name] = candidate
                break
        else:
            chosen[name] = values[order[k % len(order)]]
    return chosen


_choose = choose      # the earlier private name (tests)


class UnfillablePhrasing(ValueError):
    """A phrasing whose braces do not match the values it is filled with (a ``{name}`` with no value)."""


# ---------------------------------------------------------------- quoting a slot value (bd fix-0iuo.19)

def _number_text(conventions: Conventions) -> re.Pattern:
    """A text that is a number: digits (any script, ``\\d`` in Unicode mode) with the conventions' ``number_text_marks``
    between them, an optional sign and one of its ``number_suffix_marks`` ("1,200.50", "1.200,50", "1 200", "12%")."""
    between = "[" + re.escape(conventions.number_text_marks) + "]" if conventions.number_text_marks else r"(?!)"
    after = "[" + re.escape(conventions.number_suffix_marks) + "]?" if conventions.number_suffix_marks else ""
    return re.compile(r"[-+]?\d+(?:" + between + r"\d+)*" + after)


def length_buckets(bounds: Sequence[int] = ()) -> tuple[str, ...]:
    """The names of the value-length buckets of increasing upper word-count *bounds* (``generate.Options
    .quote_length_bounds``): ``(1, 3)`` gives ``("1", "2-3", "4+")``; () (the neutral default) gives ``("all",)``, one
    bucket for every length."""
    names, low = [], 1
    for b in bounds:
        names.append(str(b) if b == low else f"{low}-{b}")
        low = b + 1
    names.append(f"{low}+" if bounds else "all")
    return tuple(names)


def length_bucket(value: Any, bounds: Sequence[int] = (), conventions: Conventions = ENGLISH_CONVENTIONS) -> str:
    """The ``length_buckets(bounds)`` bucket of *value*'s word count (``Conventions.words``, the package's one tokeniser;
    an empty value counts as one word)."""
    n = max(1, len(conventions.words(value)))
    names = length_buckets(bounds)
    for i, b in enumerate(bounds):
        if n <= b:
            return names[i]
    return names[-1]


def _wrapped_in_quotes(text: str, conventions: Conventions) -> bool:
    return len(text) >= 2 and any(text[0] == o and text[-1] == c for o, c in conventions.quote_pairs)


@dataclasses.dataclass(frozen=True)
class QuotePolicy:
    """The generic quoting policy for ``fill_phrasing(quote=)``: a slot value is written inside quotes with the probability of
    its length bucket (``p_by_length``: ``{bucket: p}`` over ``length_buckets(bounds)``, a missing bucket 0; the neutral
    *bounds* () is one bucket, ``"all"``), with the quote mark *char* (None, the default: the first of the conventions'
    ``fallback_quote_marks``); a value that already contains *char* gets *other* instead (None: the second fallback
    mark), and one that contains both is written as is. No quote mark is held outside ``Conventions``. Never quoted: a value that is not text (a number, a date, a list) or text that is a number
    ("12", "3.5", "1,200"), and a value already wrapped in quotes. The draw is made from the *rng* the caller gives
    (``quoted_values``: seeded per phrasing, argument and value), before any of these checks, so a check never moves
    another draw. Returns the text to write, or None to write the value as it is. *conventions*: what is recognised as
    a quote mark and as a number (``Conventions``; ``register.quote_policy_from_examples`` passes the run's)."""
    p_by_length: Any = dataclasses.field(default_factory=dict)
    char: Optional[str] = None
    other: Optional[str] = None
    bounds: tuple = ()
    conventions: Conventions = dataclasses.field(default=ENGLISH_CONVENTIONS, repr=False)

    def marks(self) -> tuple[str, str]:
        """``(char, other)``, each from the conventions' ``fallback_quote_marks`` when not given."""
        first, second = self.conventions.fallback_quote_marks
        return (self.char if self.char is not None else first, self.other if self.other is not None else second)

    def __call__(self, name: str, value: Any, rng: random.Random) -> Optional[str]:
        u = rng.random()
        if not isinstance(value, str) or not value.strip() or _number_text(self.conventions).fullmatch(value.strip()):
            return None
        if u >= float(dict(self.p_by_length).get(length_bucket(value, self.bounds, self.conventions), 0.0)):
            return None
        if _wrapped_in_quotes(value.strip(), self.conventions):
            return None
        for mark in self.marks():
            if mark not in value:
                return f"{mark}{value}{mark}"
        return None


def slot_in_quotes(template: str, name: str, conventions: Conventions = ENGLISH_CONVENTIONS) -> bool:
    """Whether the phrasing *template* already writes slot ``{name}`` inside quotes: a mark right before it and the
    matching mark right after (``'{name}'``, ``"{name}"``, ...), or the slot inside a longer quoted span (``"the {name}
    report"``). For a mark that opens and closes alike, inside means an odd number of such marks stands before the slot;
    the straight single quote counts only where it is not between two letters (``person's`` is an apostrophe), and a
    closing-only single quote after a word (``users'``) can make a slot look quoted: the policy then leaves it alone,
    the safe side. A slot the template does not write is not quoted. The marks are *conventions*' ``quote_pairs``; the
    apostrophe rule applies to its ``apostrophe_marks``."""
    slot = "{" + name + "}"
    at = template.find(slot)
    if at < 0:
        return False
    before, after = template[:at], template[at + len(slot):]
    for o, c in conventions.quote_pairs:
        if before.endswith(o) and after.startswith(c):
            return True
    for o, c in conventions.quote_pairs:
        if o == c:
            if o in conventions.apostrophe_marks:
                marks = [m for m in re.finditer(re.escape(o), before)
                         if not (m.start() > 0 and before[m.start() - 1].isalnum()
                                 and before[m.start() + 1:m.start() + 2].isalnum())]
                closes = re.search(re.escape(o) + r"(?!\w)", after) is not None
            else:
                marks = [m for m in re.finditer(re.escape(o), before)]
                closes = c in after
            if len(marks) % 2 == 1 and closes:
                return True
        elif before.rfind(o) > before.rfind(c) and c in after:
            return True
    return False


def quoted_values(template: str, values: dict[str, Any], quote: Any, key: str) -> tuple[dict[str, Any], list[str]]:
    """``(values with each quoted slot's text replaced, the names quoted)``: for each slot of *template* that has a value in
    *values* and that the template does not already write inside quotes (``slot_in_quotes``), ``quote(name, value, rng)``
    with ``rng = random.Random(f"{key}:{name}:{value}:quote")`` (the same phrasing, argument and value always get the same
    decision, whatever else is drawn); a None or unchanged answer leaves the value as it is. The values are written
    as ``render`` writes them (a date as its ISO text). The quote marks recognised are the policy's own
    (``QuotePolicy.conventions``; a plain callable: the default ``Conventions``)."""
    conventions = getattr(quote, "conventions", None) or ENGLISH_CONVENTIONS
    out, names = dict(values), []
    for name in dict.fromkeys(re.findall(r"\{([^{}]*)\}", template)):
        if name not in values or slot_in_quotes(template, name, conventions):
            continue
        value = values[name]
        text = quote(name, value, random.Random(f"{key}:{name}:{_plain(value)}:quote"))
        if text is not None and text != str(_plain(value)):
            out[name] = text
            names.append(name)
    return out, names


def render(template: str, values: dict[str, Any]) -> str:
    """*template* with each ``{name}`` replaced by ``values[name]``. A ``{name}`` with no value raises
    ``UnfillablePhrasing`` naming it (braces are never kept as literal text); ``fill_phrasing`` checks first
    (``phrasings.slot_problem``) and counts such a phrasing instead. Quoting is applied before (``quoted_values``)."""
    missing = [n for n in re.findall(r"\{([^{}]*)\}", template) if n not in values]
    if missing:
        raise UnfillablePhrasing(f"no value for the slot(s) {', '.join('{' + n + '}' for n in missing)} of {template!r}")
    return re.sub(r"\{([^{}]*)\}", lambda m: str(_plain(values[m.group(1)])), template)


def safe_side_value(side: SideValue, fields: Sequence[FieldSpec], pattern: Pattern, used: Sequence[Any]) -> bool:
    """Whether *side* may be named in a distractor clause of a row written to *pattern*: it is not a value the row
    already writes, and it could not validly fill an argument the row leaves absent (the field accepts it by its
    own type, pattern and bounds, and either it is not a plain text or it is a value of an argument of the same
    name, whose values it would be)."""
    if any(_plain(side.value) == _plain(u) for u in used):
        return False
    absent = {n for n, level in pattern.levels if level.state == ABSENT}
    for field in fields:
        if field.name not in absent or not field.is_slot:
            continue
        if coerced(field, side.value) is REFUSED:
            continue
        if field.kind != "text" or field.pattern or field.name == side.argument:
            return False
    return True


def distractor(text: str, rng: random.Random, side: SideValue, templates: Sequence[str], *,
               back_share: float, conventions: Conventions = ENGLISH_CONVENTIONS) -> tuple[str, str]:
    """``(text with the clause, the clause)``: one of *templates* (clause phrasings the caller supplies for this
    workflow, each with one ``{v}`` where the side value goes, written in the workflow's own register: see
    ``fill_phrasing(distractor_phrasings=)``) with *side*'s value. The clause goes after the request with probability
    *back_share*, else in front of it, joined by *conventions* (``Conventions.join``: its ``word_separator``). Raises
    ``ValueError`` when *templates* is empty or a template has no ``{v}``."""
    usable = [t for t in templates if "{v}" in t]
    if not usable:
        raise ValueError("a distractor needs at least one clause phrasing with a {v} slot")
    clause = rng.choice(usable).replace("{v}", str(_plain(side.value)))
    if rng.random() < back_share:
        return conventions.join(text, clause), clause
    return conventions.join(clause, text), clause


def refusal_reason(refusal) -> str:
    """A short, groupable reason for a refusal, from its STRUCTURED data only (``Refusal.kind`` and ``Refusal.fields``):
    never its message, which can quote a value (a harvested one too) and would then become a report key."""
    return f"{refusal.kind}: {', '.join(sorted(refusal.fields or ())) or 'no field named'}"


def _refused_fields(refusal) -> set[str]:
    """The fields the framework's refusal names in its structured data (``Refusal.fields``), never read from its words:
    a refusal that names no field (a model validator's plain refusal, a broken rule) is unattributed."""
    return set(refusal.fields or ())


def _validate(input_model: Any, gold: dict, text: str, command: str, workflow: Any):
    """The framework's one validation driver (``fastworkflow.parameters.validate.validate``), with *workflow* in the
    validation context. ``fields.FrameworkContractMissing`` on a framework without it: there is no other path."""
    validate = framework_function("fastworkflow.parameters.validate", "validate",
                                  "the one validation driver of an Input (refusals and rewrites of a row's values)")
    return validate(input_model, gold, command_text=text, workflow=workflow, command_name=command)


def _raised(refusal) -> Optional[str]:
    """The exception type when *refusal* is the driver's report of a validator that RAISED (its kind ``raised``: an
    exception other than a refusal), else None. Never its message (it can quote a value)."""
    if refusal is None or getattr(refusal, "kind", None) != "raised":
        return None
    return str(refusal.raised or "Exception")


def check_row(input_model: Any, command: str, text: str, gold: dict, absent: set[str],
              stand_ins: Optional[dict] = None, *, workflow: Any = None) -> tuple[str, dict, str]:
    """``(status, gold, reason)``: status ``ok``, ``rewritten`` (gold is the validator's), ``dropped`` (the validation
    refused a value the request states), ``ok_absent_ignored`` (the only refused arguments are ones the request does not
    give) or ``unvalidated`` (a validator RAISED instead of refusing: nothing was checked; the reason names the
    exception type). The validation is the framework's one driver with *workflow* in its context.

    Which arguments a refusal concerns is read only from the framework's structured ``Refusal.fields``, never from its
    message. A validator raises on its first refusal, so an absent required argument can hide a refusal of a stated one,
    and a refusal that names no field cannot be attributed at all. With *stand_ins* (``{argument: a value that argument
    accepts}``) such a row is validated once more with the absent arguments that have a stand-in filled in: a refusal
    that remains (unattributed, or naming a stated argument) makes the row ``dropped``; none makes it
    ``ok_absent_ignored``. Without stand-ins, a refusal naming only absent arguments is ``ok_absent_ignored`` and an
    unattributed one is ``dropped``."""
    outcome = _validate(input_model, gold, text, command, workflow)
    if (raised := _raised(outcome.refusal)) is not None:
        return "unvalidated", gold, raised
    if outcome.refusal is not None:
        refused = _refused_fields(outcome.refusal)
        if refused and not refused <= absent:
            return "dropped", gold, refusal_reason(outcome.refusal)
        # The refusal names only absent arguments, or names no field at all (then it cannot be attributed from its
        # structured data). With stand-ins for the absent arguments, validate again: a refusal that survives them is a
        # refusal of the stated values. Without stand-ins an unattributed refusal is a refusal of the row.
        if stand_ins and absent:
            filled = {**gold, **{n: _plain(v) for n, v in stand_ins.items() if n in absent}}
            again = _validate(input_model, filled, text, command, workflow)
            if (raised := _raised(again.refusal)) is not None:
                return "unvalidated", gold, raised
            if again.refusal is not None:
                second = _refused_fields(again.refusal)
                if not second or not second <= absent:
                    return "dropped", gold, refusal_reason(again.refusal)
            return "ok_absent_ignored", gold, refusal_reason(outcome.refusal)
        if refused:
            return "ok_absent_ignored", gold, refusal_reason(outcome.refusal)
        return "dropped", gold, refusal_reason(outcome.refusal)
    # A validator's rewrite of an ABSENT argument (it decorated the framework's not-given value, say) is not a value the
    # request gives: the label keeps the not-given value there; only stated arguments take the validator's value.
    written = {k for k in outcome.written if k not in absent}
    if written:
        return "rewritten", {**gold, **{k: _plain(v) for k, v in outcome.values.items() if k not in absent}}, ""
    return "ok", gold, ""


def given_value(field: FieldSpec, value: Any) -> bool:
    """Whether the runtime reads *value* of *field* as a GIVEN value: the framework's own rule
    (``fastworkflow.parameters.check.is_given_value``: not its "not given" text or marker, not a "not given" number, not
    the default) and not the field's not-given value (``fields.not_given_for``). A pool value that fails it would label a
    stated slot as not given, so the fill skips it."""
    is_given = framework_function("fastworkflow.parameters.check", "is_given_value",
                                  "which values the runtime reads as not given")
    return bool(is_given(_plain(value), _plain(field.default) if field.has_default else None)) \
        and _plain(value) != _plain(not_given_for(field))


def _ignore_label(fields_by: dict, gold: dict, values: dict) -> tuple[dict, Optional[str], int]:
    """``(gold, dropped argument or None, labels changed)``: the gold value of each slot argument that declares
    ``ignore`` words as the runtime stores it (``strip_ignore_words``: the text keeps the value with its ignore word,
    the label the value without it); a value made only of ignore words has no value to store and drops the row."""
    changed = 0
    for name, value in values.items():
        field = fields_by.get(name)
        if field is None or not field.ignore or not isinstance(value, str):
            continue
        if ignore_words_only(value, field.ignore):
            return gold, name, 0
        stripped = strip_ignore_words(value, field.ignore)
        if stripped != gold.get(name):
            gold = {**gold, name: stripped}
            changed += 1
    return gold, None, changed


def fill_phrasing(command: str, input_model: Any, fields: Sequence[FieldSpec], pattern: Pattern,
                  phrasing: Phrasing, pool: Pool, *, fills: int = FILLS_DEFAULT, seed: int = 0,
                  distractor_rate: float = 0.0, distractor_back_share: float = 0.5, validate_rows: bool = True,
                  side_values: Sequence[SideValue] = (), style: str = "seeds", stand_ins: Optional[dict] = None,
                  fill_indices: Optional[Sequence[int]] = None, refuse_other_values: bool = False, quote: Any = None,
                  distractor_phrasings: Sequence[str] = (), workflow: Any = None, intent_only: Sequence[str] = (),
                  example_share: Optional[float] = None, conventions: Optional[Conventions] = None
                  ) -> tuple[list[Row], collections.Counter]:
    """Rows for one phrasing: *fills* different fills (one when it has no slot), plus distractor rows;
    and the counts (``empty pool: <argument>``, ``rewritten``, ``distractors``, ``refused phrasing: <reason>`` for a
    phrasing whose braces do not fit the pattern: no row, no exception).

    Every row's gold goes through the framework's validation (``check_row``, with *workflow* in its context; skipped
    when *validate_rows* is False). A refusal of a value the request states keeps the row for INTENT and makes it
    unusable for extraction (``Row.extraction_unusable``; counted ``refused (intent only): <reason>``). A validator that
    RAISES marks the row ``unvalidated`` (counted ``unvalidated (validator raised): <type>``): an exception says nothing
    about the values, so the row is kept and each view decides (``generate.Options.keep_unvalidated``). *validate_rows*
    False marks every row ``unvalidated`` (``not validated``).

    Also unusable for extraction, kept for intent: a pattern that leaves a REQUIRED argument no value can be written for
    absent (``fields.unsupported_arguments``), a filled value made only of ``ignore`` words, and every
    reason in *intent_only* (a caller's, for example a probe's).

    Labels: a slot holds its value, a choice or flag its pattern level, an absent argument its extraction default (what
    the framework extractor's prompt says for it, ``labels``); ``Row.not_given`` names every absent argument. Validation
    sees an absent argument as the runtime holds it (``fields.not_given_for``). A slot argument that declares ``ignore``
    words gets the label the runtime would store (``strip_ignore_words``, the framework's own function).

    A value that is not text is written by ``render_value`` (its declared examples' forms, else a canonical form; the
    form is on ``Row.value_formats`` and counted ``value rendered: <form>``). *example_share*: ``choose``.

    Distractors: only from *distractor_phrasings* (clause templates the caller supplies for THIS workflow, each with
    ``{v}``, see ``distractor``) and with *distractor_rate* > 0 (default 0: none); a fill gets a distractor variant with
    probability *distractor_rate*, the clause after the request with probability *distractor_back_share*. A distractor names one of
    *side_values* (values of other arguments or commands); a candidate that could fill an absent argument of the row is
    never used.

    A phrasing told to leave a choice unwritten (``Phrasing.implied``, bd fix-0iuo.16) gives rows whose label holds the
    pattern's value and whose ``implied`` names that choice, when a slot of the row was drawn from that value's own list
    (else the row is dropped: ``dropped: implied choice has no per-choice value: <choice>``). When the filled text writes
    one of the choice's words anyway, the row is kept as a written one (``implied choice written by a filled value``).
    *fill_indices*, *refuse_other_values*, *quote*: as before (``fill_implied``, ``QuotePolicy``). *conventions*: the
    tokeniser a distractor clause is joined with (None: the quote policy's, else the default ``Conventions``)."""
    counts: collections.Counter = collections.Counter()
    slots = [n for n, level in pattern.levels if level.state == SLOT]
    absent = {n for n, level in pattern.levels if level.state == ABSENT}
    problem = slot_problem(phrasing.text, slots, absent)
    if problem:                    # e.g. a literal "{x}" that is not a slot of the pattern: refused, counted, never raised
        counts[f"refused phrasing: {problem}"] += 1
        return [], counts
    rng = random.Random(f"{seed}:{phrasing.id}:rows")
    rows, seen = [], set()
    by_name = {f.name: f for f in fields}
    pattern_unusable = list(intent_only)
    unsupported = unsupported_arguments(fields)
    pattern_unusable += [f"required argument no value can be written for: {f.name}" for f in fields
                         if f.required and f.name in unsupported]
    not_given = not_given_arguments(fields, pattern)
    declared = {f.name: {repr(_plain(v)) for v in (coerced(f, e) for e in [*f.examples, *(
        e for _v, es in (f.examples_by[1] if f.examples_by else ()) for e in es)]) if v is not REFUSED}
                for f in fields if f.is_slot} if example_share is not None else None
    implied = [n for n in phrasing.implied if n in by_name and pattern[n].state == "value"]
    forbidden = {n: implied_words(fields, pattern, [n]) for n in implied}
    others: dict[str, tuple] = {}
    if refuse_other_values:
        for n in implied:
            others[n] = tuple(sorted({w for v in by_name[n].choices if str(v) != str(pattern[n].value)
                                      for w in omitted_words(by_name[n], v)} - set(forbidden[n])))
    templates = [t for t in distractor_phrasings if "{v}" in t]
    for k in (range(fills if slots else 1) if fill_indices is None else fill_indices):
        chosen = choose(pool, slots, phrasing.id, k, seed, pattern, fills=fills, example_share=example_share,
                         declared=declared) if slots else {}
        if chosen is None:
            counts["empty pool: " + next(n for n in slots if not pool.values_for(n, pattern))] += 1
            break
        values = {n: v.value for n, v in chosen.items()}
        marker = next((n for n in slots if n in by_name and not given_value(by_name[n], values[n])), None)
        if marker is not None:      # a value the runtime reads as "not given" would label the slot as not given
            counts[f"value the runtime reads as not given skipped: {marker}"] += 1
            continue
        conditioned = {n: c for n in chosen if (c := pool.condition_of(n, pattern))}
        unsupported_implied = [c for c in implied if f"{c}={pattern[c].value}" not in conditioned.values()]
        if unsupported_implied:
            counts[f"dropped: implied choice has no per-choice value: {unsupported_implied[0]}"] += 1
            continue
        written: dict[str, Any] = dict(values)
        formats: dict[str, str] = {}
        for n in slots:
            value = values[n]
            field = by_name.get(n)
            if field is not None and field.kind != TEXT:
                text_form, form = render_value(field, value, random.Random(f"{seed}:{phrasing.id}:{k}:{n}:form"))
                written[n] = text_form
                if form is not None:
                    formats[n] = form
                    counts[f"value rendered: {form}"] += 1
        if quote is not None:
            plain_written = {n: v for n, v in written.items()            # free-text slots only; never a number word
                             if v is values.get(n) and getattr(by_name.get(n), "kind", None) == TEXT}
            q, quoted = quoted_values(phrasing.text, plain_written, quote, f"{seed}:{phrasing.id}")
            if quoted:
                written = {**written, **{n: q[n] for n in quoted}}
                counts["value quoted"] += len(quoted)
        text = render(phrasing.text, written)
        if text in seen:
            continue
        seen.add(text)
        contradicting = [c for c in implied if others.get(c) and writes_any(text, others[c])]
        if contradicting:
            counts[f"dropped: implied row writes another value's word: {contradicting[0]}"] += 1
            continue
        variants = [(text, "plain", None)]
        if templates and side_values and distractor_rate > 0 and rng.random() < distractor_rate:
            candidates = [s for s in side_values if safe_side_value(s, fields, pattern, list(values.values()))
                          and not (forbidden and any(writes_any(str(_plain(s.value)), w) for w in forbidden.values()))
                          and not (others and any(writes_any(str(_plain(s.value)), w) for w in others.values() if w))]
            if candidates:
                side = rng.choice(candidates)
                with_clause, clause = distractor(text, rng, side, templates, back_share=distractor_back_share,
                                                 conventions=conventions or getattr(quote, "conventions", None)
                                                 or ENGLISH_CONVENTIONS)
                variants.append((with_clause, "distractor", {"clause": clause, "value": _plain(side.value),
                                                              "source": side.source}))
            else:
                counts["distractor skipped: no safe value"] += 1
        for variant, kind, extra in variants:
            unusable = list(pattern_unusable)
            gold = {n: _plain(v) for n, v in expected_arguments(fields, pattern, values).items()}
            gold, only_ignore, stripped = _ignore_label(by_name, gold, values)
            if only_ignore:
                unusable.append(f"value is only ignore words: {only_ignore}")
                counts[f"value is only ignore words (intent only): {only_ignore}"] += 1
            if stripped:
                counts["ignore words stripped from a label"] += stripped
            rewritten, before, unvalidated = False, dict(gold), ""
            if validate_rows:
                # validated as the runtime holds it (an absent argument at its runtime not-given value); the label
                # keeps the extraction default of every absent argument (``labels``)
                runtime = {**gold, **{n: _plain(not_given_for(by_name[n])) for n in absent if n in by_name}}
                status, checked, reason = check_row(input_model, command, variant, runtime, absent, stand_ins,
                                                    workflow=workflow)
                gold = {**gold, **{k: v for k, v in checked.items() if k not in absent}}
                if status == "unvalidated":
                    unvalidated = reason
                    counts[f"unvalidated (validator raised): {reason.split(':', 1)[0]}"] += 1
                elif status == "dropped":
                    unusable.append(f"refused: {reason}")
                    counts[f"refused (intent only): {reason}"] += 1
                    counts[REFUSED_ROWS] += 1          # the total, read by the author report (no key is parsed)
                elif status == "ok_absent_ignored":
                    counts[f"absent-argument refusal ignored: {reason}"] += 1
                rewritten = status == "rewritten"
                counts["rewritten"] += rewritten
            else:
                unvalidated = "not validated"
                counts["not validated"] += 1
            if pattern_unusable:
                counts["pattern unusable for extraction (intent only)"] += 1
            counts[kind] += 1
            left_out = [c for c in implied if not writes_any(variant, forbidden[c])]
            if len(left_out) < len(implied):
                counts["implied choice written by a filled value"] += len(implied) - len(left_out)
            if left_out:
                counts["implied choice rows"] += 1
            rows.append(Row(text=variant, command=command, arguments=gold, pattern_key=pattern.key(),
                            phrasing_id=phrasing.id, persona=phrasing.persona,
                            value_sources={n: v.tier for n, v in chosen.items()}, kind=kind,
                            rewritten=rewritten, style=style, distractor=extra,
                            conditioned_on=conditioned, implied=left_out,
                            rewrites={k: {"from": before[k], "to": gold[k]} for k in gold if gold[k] != before[k]},
                            not_given=list(not_given), extraction_unusable=list(dict.fromkeys(unusable)),
                            unvalidated=unvalidated, value_formats=dict(formats),
                            written={n: str(written[n]) for n in slots}))
    return rows, counts


def implied_values(source: ImpliedSource, pool: Pool, weights: Optional[dict] = None) -> list[tuple[Any, float]]:
    """``[(choice value, weight)]`` a row of *source* may imply with *pool*: the values of ``source.values`` for which a
    carrier slot of the pattern has a per-choice list in the pool (``Pool.condition_of``), each with its weight from
    *weights* (``{value: weight}``; None: 1 each, an even spread). A value whose weight is not positive is left out."""
    out = []
    for value in source.values:
        stated = source.stated(value)
        if not any(pool.condition_of(slot, stated) for slot in source.carriers):
            continue
        w = 1.0 if weights is None else float(weights.get(str(value), weights.get(value, 0.0)) or 0.0)
        if w > 0:
            out.append((value, w))
    return out


def implied_draws(source: ImpliedSource, phrasing_id: str, fills: int, pool: Pool, *, seed: int = 0,
                  weights: Optional[dict] = None) -> list[Any]:
    """The value each fill 0..fills-1 of *phrasing_id* implies: a seeded draw per fill, in proportion to the weights of
    ``implied_values``; [] when no value can be implied."""
    options = implied_values(source, pool, weights)
    if not options:
        return []
    values, w = [v for v, _ in options], [x for _, x in options]
    return [random.Random(f"{seed}:{phrasing_id}:{k}:implied").choices(values, w)[0] for k in range(fills)]


def fill_implied(command: str, input_model: Any, fields: Sequence[FieldSpec], source: ImpliedSource,
                 phrasing: Phrasing, pool: Pool, *, fills: int = FILLS_DEFAULT, seed: int = 0,
                 weights: Optional[dict] = None, **kwargs) -> tuple[list[Row], collections.Counter]:
    """Rows with an IMPLIED choice, built from a phrasing written for ``source.pattern`` (the choice ABSENT: the writer was
    never told its value), bd fix-0iuo.16. Each fill k draws one value of the choice (``implied_draws``: seeded,
    in proportion to *weights*; None, the default: uniform over the values that have a per-choice list), fills the carrier slot(s) from THAT value's per-choice list, and is labelled
    with that value: the row's ``pattern_key`` is ``source.stated(value)``, ``phrased_as`` the absent pattern's key, and
    ``implied`` names the choice. Each row then goes through ``fill_phrasing`` as any row (the command's validation: a
    refused row is kept for intent and marked unusable for extraction, a rewritten one marked), with the text checks of an implied choice: a row whose filled text
    writes the value's own name or words is kept as a WRITTEN row (``implied`` empty; ``implied choice written by a filled
    value``), one that writes another value's name or words is dropped (``refuse_other_values``). *kwargs*: the other
    options of ``fill_phrasing`` (``validate_rows``, ``side_values``, ``stand_ins`` ...). No model
    call; a phrasing whose pattern implies nothing gives no row (``implied: no value with a per-choice list``)."""
    counts: collections.Counter = collections.Counter()
    draws = implied_draws(source, phrasing.id, fills, pool, seed=seed, weights=weights)
    if not draws:
        counts["implied: no value with a per-choice list"] += 1
        return [], counts
    marked = dataclasses.replace(phrasing, implied=(source.choice,))
    rows, seen = [], set()
    for value in dict.fromkeys(draws):            # each drawn value once, in first-drawn order
        ks = [k for k, v in enumerate(draws) if v == value]
        got, c = fill_phrasing(command, input_model, fields, source.stated(value), marked, pool, fills=fills, seed=seed,
                               fill_indices=ks, refuse_other_values=True, **kwargs)
        counts.update(c)
        counts[f"implied fills: {source.choice}={value}"] += len(ks)
        for row in got:
            if row.text in seen:
                continue
            seen.add(row.text)
            row.phrased_as = source.pattern.key()
            rows.append(row)
    return rows, counts
