"""The shared set as training data: one row format, two readers (bd fix-0iuo.5).

Row schema (one JSON object per line of ``rows.jsonl``, written by ``fill.Row.to_json``):

- ``text``: the request as a user would write it, slots filled.
- ``command``: the command it is written for (the label of intent detection).
- ``arguments``: gold arguments of the command, by name. A stated value is the row's value; an
  argument the request does not give holds what the runtime holds for it (the framework's own not-given value: its
  default, or the framework's marker for its type). The gold of the pre-validator form: see ``rewritten``.
- ``not_given`` (always written by ``fill.Row.to_json``): EVERY argument the row's pattern leaves absent, with or without
  a default (``patterns.not_given_arguments``); its gold is its extraction default (``labels``: the framework's
  not-given value, or the default; a required one is one the runtime treats as missing). Readers use this list and
  never recognise a marker value.
- ``extraction_unusable`` (present only when not empty): why the label cannot train an extractor (a validator's refusal,
  a required argument no value can be written for, ...); the text is still a request for the command, so the intent view
  keeps the row and the extraction view drops it.
- ``unvalidated`` (present only when set): a validator raised instead of checking the row (its exception type); the
  extraction view drops such rows unless asked to keep them (``usable_for_extraction(keep_unvalidated=True)``).
- ``value_formats`` (present only when not empty): the form each non-text slot value is written in.
- ``pattern_key``: ``patterns.Pattern.key()`` of the pattern the phrasing was written to. It says
  which arguments the text states (``Pattern.from_key(key).stated()``); ``arguments`` alone cannot,
  because a default and a stated value can be equal.
- ``phrasing_id``, ``persona``: the phrasing the row was filled from, and who the model wrote as.
- ``value_sources``: ``{slot argument: pool tier}`` of the values written into the text.
- ``kind``: ``plain``, ``distractor`` (an unrelated clause was added; the label is unchanged), ``persona`` (an
  unchecked style variation of a row that passed, round 11: ``variations``; intent view only, ``INTENT_ONLY_KINDS``) or ``agent`` (part A, round 11: an agent-format text built
  in code, ``agent_rows``; extraction view only, ``EXTRACTION_ONLY_KINDS``).
- ``rewritten`` and ``rewrites``: the command's validator changed a value the text states
  (``{argument: {"from", "to"}}``); ``arguments`` then holds the validator's value, which is not
  what an extractor reading the text would answer. Intent detection does not care; extraction
  drops these rows.
- ``blind_check``: the second model's reading of the text without the pattern.
- ``style`` (version 2): ``seeds`` (written from seed utterances and personas only: what a new workflow has) or
  ``recorded`` (also shown recorded requests of the command as style examples).
- ``conditioned_on`` (version 2): ``{argument: "choice=value"}`` where a text value was drawn from the list for that value of a
  choice argument (a product's name versus a person's).
- ``distractor`` (version 2): for a ``distractor`` row, ``{"clause", "value", "source"}``: the side remark and the value of
  another argument or command it names (the remark excludes it; the label is unchanged).
- ``implied`` (bd fix-0iuo.16, present only when not empty): the choice arguments whose value the gold holds while the
  text writes no word for it, understood from a value drawn from that choice value's own list (a name of that kind), as
  recorded requests often do. Such an argument still counts as stated (``row_stated``): its gold holds a value, like the
  recorded requests a prior is computed from.
- ``phrased_as`` (present only for a row built by ``fill.fill_implied``): the key of the choice-ABSENT pattern
  the phrasing was written for. ``pattern_key`` is then that pattern with the choice at the label's value, so every
  reader of the pattern key (``row_stated``, ``drops_null_required_choice``) sees the choice stated, as the label holds
  it; ``sample_per_command(implied_share=)`` sets their share in the sample.

"Stated" has ONE definition (``value_is_stated``, ``row_stated``): an argument the row's pattern gives a value that is
a given value by the framework's own rule (``parameters.check.is_given_value``: not the argument's default).

The views take every usable row: how often each argument is stated is planned BEFORE any phrasing is written
(``generate.plan_phrasings``), and so is how many rows each command gets (the per-command row budget,
``generate.budget_plan``), never trimmed afterwards here. ``sample_per_command(cap)`` spreads a cap evenly over patterns
and phrasings; the generator calls it with no cap (every row), for its implied-row share only.
"""
from __future__ import annotations

import collections
import json
import random
import re
import unicodedata
from typing import Any, Iterable, Mapping, Sequence

from .patterns import ABSENT, VALUE, Pattern

Row = dict


def _flags_of(unstated_flags: Iterable[str] | Mapping[str, Iterable[str]], command: str) -> tuple[str, ...]:
    if isinstance(unstated_flags, Mapping):
        return tuple(unstated_flags.get(command, ()))
    return tuple(unstated_flags)


def leaves_unstated(row: Row, names: Iterable[str]) -> bool:
    """Whether the row's pattern leaves every argument in *names* absent. A name the command does not have is ignored."""
    levels = dict(Pattern.from_key(row["pattern_key"]).levels)
    return all(levels.get(name) is None or levels[name].state == ABSENT for name in names)


def for_extraction(rows: Iterable[Row], *, unstated_flags: Iterable[str] | Mapping[str, Iterable[str]] = ()) -> list[Row]:
    """The rows usable to train a parameter extractor, in input order.

    Rows whose gold a validator rewrote are left out. *unstated_flags*: argument names
    (for every command that has them) or ``{command: names}`` that something other than the
    extractor decides (``classifier_decides``); a row is kept only when its pattern leaves them
    unstated (absent), so no row teaches the extractor to answer them."""
    kept = []
    for row in rows:
        if row.get("rewritten"):
            continue
        names = _flags_of(unstated_flags, row["command"])
        if names and not leaves_unstated(row, names):
            continue
        kept.append(row)
    return kept


def squash(text: str) -> str:
    """NFKC-normalised and case-folded, punctuation and runs of spaces removed (Unicode ``\\w``): how a synthetic text is
    compared with a test input."""
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFKC", text).casefold())).strip()


#: The mark that joins and pads the words of a text for the containment check (``Decontaminator``): a control
#: character no squashed text holds, so a match always starts and ends at a word boundary.
_WORD_JOIN = "\x1f"


class Decontaminator:
    """Whether a text contains a test input (as whole words) or is contained in one. The test texts are used only for this
    containment check: nothing else reads them.

    *test_inputs*: the texts of one held-out set, or several named sets as ``{name: texts}`` (bd fix-0iuo.22: the
    extraction test inputs and an application's held-out intent requests). ``contaminated`` checks against every set;
    ``sets_of`` names the sets a text overlaps and ``counts`` counts, per set, the texts it would remove.

    Words are *conventions*' (``Conventions.words``, the package's one tokeniser; default the package's ``ENGLISH``):
    for a script written without spaces whose conventions make each character a word, containment is a character
    n-gram containment, not the whole-text equality a space split would give it."""

    def __init__(self, test_inputs: Iterable[str] | Mapping[str, Iterable[str]], conventions: Any = None):
        from .conventions import ENGLISH   # noqa: PLC0415
        self._conventions = conventions or ENGLISH
        named = test_inputs if isinstance(test_inputs, Mapping) else {"test": test_inputs}
        self._by_set = {name: sorted({self._padded_text(x) for x in texts} - {_WORD_JOIN * 2})
                        for name, texts in sorted(named.items())}
        self._padded = sorted({t for padded in self._by_set.values() for t in padded})

    def _padded_text(self, text: str) -> str:
        """*text* squashed (``squash``), cut into words and joined and padded with ``_WORD_JOIN``."""
        return _WORD_JOIN + _WORD_JOIN.join(self._conventions.words(squash(text))) + _WORD_JOIN

    def __len__(self) -> int:
        return len(self._padded)

    @property
    def names(self) -> tuple[str, ...]:
        """The names of the held-out sets (``("test",)`` for a plain list of texts)."""
        return tuple(self._by_set)

    def contaminated(self, text: str) -> bool:
        mine = self._padded_text(text)
        return any(t in mine or mine in t for t in self._padded)

    def sets_of(self, text: str) -> tuple[str, ...]:
        """The names of the held-out sets *text* overlaps (contains one of its texts or is contained in one)."""
        mine = self._padded_text(text)
        return tuple(name for name, padded in self._by_set.items() if any(t in mine or mine in t for t in padded))

    def counts(self, texts: Iterable[str]) -> dict[str, int]:
        """``{set name: texts that overlap it, "any": texts that overlap at least one}`` (a text may count in several sets)."""
        out = {name: 0 for name in self._by_set}
        out["any"] = 0
        for text in texts:
            found = self.sets_of(text)
            for name in found:
                out[name] += 1
            out["any"] += bool(found)
        return out


def drops_null_required_choice(row: Row, required_choices: Iterable[str] | Mapping[str, Iterable[str]]) -> bool:
    """Whether the row's pattern leaves a required choice (one with no default, which cannot be answered with a null)
    absent: its training target would hold a null, which the extractor's answer format cannot carry."""
    names = _flags_of(required_choices, row["command"])
    if not names:
        return False
    levels = dict(Pattern.from_key(row["pattern_key"]).levels)
    return any(levels.get(n) is not None and levels[n].state == ABSENT for n in names)


def usable_for_extraction(rows: Iterable[Row], *, unstated_flags: Iterable[str] | Mapping[str, Iterable[str]] = (),
                          required_choices: Iterable[str] | Mapping[str, Iterable[str]] = (),
                          test_inputs: Iterable[str] = (), keep_unvalidated: bool = False,
                          conventions: Any = None) -> tuple[list[Row], dict]:
    """The rows that pass every training filter, in input order, and the counts after each stage:
    ``{"rows", "no_intent_only", "label_usable", "validated", "not_rewritten", "classifier_flags_unstated", "no_null_required_choice",
    "decontaminated"}``.

    Stages: the row is not of an intent-only kind (``INTENT_ONLY_KINDS``: the unchecked style variations); its label is
    usable (no ``extraction_unusable`` reason: a validator's refusal, a required argument no
    value can be written for, ...); its label was validated (no ``unvalidated`` mark, unless *keep_unvalidated*: a
    validator that raised checked nothing); not rewritten by a validator; the pattern leaves the ``classifier_decides``
    arguments (*unstated_flags*) unstated; the pattern leaves no required choice (*required_choices*) absent; the text
    neither contains nor is contained in a test input (*test_inputs*, used for that check only; words by *conventions*,
    ``Decontaminator``)."""
    rows = list(rows)
    counts = {"rows": len(rows)}
    rows = [r for r in rows if r.get("kind", "plain") not in INTENT_ONLY_KINDS]
    counts["no_intent_only"] = len(rows)
    rows = [r for r in rows if not r.get("extraction_unusable")]
    counts["label_usable"] = len(rows)
    rows = rows if keep_unvalidated else [r for r in rows if not r.get("unvalidated")]
    counts["validated"] = len(rows)
    a = for_extraction(rows)
    counts["not_rewritten"] = len(a)
    b = for_extraction(a, unstated_flags=unstated_flags)
    counts["classifier_flags_unstated"] = len(b)
    c = [r for r in b if not drops_null_required_choice(r, required_choices)]
    counts["no_null_required_choice"] = len(c)
    deco = Decontaminator(test_inputs, conventions)
    d = [r for r in c if not deco.contaminated(r["text"])] if len(deco) else c
    counts["decontaminated"] = len(d)
    return d, counts


def _spread(rows: Sequence[Row], count: int, rng: random.Random) -> list[Row]:
    """*count* rows of one command spread over its pattern keys first, then over the phrasing ids of
    each pattern: every round takes one row from each remaining pattern (in a fresh seeded order),
    and each pattern hands out its phrasings in turn."""
    if count <= 0:
        return []
    by_pattern: dict[str, dict[str, list[Row]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in sorted(rows, key=lambda r: (r["pattern_key"], r["phrasing_id"], r["text"])):
        by_pattern[row["pattern_key"]][row["phrasing_id"]].append(row)
    queues: dict[str, list[list[Row]]] = {}
    for key in sorted(by_pattern):
        phrasings = [by_pattern[key][pid] for pid in sorted(by_pattern[key])]
        for rows_of in phrasings:
            rng.shuffle(rows_of)
        rng.shuffle(phrasings)
        queues[key] = phrasings
    chosen: list[Row] = []
    while len(chosen) < count and queues:
        order = sorted(queues)
        rng.shuffle(order)
        for key in order:
            if len(chosen) >= count:
                break
            phrasings = queues[key]
            chosen.append(phrasings[0].pop())
            if phrasings[0]:
                phrasings.append(phrasings.pop(0))      # next phrasing's turn
            else:
                phrasings.pop(0)
            if not phrasings:
                del queues[key]
    return chosen


def value_is_stated(value: Any, default: Any = None) -> bool:
    """The ONE reading of "a request states an argument's value", for a pattern level and for a recorded answer alike: the
    framework's own rule (``parameters.check.is_given_value``): a value is stated when it is not the argument's default
    (*default*; None when it has none) nor the extractor's way of saying "not given", a flag included. A request that
    states a choice's default value and one that says nothing both leave it at its default: the label is the same."""
    from .fields import framework_function   # noqa: PLC0415
    return bool(framework_function("fastworkflow.parameters.check", "is_given_value")(value, default))


def choice_defaults(fields_by_command: Mapping[str, Iterable[Any]]) -> dict[str, dict[str, Any]]:
    """``{command: {argument: default}}`` for ``row_stated(defaults=)``, ``sample_per_command(defaults=)`` and
    ``for_extraction(defaults=)``, from the ``fields.FieldSpec`` records: every argument that has a default which is not
    None, a flag's included (``<choice>='<its default value>'``, ``<flag>=False``). Duck-typed on ``name``,
    ``has_default``, ``default``."""
    out = {}
    for command, fields in sorted(fields_by_command.items()):
        found = {f.name: f.default for f in fields
                 if getattr(f, "has_default", False) and f.default is not None}
        if found:
            out[command] = found
    return out


#: The neutral share of constructed implied rows in a sample (``sample_per_command(implied_share=)``): 0, none.
IMPLIED_SHARE = 0.0


def constructed_choice(row: Row) -> str | None:
    """For a row built by ``fill.fill_implied`` (it has ``phrased_as``), the choice argument its phrasing left absent and
    its label states; None for every other row."""
    if not row.get("phrased_as"):
        return None
    written = dict(Pattern.from_key(row["phrased_as"]).levels)
    for name, level in Pattern.from_key(row["pattern_key"]).levels:
        if level.state == VALUE and written.get(name) is not None and written[name].state == ABSENT:
            return name
    return None


def holds_value(row: Row, name: str) -> bool:
    """Whether the row's label holds a value for argument *name*: not one of its ``not_given`` arguments (whose label is the
    framework's not-given value) and not None. A row written before ``not_given`` existed is read by its label alone."""
    return name not in (row.get("not_given") or ()) and (row.get("arguments") or {}).get(name) is not None


def _implied_fill(base: Sequence[Row], constructed: Sequence[Row], share: float, seed: str) -> tuple[list[Row], dict]:
    """The constructed implied rows to add to *base* (one command's sampled rows without constructed ones) so that, for
    every choice with constructed rows, they are *share* of the rows of the result holding a value for that choice:
    ``k = round(h * share / (1 - share))`` where ``h`` is the other rows holding a value for it (the base rows and the
    rows constructed for OTHER choices, which can hold one too), at most the constructed rows there are. Rows are taken in
    a seeded spread order (``_spread``) as a prefix, so a larger ``k`` keeps the smaller one's rows. The counts depend on
    each other through the rows constructed for other choices: they are recomputed until they no longer change. That
    happens within ``sum(available) + 1`` rounds: starting from 0, each round's counts are at least the previous
    round's (more rows kept for one choice can only add rows holding a value for another, so its ``asked`` never
    falls), and they are bounded by the rows available, so a round either changes no count or raises their sum by at
    least one. The loop runs to that proven bound and raises ``RuntimeError`` if it were ever passed (never silent).
    The second value: ``{choice: {"asked", "available", "kept"}}``."""
    by_choice: dict[str, list[Row]] = collections.defaultdict(list)
    for row in constructed:
        by_choice[constructed_choice(row)].append(row)
    order = {c: _spread(rows, len(rows), random.Random(f"{seed}:{c}:implied")) for c, rows in by_choice.items()}
    kept = {c: 0 for c in by_choice}
    asked = dict(kept)
    bound = sum(len(v) for v in order.values()) + 1
    for _round in range(bound + 1):
        if _round == bound:
            raise RuntimeError(f"implied rows: the counts did not settle within {bound} rounds")
        added = {c: order[c][:kept[c]] for c in order}
        new = {}
        for c in sorted(order):
            others = [r for r in base if holds_value(r, c)]
            others += [r for d, rows in added.items() if d != c for r in rows if holds_value(r, c)]
            asked[c] = len(order[c]) if share >= 1 else round(len(others) * share / (1 - share)) if share > 0 else 0
            new[c] = min(asked[c], len(order[c]))
        if new == kept:
            break
        kept = new
    rows = [r for c in sorted(order) for r in order[c][:kept[c]]]
    return rows, {c: {"asked": asked[c], "available": len(order[c]), "kept": kept[c]} for c in sorted(order)}


def row_stated(row: Row, defaults: Mapping[str, Any] | None = None) -> frozenset[str]:
    """The arguments a row's request states, from its pattern key: a slot, or a choice or flag value that ``value_is_stated``
    (a value, a flag's included, only when it differs from the argument's default in *defaults*,
    ``{argument: default}`` of this row's command, see ``choice_defaults``). A level at its default (a choice at its
    default value, a flag stated as false when false is its default) is what a recorded request that does not mention the argument holds, so it is NOT stated. Arguments no pattern
    ever states (the classifier-decided ones are held absent) are never in the set.

    A choice the text leaves unwritten (``implied``) is stated: the gold holds its value, as a recorded request's label
    holds a value its text only implies, and the pattern prior and the sampler compare with those labels. Pass
    *implied_as_stated* False for what the text WRITES (those arguments are then left out)."""
    out = set()
    for name, level in Pattern.from_key(row["pattern_key"]).levels:
        if level.state == ABSENT:
            continue
        if level.state == VALUE and not value_is_stated(level.value, (defaults or {}).get(name)):
            continue
        out.add(name)
    return frozenset(out)


def sample_per_command(rows: Iterable[Row], cap: int, seed: int, *, implied_share: float | None = None,
                       report: dict | None = None) -> list[Row]:
    """A seeded sample of at most *cap* rows per command, spread over pattern keys first and phrasing ids second
    (``_spread``); distractor rows take their share of the command's rows. The same rows, cap and seed give the same
    sample; the result is ordered by command, then plain rows before distractors in the order drawn.

    *implied_share* (None: constructed implied rows, ``constructed_choice``, are sampled like any other row): the share
    the constructed rows of each choice must have, IN THE SAMPLE, of the plain rows holding a value for that choice. The
    other plain rows are drawn first, the constructed rows are added to that share (``_implied_fill``), and the plain draw
    is made smaller until both fit in the cap. 0 keeps no constructed row. The realised share is lower only when the pool
    holds too few constructed rows, which *report* (``{command: {choice: {"asked", "available", "kept"}}}``) shows."""
    by_command: dict[str, list[Row]] = collections.defaultdict(list)
    for row in rows:
        by_command[row["command"]].append(row)
    out: list[Row] = []
    for command in sorted(by_command):
        plain = [r for r in by_command[command] if r.get("kind", "plain") in REQUEST_KINDS]
        distractors = [r for r in by_command[command] if r.get("kind", "plain") not in REQUEST_KINDS]
        total = len(plain) + len(distractors)
        d = min(len(distractors), round(min(cap, total) * len(distractors) / total)) if total else 0
        p = min(len(plain), cap - d)
        d = min(len(distractors), cap - p)          # plain rows run out: the rest of the cap is distractors

        def draw(pool, n, tag):
            return _spread(pool, n, random.Random(f"{seed}:{command}:{tag}"))

        if implied_share is None:
            out += draw(plain, p, "plain")
        else:
            base_pool = [r for r in plain if constructed_choice(r) is None]
            constructed = [r for r in plain if constructed_choice(r) is not None]
            m = min(p, len(base_pool))
            while True:
                base = draw(base_pool, m, "plain")
                added, counts = _implied_fill(base, constructed, implied_share, f"{seed}:{command}")
                if m == 0 or len(base) + len(added) <= p:
                    break
                m = max(0, m - max(1, len(base) + len(added) - p))
            out += base + added
            if report is not None and counts:
                report[command] = counts
        out += draw(distractors, d, "distractor")
    return out


# ---------------------------------------------------------------- the intent view (bd fix-0iuo.22)
#
# The same rows serve two models. For the parameter extractor a row is (text, arguments): ``usable_for_extraction`` and
# ``sample_per_command`` (unchanged). For the intent model a row is (text, command), and the extraction rules are the
# wrong ones: a row dropped for an extraction-only reason (a validator rewrote a value, the text states a classifier-
# decided flag, a required choice is left absent) is still a valid request for its command; while the many fills of one
# phrasing are near-duplicate text that an intent head learns as one example seen many times. ``usable_for_intent`` and
# ``sample_for_intent`` are that view.

#: The row kinds that are a request with no added clause (``sample_per_command`` draws them as plain rows), and the kinds
#: that are extraction rows only (round 11: part A, ``agent_rows.KIND``).
REQUEST_KINDS = ("plain", "persona", "agent")
EXTRACTION_ONLY_KINDS = ("agent",)
#: The row kinds that are intent rows only (round 11, owner's decision of 2026-11-25: the unchecked style variations,
#: ``variations``): ``usable_for_extraction`` never takes them.
INTENT_ONLY_KINDS = ("persona",)

#: The actions a command-check policy gives a phrasing per view (``command_check.actions``): kept, kept and marked, left out.
KEEP, FLAG, DROP = "keep", "flag", "drop"


def phrasing_key(command: str, phrasing_id: str) -> str:
    """The key of one phrasing of one command, as the command check's actions are keyed (``"command|phrasing_id"``)."""
    return f"{command}|{phrasing_id}"


def row_id(row: Row) -> str:
    """A stable id of a generated row: a digest of its command, phrasing, kind and text (rows carry no id of their own)."""
    import hashlib   # noqa: PLC0415
    blob = json.dumps([row["command"], row.get("phrasing_id", ""), row.get("kind", "plain"), row["text"]], ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def usable_for_intent(rows: Iterable[Row], *, command_check: Mapping[str, str] | None = None,
                      held_out: Iterable[str] | Mapping[str, Iterable[str]] = (),
                      distractors: bool = False, conventions: Any = None) -> tuple[list[Row], dict]:
    """The generated rows an intent model may learn from, in input order, and the counts after each stage:
    ``{"rows", "no_distractor", "command_check", "decontaminated", "held_out_removed": {set: n, "any": n},
    "command_check_actions": {action: rows}}``.

    Every row of a set comes from a phrasing the fill was given. Stages:

    - rows of an extraction-only kind (``EXTRACTION_ONLY_KINDS``: part A's agent-format texts) are never intent rows;
    - distractor rows (an unrelated side clause, ``kind`` ``distractor``) are left out unless *distractors*: the clause
      names a value of another argument or command and may blur which command is asked for;
    - implied rows (``implied`` or ``phrased_as``: the text leaves a choice unwritten) are ordinary requests for the
      command and are kept;
    - *command_check* (``{phrasing_key: action}``, ``command_check.actions(...)``'s intent view): a phrasing whose action
      is ``drop`` loses every row; ``keep`` and ``flag`` keep them, and so does a phrasing with no action. None: no
      command check;
    - decontamination against every held-out set of *held_out* (one list, or ``{name: texts}``): a text that contains a
      held-out text or is contained in one is left out; ``held_out_removed`` counts per set (a row may count in two);
      words by *conventions* (``Decontaminator``).

    Deliberately NOT applied (extraction-only reasons; the text is still a valid request for the command): a value a
    validator rewrote (``rewritten``) or refused (``extraction_unusable``), a validator that raised (``unvalidated``), a
    classifier-decided flag the text states, a required choice the pattern leaves absent (``drops_null_required_choice``),
    a required argument no value can be written for. Only the command check (*command_check*) judges whether a text is a
    request for its command."""
    rows = list(rows)
    counts: dict = {"rows": len(rows)}
    rows = [r for r in rows if r.get("kind", "plain") not in EXTRACTION_ONLY_KINDS]
    counts["no_extraction_only"] = len(rows)
    a = rows if distractors else [r for r in rows if r.get("kind", "plain") != "distractor"]
    counts["no_distractor"] = len(a)
    b = a
    if command_check is not None:
        actions = collections.Counter()
        c = []
        for r in b:
            action = command_check.get(phrasing_key(r["command"], r["phrasing_id"]), KEEP)
            actions[action] += 1
            if action != DROP:
                c.append(r)
        counts["command_check_actions"] = dict(sorted(actions.items()))
    else:
        c = b
    counts["command_check"] = len(c)
    deco = Decontaminator(held_out, conventions)
    if len(deco):
        counts["held_out_removed"] = deco.counts(r["text"] for r in c)
        d = [r for r in c if not deco.contaminated(r["text"])]
    else:
        counts["held_out_removed"] = {}
        d = c
    counts["decontaminated"] = len(d)
    return d, counts


def sample_for_intent(rows: Iterable[Row], cap: int | None = None, seed: int = 0, *,
                      fills_per_phrasing: int | None = None) -> tuple[list[dict], dict]:
    """The intent view of usable rows (``usable_for_intent``): rows in the minimal intent shape ``{"text", "command",
    "phrasing_id", "source_row"}`` (``source_row``: ``row_id`` of the row it was taken from), ordered by command then
    in the order drawn, and the counts ``{"rows", "phrasings", "one_per_phrasing", "duplicate_text_dropped",
    "conflicting_text_dropped", "capped", "per_command": {command: rows}}``.

    - *fills_per_phrasing* (``generate.Options.intent_fills_per_phrasing``; None, the default: every fill): that many
      distinct texts are kept per phrasing, a seeded choice (``f"{seed}:{command}:{phrasing_id}:fill"``);
    - *cap* per command (None: no cap), spread over pattern keys then phrasings (``_spread``, the sampler's own spread);
    - a text kept twice for one command is kept once; a text that two commands share (after masking) is left out for
      both, since its label is not decidable from the text.
    Deterministic for the same rows, cap, seed and options."""
    rows = list(rows)
    by_phrasing: dict[tuple[str, str], list[Row]] = collections.defaultdict(list)
    for r in rows:
        by_phrasing[(r["command"], r["phrasing_id"])].append(r)
    chosen: dict[str, list[Row]] = collections.defaultdict(list)
    for (command, pid) in sorted(by_phrasing):
        distinct = {}
        for r in sorted(by_phrasing[(command, pid)], key=lambda r: (r["text"], r.get("kind", "plain"))):
            distinct.setdefault(r["text"], r)
        members = list(distinct.values())
        random.Random(f"{seed}:{command}:{pid}:fill").shuffle(members)
        chosen[command] += members[:fills_per_phrasing] if fills_per_phrasing else members
    counts: dict = {"rows": len(rows), "phrasings": len(by_phrasing),
                    "one_per_phrasing": sum(len(v) for v in chosen.values())}
    drawn: list[tuple[Row, str]] = []
    for command in sorted(chosen):
        for r in _spread(chosen[command], len(chosen[command]), random.Random(f"{seed}:{command}:intent")):
            drawn.append((r, r["text"]))
    commands_of: dict[str, set] = collections.defaultdict(set)
    for r, text in drawn:
        commands_of[squash(text)].add(r["command"])
    seen, kept, dup, conflict = set(), collections.defaultdict(list), 0, 0
    for r, text in drawn:
        key = (squash(text), r["command"])
        if len(commands_of[key[0]]) > 1:
            conflict += 1
            continue
        if key in seen:
            dup += 1
            continue
        seen.add(key)
        kept[r["command"]].append((r, text))
    counts["duplicate_text_dropped"] = dup
    counts["conflicting_text_dropped"] = conflict
    out: list[dict] = []
    for command in sorted(kept):
        # the cap: the first `cap` of the spread order, which takes one row from each pattern in turn
        for r, text in kept[command][:cap]:
            out.append({"text": text, "command": command, "phrasing_id": r["phrasing_id"], "source_row": row_id(r)})
    counts["capped"] = len(out)
    counts["per_command"] = dict(collections.Counter(r["command"] for r in out))
    return out, counts
