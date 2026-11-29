"""One value per thing: deduplication of the values harvested for one slot (bd fix-0iuo.14; made generic in
fix-0iuo.23).

The harvest gives, per slot argument, observations: a raw value, the units (task, else turn) it
was seen in, its call count, the sources that gave it (an argument, an Output field), and, for a
value an Output row carries beside a record identifier, that identifier. ``deduplicate`` turns
them into distinct values in four steps, each counted in a ``DedupReport``:

1. **Canonical key** (``canonical_key``): Unicode NFKC and whitespace collapsed (any Unicode space); nothing else is
   removed (no quote or punctuation list: ``Dune.`` and ``Dune`` are two spellings). Case is folded ONLY when the
   slot's declarations say case does not tell values apart (``case_rule``: a choice, whose members the framework
   matches without case, or a ``pattern`` compiled case-insensitively); otherwise ``ab12`` and ``AB12`` stay two
   values. Spellings with one key are one value; the stored spelling is the one seen in the most units, then in the
   most calls, then one an Output carries (the system's own spelling), then the first in code point order.
2. **One entity, one value**: keys that share a record identifier (an Output row's id beside the
   label, ``entities``), or a key that IS such an identifier (a name-vs-id form), are one value.
   The other surface forms are kept as ``variants``: useful for phrasing variety, never counted
   as separate values.
3. **Near-duplicates**, OFF unless the caller sets their thresholds (``DedupRules``): a form whose tokens are a
   contiguous run of another's (``contained_min_tokens`` with ``contained_min_cover``), or a one-token typo of
   another (``typo_min_chars`` with its companions), is merged into it only when the two do not carry different
   record identifiers and at most one of them is a form an Output carries (two forms the system itself returns are
   two records). The kept form is an Output's spelling first, then the longest, then the best supported. Every match
   not merged is counted (``kept_apart``). Tokens are Unicode word-character runs; no rule reads a word of any
   language.
4. **Cap for variety** (``select_varied``), only when the caller sets ``DedupRules.cap`` with its ``top_share`` and
   ``buckets`` (default: no cap, every value is kept): a deterministic selection that keeps the best supported values
   first and fills the rest round-robin over word-count buckets.

No rule reads a field NAME. Entity grouping uses only the record ids the harvest attached to an
observation (from the workflow's declared id fields).

A value's ``weight`` is the number of distinct units across all its variants, never a raw count.
``Value`` and ``Observation`` hold recorded values; a
``DedupReport`` holds counts only. No model call, no store access: pure functions of the observations.
"""
from __future__ import annotations

import dataclasses
import math
import re
import unicodedata
from collections import Counter
from typing import Any, Iterable, Optional, Sequence

from .conventions import ENGLISH as ENGLISH_CONVENTIONS, Conventions

_TOKEN = re.compile(r"\w+")

#: Rules a merge is counted under in ``DedupReport.merged``.
SPELLING, ENTITY, CONTAINED, TYPO = "spelling", "entity", "contained", "typo"


@dataclasses.dataclass(frozen=True)
class DedupRules:
    """The caller's near-duplicate and cap policy. Every rule is OFF by default (the neutral rules): only equal
    canonical keys and shared record ids make one value, and every value is kept. A rule the caller turns on needs all
    of its thresholds (``check`` raises ``ValueError`` naming a missing one); the values given are the caller's policy
    and belong in its manifest."""
    #: Fold case in the canonical key. Off by default: case is folded only for a slot whose declarations say case does
    #: not tell its values apart (``case_rule``); the harvest sets it per slot.
    fold_case: bool = False
    #: Containment rule: a form with at least this many tokens ...
    contained_min_tokens: Optional[int] = None
    #: ... covering at least this share of the longer form's tokens.
    contained_min_cover: Optional[float] = None
    #: Typo rule: both texts at least this long (characters of the canonical key) ...
    typo_min_chars: Optional[int] = None
    #: ... the same number of tokens, exactly one different, at least this long in its longer spelling, with no digit
    typo_min_token_chars: Optional[int] = None
    #: ... at most this edit distance inside the token ...
    typo_max_token_edits: Optional[int] = None
    #: ... plus ``typo_long_token_extra_edits`` more for a token of at least ``typo_long_token_chars`` characters ...
    typo_long_token_chars: Optional[int] = None
    typo_long_token_extra_edits: int = 0
    #: ... and at most this edit distance over the whole text, relative to its length.
    typo_max_ratio: Optional[float] = None
    #: Values kept per slot after dedup (None: no cap, every value is kept) ...
    cap: Optional[int] = None
    #: ... of which this share is taken by support alone ...
    top_share: Optional[float] = None
    #: ... and the rest round-robin over these upper word-count bounds (the last bucket is open).
    buckets: Optional[tuple] = None

    @property
    def contained_on(self) -> bool:
        return self.contained_min_tokens is not None

    @property
    def typo_on(self) -> bool:
        return self.typo_min_chars is not None

    def check(self) -> None:
        """``ValueError`` naming a threshold a rule that is on lacks."""
        needs = []
        if self.contained_on and self.contained_min_cover is None:
            needs.append("contained_min_cover")
        if self.typo_on:
            needs += [n for n in ("typo_min_token_chars", "typo_max_token_edits", "typo_max_ratio")
                      if getattr(self, n) is None]
            if self.typo_long_token_extra_edits and self.typo_long_token_chars is None:
                needs.append("typo_long_token_chars")
        if self.cap is not None:
            needs += [n for n in ("top_share", "buckets") if getattr(self, n) is None]
        if needs:
            raise ValueError(f"DedupRules: a rule that is on needs {needs}")


@dataclasses.dataclass
class Observation:
    """One raw value as a source gave it. ``units`` are opaque ids of the tasks (else turns) it was
    seen in; ``entities`` the record identifiers an Output row carried beside it. Holds a recorded value: private."""
    value: Any
    units: frozenset = frozenset()
    calls: int = 1
    last_seen: str = ""
    sources: frozenset = frozenset()
    entities: frozenset = frozenset()
    in_output: bool = False


@dataclasses.dataclass
class Value:
    """One deduplicated value of a slot. Holds a recorded value: private."""
    value: Any
    key: str
    weight: int                     # distinct units over every variant
    calls: int
    last_seen: str
    sources: tuple = ()
    variants: tuple = ()            # other surface forms of the same thing
    entities: tuple = ()
    in_output: bool = False
    units: frozenset = frozenset()  # not written out

    @property
    def words(self) -> int:
        """The value's word count by the default conventions (``word_count`` takes the run's)."""
        return self.word_count(ENGLISH_CONVENTIONS)

    def word_count(self, conventions: Conventions = ENGLISH_CONVENTIONS) -> int:
        """The value's word count (``Conventions.words``, the package's one tokeniser)."""
        return len(conventions.words(str(self.value)))


@dataclasses.dataclass
class DedupReport:
    raw_distinct: int = 0
    after_key: int = 0
    after_entity: int = 0
    after_near: int = 0
    after_cap: int = 0
    merged: Counter = dataclasses.field(default_factory=Counter)   # rule -> merges
    dropped: Counter = dataclasses.field(default_factory=Counter)  # reason -> values
    #: near-duplicate matches NOT merged, by rule and why (for review of the thresholds)
    kept_apart: Counter = dataclasses.field(default_factory=Counter)

    def to_dict(self) -> dict:
        return {"raw_distinct": self.raw_distinct, "after_key": self.after_key,
                "after_entity": self.after_entity, "after_near": self.after_near, "after_cap": self.after_cap,
                "merged": dict(sorted(self.merged.items())), "dropped": dict(sorted(self.dropped.items())),
                "kept_apart": dict(sorted(self.kept_apart.items()))}


def case_rule(field: Any) -> bool:
    """Whether case may be folded for the values of *field* (a ``fields.FieldSpec``), from its declarations
    only: True for a choice (the framework matches a ``Literal`` member in another case to its declared
    spelling) and for a text whose declared ``pattern`` is compiled case-insensitively (``(?i)``); False
    otherwise, including a text with no declaration either way (case may tell two ids apart). A field whose
    declared examples differ only in case is case-sensitive whatever else it declares."""
    examples = [e for e in getattr(field, "examples", ()) or () if isinstance(e, str)]
    folded = {}
    for e in examples:
        other = folded.setdefault(unicodedata.normalize("NFKC", e).casefold(), e)
        if other != e:
            return False
    if getattr(field, "kind", None) == "choice":
        return True
    pattern = getattr(field, "pattern", None)
    if pattern:
        return bool(re.compile(pattern).flags & re.IGNORECASE)     # an invalid pattern raises: never read as a rule
    return False


def canonical_key(value: Any, fold_case: bool = False) -> Optional[str]:
    """The key one value is known by, or None for no value (a bool, None, an empty text).
    Texts: ``s:`` + NFKC, whitespace collapsed, case-folded only with *fold_case* (``case_rule``). Numbers:
    ``n:`` + repr."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return f"n:{value!r}"
    text = unicodedata.normalize("NFKC", str(value))
    text = " ".join((text.casefold() if fold_case else text).split())
    return f"s:{text}" if text else None


def match_key(value: Any) -> Optional[str]:
    """The case-folded canonical key: for EVIDENCE (is this parameter value found in that Output value),
    never for deciding that two values are one."""
    return canonical_key(value, fold_case=True)


def _text(key: str) -> str:
    return key[2:]


def tokens(key: str) -> list[str]:
    """The Unicode word-character runs of a text key (``canonical_key``); [] for a number key."""
    return _TOKEN.findall(_text(key)) if key.startswith("s:") else []


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance."""
    if len(a) < len(b):
        a, b = b, a
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def contained(short: str, long: str, rules: DedupRules) -> bool:
    """Whether the tokens of key *short* are a contiguous run of key *long*'s, with enough tokens
    and enough of *long* covered (a truncated or shortened form). False when the rule is off."""
    if not rules.contained_on:
        return False
    a, b = tokens(short), tokens(long)
    if len(a) < rules.contained_min_tokens or len(a) >= len(b) or len(a) / len(b) < rules.contained_min_cover:
        return False
    return any(b[i:i + len(a)] == a for i in range(len(b) - len(a) + 1))


def typo(a: str, b: str, rules: DedupRules) -> bool:
    """Whether keys *a* and *b* differ by a typo in one long, digit-free token. False when the rule is off."""
    if not rules.typo_on:
        return False
    ta, tb = tokens(a), tokens(b)
    if a == b or min(len(_text(a)), len(_text(b))) < rules.typo_min_chars or len(ta) != len(tb):
        return False
    diff = [(x, y) for x, y in zip(ta, tb) if x != y]
    if len(diff) != 1:
        return False
    x, y = diff[0]
    if max(len(x), len(y)) < rules.typo_min_token_chars or any(ch.isdigit() for ch in x + y):
        return False
    long_token = rules.typo_long_token_chars is not None and max(len(x), len(y)) >= rules.typo_long_token_chars
    allowed = rules.typo_max_token_edits + (rules.typo_long_token_extra_edits if long_token else 0)
    if edit_distance(x, y) > allowed:
        return False
    return edit_distance(_text(a), _text(b)) / max(len(_text(a)), len(_text(b))) <= rules.typo_max_ratio


@dataclasses.dataclass
class _Group:
    keys: list
    spellings: Counter            # spelling -> units seen
    calls_by: Counter             # spelling -> calls
    output_spellings: set
    units: set
    calls: int
    last_seen: str
    sources: set
    entities: set
    in_output: bool

    def merge(self, other: "_Group") -> None:
        self.keys += other.keys
        self.spellings.update(other.spellings)
        self.calls_by.update(other.calls_by)
        self.output_spellings |= other.output_spellings
        self.units |= other.units
        self.calls += other.calls
        self.last_seen = max(self.last_seen, other.last_seen)
        self.sources |= other.sources
        self.entities |= other.entities
        self.in_output = self.in_output or other.in_output


def _spelling_order(group: _Group):
    """Most units, then most calls, then an Output's spelling, then code point order."""
    return sorted(group.spellings, key=lambda s: (-group.spellings[s], -group.calls_by[s],
                                                  s not in group.output_spellings, _plain_key(s)))


def _plain_key(value: Any) -> str:
    return f"{type(value).__name__}:{value!r}"


def _head_rank(key: str, by_key: dict) -> tuple:
    g = by_key[key]
    return (not g.in_output, -len(tokens(key)), -len(_text(key)), -len(g.units), key)


def deduplicate(observations: Iterable[Observation], rules: DedupRules = DedupRules(),
                conventions: Conventions = ENGLISH_CONVENTIONS) -> tuple[list[Value], DedupReport]:
    """The distinct values of one slot, best supported first, capped for variety (module note; word counts by
    *conventions*)."""
    rules.check()
    report = DedupReport()
    raw: set = set()
    by_key: dict[str, _Group] = {}
    for ob in observations:
        key = canonical_key(ob.value, rules.fold_case)
        if key is None:
            report.dropped["not a value"] += 1
            continue
        spelling = ob.value.strip() if isinstance(ob.value, str) else ob.value
        raw.add(_plain_key(spelling))
        g = by_key.get(key)
        fresh = _Group([key], Counter(), Counter(), set(), set(), 0, "", set(), set(), False)
        g = by_key.setdefault(key, fresh)
        g.spellings[spelling] += len(ob.units) or 1
        g.calls_by[spelling] += ob.calls
        if ob.in_output:
            g.output_spellings.add(spelling)
        g.units |= set(ob.units)
        g.calls += ob.calls
        g.last_seen = max(g.last_seen, ob.last_seen or "")
        g.sources |= set(ob.sources)
        g.entities |= set(ob.entities)
        g.in_output = g.in_output or ob.in_output
    report.raw_distinct = len(raw)
    report.after_key = len(by_key)
    report.merged[SPELLING] = sum(len(g.spellings) - 1 for g in by_key.values())

    # 2. one entity, one value: union keys that share a record identifier, or that ARE one
    parent = {k: k for k in by_key}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    owner: dict[str, str] = {}
    for key in sorted(by_key):
        for ent in sorted(by_key[key].entities):
            if ent in owner:
                a, b = find(owner[ent]), find(key)
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                owner[ent] = key
    by_id_text = {}
    for ent, key in owner.items():
        if ent.startswith("uid:"):
            id_key = canonical_key(ent[len("uid:"):], rules.fold_case)
            if id_key is not None:
                by_id_text.setdefault(id_key, key)
    for key in sorted(by_key):     # a value written as the identifier itself (name-vs-id)
        ent_key = by_id_text.get(key) if key.startswith("s:") else None
        if ent_key is not None and find(ent_key) != find(key):
            a, b = find(ent_key), find(key)
            parent[max(a, b)] = min(a, b)
    groups: dict[str, _Group] = {}
    for key in sorted(by_key):
        root = find(key)
        if root in groups:
            groups[root].merge(dataclasses.replace(by_key[key], keys=list(by_key[key].keys)))
            report.merged[ENTITY] += 1
        else:
            groups[root] = dataclasses.replace(by_key[key], keys=list(by_key[key].keys),
                                               spellings=Counter(by_key[key].spellings),
                                               calls_by=Counter(by_key[key].calls_by),
                                               output_spellings=set(by_key[key].output_spellings),
                                               units=set(by_key[key].units), sources=set(by_key[key].sources),
                                               entities=set(by_key[key].entities))
    report.after_entity = len(groups)

    # 3. near-duplicates: compare each group with the heads accepted so far (no chaining)
    def head_key(g: _Group) -> str:
        return min(g.keys, key=lambda k: _head_rank(k, by_key))

    order = sorted(groups.values(), key=lambda g: (not g.in_output, -len(g.units), -g.calls, head_key(g)))
    heads: list[_Group] = []
    for g in order:
        gk = head_key(g)
        target, rule = None, None
        for h in heads:
            hk = head_key(h)
            match = CONTAINED if contained(gk, hk, rules) or contained(hk, gk, rules) else (
                TYPO if typo(gk, hk, rules) else None)
            if match is None:
                continue
            if g.entities and h.entities and not (g.entities & h.entities):
                report.kept_apart[f"{match}: different records"] += 1    # the system says so
                continue
            if g.in_output and h.in_output:
                report.kept_apart[f"{match}: both forms the system's"] += 1   # two records it returns
                continue
            target, rule = h, match
            break
        if target is None:
            heads.append(g)
        else:
            target.merge(g)
            report.merged[rule] += 1
    report.after_near = len(heads)

    values = []
    for g in heads:
        key = head_key(g)
        member = by_key[key]
        stored = _spelling_order(member)[0]
        variants = [s for k in sorted(g.keys) for s in _spelling_order(by_key[k]) if _plain_key(s) != _plain_key(stored)]
        values.append(Value(stored, key, len(g.units), g.calls, g.last_seen, tuple(sorted(g.sources)),
                            tuple(dict.fromkeys(variants)), tuple(sorted(g.entities)), g.in_output,
                            frozenset(g.units)))
    values = rank(values)
    kept = select_varied(values, rules, conventions)
    report.dropped["over cap"] += len(values) - len(kept)
    report.after_cap = len(kept)
    return kept, report


def rank(values: Sequence[Value]) -> list[Value]:
    """Most units first, then most calls, then the key: deterministic."""
    return sorted(values, key=lambda v: (-v.weight, -v.calls, v.key))


def bucket_of(words: int, bounds: Sequence[int]) -> int:
    for i, bound in enumerate(bounds):
        if words <= bound:
            return i
    return len(bounds)


def select_varied(values: Sequence[Value], rules: DedupRules = DedupRules(),
                  conventions: Conventions = ENGLISH_CONVENTIONS) -> list[Value]:
    """At most ``rules.cap`` of *values* (ranked by ``rank``): the first ``ceil(cap * top_share)`` by
    support, then round-robin over the word-count buckets (shortest bucket first), each bucket giving
    its best supported value not yet taken, until the cap; returned in rank order. Deterministic."""
    rules.check()
    ranked = rank(values)
    if rules.cap is None or len(ranked) <= rules.cap:
        return ranked
    top = min(rules.cap, math.ceil(rules.cap * rules.top_share))
    taken = set(range(top))
    queues: dict[int, list[int]] = {}
    for i in range(top, len(ranked)):
        queues.setdefault(bucket_of(ranked[i].word_count(conventions), rules.buckets), []).append(i)
    while len(taken) < rules.cap and any(queues.values()):
        for bucket in sorted(queues):
            if queues[bucket] and len(taken) < rules.cap:
                taken.add(queues[bucket].pop(0))
    return [ranked[i] for i in sorted(taken)]
