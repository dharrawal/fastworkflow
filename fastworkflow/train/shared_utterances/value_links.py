"""Which recorded values are values of the same thing as an argument: links derived from use
(bd fix-0iuo.14, made generic in fix-0iuo.23).

A planning command is rarely called with many different values, but its arguments are passed on to
the execution commands its steps call, and those commands and their outputs are called and listed
with many more. A **link** says "the values of SOURCE are values of TARGET", where TARGET is a slot
argument ``Command.argument`` and SOURCE is an execution command's parameter
(``argument:Context/command.parameter``) or an Output field (``output:Context/command.field``).

**Applied or proposed.** A link enters a pool (``LinkSet.links``) only with evidence from the
FRAMEWORK'S OWN DEFINITIONS, or when the workflow's confirmations file confirms its id. The recordings
alone never apply a link: it is only proposed (``LinkSet.proposed``), with its evidence counts, for a
person to confirm or reject (``harvest.Confirmations``). The framework evidence used:

* **declared** (``declared``): an argument's ``from_command_output`` declaration names the Output field
  that supplies it. Always applied.
* **pass-through** (``pass_through``): in a recorded run of a planning command the argument's value
  reappeared as a parameter value of an execution command one of its steps called, AND the framework
  says the planning command calls that command (*callees*: the qualified names its steps call,
  ``planning_commands.FieldSourceResolution.callees`` in the current framework). Applied only when the
  caller gave ``LinkRules`` apply thresholds and it reaches them (the neutral default gives none: it is
  proposed). Without *callees* (or with a command the planning command does not call) it is proposed.
* every **output** link (``output_same_call``: a parameter's value appears in an Output field of the
  same call; ``output_earlier``: in an Output of an earlier command of the turn) and every **contained**
  link (``contained``: a typed fragment found inside an Output value) is recorded evidence only: it is
  always proposed, never applied, until confirmed.

An output link of a parameter that is itself a source of a planning argument is a source of that
argument too (``via`` names the parameter). Two pass-through sources of different commands that received
the value in exactly the same runs (a lookup that tries both ways) are **ambiguous**. When the caller can
check values against the argument's own field (``accepts``), the pair is settled by it: both are kept,
marked ``union`` (the argument can be either kind of thing), when the field accepts the values of both;
the one it accepts when only one; none when neither (``LinkRules.union`` off: neither is kept unless the
caller confirms one).

**Same kind of record** (output links of a parameter, same call): a search can list records of more than
one kind in parallel id/label fields. The recordings say which kind the parameter's value resolved to: the
id field of that call whose values a LATER step of the turn used (``resolved``). Which Output fields hold
record ids, and which label sits beside which id, comes from the workflow's declarations
(``harvest.Declarations``: the ``from_command_output`` sources and the ``ui.table`` groups of the Output
models), never from field names.

**Conditional links.** An argument whose meaning depends on a choice argument is explained by different
parameters depending on the choice. When, for a source, the runs split by a choice argument's value, the
argument is linked PER VALUE of that choice: the link carries ``condition = (choice, values)`` and its
values go to the pool's conditional lists, never into the plain list.

**Link ids** are structured (``link_id``: a JSON array ``[target, [choice, [values...]] | null, source]``),
so a choice value holding ``,`` ``=`` ``|`` ``/`` quotes or a newline round-trips through an id, a
confirmations file and a report key (``slot_key``). No model call, no store access.
"""
from __future__ import annotations

import dataclasses
import json
from collections import defaultdict
from typing import Any, Callable, Collection, Iterable, Mapping, Optional, Sequence

LINKS_VERSION = 2
PASS_THROUGH, OUTPUT_SAME_CALL, OUTPUT_EARLIER, DECLARED, CONFIRMED, CONTAINED = (
    "pass_through", "output_same_call", "output_earlier", "declared", "confirmed", "contained")
#: ``Link.mark`` of the links an ambiguous pair keeps when the argument's field accepts both sources.
UNION = "union"
#: ``kind`` of a below-rules entry for a pass-through pair the recordings cannot tell apart (its ``detail`` says why).
AMBIGUOUS = "ambiguous"


@dataclasses.dataclass(frozen=True)
class LinkRules:
    """The caller's policy for derived links. A run is one recorded run of a planning command; a task is the
    caller's task id of the run (``harvest``'s *task_ids*; else the turn). Every threshold is None by default, the NEUTRAL rules:

    * no derived link is APPLIED: a pass-through candidate with framework evidence is PROPOSED (with its
      counts) for a person to confirm, until the caller gives all four apply thresholds (``min_runs``,
      ``min_tasks``, ``min_values``, ``min_share``; ``applies``) and the candidate reaches them;
    * every candidate with any evidence is proposed (no proposal threshold): a proposal is never used until
      confirmed, so a loose proposal rule costs a reviewer's time, not a wrong pool;
    * a choice value takes part in a split from one run (``min_condition_runs``); a source "holds" a choice
      value when every run of it passed the value (share 1, or ``min_share`` when given) and "does not hold" it
      when none did (share 0, or ``split_max_leak`` / ``1 - min_share`` when given);
    * every fragment counts as containment evidence (``contained_min_tokens`` / ``contained_min_chars``);
    * an ambiguous pair is settled by the argument's own field when it accepts every recorded value of a source
      (``union_min_accept``, default ``min_share`` when given, else 1);
    * every id field a later step used counts as "used" (``kind_min_share`` 0).

    A threshold given is the caller's policy and belongs in its manifest (``harvest_report.json["rules"]``)."""
    min_runs: Optional[int] = None
    min_tasks: Optional[int] = None
    min_values: Optional[int] = None
    min_share: Optional[float] = None
    #: An output link of a parameter (a PROPOSAL only): distinct parameter values seen in the field, and their share.
    output_min_values: Optional[int] = None
    output_min_share: Optional[float] = None
    min_condition_runs: Optional[int] = None
    split_max_leak: Optional[float] = None
    #: Containment (PROPOSALS only): a parameter value counts as a fragment from this many tokens or characters.
    contained_min_tokens: Optional[int] = None
    contained_min_chars: Optional[int] = None
    contained_min_values: Optional[int] = None
    contained_min_share: Optional[float] = None
    #: An ambiguous pair is settled by the argument's own field (``accepts``); off: neither is kept.
    union: bool = True
    union_min_accept: Optional[float] = None
    #: Same kind of record: check same-call output links against the id fields later steps used.
    kind_filter: bool = True
    kind_min_share: Optional[float] = None

    @property
    def applies(self) -> bool:
        """Whether the caller gave the thresholds under which a derived pass-through link is applied."""
        return None not in (self.min_runs, self.min_tasks, self.min_values, self.min_share)

    @property
    def holds(self) -> float:
        return 1.0 if self.min_share is None else self.min_share

    @property
    def leak(self) -> float:
        if self.split_max_leak is not None:
            return self.split_max_leak
        return 0.0 if self.min_share is None else 1 - self.min_share

    @property
    def accept_share(self) -> float:
        if self.union_min_accept is not None:
            return self.union_min_accept
        return 1.0 if self.min_share is None else self.min_share

    @property
    def condition_runs(self) -> int:
        return 1 if self.min_condition_runs is None else self.min_condition_runs


def link_id(target: str, source: str, condition: Optional[tuple] = None) -> str:
    """The id of a link: a JSON array ``[target, [choice, [values...]] | null, source]`` (compact, not
    ASCII-escaped). Any character in a choice value round-trips (``parse_link_id``)."""
    cond = [condition[0], [str(v) for v in condition[1]]] if condition else None
    return json.dumps([target, cond, source], ensure_ascii=False, separators=(",", ":"))


def parse_link_id(text: str) -> tuple[str, Optional[tuple], str]:
    """``(target, condition or None, source)`` of a ``link_id``; ``ValueError`` naming what is wrong."""
    try:
        raw = json.loads(text)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"not a link id (a JSON array [target, condition, source]): {exc}") from exc
    if not (isinstance(raw, list) and len(raw) == 3 and isinstance(raw[0], str) and isinstance(raw[2], str)):
        raise ValueError("not a link id: expected a JSON array [target, condition or null, source]")
    cond = raw[1]
    if cond is None:
        return raw[0], None, raw[2]
    if not (isinstance(cond, list) and len(cond) == 2 and isinstance(cond[0], str) and isinstance(cond[1], list)):
        raise ValueError("not a link id: the condition is [choice argument, [values...]] or null")
    return raw[0], (cond[0], tuple(str(v) for v in cond[1])), raw[2]


def slot_key(target: str, on: Optional[str] = None, value: Any = None) -> str:
    """The report key of a slot list: the target ``"Cmd.arg"`` for its plain list, a JSON array
    ``[target, choice, value]`` for the list of one choice value (round-trips any value)."""
    if on is None:
        return target
    return json.dumps([target, on, str(value)], ensure_ascii=False, separators=(",", ":"))


@dataclasses.dataclass
class Link:
    target: str                              # "Command.argument"
    source: str                              # "argument:Cmd.param" or "output:Cmd.field"
    rule: str
    condition: Optional[tuple] = None        # (choice argument, (values, ...))
    via: Optional[str] = None                # the parameter an output link came through
    evidence: dict = dataclasses.field(default_factory=dict)
    status: str = "derived"                  # derived | confirmed | declared | proposed
    mark: Optional[str] = None               # UNION: kept from an ambiguous pair the field accepts both of

    @property
    def id(self) -> str:
        return link_id(self.target, self.source, self.condition)

    def to_dict(self) -> dict:
        return {"id": self.id, "target": self.target, "source": self.source, "rule": self.rule,
                "condition": {"on": self.condition[0], "values": list(self.condition[1])} if self.condition else None,
                "via": self.via, "evidence": self.evidence, "status": self.status, "mark": self.mark}


@dataclasses.dataclass
class LinkSet:
    links: list = dataclasses.field(default_factory=list)
    #: Candidates that did not reach the rules: [{id, rule, evidence, why}].
    below_rules: list = dataclasses.field(default_factory=list)
    rejected: list = dataclasses.field(default_factory=list)   # ids the caller rejected
    #: Planning arguments with no link, and why (counts only).
    unsupported: dict = dataclasses.field(default_factory=dict)
    rules: LinkRules = LinkRules()
    #: Links derived but not applied until the caller confirms their id (``contained``).
    proposed: list = dataclasses.field(default_factory=list)

    def for_target(self, target: str) -> list[Link]:
        return [link for link in self.links if link.target == target]

    def to_json(self) -> str:
        return json.dumps({"version": LINKS_VERSION, "rules": dataclasses.asdict(self.rules),
                           "links": [link.to_dict() for link in sorted(self.links, key=lambda l: l.id)],
                           "below_rules": sorted(self.below_rules, key=lambda r: r["id"]),
                           "rejected": sorted(self.rejected), "unsupported": dict(sorted(self.unsupported.items())),
                           "proposed": [link.to_dict() for link in sorted(self.proposed, key=lambda l: l.id)]},
                          indent=1, sort_keys=True)


def _share(n: int, d: int) -> float:
    return round(n / d, 4) if d else 0.0


def _choice_splits(runs: Sequence[dict], arg: str, sources: Iterable[str], choices: Collection[str],
                   rules: LinkRules) -> dict[str, tuple[str, list]]:
    """Per pass-through source of *arg*, the choice argument it splits by and the choice values it holds:
    ``{source: (choice, [values])}``; a source that splits by no choice is absent. A source splits by a choice when,
    over the choice values with enough runs (``LinkRules.condition_runs``, at least two of them), it holds some values
    (run share at least ``LinkRules.holds``) and not the others (share at most ``LinkRules.leak``). Each source is
    judged on its own, so two sources of one argument may split by two different choices. Of several choices a source
    splits by, the one with more observed values, then the first by name."""
    found: dict[str, tuple[str, list, int]] = {}
    for choice in sorted(choices):
        by_value = defaultdict(list)
        for run in runs:
            if choice in run.get("choices", {}):
                by_value[str(run["choices"][choice])].append(run)
        observed = {c: rs for c, rs in by_value.items() if len(rs) >= rules.condition_runs}
        if len(observed) < 2:
            continue
        for source in sources:
            share = {c: sum([arg, source] in r["passes"] for r in rs) / len(rs) for c, rs in observed.items()}
            held = sorted(c for c, x in share.items() if x >= rules.holds)
            if held and len(held) < len(observed) and all(x <= rules.leak for c, x in share.items() if c not in held):
                if source not in found or len(observed) > found[source][2]:
                    found[source] = (choice, held, len(observed))
    return {source: (choice, held) for source, (choice, held, _n) in found.items()}


def _evidence(runs: Sequence[dict], arg: str, test) -> dict:
    """Counts over the runs that give *arg* a value: those where *test(run)* holds."""
    observed = {r["args"][arg] for r in runs}
    hit = [r for r in runs if test(r)]
    explained = {r["args"][arg] for r in hit}
    return {"runs": len(hit), "tasks": len({r["task"] for r in hit}), "values_explained": len(explained),
            "values_observed": len(observed), "share": _share(len(explained), len(observed)),
            "runs_observed": len(runs)}


def _below(ev: dict, checks: Sequence[tuple[str, str, Any]]) -> Optional[str]:
    """Why *ev* misses the first of *checks* (``(label, evidence key, threshold)``; a None threshold is no check)."""
    for label, key, threshold in checks:
        if threshold is not None and ev[key] < threshold:
            return f"{label} {ev[key]} < {threshold}"
    return None


def _passes(ev: dict, rules: LinkRules) -> Optional[str]:
    """Why *ev* does not reach the caller's apply thresholds, or None (no threshold given: None)."""
    return _below(ev, (("runs", "runs", rules.min_runs), ("tasks", "tasks", rules.min_tasks),
                       ("values", "values_explained", rules.min_values), ("share", "share", rules.min_share)))


def _output_evidence(entry: Mapping[str, Any], total: int) -> dict:
    return {"runs": len(entry["units"]), "tasks": len(entry["tasks"]), "values_explained": len(entry["values"]),
            "values_observed": total, "share": _share(len(entry["values"]), total),
            "rules": sorted(entry["rules"])}


def _output_passes(ev: dict, rules: LinkRules) -> Optional[str]:
    return _below(ev, (("runs", "runs", rules.min_runs), ("tasks", "tasks", rules.min_tasks),
                       ("values", "values_explained", rules.output_min_values),
                       ("share", "share", rules.output_min_share)))


def is_fragment(entry: Mapping[str, Any], rules: LinkRules) -> bool:
    """Whether a contained value (``{"ntok", "nchar"}``) is long enough to count (``LinkRules``; no threshold given:
    every fragment counts)."""
    if rules.contained_min_tokens is None and rules.contained_min_chars is None:
        return entry["ntok"] >= 1
    return (rules.contained_min_tokens is not None and entry["ntok"] >= rules.contained_min_tokens) or (
        rules.contained_min_chars is not None and entry["nchar"] >= rules.contained_min_chars)


def contained_entry(per_value: Mapping[str, Mapping[str, Any]], rules: LinkRules) -> dict:
    """The containment evidence of one (parameter, Output field): ``per_value`` is ``{value key id: {"units",
    "tasks", "hits", "ntok", "nchar"}}``; only values that are fragments by *rules* count."""
    kept = {k: e for k, e in per_value.items() if is_fragment(e, rules)}
    union = lambda name: set().union(*(e[name] for e in kept.values())) if kept else set()   # noqa: E731
    return {"values": set(kept), "units": union("units"), "tasks": union("tasks"), "hits": union("hits"),
            "rules": {CONTAINED}}


def _contained_passes(ev: dict, rules: LinkRules) -> Optional[str]:
    return _below(ev, (("runs", "runs", rules.min_runs), ("tasks", "tasks", rules.min_tasks),
                       ("values", "values_explained", rules.contained_min_values),
                       ("share", "share", rules.contained_min_share)))


def kind_check(param: str, field: str, pairs: Optional[Mapping[str, str]],
               resolved: Optional[Mapping[str, Mapping[str, int]]], rules: LinkRules) -> tuple[Optional[str], dict]:
    """``(why not, evidence)`` of the same-kind rule for a same-call output link of *param* from *field*
    (``"Cmd.field"``): *resolved* ``{"Cmd.param": {"Cmd.uid_field": turns}}`` counts the turns in which a later
    step used a uid that field of the call returned; *pairs* ``{"Cmd.field": "Cmd.uid_field"}`` (a uid field
    maps to itself). Names and counts only."""
    command = field.rsplit(".", 1)[0]
    used = {u: n for u, n in ((resolved or {}).get(param) or {}).items() if u.rsplit(".", 1)[0] == command}
    uid = (pairs or {}).get(field)
    if not used:
        return None, {"verdict": "no evidence", "uid_field": uid}
    top = max(used.values())
    kinds = sorted(u for u, n in used.items() if n >= (rules.kind_min_share or 0.0) * top)
    ev = {"uid_field": uid, "used_uid_fields": kinds, "turns": dict(sorted(used.items()))}
    if uid in kinds:
        return None, {**ev, "verdict": "same kind"}
    if uid is None:
        return (f"another kind: no uid field pairs with {field}; later steps used {', '.join(kinds)}",
                {**ev, "verdict": "no pair"})
    return (f"another kind: {field} pairs with {uid}; later steps used {', '.join(kinds)}",
            {**ev, "verdict": "another kind"})


def derive_links(runs: Sequence[dict], echo: Mapping[str, Mapping[str, Mapping[str, Any]]],
                 param_values: Mapping[str, Collection[str]], *,
                 slot_args: Optional[Mapping[str, Collection[str]]] = None,
                 choice_args: Optional[Mapping[str, Collection[str]]] = None,
                 declared: Optional[Mapping[str, Collection[str]]] = None,
                 execution_targets: Collection[str] = (),
                 callees: Optional[Mapping[str, Collection[str]]] = None,
                 rules: LinkRules = LinkRules(), confirmed: Collection[str] = (),
                 rejected: Collection[str] = (),
                 contained: Optional[Mapping[str, Mapping[str, Mapping[str, Mapping[str, Any]]]]] = None,
                 accepts: Optional[Callable[[str, str], Optional[bool]]] = None,
                 pairs: Optional[Mapping[str, str]] = None,
                 resolved: Optional[Mapping[str, Mapping[str, int]]] = None) -> LinkSet:
    """The links of every planning argument seen in *runs*, and the (proposed) output links of the
    execution parameters in *execution_targets* (``"Cmd.param"``); every declared source is a link of its
    argument. Applied vs proposed: module note.

    *runs*: one dict per recorded planning run: ``cmd``, ``task``, ``args`` (``{argument: canonical
    key hash}``), ``choices`` (``{choice argument: value}``), ``passes`` (``[[argument, "Cmd.param"]]``:
    the argument's value reappeared as that parameter's value in a step), ``earlier``
    (``[[argument, "Cmd.field"]]``: it appeared in an earlier Output of the turn). *echo*:
    ``{"Cmd.param": {"Cmd.field": {"values", "units", "tasks", "rules"}}}`` (sets), the parameter's
    values found in that Output field, same call or earlier. *param_values*: ``{"Cmd.param": distinct
    value keys}``. *slot_args* / *choice_args*: per command, the arguments to link and the choice
    arguments a link may be conditioned on (from the fields; without them every argument seen is a
    target and nothing is conditional). *declared*: ``{"Cmd.arg": ["Cmd.field", ...]}``
    (``from_command_output``). *callees*: ``{planning command: qualified names its steps call}`` from the
    framework (None: unknown, so no pass-through link is applied without confirmation). *confirmed* /
    *rejected*: link ids (``link_id``).

    *contained*: ``{"Cmd.param": {"Cmd.field": {value key id: {"units", "tasks", "hits", "ntok", "nchar"}}}}``,
    the parameter's values found strictly inside values of an Output field of the same call; gives
    PROPOSED ``contained`` links. *accepts(target, source)*: whether the target argument's own field
    accepts the source's recorded values (True / False / None for unknown); settles an ambiguous pair
    (module note). *pairs* / *resolved*: the same-kind rule (``kind_check``).
    """
    result = LinkSet(rules=rules, rejected=sorted(set(rejected)))
    rejected = set(rejected)
    confirmed = set(confirmed)
    for link_text in (*confirmed, *rejected):
        parse_link_id(link_text)                       # a malformed id is an error, not a silent miss
    by_cmd = defaultdict(list)
    for run in runs:
        by_cmd[run["cmd"]].append(run)

    def settle(link: Link, why: Optional[str], needs: Optional[str], ambiguous: Optional[str] = None) -> int:
        """Applied (1), proposed or below the rules (0). *why*: the rule it misses; *needs*: why it has no
        framework evidence (None: it has); *ambiguous*: what makes it an ambiguous pair (its below-rules entry then
        carries ``kind`` ``AMBIGUOUS`` and this ``detail``: no reader keys on the text of *why*)."""
        if link.id in rejected:
            return 0
        if link.id in confirmed:
            link.status = "confirmed"
            result.links.append(link)
            return 1
        if why is not None:
            result.below_rules.append({"id": link.id, "rule": link.rule, "evidence": link.evidence, "why": why,
                                       **({"kind": AMBIGUOUS, "detail": ambiguous} if ambiguous is not None else {})})
            return 0
        if needs is not None:
            link.status = "proposed"
            link.evidence["needs_confirmation"] = needs
            result.proposed.append(link)
            return 0
        result.links.append(link)
        return 1

    def same_kind(param: str, field: str, ev: dict) -> Optional[str]:
        if not rules.kind_filter:
            return None
        why, kind = kind_check(param, field, pairs, resolved, rules)
        ev["kind"] = kind
        return why

    recorded_only = "recorded evidence only: an Output field is a source by declaration or confirmation"

    def output_links(target: str, param: str, condition) -> None:
        total = len(param_values.get(param, ()))
        via = None if param == target else f"argument:{param}"
        for field, entry in sorted((echo.get(param) or {}).items()):
            ev = _output_evidence(entry, total)
            rule = OUTPUT_SAME_CALL if "same_call" in entry["rules"] else OUTPUT_EARLIER
            why = _output_passes(ev, rules)
            if rule == OUTPUT_SAME_CALL:
                why = why or same_kind(param, field, ev)
            settle(Link(target, f"output:{field}", rule, condition, via=via, evidence=ev), why, recorded_only)
        for field, per_value in sorted(((contained or {}).get(param) or {}).items()):
            entry = contained_entry(per_value, rules)
            if not entry["values"]:
                continue
            ev = _output_evidence(entry, total)
            why = _contained_passes(ev, rules)
            why = why or same_kind(param, field, ev)
            settle(Link(target, f"output:{field}", CONTAINED, condition, via=via, evidence=ev), why, recorded_only)

    for cmd in sorted(by_cmd):
        cmd_runs = by_cmd[cmd]
        args = sorted({a for r in cmd_runs for a in r["args"]})
        wanted = set(slot_args[cmd]) if slot_args is not None and cmd in slot_args else None
        calls = None if callees is None else set(callees.get(cmd, ()))
        for arg in args:
            if wanted is not None and arg not in wanted:
                continue
            target = f"{cmd}.{arg}"
            runs_a = [r for r in cmd_runs if arg in r["args"]]
            sources = sorted({s for r in runs_a for a, s in r["passes"] if a == arg})
            splits = _choice_splits(runs_a, arg, sources, (choice_args or {}).get(cmd, ()), rules)
            made = 0
            candidates = []
            for source in sources:
                if source in splits:
                    choice, held = splits[source]
                    condition = (choice, tuple(held))
                    scope = [r for r in runs_a if str(r.get("choices", {}).get(choice)) in held]
                else:
                    condition, scope = None, runs_a
                ev = _evidence(scope, arg, lambda r, s=source: [arg, s] in r["passes"])
                hit = frozenset(r["unit"] for r in scope if [arg, source] in r["passes"])
                candidates.append((Link(target, f"argument:{source}", PASS_THROUGH, condition, evidence=ev), hit))
            for link, hit in candidates:
                why = _passes(link.evidence, rules)
                ambiguous = None
                twins = sorted(other.source for other, other_hit in candidates if other is not link
                               and other.condition == link.condition and other_hit == hit
                               and other.source.rsplit(".", 1)[0] != link.source.rsplit(".", 1)[0])
                if why is None and twins:
                    # the value went to two commands' parameters in exactly the same runs (a lookup
                    # tried both ways): the recordings cannot say which is the same kind of thing, but
                    # the argument's own field can say which kinds of thing it takes
                    ambiguous = "the same runs pass it to " + ", ".join(twins)
                    why = f"{AMBIGUOUS}: {ambiguous}"
                    if accepts is not None and rules.union:
                        verdict = {s: accepts(target, s) for s in [link.source, *twins]}
                        taken = sorted(s for s, ok in verdict.items() if ok is True)
                        link.evidence["ambiguous_with"] = twins
                        link.evidence["field_accepts"] = taken
                        if link.source in taken:
                            why = ambiguous = None
                            if len(taken) >= 2:
                                link.mark = UNION
                        elif None not in verdict.values():
                            ambiguous = ("the argument's field accepts "
                                         + ("neither source" if not taken else "only " + ", ".join(taken)))
                            why = f"{AMBIGUOUS}: {ambiguous}"
                source_command = link.source.split(":", 1)[1].rsplit(".", 1)[0]
                if calls is None:
                    needs = "no framework evidence: the planning command's calls are not known (callees)"
                elif source_command not in calls:
                    needs = f"no framework evidence: {cmd} declares no call of {source_command}"
                elif not rules.applies:
                    needs = "no apply thresholds given (LinkRules.min_runs, min_tasks, min_values, min_share)"
                else:
                    needs = None
                applied = settle(link, why, needs, ambiguous)
                made += applied
                if applied or link.status == "proposed":
                    output_links(target, link.source.split(":", 1)[1], link.condition)
            for field in sorted({o for r in runs_a for a, o in r.get("earlier", ()) if a == arg}):
                ev = _evidence(runs_a, arg, lambda r, f=field: [arg, f] in r.get("earlier", ()))
                made += settle(Link(target, f"output:{field}", OUTPUT_EARLIER, None, evidence=ev), _passes(ev, rules),
                               recorded_only)
            made += len((declared or {}).get(target, ()))
            if not made:
                observed = len({r["args"][arg] for r in runs_a})
                waiting = sum(1 for l in result.proposed if l.target == target)
                result.unsupported[target] = (
                    (f"{waiting} proposed link(s) await confirmation; " if waiting else "")
                    + (f"no source reached the rules ({len(sources)} pass-through candidates, {observed} distinct "
                       f"values in {len(runs_a)} runs)" if sources else
                       f"no pass-through evidence ({observed} distinct values in {len(runs_a)} runs)"))
    for param in sorted(execution_targets):
        output_links(param, param, None)
    for target in sorted(declared or {}):      # a declared source is a link of any argument, always
        for field in sorted(declared[target]):
            result.links.append(Link(target, f"output:{field}", DECLARED, None, status="declared"))
    for text in sorted(confirmed - {l.id for l in result.links} - rejected):   # confirmed, never derived
        target, condition, source = parse_link_id(text)
        result.links.append(Link(target, source, CONFIRMED, condition, status="confirmed"))
    # one link per id: a declared or confirmed link the evidence also derived is kept once
    seen, unique = set(), []
    for link in result.links:
        if link.id not in seen:
            seen.add(link.id)
            unique.append(link)
    result.links = unique
    applied = {l.id for l in result.links}
    seen, unique = set(), []
    for link in result.proposed:
        if link.id not in seen and link.id not in applied:
            seen.add(link.id)
            unique.append(link)
    result.proposed = unique
    return result


# --- a reviewable rendering (counts only: it is shown in previews that are committed) -------

_STATUS_ORDER = {"applied": 0, "proposed": 1, "ambiguous": 2, "rejected": 3}
_KIND_OF_RULE = {DECLARED: "declared", PASS_THROUGH: "pass-through", OUTPUT_SAME_CALL: "output",
                 OUTPUT_EARLIER: "output", CONTAINED: "contained"}


def link_kind(rule: Optional[str], source: str, mark: Optional[str] = None) -> str:
    """declared / pass-through / output / contained / union."""
    if mark == UNION:
        return "union"
    return _KIND_OF_RULE.get(rule) or ("pass-through" if source.startswith("argument:") else "output")


def _source_text(source: str) -> str:
    kind, ref = source.split(":", 1)
    if kind == "argument":
        return f"`{ref}`"
    command, field = ref.rsplit(".", 1)
    return f"`{command}` Output `{field}`"


def contributions(links: "LinkSet", slots: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    """``{link id: values}``: how many of the slot's kept values (after dedup and cap) carry the link's
    source, from a harvest report's ``slots`` (keys ``slot_key``: ``{"Cmd.arg" or [target, choice, value]: {"sources": {...}}}``);
    a conditional link sums its choice values' lists."""
    found = {}
    for link in links.links:
        if link.condition:
            on, values = link.condition
            found[link.id] = sum((slots.get(slot_key(link.target, on, v)) or {}).get("sources", {}).get(link.source, 0)
                                 for v in values)
        else:
            found[link.id] = (slots.get(link.target) or {}).get("sources", {}).get(link.source, 0)
    return found


def _cell(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def render_markdown(links: "LinkSet", *, slots: Optional[Mapping[str, Mapping[str, Any]]] = None,
                    commands: Optional[Iterable[str]] = None) -> str:
    """A markdown section per command (*commands*, else every command a link, a proposal, an ambiguous
    or rejected candidate or an unsupported argument names): each argument's links with kind, condition,
    source, evidence counts (runs, tasks, distinct values explained of observed, share), status
    (applied / proposed / ambiguous / rejected) and, given a harvest report's *slots*, the values it
    contributed after dedup and cap; then the arguments with no applied link and why. NO VALUE is
    written (only names, choice values of a condition and counts). Deterministic."""
    rows: list[dict] = []
    given = contributions(links, slots) if slots is not None else {}
    for status, items in (("applied", links.links), ("proposed", links.proposed)):
        for link in items:
            rows.append({"id": link.id, "target": link.target, "condition": link.condition, "source": link.source,
                         "kind": link_kind(link.rule, link.source, link.mark), "status": status,
                         "evidence": link.evidence, "via": link.via,
                         "confirmed": link.status == "confirmed", "values": given.get(link.id)})
    for below in links.below_rules:
        if below.get("kind") == AMBIGUOUS:
            target, condition, source = parse_link_id(below["id"])
            rows.append({"id": below["id"], "target": target, "condition": condition, "source": source,
                         "kind": link_kind(below.get("rule"), source), "status": "ambiguous",
                         "evidence": below.get("evidence") or {}, "via": None, "confirmed": False, "values": None,
                         "why": below["why"], "detail": below["detail"]})
    for link_id in links.rejected:
        target, condition, source = parse_link_id(link_id)
        rows.append({"id": link_id, "target": target, "condition": condition, "source": source,
                     "kind": link_kind(None, source), "status": "rejected", "evidence": {}, "via": None,
                     "confirmed": False, "values": None})
    by_command: dict[str, list] = defaultdict(list)
    for row in rows:
        by_command[row["target"].rsplit(".", 1)[0]].append(row)
    unsupported: dict[str, dict] = defaultdict(dict)
    for target, why in links.unsupported.items():
        command, arg = target.rsplit(".", 1)
        unsupported[command][arg] = why
    names = sorted(set(commands)) if commands is not None else sorted(set(by_command) | set(unsupported))
    out = []
    for command in names:
        out.append(f"## `{command}`")
        out.append("")
        mine = sorted(by_command.get(command, ()), key=lambda r: (
            r["target"], _STATUS_ORDER[r["status"]], r["kind"], r["condition"] or (), r["source"]))
        if mine:
            out.append("| argument | kind | condition | source | runs | tasks | values | share | status | values kept | id |")
            out.append("|---|---|---|---|---|---|---|---|---|---|---|")
            for r in mine:
                ev = r["evidence"]
                cond = f"{r['condition'][0]} = {', '.join(r['condition'][1])}" if r["condition"] else ""
                source = _source_text(r["source"]) + (f" (via {_source_text(r['via'])})" if r["via"] else "")
                values = (f"{ev['values_explained']} of {ev['values_observed']}"
                          if "values_explained" in ev else "")
                status = r["status"] + (" (confirmed)" if r["confirmed"] else "")
                if r["status"] == "ambiguous":
                    status += ": " + r["detail"]
                out.append("| " + " | ".join(_cell(x) for x in (
                    f"`{r['target'].rsplit('.', 1)[1]}`", r["kind"], cond, source, ev.get("runs", ""), ev.get("tasks", ""),
                    values, ev.get("share", ""), status, "" if r["values"] is None else r["values"],
                    f"`{r['id']}`")) + " |")
            out.append("")
        lonely = unsupported.get(command, {})
        if lonely:
            out.append("No applied link:")
            out.append("")
            for arg in sorted(lonely):
                out.append(f"- `{arg}`: {lonely[arg]}")
            out.append("")
        if not mine and not lonely:
            out.append("No link and no argument without one.")
            out.append("")
    return "\n".join(out).rstrip() + "\n"
