"""Command-level check of phrasings: is a generated request read as the command it was written for? (bd fix-0iuo.22,
made generic in fix-0iuo.23)

The blind check (``blind_check``) asks a reader which argument values a request gives, never which command it is for. For
the intent model a row is (text, command), so a request that fits a neighbouring command better is a mislabelled intent
row. Here a reader model is shown requests and a list of candidate commands, as the framework's remote intent matcher
is (``intent_detector.MatcherEngine``: each command's name and docstring, and some of its example requests; the matcher
reads the docstring whole), plus each command's argument names, and answers for each request with the LIST of the
command names that fit it: one name, several, or none (an empty list). The reader is never told which command a request
was written for.

- One read per PHRASING (``CommandItem``: a phrasing filled once, from a pool without harvested values), never per fill.
- Candidates: the commands reachable where the row's command lives, from the framework's own routing definition
  (``routing_candidates``: the commands of each context that offers it, the global scope's included); a caller may pass
  its own ``candidates``; with none, every command given (and ``stats["candidates"]`` says so). *cap* (a caller option,
  default None: every candidate is shown): over *cap* candidates, the list keeps the row's own command and its nearest
  neighbours by a lexical similarity weighted by the commands' own vocabulary (``neighbours``, ``word_weights``).
- Names: an answer is read by the framework's naming rule (``names_command``: a qualified answer must match the whole
  name, a leaf answer the leaf); a leaf that names two candidates is not a reading.
- Batching: only requests with no cached result are asked (round 11J); those shown the same candidate set share a call,
  ``batch_size`` per call (default 1: each request read alone, as the matcher reads one), in an order seeded by their
  cache keys; the candidates are listed in a seeded order per batch, so a position never gives the label away.
- Cache: one result per request under ``item_key`` (the model id and a digest of the whole prompt the request would be
  read with, alone, against its candidate set in name order): a reading, or ``unanswered`` after an unreadable answer
  was asked again up to *max_attempts* times (``stats["parse_failures"]``).
- Verdicts: ``agree``, ``other`` (``answer``), ``several`` (``alternatives``), ``none``, ``unanswered``, ``refused`` (the
  request's own prompt was refused by the caller: see ``check``'s *refusals*; flagged like ``unanswered``); a verdict for a
  command with no docstring carries ``undescribed`` (the reader saw only its name) and is reported, not dropped
  (``Policy.undescribed``).
- Policy as data (``Policy``, ``actions``): per verdict an action for each view (``keep``, ``flag``, ``drop``).
- ``report``: counts per command and group, shares, and the confusion pairs; never a text.

No model call is made here: the caller supplies ``complete(prompt) -> text`` and the model id used in cache keys.
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import math
import random
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Collection, Iterable, Mapping, Optional, Sequence

from .conventions import ENGLISH as ENGLISH_CONVENTIONS, Conventions
from .dataset import DROP, FLAG, KEEP, phrasing_key
from .instructions import ENGLISH, Instructions, fill as _fill

PROMPT_VERSION = 3
#: The verdicts.
AGREE, OTHER, SEVERAL, NONE, UNANSWERED, REFUSED = "agree", "other", "several", "none", "unanswered", "refused"


@dataclasses.dataclass(frozen=True)
class CommandInfo:
    """What the reader is shown of one command: its name, its docstring (``description``), its argument names and some
    example requests (its seed utterances; the matcher shows up to nine)."""
    name: str
    description: str = ""
    arguments: tuple = ()
    examples: tuple = ()


@dataclasses.dataclass(frozen=True)
class CommandItem:
    """One phrasing to read: its ``id`` (unique among the items of a check), the ``command`` it was written for, the
    ``text`` read (the phrasing filled once) and ``groups`` (``{name: value}`` tags the report breaks counts down by, such
    as the phrasing's style or whether it is an implied-choice twin)."""
    id: str
    command: str
    text: str
    groups: Mapping = dataclasses.field(default_factory=dict, hash=False, compare=False)


def doc_summary(doc: str) -> str:
    """*doc* on one line: the whole docstring, as the framework's matcher reads it."""
    return " ".join((doc or "").split())


def _words(text: str) -> set[str]:
    """The words of *text*: runs of letters of any script, Unicode NFKC and case folded. No stop words and no length
    rule: how much a word counts is ``word_weights``'s, derived from the commands themselves."""
    return set(re.findall(r"[^\W\d_]+", unicodedata.normalize("NFKC", text or "").casefold()))


def _humanise() -> Callable[[str], str]:
    """The framework's rule for a command name as words (``fastworkflow.train.embedding_head.humanise``: the leaf of a
    qualified name, its underscores as spaces), which is also what the matcher shows for a command with no description
    (``intent_detector._described``, private, the same rule)."""
    from .fields import framework_function   # noqa: PLC0415
    return framework_function("fastworkflow.train.embedding_head", "humanise")


def _name_words(name: str) -> set[str]:
    """The words of a command name: each part of the qualified name (``/``, the framework's qualifier) as the framework
    writes a command name as words (``_humanise``)."""
    humanise = _humanise()
    return _words(" ".join(humanise(part) for part in name.split("/")))


def word_weights(infos: Mapping[str, "CommandInfo"]) -> dict[str, float]:
    """``{word: weight}``: each word of the commands' names and docstrings weighted by how rare it is among them,
    ``log(N / df)`` (N commands, df the commands whose name or docstring has it). A word every command writes weighs 0,
    so the function words of any language drop out by the data, not by a list."""
    n = len(infos) or 1
    df: collections.Counter = collections.Counter()
    for info in infos.values():
        df.update(_name_words(info.name) | _words(info.description))
    return {w: math.log(n / c) for w, c in df.items()}


def similarity(a: CommandInfo, b: CommandInfo, weights: Optional[Mapping[str, float]] = None) -> float:
    """A cheap lexical similarity of two commands: the sum of three terms, each in [0, 1] and weighted alike (no term is
    preferred): the weighted Jaccard overlap of their name words, that of their docstring words, and 1 when either
    docstring names the other command (else 0). *weights* (``word_weights``; None: every word 1). Deterministic; no
    model."""
    def jac(x: set, y: set) -> float:
        if weights is None:
            return len(x & y) / len(x | y) if x | y else 0.0
        union = sum(weights.get(w, 0.0) for w in x | y)
        return sum(weights.get(w, 0.0) for w in x & y) / union if union else 0.0
    named = bool(re.search(rf"(?<![\w]){re.escape(b.name)}(?![\w])", a.description or "")) or \
        bool(re.search(rf"(?<![\w]){re.escape(a.name)}(?![\w])", b.description or ""))
    return jac(_name_words(a.name), _name_words(b.name)) + jac(_words(a.description), _words(b.description)) + named


def neighbours(command: str, infos: Mapping[str, CommandInfo], pool: Iterable[str],
               weights: Optional[Mapping[str, float]] = None) -> list[str]:
    """The commands of *pool* (not *command*) from the most to the least similar to *command* (``similarity`` with
    *weights*, default ``word_weights(infos)``), ties by name."""
    me = infos[command]
    weights = word_weights(infos) if weights is None else weights
    return sorted((c for c in set(pool) if c != command), key=lambda c: (-similarity(me, infos[c], weights), c))


def candidate_set(command: str, infos: Mapping[str, CommandInfo], candidates: Optional[Mapping[str, Sequence[str]]] = None,
                  *, cap: Optional[int] = None, weights: Optional[Mapping[str, float]] = None) -> tuple[str, ...]:
    """The candidates shown with a request written for *command*, sorted by name: ``candidates[command]`` (default every
    command of *infos*), always with *command* itself; over *cap* (None: no cap), *command* and its ``cap - 1`` most
    similar commands (``neighbours``). A name with no ``CommandInfo`` is left out."""
    pool = set(candidates.get(command, infos) if candidates is not None else infos) & set(infos)
    pool.add(command)
    if cap is None or len(pool) <= cap:
        return tuple(sorted(pool))
    ranked = neighbours(command, infos, pool, weights)
    return tuple(sorted([command] + ranked[:max(0, cap - 1)]))


# ---------------------------------------------------------------- what the framework says is reachable, and names

def routing_candidates(*, definition: Any) -> tuple[dict[str, tuple], dict]:
    """``({command: reachable commands}, report)`` from the framework's own routing *definition* of the workflow
    (``fastworkflow.RoutingRegistry.get_definition``): for every context,
    its commands (``get_command_names``, inheritance applied by the framework) and planning commands
    (``get_planning_command_names`` where the framework has it), plus the global scope ``*``'s; a command's candidates
    are those of every context that offers it. The framework's core commands are left out
    (``workflow_agent.core_command_names``); when the framework cannot say which they are (not initialised) they stay in
    and ``report["core_excluded"]`` is False with the error class (``candidate_set`` keeps only commands with a
    ``CommandInfo`` anyway). ``report``: ``contexts``, ``commands``, ``planning`` (whether planning commands were read),
    ``core_excluded``, ``core_error``."""
    planning = hasattr(definition, "get_planning_command_names")
    scopes: dict[str, set] = {}
    for context in definition.contexts:
        names = set(definition.get_command_names(context))
        if planning:
            names |= set(definition.get_planning_command_names(context))
        scopes[context] = names
    report: dict = {"contexts": len(scopes), "planning": planning, "core_excluded": True, "core_error": None}
    try:
        from fastworkflow.agent import workflow_agent   # noqa: PLC0415
        core = set(workflow_agent.core_command_names())
    except Exception as error:   # noqa: BLE001  reported, never silent: the framework is not initialised here
        core = set()
        report.update(core_excluded=False, core_error=type(error).__name__)
    global_names = scopes.get("*", set())
    out: dict[str, set] = collections.defaultdict(set)
    for names in scopes.values():
        reach = (names | global_names) - core
        for command in names - core:
            out[command] |= reach
    report["commands"] = len(out)
    return {c: tuple(sorted(v)) for c, v in sorted(out.items())}, report


def _naming_rule() -> tuple[Callable[[str, str], bool], str]:
    """The framework's rule for whether a written command token names a qualified command
    (``fastworkflow.core.context_navigation.token_names_command``; ``FrameworkContractMissing`` without it)."""
    from .fields import framework_function   # noqa: PLC0415
    return framework_function("fastworkflow.core.context_navigation", "token_names_command"), "framework"


def naming_rule_source() -> str:
    """``framework``: the naming rule ``resolve_name`` reads answers with (for a run manifest)."""
    return _naming_rule()[1]


def matcher_examples() -> int:
    """How many example requests the framework's matcher shows per command (``workflow_agent.MATCHER_EXAMPLES``)."""
    from .fields import framework_function   # noqa: PLC0415
    return int(framework_function("fastworkflow.agent.workflow_agent", "MATCHER_EXAMPLES"))


def infos_from_framework(workflow_folder: Any) -> tuple[dict[str, "CommandInfo"], dict]:
    """``({command: CommandInfo}, report)``: every command the framework's matcher could be offered in any context of the
    workflow, as the matcher's candidate builder reads it (``intent_detector.candidates``: name, description, example
    requests), core commands included. A context the framework cannot list is counted in ``report["contexts_failed"]``."""
    from .fields import framework_function   # noqa: PLC0415
    import fastworkflow   # noqa: PLC0415
    candidates = framework_function("fastworkflow.intent.intent_detector", "candidates")
    definition = fastworkflow.RoutingRegistry.get_definition(str(workflow_folder))
    infos: dict[str, CommandInfo] = {}
    failed = 0
    for context in sorted(definition.contexts):
        try:
            offered = candidates(str(workflow_folder), context)
        except ValueError:
            failed += 1
            continue
        for c in offered:
            infos.setdefault(c.name, CommandInfo(c.name, c.description, (), tuple(c.examples)))
    return infos, {"contexts": len(definition.contexts), "contexts_failed": failed, "commands": len(infos)}


def resolve_name(token: Any, names: Sequence[str], conventions: Conventions = ENGLISH_CONVENTIONS) -> Optional[str]:
    """The one candidate of *names* the written *token* names by the naming rule (``_naming_rule``), or None when it
    names none or several (a leaf two contexts share). Quote marks around the token (``Conventions.quote_marks``) are not
    part of it."""
    if not isinstance(token, str):
        return None
    text = token.strip().strip(conventions.quote_marks()).strip()
    if not text:
        return None
    rule = _naming_rule()[0]
    found = [n for n in names if rule(text, n)]
    return found[0] if len(found) == 1 else None


def _info_record(info: CommandInfo, examples: int) -> list:
    return [info.name, doc_summary(info.description), list(info.arguments), list(info.examples[:max(0, examples)])]


def fingerprint(names: Sequence[str], infos: Mapping[str, CommandInfo], *,
                examples: int = 0) -> str:
    """A digest of what a candidate list shows (names, descriptions, arguments, examples), independent of order."""
    blob = json.dumps([_info_record(infos[n], examples) for n in sorted(names)], sort_keys=True,
                      ensure_ascii=False)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _line(info: CommandInfo, examples: int, ins: Instructions = ENGLISH) -> str:
    """The matcher's own listing line (``intent_detector.candidate_line``), with the matcher's fallback for a command
    with no description (its leaf name in words); argument names are added only when *info* carries them."""
    from .fields import framework_function   # noqa: PLC0415
    line_of = framework_function("fastworkflow.intent.intent_detector", "candidate_line")
    described = doc_summary(info.description) or _humanise()(info.name)
    line = line_of(info.name, described, info.examples, examples)
    if info.arguments:
        line += _fill(ins.command_arguments, names=", ".join(info.arguments))
    return line


def prompt_for(names: Sequence[str], infos: Mapping[str, CommandInfo], texts: Sequence[str], *,
               examples: int = 0, ins: Instructions = ENGLISH) -> str:
    """The reader's prompt (``Instructions.command_prompt``): the candidate commands in the order of *names*, then the
    numbered requests."""
    listing = "\n".join(_line(infos[n], examples, ins) for n in names)
    numbered = "\n".join(_fill(ins.numbered_item, n=i + 1, text=t) for i, t in enumerate(texts))
    return _fill(ins.command_prompt, listing=listing, numbered=numbered)


def reading_prompt(names: Sequence[str], infos: Mapping[str, CommandInfo], text: str, *,
                   examples: int = 0, ins: Instructions = ENGLISH) -> str:
    """The prompt that reads *text* alone against the candidates *names* in name order: what a reading's key digests."""
    return prompt_for(sorted(names), infos, [text], examples=examples, ins=ins)


def item_key(model: str, prompt: str) -> str:
    """The cache key of one reading: the model id and the whole prompt it would be read with alone
    (``reading_prompt``: the template, every candidate's name, description, arguments and examples, and the text)."""
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    return hashlib.sha256(f"{PROMPT_VERSION}|{model}|{digest}".encode()).hexdigest()[:24]


def parse_answers(raw: str, count: int, names: Sequence[str],
                  conventions: Conventions = ENGLISH_CONVENTIONS) -> dict[int, dict]:
    """``{index (0-based): {"answer": name | "several" | "none", "alternatives": [names]}}`` for the requests the answer
    reads cleanly. The answer is the first JSON object in *raw* (``jsonfiles.first_json``); a request's value must be an
    array of strings each naming exactly one candidate (``resolve_name``): an empty array is ``none``, one name is that
    command, two or more are ``several``. A request whose value is missing, of another shape, or holds a string that
    names no candidate or several is left out (the caller counts it as a parse failure)."""
    from .jsonfiles import first_json   # noqa: PLC0415
    found = first_json(raw, dict) or {}
    out: dict[int, dict] = {}
    for key, value in found.items():
        if not (str(key).isdigit() and 1 <= int(key) <= count) or not isinstance(value, list):
            continue
        resolved = [resolve_name(v, names, conventions) for v in value]
        if any(r is None for r in resolved):
            continue
        listed = list(dict.fromkeys(resolved))
        if not listed:
            out[int(key) - 1] = {"answer": NONE, "alternatives": []}
        elif len(listed) == 1:
            out[int(key) - 1] = {"answer": listed[0], "alternatives": []}
        else:
            out[int(key) - 1] = {"answer": SEVERAL, "alternatives": listed}
    return out


def verdict(command: str, answer: Optional[dict], *, undescribed: bool = False, refused: bool = False) -> dict:
    """``{"verdict", "command", "answer", "alternatives"}`` of one reading: ``agree`` when the reader named *command*,
    ``other`` when it named another (``answer``), ``several`` with the ``alternatives`` it named, ``none``, or
    ``unanswered`` when there is no reading. *undescribed* (the command has no docstring, so the reader saw only its
    name) adds ``"undescribed": True``."""
    extra = {"undescribed": True} if undescribed else {}
    if refused:
        return {"verdict": REFUSED, "command": command, "answer": None, "alternatives": [], **extra}
    if answer is None:
        return {"verdict": UNANSWERED, "command": command, "answer": None, "alternatives": [], **extra}
    a = answer["answer"]
    if a == SEVERAL:
        v = SEVERAL
    elif a == NONE:
        v = NONE
    else:
        v = AGREE if a == command else OTHER
    return {"verdict": v, "command": command, "answer": a, "alternatives": list(answer.get("alternatives") or []),
            **extra}


@dataclasses.dataclass(frozen=True)
class Batch:
    names: tuple            # the candidates, in the order shown
    fp: str                 # their fingerprint
    items: tuple            # CommandItem: the requests asked, shown in this order (none has a result)


def plan(items: Sequence[CommandItem], infos: Mapping[str, CommandInfo], *, model: str, cache=None,
         candidates: Optional[Mapping[str, Sequence[str]]] = None, cap: Optional[int] = None,
         batch_size: int = 1, seed: int = 0,
         examples: int = 0, ins: Instructions = ENGLISH) -> tuple[list[Batch], dict[str, Optional[dict]], dict[str, tuple]]:
    """``(batches to ask, cached results {cache key: answer or None when unanswered}, {item id: (candidate names, cache
    key)})``, no call.

    Results are cached per REQUEST (round 11J, the owner's decision of 2026-11-26) under ``item_key``: the model, the
    prompt template's version and the prompt that reads that one request against its candidate set in name order (every
    candidate's name, description, arguments and examples). No batch neighbour, order or cache state enters it. Every
    request is looked up first; the batches hold only the requests with no result, ONE per key (two requests with the
    same text and candidates take one reading), grouped by candidate set, in an order seeded by their keys alone,
    *batch_size* per batch, each batch with its candidates in an order seeded by its members' keys. So adding a request
    asks that request (with the other new ones) and nothing else. Deterministic for the same items, cache, seed and
    options."""
    sets: dict[str, tuple] = {}
    cached: dict[str, Optional[dict]] = {}
    groups: dict[tuple, dict[str, CommandItem]] = collections.defaultdict(dict)
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise ValueError("command check: item ids must be unique")
    weights = word_weights(infos)
    for item in items:
        if item.command not in infos:
            raise ValueError(f"command check: no CommandInfo for {item.command!r}")
        names = candidate_set(item.command, infos, candidates, cap=cap, weights=weights)
        fp = fingerprint(names, infos, examples=examples)
        key = item_key(model, reading_prompt(names, infos, item.text, examples=examples,
                                             ins=ins))
        sets[item.id] = (names, key)
        if key in cached or any(key in g for g in groups.values()):
            continue
        hit = cache.get(key) if cache is not None else None
        if hit is not None:
            cached[key] = hit.get("answer")
        else:
            groups[(names, fp)][key] = item
    batches = []
    for (names, fp) in sorted(groups):
        members = [groups[(names, fp)][k] for k in sorted(groups[(names, fp)],
                                                          key=lambda k: hashlib.sha256(f"{seed}|{k}".encode()).hexdigest())]
        for start in range(0, len(members), batch_size):
            chunk = tuple(members[start:start + batch_size])
            order = list(names)
            random.Random(f"{seed}:{fp}:" + "|".join(sets[i.id][1] for i in chunk)).shuffle(order)
            batches.append(Batch(tuple(order), fp, chunk))
    return batches, cached, sets


def check(items: Sequence[CommandItem], infos: Mapping[str, CommandInfo], *, complete: Callable[[str], str], model: str,
          cache=None, candidates: Optional[Mapping[str, Sequence[str]]] = None, cap: Optional[int] = None,
          batch_size: int = 1, seed: int = 0,
          examples: int = 0, workers: int = 1, max_attempts: int = 1,
          ins: Instructions = ENGLISH, refusals: tuple = ()) -> tuple[dict[str, dict], dict]:
    """``({item id: verdict}, stats)``; ``stats`` counts ``items``, ``calls``, ``cached`` (cache keys with a result),
    ``parse_failures`` (requests an answer did not read cleanly, over every attempt), ``unanswered`` (no clean reading
    after *max_attempts* asks), ``refused_batches`` and ``refused_items`` (see *refusals*), and says ``candidates``
    (``given``: the caller's, from ``routing_candidates`` or its own; ``all``: every command of *infos*),
    ``naming_rule`` (``framework`` or ``local``) and ``undescribed`` (the commands among the items and their candidates
    with no docstring, by name). Each batch of ``plan`` (the requests with no cached result) is one ``complete(prompt)``
    call (*workers* at a time, submitted together and read as each finishes, so one batch's failure neither cancels nor
    discards another's reading); the requests a call leaves unreadable are asked again, alone with each other, up to
    *max_attempts* calls in all, and then have the result ``unanswered``. Every result, a reading or ``unanswered``, is
    cached per request as soon as its batch is read (round 11J), so a rerun asks nothing it asked before. *refusals*:
    exception types *complete* raises for a prompt the caller will not send (the generator's private-value check): a
    refused batch of several requests is asked again one request per call, and a request whose own prompt is refused gets
    the verdict ``refused`` (not cached); the stage goes on. Any other exception (the budget) is raised after every
    finished batch has been read and cached. *model*: the id of the model behind *complete*, used only in cache keys."""
    if max_attempts < 1 or batch_size < 1:
        raise ValueError(f"max_attempts and batch_size must be at least 1, got {max_attempts}, {batch_size}")
    refusals = tuple(refusals)
    batches, cached, sets = plan(items, infos, model=model, cache=cache, candidates=candidates, cap=cap,
                                 batch_size=batch_size, seed=seed, examples=examples,
                                 ins=ins)
    shown = {n for names, _ in sets.values() for n in names}
    undescribed = sorted(n for n in shown if not (infos[n].description or "").strip())
    stats = {"items": len(items), "calls": 0, "cached": len(cached), "parse_failures": 0, "unanswered": 0,
             "refused_batches": 0, "refused_items": 0,
             "candidates": "given" if candidates is not None else "all", "naming_rule": naming_rule_source(),
             "undescribed": undescribed}
    by_key: dict[str, Optional[dict]] = dict(cached)
    refused: set = set()

    def one(batch: Batch) -> tuple[Batch, list, int, int, int, list]:
        """``(batch, [(item, reading or None)], calls, parse failures, refused batches, refused items)``."""
        done, calls, failures, refused_batches, refused_items = [], 0, 0, 0, []

        def ask(shown: list) -> None:
            nonlocal calls, failures, refused_batches
            for _attempt in range(max_attempts):
                if not shown:
                    return
                try:
                    raw = complete(prompt_for(batch.names, infos, [i.text for i in shown], examples=examples, ins=ins))
                except refusals:
                    if len(shown) > 1:
                        refused_batches += 1
                        for item in shown:
                            ask([item])
                    else:
                        refused_items.extend(shown)
                    return
                calls += 1
                found = parse_answers(raw, len(shown), batch.names, ins.conventions)
                still = []
                for index, item in enumerate(shown):
                    if index in found:
                        done.append((item, found[index]))
                    else:
                        failures += 1
                        still.append(item)
                shown = still
            done.extend((item, None) for item in shown)

        ask(list(batch.items))
        return batch, done, calls, failures, refused_batches, refused_items

    def take(result) -> None:
        batch, done, calls, failures, refused_batches, refused_items = result
        stats["calls"] += calls
        stats["parse_failures"] += failures
        stats["refused_batches"] += refused_batches
        stats["refused_items"] += len(refused_items)
        refused.update(sets[i.id][1] for i in refused_items)
        for item, got in done:
            key = sets[item.id][1]
            by_key[key] = got
            stats["unanswered"] += got is None
            if cache is not None:
                cache.set(key, {"command": item.command, "text": item.text, "candidates": sorted(batch.names),
                                "answer": got, **({"unanswered": True} if got is None else {})})

    error: Optional[BaseException] = None
    if workers > 1 and len(batches) > 1:
        from concurrent.futures import as_completed   # noqa: PLC0415
        with ThreadPoolExecutor(workers) as pool:
            futures = [pool.submit(one, b) for b in batches]
            for future in as_completed(futures):
                try:
                    take(future.result())
                except Exception as raised:   # noqa: BLE001  re-raised below, after every finished batch is kept
                    error = error or raised
    else:
        for b in batches:
            try:
                take(one(b))
            except Exception as raised:   # noqa: BLE001  re-raised below, after every finished batch is kept
                error = error or raised
    if error is not None:
        raise error
    return {item.id: verdict(item.command, by_key.get(sets[item.id][1]), undescribed=item.command in undescribed,
                             refused=sets[item.id][1] in refused)
            for item in items}, stats

# ---------------------------------------------------------------- policy: verdicts into actions per view

@dataclasses.dataclass(frozen=True)
class Policy:
    """``{verdict: action}`` for each view (``KEEP``, ``FLAG``: kept and marked, ``DROP``). The default (``default_policy``):
    ``other`` drops the phrasing from the intent view AND the extraction view (a request read as another command does
    not reach this command's extractor at run time); ``several`` drops it from the intent view and keeps it for
    extraction; ``none`` drops it from both; ``unanswered`` (no reading) and ``refused`` (its prompt was not sent) are kept and flagged
    in both (neutral: no reading says nothing about the request).
    ``undescribed``: ``{verdict: action}`` that replaces the action of both views for a verdict whose command has no
    docstring (``verdict(undescribed=True)``): by default ``none`` is flagged, not dropped (the reader saw only a name,
    so "none" reports the missing description, not the request)."""
    intent: Mapping[str, str]
    extraction: Mapping[str, str]
    undescribed: Mapping[str, str] = dataclasses.field(default_factory=lambda: {NONE: FLAG})


#: What the command check does to the EXTRACTION view (``generate.Options.command_check_extraction``, bd fix-0iuo.23
#: round 9). The check asks which command a request is for, never which argument values it gives; the blind check
#: answers that. ``drop_none`` (the default, the owner's choice): a request the reader found NO candidate for (``none``) is dropped
#: (it is not a request for this command at all), every other verdict is kept and recorded on the row (``command_check``),
#: a request two commands could serve still having correct labels for the command it was written for when the blind
#: reader agreed on every argument; ``record``: no effect on the extraction view (every verdict recorded only); ``filter``: round 8's
#: rule (``other`` and ``none`` dropped, ``several`` kept).
EXTRACTION_RULES = ("drop_none", "record", "filter")
#: What the command check does to the INTENT view (``generate.Options.command_check_intent``, bd fix-0iuo.24 M7):
#: ``filter`` (the default: the check is on, ``Options.command_check``): ``other``, ``several`` and ``none`` dropped (an
#: intent row is (text, command), and a request read as another command, as several equally, or as none is not a clear
#: example of this one); ``keep_several``: as ``filter``, but a request the reader fits to several commands equally (two
#: commands whose requests legitimately overlap, such as one leaf in two contexts) is kept and flagged; ``record``: no
#: effect on the intent view (every verdict recorded on the row only).
INTENT_RULES = ("filter", "keep_several", "record")


def default_policy(extraction: str = "drop_none", intent: str = "filter") -> Policy:
    """The ``Policy`` with the extraction rule *extraction* (``EXTRACTION_RULES``) and the intent rule *intent*
    (``INTENT_RULES``). The defaults are ``generate.Options``'s (``command_check_extraction``, ``command_check_intent``),
    so a caller of ``actions`` with no policy gets the generator's rule."""
    if extraction not in EXTRACTION_RULES:
        raise ValueError(f"extraction must be one of {EXTRACTION_RULES}, not {extraction!r}")
    if intent not in INTENT_RULES:
        raise ValueError(f"intent must be one of {INTENT_RULES}, not {intent!r}")
    ext = {"filter": {AGREE: KEEP, OTHER: DROP, SEVERAL: KEEP, NONE: DROP, UNANSWERED: FLAG, REFUSED: FLAG},
           "drop_none": {AGREE: KEEP, OTHER: FLAG, SEVERAL: FLAG, NONE: DROP, UNANSWERED: FLAG, REFUSED: FLAG},
           "record": {AGREE: KEEP, OTHER: FLAG, SEVERAL: FLAG, NONE: FLAG, UNANSWERED: FLAG, REFUSED: FLAG}}[extraction]
    inte = {"filter": {AGREE: KEEP, OTHER: DROP, SEVERAL: DROP, NONE: DROP, UNANSWERED: FLAG, REFUSED: FLAG},
            "keep_several": {AGREE: KEEP, OTHER: DROP, SEVERAL: FLAG, NONE: DROP, UNANSWERED: FLAG, REFUSED: FLAG},
            "record": {AGREE: KEEP, OTHER: FLAG, SEVERAL: FLAG, NONE: FLAG, UNANSWERED: FLAG, REFUSED: FLAG}}[intent]
    return Policy(intent=inte, extraction=ext)


def verdict_keys(verdicts: Mapping[str, dict], items: Sequence[CommandItem]) -> dict[str, dict]:
    """``{phrasing key: verdict}`` (``dataset.phrasing_key(item.command, item.groups["phrasing_id"])`` when the item
    carries that group, else ``phrasing_key(item.command, item.id)``) for every item with a verdict."""
    out = {}
    for item in items:
        v = verdicts.get(item.id)
        if v is not None:
            out[phrasing_key(item.command, str(item.groups.get("phrasing_id", item.id)))] = v
    return out


def actions(verdicts: Mapping[str, dict], items: Sequence[CommandItem], *,
            policy: Optional[Policy] = None) -> dict[str, dict[str, str]]:
    """``{"intent": {key: action}, "extraction": {key: action}}`` for every item with a verdict, under *policy*
    (default ``default_policy()``), keyed as ``verdict_keys``. A verdict marked ``undescribed`` takes
    ``policy.undescribed``'s action where it has one."""
    return actions_of(verdict_keys(verdicts, items), policy=policy)


def actions_of(by_key: Mapping[str, dict], *, policy: Optional[Policy] = None) -> dict[str, dict[str, str]]:
    """``actions`` from ``{phrasing key: verdict}`` (``verdict_keys``)."""
    policy = policy or default_policy()
    out = {"intent": {}, "extraction": {}}
    for k, v in by_key.items():
        override = policy.undescribed.get(v["verdict"]) if v.get("undescribed") else None
        out["intent"][k] = override or policy.intent.get(v["verdict"], KEEP)
        out["extraction"][k] = override or policy.extraction.get(v["verdict"], KEEP)
    return out


#: The verdicts that are a reading of the request (not ``unanswered`` / ``refused``).
READ_VERDICTS = (AGREE, OTHER, SEVERAL, NONE)


def suspect_commands(by_key: Mapping[str, dict], share: float, *, min_reads: int = 1) -> dict[str, dict]:
    """``{command: record}`` of the commands at least *share* of whose read phrasings (``READ_VERDICTS``) the reader did
    not read as the command (``agree``), with at least *min_reads* read phrasings. ``generate`` calls it twice: with
    share 1.0 for the author report (a check that read EVERY read phrasing of a command as something else: the
    declarations overlap, or the requests written for it are generic), and, only when the caller sets
    ``Options.command_check_suspect_share`` (default None: the check is always applied), with that share and
    ``Options.command_check_suspect_min_reads`` for the checks ``suspend`` does not apply. *record*: ``read``,
    ``agree``, ``not_agree``, ``share``, ``verdicts`` (counts by verdict) and ``read_as`` (counts of every command named
    instead, ``other`` answers and ``several`` alternatives)."""
    if min_reads < 1:
        raise ValueError("min_reads must be at least 1")
    per: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    read_as: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for v in by_key.values():
        c = v.get("command")
        if c is None or v["verdict"] not in READ_VERDICTS:
            continue
        per[c][v["verdict"]] += 1
        if v["verdict"] == OTHER and v.get("answer"):
            read_as[c][v["answer"]] += 1
        for alt in v.get("alternatives") or ():
            if alt != c:
                read_as[c][alt] += 1
    out = {}
    for c, counts in sorted(per.items()):
        read = sum(counts.values())
        not_agree = read - counts[AGREE]
        if read >= min_reads and not_agree / read >= share:
            out[c] = {"read": read, "agree": counts[AGREE], "not_agree": not_agree,
                      "share": round(not_agree / read, 4), "verdicts": dict(sorted(counts.items())),
                      "read_as": dict(sorted(read_as[c].items(), key=lambda kv: (-kv[1], kv[0])))}
    return out


def suspend(view_actions: Mapping[str, Mapping[str, str]], by_key: Mapping[str, dict],
            suspect: Collection[str]) -> dict[str, dict[str, str]]:
    """*view_actions* with every ``drop`` of a phrasing of a *suspect* command (the command of its verdict in *by_key*,
    ``verdict_keys``) turned into ``flag`` in both views: a suspect check is reported and not applied (its verdicts stay
    recorded on the rows)."""
    bad = {k for k, v in by_key.items() if v.get("command") in set(suspect)}
    return {view: {k: (FLAG if a == DROP and k in bad else a) for k, a in acts.items()}
            for view, acts in view_actions.items()}


def filter_rows(rows: Iterable[dict], view_actions: Mapping[str, str]) -> tuple[list[dict], dict]:
    """The rows whose phrasing's action (``actions(...)[view]``) is not ``drop``, in input order, and ``{action: rows}``
    counts (``unchecked`` for a phrasing with no action). A ``flag`` row is kept unchanged: the counts say how many."""
    kept, counts = [], collections.Counter()
    for r in rows:
        action = view_actions.get(phrasing_key(r["command"], r["phrasing_id"]), KEEP)
        counts[action] += 1
        if action != DROP:
            kept.append(r)
    return kept, dict(sorted(counts.items()))
