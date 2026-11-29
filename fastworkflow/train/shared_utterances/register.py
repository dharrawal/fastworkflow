"""The register of the agent path: how a request reads when it reaches a command as SUB-TASK text (bd fix-0iuo.21,
made generic in fix-0iuo.23).

On a framework workflow's agent path the text that reaches intent detection and parameter extraction is not the user's
message: the framework's request splitter (``SplitIntoSubtasks``) and planner write each sub-task out on its own first.
A workflow declares its own splitter examples as data (``split_examples``: request and sub-task pairs) in its settings
file, which the framework names (``workflow_agent.WORKFLOW_FILE``) and reads (the package never parses it). Those examples are author-written sub-task texts: the
day-zero evidence of the register a workflow's commands are sent. They are read through the framework's own reader
(``fastworkflow.agent.workflow_agent.split_examples(workflow_folderpath, workflow_only=True)``); the framework's DEFAULT splitter
examples belong to no workflow and are never read.

- ``splitter_examples``: the sub-task example texts a workflow declares for its splitter (none: ``source="none"``).
- ``register_profile`` / ``register_description``: the structural form of those texts (length, sentences, colons,
  questions, quoted values), the only register a writer of ``subtask`` requests is told; no fixed register text exists.
- ``quoted_spans``: the values an example writes inside quote marks.
- ``quote_policy_from_examples``: a ``fill.QuotePolicy`` derived from the workflow's OWN examples when they hold enough
  evidence (``min_observations`` per length bucket, a caller option whose neutral default 1 trusts any evidence); otherwise no quoting. The evidence is the values the
  WORKFLOW DECLARES (its fields' examples) found written in the examples, quoted or not: letter case plays no part, so a
  caseless script is read like any other.

No model call. The splitter's examples are read as data by the framework (``workflow_agent.split_examples``): the
package parses no instructions text. The register text a writer is told comes from the caller's
``instructions.Instructions``.
"""
from __future__ import annotations

import collections
import dataclasses
import functools
import re
import statistics
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

from .conventions import ENGLISH as ENGLISH_CONVENTIONS, Conventions

#: The sources of splitter examples (``SplitterExamples.source``).
WORKFLOW, NONE = "workflow", "none"


@dataclasses.dataclass(frozen=True)
class SplitterExamples:
    """``texts``: the example sub-task texts (deduplicated, in order); ``source``: ``workflow`` (its split file declares
    them), ``framework`` (the framework's default splitter, used when the workflow declares none) or ``none``;
    ``path``: the settings file they were read from, as the framework names it (``workflow_agent.WORKFLOW_FILE``; the
    package builds no path of the framework's layout)."""
    texts: tuple
    source: str
    path: str = ""


class SplitFileError(ValueError):
    """A split file exists but cannot be read or parsed: its examples are unknown, so nothing falls back silently."""


def splitter_examples(workflow_folder: Optional[Path]) -> SplitterExamples:
    """The sub-task example texts the workflow at *workflow_folder* declares for its splitter: the sub-tasks of the
    examples it declares (``split_examples``, in the settings file the framework names: ``workflow_agent.WORKFLOW_FILE``),
    read by the framework's public
    ``workflow_agent.split_examples(folder, workflow_only=True)``; whitespace runs collapsed, a text repeated across
    examples kept once. None declared (or no folder): ``source="none"``. A split file the framework cannot load raises
    ``SplitFileError`` with the framework's message."""
    if workflow_folder is None:
        return SplitterExamples((), NONE, "")
    from .fields import framework_function   # noqa: PLC0415
    examples_of = framework_function("fastworkflow.agent.workflow_agent", "split_examples")
    split_file = framework_function("fastworkflow.agent.workflow_agent", "WORKFLOW_FILE")
    folder = Path(workflow_folder).resolve()
    try:
        examples = examples_of(str(folder), workflow_only=True)
    except ValueError as error:          # PlanningCommandFormatError
        raise SplitFileError(str(error)) from error
    texts: list[str] = []
    for example in examples:
        for subtask in example.subtasks:
            text = " ".join(subtask.split())
            if text not in texts:
                texts.append(text)
    if texts:
        return SplitterExamples(tuple(texts), WORKFLOW, str(split_file))   # the file the framework names; no path built
    return SplitterExamples((), NONE, "")


# ------------------------------------------------------------------------------------------------ register profile

@functools.lru_cache(maxsize=8)
def _profile_marks(conventions: Conventions) -> tuple:
    """``(sentence end, question end, colon, comma)`` patterns of *conventions* (``Conventions.sentence_end_marks``,
    ``question_marks``, ``colon_marks``, ``comma_marks``); a table left empty matches nothing."""
    def klass(marks: str) -> str:
        return "[" + re.escape(marks) + "]" if marks else r"(?!)"
    return (re.compile(klass(conventions.sentence_end_marks) + r"+(?=\s|$)"),
            re.compile(klass(conventions.question_marks) + r"\s*$"),
            re.compile(klass(conventions.colon_marks)), re.compile(klass(conventions.comma_marks)))


def register_profile(texts: Sequence[str], conventions: Conventions = ENGLISH_CONVENTIONS) -> dict:
    """The structural form of *texts*, for telling a writer the register: ``n``; the word counts (``Conventions.words``,
    the package's one tokeniser)
    ``words_min``, ``words_median``, ``words_max``; how many texts have more than one sentence (``multi_sentence``),
    contain a colon (``colon``), end as a question (``question``), quote a value (``quoted``) and contain a comma
    (``comma``). No word of any language is read; the marks are *conventions*' (``Conventions``)."""
    sentence_end, question, colon, comma = _profile_marks(conventions)
    texts = [t for t in texts if t and t.strip()]
    counts = [len(conventions.words(t)) for t in texts]
    return {"n": len(texts),
            "words_min": min(counts) if counts else None,
            "words_median": statistics.median(counts) if counts else None,
            "words_max": max(counts) if counts else None,
            "multi_sentence": sum(len(sentence_end.findall(t.strip())) > 1 for t in texts),
            "colon": sum(bool(colon.search(t)) for t in texts),
            "question": sum(bool(question.search(t.strip())) for t in texts),
            "quoted": sum(bool(quoted_spans(t, conventions)) for t in texts),
            "comma": sum(bool(comma.search(t)) for t in texts)}


def register_description(profile: Mapping[str, Any], ins: Any = None) -> str:
    """The register a ``subtask`` writer is told, from ``register_profile`` of the style examples it is shown: their
    length and how many of them have more than one sentence, a colon, a comma, end as a question, quote a value. ""
    when the profile has no text (the writer is then told no register). *ins*: the ``instructions.Instructions`` in use."""
    n = profile.get("n") or 0
    if not n:
        return ""
    from .instructions import ENGLISH, fill   # noqa: PLC0415
    ins = ins or ENGLISH
    lines = [fill(ins.register_head, n=n),
             fill(ins.register_length, low=profile["words_min"], high=profile["words_max"],
                  median=profile["words_median"]),
             fill(ins.register_shape, multi=profile["multi_sentence"], n=n, colon=profile["colon"],
                  comma=profile["comma"], question=profile["question"], quoted=profile["quoted"]),
             fill(ins.register_rules)]
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ names and quotes

@functools.lru_cache(maxsize=8)
def _quoted_patterns(conventions: Conventions) -> tuple:
    return tuple((mark, re.compile(rx)) for mark, rx in conventions.quoted_value_patterns)


def quoted_spans(text: str, conventions: Conventions = ENGLISH_CONVENTIONS) -> list[tuple[str, str]]:
    """``[(mark, inner text)]`` of the values *text* writes inside quote marks (``Conventions.quoted_value_patterns``),
    in order of the mark kinds."""
    out = []
    for mark, rx in _quoted_patterns(conventions):
        out.extend((mark, m.group(1).strip()) for m in rx.finditer(text) if m.group(1).strip())
    return out




def quote_evidence(texts: Sequence[str], values: Sequence[str], bounds: Sequence[int] = (),
                   conventions: Conventions = ENGLISH_CONVENTIONS) -> dict:
    """Per length bucket (``fill.length_bucket`` of *bounds*; () one bucket): how often a value of *values* (the values the workflow declares) is
    written in *texts* inside quote marks and how often outside them, matched whole (Unicode word edges, case folded);
    ``{"quoted": {b: n}, "unquoted": {b: n}, "marks": {mark: n}}``. Letter case decides nothing."""
    from .fill import length_bucket   # noqa: PLC0415  (fill imports phrasings; this module must not at import)
    import unicodedata   # noqa: PLC0415
    norm = [unicodedata.normalize("NFKC", v).casefold() for v in dict.fromkeys(str(v).strip() for v in values) if v]
    quoted, unquoted, marks = collections.Counter(), collections.Counter(), collections.Counter()
    for t in texts:
        spans = quoted_spans(t, conventions)
        inside = {unicodedata.normalize("NFKC", inner).casefold() for _, inner in spans}
        folded = unicodedata.normalize("NFKC", t).casefold()
        for v in norm:
            hits = len(re.findall(rf"(?<!\w){re.escape(v)}(?!\w)", folded))
            if not hits:
                continue
            q = 1 if v in inside else 0
            quoted[length_bucket(v, bounds, conventions)] += q
            unquoted[length_bucket(v, bounds, conventions)] += hits - q
        for mark, inner in spans:
            if unicodedata.normalize("NFKC", inner).casefold() in norm:
                marks[mark] += 1
    return {"quoted": dict(quoted), "unquoted": dict(unquoted), "marks": dict(marks)}


def quote_policy_from_examples(texts: Union[SplitterExamples, Sequence[str]], values: Sequence[str] = (), *,
                               min_observations: int = 1, bounds: Sequence[int] = (),
                               conventions: Conventions = ENGLISH_CONVENTIONS) -> tuple[Any, dict]:
    """``(policy or None, report)``: a ``fill.QuotePolicy`` that follows the workflow's OWN splitter examples.

    *texts*: a ``SplitterExamples`` (its ``source`` is used) or plain texts (the caller states they are the workflow's
    own) and *values* (the values the workflow declares, ``quote_evidence``). Texts
    whose source is not ``workflow`` derive nothing: the policy is None ("no quoting") and the report says why. Per
    length bucket the quoting rate is the observed share quoted / (quoted + unquoted) of declared values, derived only for a bucket with at least
    *min_observations* observations (default 1: any evidence; ``generate.Options.min_quote_observations``); a bucket with
    fewer is not quoted. *bounds*: the length buckets (``fill.length_buckets``; () the neutral one bucket,
    ``generate.Options.quote_length_bounds``). The mark is the one
    the texts use most (ties: the earlier in ``Conventions.quoted_value_patterns``); the other is the next most used,
    else the conventions' ``fallback_quote_marks`` (the first, or the second when the main mark is the first). None when
    no bucket gets a rate above 0. The policy recognises quotes and numbers by *conventions*."""
    from .fill import QuotePolicy, length_buckets   # noqa: PLC0415  (fill imports phrasings; this module must not)
    buckets = length_buckets(bounds)
    source = WORKFLOW
    if isinstance(texts, SplitterExamples):
        source, texts = texts.source, texts.texts
    ev = quote_evidence(texts, values, bounds, conventions)
    report = {**ev, "source": source, "min_observations": min_observations, "p_by_length": {}, "reasons": {}}
    if source != WORKFLOW:
        report["reasons"] = {b: f"source:{source}" for b in buckets}
        return None, report
    p = {}
    for b in buckets:
        q, u = ev["quoted"].get(b, 0), ev["unquoted"].get(b, 0)
        if q + u < min_observations:
            p[b] = 0.0
            report["reasons"][b] = f"observations:{q + u}<{min_observations}"
        else:
            p[b] = round(q / (q + u), 4)
            report["reasons"][b] = f"quoted:{q}/{q + u}"
    order = [m for m, _ in conventions.quoted_value_patterns]
    marks = ev["marks"]
    ranked = sorted(marks, key=lambda m: (-marks[m], order.index(m)))
    first, second = conventions.fallback_quote_marks
    char = ranked[0] if ranked else first
    other = ranked[1] if len(ranked) > 1 else (second if char != second else first)
    report.update(p_by_length=p, char=char, other=other)
    if not any(p.values()):
        return None, report
    return QuotePolicy(p_by_length=p, char=char, other=other, bounds=tuple(bounds), conventions=conventions), report
