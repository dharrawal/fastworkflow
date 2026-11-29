"""The single entry point of the shared utterance generator: one workflow folder in, one output folder out.

``generate(workflow_folder, out_dir, complete=..., model_id=...)`` runs every stage for every command of the workflow
the framework loads (every context, execution and planning commands; the framework's core commands are left out):

1. the commands, their ``Signature``, ``Input`` and ``Output`` through the framework's routing definition, and the
   field declarations (``fields.read_fields``);
2. optionally, the recordings: values harvested from a store and the statistics recordings supply
   (``harvest.harvest_workflow``), with the held-out ids AND texts kept out;
3. per command: which slot values depend on a choice (the author's ``examples_by``; a model's reading only as the
   caller's ``Options.dependency_proposals`` says), the value pool and the
   model's proposals for thin slots, asked JOINTLY over the command's slot arguments so the values of one row belong
   together (``value_proposals.suggest_records``; every value checked by the command's own validation; every proposal
   prompt carries the workflow context: the commands beside it and what they do), the patterns
   (``patterns.enumerate_patterns``, probed by ``probe.probe_all``);
4. the PLAN (``plan_phrasings``): how many phrasings each pattern gets so that the share of rows stating each argument
   and each choice value lands on its target (``_answer_targets``: the recorded rate and shares, else every row for a
   required argument, ``Options.day_zero_stated_rate`` for an optional one (default: uniform over its enumerated
   levels), uniform values; a recorded statistic never removes a declared level or zeroes a declared value; "stated" is the framework's
   ``is_given_value``, a flag included), every pattern written at least ``Options.min_phrasings_per_pattern`` times; the
   target and its basis, the planned and the realised share are all in the manifest; under the per-command row budget
   (``budget_plan``) the planned rows of each pattern, which size the writer's request (``writer_count``);
5. the phrasings (``phrasings.phrase``, refusing the prompt's own scaffolding; a request that keeps none, or that the
   private-value check refuses (round 11I), is halved down to one line: round 11H, ``ask_halving``, manifest
   ``writer_requests``), optional distractor clauses, the fill with
   the framework's validators and a real workflow object (``fill``), the blind check of EVERY kept fill (``blind_check``),
   the planned rows filled (round 11G: a pattern's own spare fills, then the coverage loop for the shortfall only, then
   the re-plan to the command's other patterns with rows to spare, ``replan``; reported in ``fill_report``), and the
   command check over the matcher's own evidence (``command_check``);
6. the intent view (a text the command check accepts is intent-usable, whatever the argument checks said) and the
   extraction view (``dataset``: every usable row; no trimming toward a rate), and extraction training pairs whose prompt
   is the one the framework's extractor builds (``signatures.extraction_messages``) and whose target is what that
   prompt tells the extractor to answer (``labels.target``, written by ``signatures.extraction_answer``).

Nothing here knows an application: every name comes from the workflow. Every sentence a model reads comes from
``Options.instructions`` (``instructions.Instructions``). The model is the caller's
``complete(prompt) -> text`` and ``model_id`` (with every sampling setting in it) is part of every cache key. Every
answer is cached in ONE folder, ``<out_dir>/cache``, so a rerun with the same inputs makes no model call.
``manifest.json`` says, for every setting, its value and where it came from, and the realised distributions;
``author_report.md`` says what the workflow's author could declare to improve the set.

**Privacy.** With recordings, every output file that can hold a harvested value (the rows, both views, the pairs, the
caches, the logs) is written under *out_dir*, and the run first verifies that git ignores *out_dir* (or that it is in
no git work tree); otherwise it refuses (``PrivateOutputError``) unless the caller passes
``Options.allow_unignored_outputs``, which is recorded. Every such directory gets the privacy marker
(``harvest.PRIVATE_MARKER_FILE``). No prompt holds a harvested value (``PrivateValueInPrompt``), and no manifest or report
key is derived from refusal text or recorded text (refusals are counted by their structured kind and field names).
"""
from __future__ import annotations

import collections
import dataclasses
import datetime
import functools
import hashlib
import io
import json
import math
import random
import re
import subprocess
import sys
import tarfile
import threading
import unicodedata
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, Mapping, NamedTuple, Optional, Sequence

from . import agent_rows as AR
from . import blind_check as B
from . import command_check as CC
from . import dataset as D
from . import decision_reader as DR
from . import fields as F
from . import fill as FL
from . import instructions as I
from . import labels as L
from . import patterns as P
from . import phrasings as PH
from . import probe as PR
from . import register as REG
from . import report as R
from . import value_pool as V
from . import value_proposals as VP
from . import variations as VA
from . import verify as VF
from .report import CALLER, DEFAULT, DERIVED, RECORDINGS, WORKFLOW   # where a setting came from (manifest)

#: The views and files a run writes.
ROWS_FILE, INTENT_FILE, EXTRACTION_FILE, PAIRS_FILE = "rows.jsonl", "intent.jsonl", "extraction.jsonl", "pairs.jsonl"
MANIFEST_FILE, AUTHOR_REPORT_FILE, CACHE_DIR = "manifest.json", "author_report.md", "cache"

#: The register a phrasing is written in (``Options.register``). ``auto``: the sub-task register exactly when the
#: workflow declares at least one splitter example of its own (``split_examples``) (read through the framework's
#: ``workflow_agent.split_examples``), else requests like the workflow's own seed utterances. ``seeds`` and ``subtask``
#: force one.
REGISTERS = ("auto", "seeds", "subtask")
#: The Exclusions fields a held-out id may name (``harvest.Exclusions.of``).
HELDOUT_ID_KINDS = ("tasks", "traces", "span_ids", "turn_keys")


class CallRefused(RuntimeError):
    """A model call the run refuses to make; ``reason`` is what the skip records."""
    reason = "refused"


class BudgetExhausted(CallRefused):
    """The caller's budget of model calls is spent: the stage that needed one more call stops here."""
    reason = R.BUDGET


class PrivateValueInPrompt(CallRefused):
    """A prompt holds a value harvested from the recordings: it is never sent (the stage stops here)."""
    reason = R.PRIVATE


class GenerationError(RuntimeError):
    """The workflow cannot be generated for at all (the framework lacks the contract, no command loads, a held-out file
    yields nothing)."""


class PrivateOutputError(GenerationError):
    """Recordings were given, and the output directory is not verified git-ignored."""


#: ``Options.required_not_given`` (bd fix-0iuo.23 round 9; round 11): a REQUIRED argument (its declaration) still has
#: the answer shape "not given" at run time (the framework asks the user for a missing required value), and every
#: pattern that holds one absent is in the enumeration (``patterns.enumerate_patterns``: required and optional alike).
#: ``named`` (the owner's policy): the writer is told which required arguments the request leaves unsaid
#: (``patterns.required_absent``, ``phrasings.WriterSettings.unsaid``; those prompts only); ``hidden``: nothing said
#: (``absent_arguments`` alone governs the writer's text).
REQUIRED_NOT_GIVEN_RULES = ("named", "hidden")

#: ``Options.missing_shape_minimum`` (round 11 option c, the owner's decision of 2026-11-25 to measure it): which
#: patterns that hold a required argument absent (and whose argument's target is every row: ``minimum_only`` in the
#: plan) keep the guaranteed minimum when the per-command row budget binds (``budget_plan``; written and part A rows
#: alike). ``pattern``: every such pattern (round 11 fix 2 as built). ``single``: one "missing shape" per required
#: argument, it alone absent and every other argument in its plainest state (``patterns.missing_shapes``). ``set``: one
#: per nonempty set of required arguments held absent together, the others plain. A complete request (every required
#: argument given) keeps its minimum under every rule; a missing-argument pattern that is not a shape has no guaranteed
#: row and gets one only when every other pattern holds its plan's rows (its ordinary weight beyond the minimum is
#: none: the targets say a required argument is stated in every row). Without a binding budget every pattern keeps its
#: plan's rows, so the rule changes nothing there. The default is ``single``: its count of shapes grows with the number
#: of required arguments (k), where ``set``'s grows as 2**k - 1 and, on a command with many required arguments and few
#: optional ones, guarantees nearly every missing-argument pattern again (the rule it replaces).
MISSING_SHAPE_RULES = ("pattern", "single", "set")
#: The ONE default of that setting (``Options.missing_shape_minimum`` and ``budget_plan``).
MISSING_SHAPE_DEFAULT = "single"

#: ``Options.dependency_proposals`` (bd fix-0iuo.24 H3): which text argument's values a choice argument decides. The ONE
#: source that reshapes the pool and the prompts is the author's declaration (a field's ``examples_by`` names its choice):
#: such a slot is filled from per-choice values. ``off`` (the default, neutral: no model call): nothing else. ``report``:
#: a model is asked once per command (``value_proposals.find_dependencies``) and what it finds is a SUGGESTION in the
#: author report and the manifest (``dependencies_suggested``), never applied. ``apply``: the model's finding is applied
#: as if declared (the rule up to round 9).
DEPENDENCY_RULES = ("off", "report", "apply")


@dataclasses.dataclass(frozen=True)
class Options:
    """The caller's settings. Every default is neutral (off, uniform, all, one) and none was fitted on one data set; its
    basis is ``SETTING_BASIS``. The manifest records each value with its source."""
    commands: tuple = ()                    # qualified command names to generate for; () = every command
    budget: Optional[int] = None            # the most model calls the run may make; None = no cap
    seed: int = 0
    phrasings_per_pattern: int = PH.DEFAULT_COUNT   # SIZE policy: the MEAN phrasings per pattern (per_pattern_counts)
    max_patterns: Optional[int] = None      # the caller's budget of patterns per command; None = the full product
    min_rows_per_shape: int = 1             # planned rows every guaranteed pattern (answer shape) gets at least
    coverage_attempts: int = 1              # regenerations of a pattern below its planned rows (recorded limit)
    fills: int = FL.FILLS_DEFAULT           # SIZE policy: rows per phrasing
    values_per_slot: Optional[int] = None   # values proposed per slot; None = derived (per_pattern_counts)
    register: str = "auto"                  # one of REGISTERS
    quoting: str = "auto"                   # auto: from the workflow's own splitter examples; off: never quote
    min_quote_observations: int = 1         # observations a length bucket needs before its quoting rate is used
    quote_length_bounds: tuple = ()         # upper word counts of the quoting length buckets; () = one bucket
    implied_share: float = D.IMPLIED_SHARE  # share of constructed implied rows in the extraction sample (0 = none)
    distractors: int = 0                    # distractor clauses written per command (0 = none)
    distractor_rate: float = 0.0            # share of fills given a distractor variant (0 = none; needs distractors)
    distractor_back_share: float = 0.5      # share of distractor clauses put after the request
    agent_rows: bool = True                 # part A: agent-format rows built in code (extraction view only)
    persona_variations: int = 1             # SIZE policy: unchecked intent-only style variations per passed row
    variation_batch_size: int = 1           # style variations a writer call asks for (one command's, several patterns)
    reader_absent: str = "llm"              # who reads an absent argument (DR.READERS)
    reader_choice: str = "llm"              # who reads a choice value (DR.READERS)
    reader_flag: str = "llm"                # who reads a flag state (DR.READERS)
    decision_thresholds: Optional[tuple] = None     # ((point, threshold), ...) of a decision reader; None = calibrated or neutral
    decision_calibration: bool = False      # per-workflow: calibrate a decision reader on recorded training cases (off)
    second_reader: bool = False             # a second, independent blind reading of every fill the first passed
    blind_check: bool = True
    blind_fills: Optional[int] = None       # fills of each phrasing the blind check reads; None = every fill
    blind_batch_size: int = 1               # requests a blind reader reads in one call
    command_check: bool = True
    command_batch_size: int = 1             # requests the command reader reads in one call
    command_candidates: Optional[int] = None    # most candidate commands shown with a request; None = every candidate
    command_check_extraction: str = "drop_none"    # what the command check does to the extraction view (CC.EXTRACTION_RULES)
    command_check_intent: str = "filter"    # what the command check does to the intent view (CC.INTENT_RULES)
    command_check_suspect_share: Optional[float] = None   # None: the check is always applied; a share: a command check
                                                # reading at least this share of a command's phrasings as not that
                                                # command is reported and NOT applied to it
    command_check_suspect_min_reads: int = 1    # with a suspect share: the read phrasings a command needs before it can be suspect
    max_attempts: int = 1                   # asks of one prompt whose answer does not read (every stage)
    max_listed_choices: Optional[int] = None    # values of a choice listed in the writer's prompt; None = all
    style_examples_shown: Optional[int] = None  # splitter examples shown per pattern; None = all
    style_leak: str = "off"                 # what a sub-task example's words leaking into a request is (PH.STYLE_LEAK_RULES)
    absent_arguments: str = "hidden"        # what the writer is told of an argument its pattern leaves absent (PH.ABSENT_ARGUMENT_RULES)
    value_wording: str = "plain"            # how the writer is told a given choice or flag value (PH.VALUE_WORDING_RULES)
    examples_shown: Optional[int] = None    # declared examples shown to the proposer per argument; None = all
    sibling_commands: Optional[int] = None  # commands of the workflow context shown to the proposer; None = all
    proposals: bool = True
    dependency_proposals: str = "off"       # a model's guess of which choice decides a text argument (DEPENDENCY_RULES)
    command_row_budget: Optional[int] = None    # SIZE: most planned rows per command (written + part A); None = derived
                                            # (the run's planned rows spread equally over its commands); 0 = no budget
    missing_shape_minimum: str = MISSING_SHAPE_DEFAULT   # under a binding budget, which missing-argument patterns keep a minimum (MISSING_SHAPE_RULES)
    extraction_floor: Optional[int] = None  # a command with fewer usable rows is left out of the extraction view
    intent_cap: Optional[int] = None        # rows per command in the intent view; None = every usable row
    intent_fills_per_phrasing: Optional[int] = None  # distinct fills of one phrasing in the intent view; None = all
    pairs: bool = True                      # write extraction training pairs
    validate: bool = True                   # run the command's validators (with a real workflow) on every value and row
    keep_unvalidated: bool = False          # the extraction view keeps rows no validator checked
    workers: int = 1                        # model calls in flight at once (commands in parallel)
    role: str = "SYNDATA_GEN"               # the command line's model role (``LLM_<role>``); recorded only
    drop_null_required: bool = False        # leave out patterns whose label holds None for an absent required argument
    day_zero_stated_rate: Optional[float] = None    # with no recorded rate: the target share of rows stating an
                                            # OPTIONAL argument; None = uniform over its enumerated levels (_answer_targets)
    required_not_given: str = "named"       # what the writer is told of a required argument held absent (REQUIRED_NOT_GIVEN_RULES)
    max_example_share: Optional[float] = None   # most share of a slot's fills drawn from its declared examples
    side_values_per_field: Optional[int] = None  # distractor side values per other slot; None = all
    private_check_min_chars: int = 1        # harvested values at least this long are matched against every prompt
    allow_unignored_outputs: bool = False   # with recordings: write outputs where git does not ignore them
    statistics_rules: Optional[tuple] = None    # ((name, value), ...) for harvest.StatisticsRules; None = its defaults
    recorded_targets: bool = True           # recorded stated rates / choice shares replace the day-zero targets (TRIAGE)
    recorded_choice_shares: bool = False    # a choice's values split its stated rate by their RECORDED shares; off:
                                            # uniformly over the declared values (round 13, bd fix-0iuo.25)
    instructions: I.Instructions = I.ENGLISH    # every sentence a model reads (another language: another object)

    def __post_init__(self):
        if self.register not in REGISTERS:
            raise ValueError(f"register must be one of {REGISTERS}, not {self.register!r}")
        if self.quoting not in ("auto", "off"):
            raise ValueError(f"quoting must be 'auto' or 'off', not {self.quoting!r}")
        if not 0 <= self.implied_share < 1:
            raise ValueError("implied_share must be in [0, 1)")
        if self.budget is not None and self.budget < 0:
            raise ValueError("budget must be >= 0")
        if self.day_zero_stated_rate is not None and not 0 < self.day_zero_stated_rate < 1:
            raise ValueError("day_zero_stated_rate must be in (0, 1) (or None: uniform over the enumerated levels)")
        if self.max_patterns is not None and self.max_patterns < 1:
            raise ValueError("max_patterns must be at least 1 (or None: the full product)")
        for name in ("reader_absent", "reader_choice", "reader_flag"):
            if getattr(self, name) not in DR.READERS:
                raise ValueError(f"{name} must be one of {DR.READERS}, not {getattr(self, name)!r}")
        if self.decision_thresholds is not None:
            for point, threshold in self.decision_thresholds:
                if point not in DR.POINTS or not 0 <= float(threshold) <= 1:
                    raise ValueError(f"decision_thresholds: ({point!r}, {threshold!r}) is not (one of {DR.POINTS}, a "
                                     "number in [0, 1])")
        if self.persona_variations < 0:
            raise ValueError("persona_variations must be >= 0")
        if self.min_rows_per_shape < 0 or self.coverage_attempts < 0:
            raise ValueError("min_rows_per_shape and coverage_attempts must be >= 0")
        if self.command_row_budget is not None and self.command_row_budget < 0:
            raise ValueError("command_row_budget must be >= 0 (0: no budget; None: derived)")
        if self.values_per_slot is not None and self.values_per_slot < 1:
            raise ValueError("values_per_slot must be at least 1 (or None: derived)")
        if self.absent_arguments not in PH.ABSENT_ARGUMENT_RULES:
            raise ValueError(f"absent_arguments must be one of {PH.ABSENT_ARGUMENT_RULES}, not {self.absent_arguments!r}")
        if self.value_wording not in PH.VALUE_WORDING_RULES:
            raise ValueError(f"value_wording must be one of {PH.VALUE_WORDING_RULES}, not {self.value_wording!r}")
        if self.command_check_extraction not in CC.EXTRACTION_RULES:
            raise ValueError(f"command_check_extraction must be one of {CC.EXTRACTION_RULES}, "
                             f"not {self.command_check_extraction!r}")
        if self.command_check_intent not in CC.INTENT_RULES:
            raise ValueError(f"command_check_intent must be one of {CC.INTENT_RULES}, not {self.command_check_intent!r}")
        if self.command_check_suspect_share is not None and not 0 < self.command_check_suspect_share <= 1:
            raise ValueError("command_check_suspect_share must be in (0, 1] (or None: the check is always applied)")
        if self.command_check_suspect_min_reads < 1:
            raise ValueError("command_check_suspect_min_reads must be at least 1")
        if self.dependency_proposals not in DEPENDENCY_RULES:
            raise ValueError(f"dependency_proposals must be one of {DEPENDENCY_RULES}, not {self.dependency_proposals!r}")
        if self.missing_shape_minimum not in MISSING_SHAPE_RULES:
            raise ValueError(f"missing_shape_minimum must be one of {MISSING_SHAPE_RULES}, "
                             f"not {self.missing_shape_minimum!r}")
        if self.required_not_given not in REQUIRED_NOT_GIVEN_RULES:
            raise ValueError(f"required_not_given must be one of {REQUIRED_NOT_GIVEN_RULES}, "
                             f"not {self.required_not_given!r}")
        if self.style_leak not in PH.STYLE_LEAK_RULES:
            raise ValueError(f"style_leak must be one of {PH.STYLE_LEAK_RULES}, not {self.style_leak!r}")
        if self.private_check_min_chars < 1:
            raise ValueError("private_check_min_chars must be at least 1")
        if self.max_example_share is not None and not 0 <= self.max_example_share <= 1:
            raise ValueError("max_example_share must be in [0, 1]")
        if self.blind_fills is not None and self.blind_fills < 1:
            raise ValueError("blind_fills must be at least 1 (or None: every fill)")
        for name in ("blind_batch_size", "command_batch_size", "variation_batch_size", "max_attempts",
                     "min_quote_observations",
                     "phrasings_per_pattern", "fills"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        for name in ("command_candidates", "max_listed_choices", "style_examples_shown",
                     "examples_shown", "sibling_commands"):
            if getattr(self, name) is not None and getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0 (or None: no limit)")
        if not 0 <= self.distractor_rate <= 1 or not 0 <= self.distractor_back_share <= 1:
            raise ValueError("distractor_rate and distractor_back_share must be in [0, 1]")
        if (self.distractors > 0) != (self.distractor_rate > 0):
            raise ValueError("distractors and distractor_rate go together: both 0 (no distractor rows) or both above 0")
        if not isinstance(self.instructions, I.Instructions):
            raise ValueError("instructions must be an instructions.Instructions object")


#: Why each default is what it is (the manifest's ``basis`` of a package default; the texts are ``report``'s).
SETTING_BASIS = R.SETTING_BASIS


# ---------------------------------------------------------------- the model, counted and capped

class _Calls:
    """The caller's ``complete`` with a count per stage, the budget and the answer log (``cache/answers.jsonl``; a rerun
    replays every answer, unreadable ones included). A call past the budget raises ``BudgetExhausted``; a prompt holding
    a private value raises ``PrivateValueInPrompt``; *ledger* gets one line per call actually made."""

    def __init__(self, complete: Callable[[str], str], budget: Optional[int], ledger: Optional[Path] = None,
                 model_id: str = "", answers: Optional[Path] = None):
        self._complete, self.budget, self.ledger, self.model_id, self.answers = complete, budget, ledger, model_id, answers
        self.counts: collections.Counter = collections.Counter()
        self.replayed: collections.Counter = collections.Counter()
        self.refused: collections.Counter = collections.Counter()
        self.refused_private: collections.Counter = collections.Counter()
        self._asked: collections.Counter = collections.Counter()
        self._lock = threading.Lock()
        self._store: dict = {}
        self._private_rx: Optional[re.Pattern] = None
        if answers is not None and answers.is_file():
            for line in answers.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    entry = json.loads(line)
                    self._store[entry["key"]] = entry["answer"]

    def set_private(self, values: Iterable[str]) -> None:
        """Harvested values no prompt may hold, matched as whole words (Unicode, case folded); held only in memory."""
        found = sorted({unicodedata.normalize("NFKC", v).casefold() for v in values if v.strip()}, key=len, reverse=True)
        self._private_rx = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, found)) + r")(?!\w)") if found else None

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def charge(self, stage: str, text: str, private: bool = True) -> None:
        """Count one call of a model the run does not call through ``bound`` (a decision model), after the same guards:
        a *text* holding a private value raises ``PrivateValueInPrompt`` (unless *private* is False: the caller's
        per-workflow permission, ``Options.decision_calibration``), a call past the budget raises ``BudgetExhausted``."""
        with self._lock:
            if private and self._private_rx is not None and self._private_rx.search(
                    unicodedata.normalize("NFKC", text).casefold()):
                self.refused_private[stage] += 1
                raise PrivateValueInPrompt(stage)
            if self.budget is not None and self.total >= self.budget:
                self.refused[stage] += 1
                raise BudgetExhausted(stage)
            self.counts[stage] += 1
            if self.ledger is not None:
                with self.ledger.open("a", encoding="utf-8") as handle:
                    handle.write(stage + "\n")

    def bound(self, stage: str) -> Callable[[str], str]:
        def complete(prompt: str) -> str:
            digest = hashlib.sha256(f"{self.model_id}\n{prompt}".encode()).hexdigest()
            with self._lock:
                key = f"{digest}#{self._asked[digest]}"
                self._asked[digest] += 1
                if key in self._store:
                    self.replayed[stage] += 1
                    return self._store[key]
                if self._private_rx is not None and self._private_rx.search(
                        unicodedata.normalize("NFKC", prompt).casefold()):
                    self.refused_private[stage] += 1
                    raise PrivateValueInPrompt(stage)
                if self.budget is not None and self.total >= self.budget:
                    self.refused[stage] += 1
                    raise BudgetExhausted(stage)
                self.counts[stage] += 1
                if self.ledger is not None:
                    with self.ledger.open("a", encoding="utf-8") as handle:
                        handle.write(stage + "\n")
            answer = self._complete(prompt)
            with self._lock:
                self._store[key] = answer
                if self.answers is not None:
                    with self.answers.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps({"key": key, "stage": stage, "answer": answer}, ensure_ascii=False) + "\n")
            return answer
        return complete


class _Cache(PH.JsonCache):
    """``phrasings.JsonCache`` with a lock: one file per stage and command, read and written from worker threads."""

    def __init__(self, path: Path):
        super().__init__(path, flush_every=10)
        self._lock = threading.RLock()

    def get(self, key):
        with self._lock:
            return super().get(key)

    def set(self, key, value):
        with self._lock:
            super().set(key, value)

    def flush(self):
        with self._lock:
            super().flush()


def _slug(command: str) -> str:
    """A file name for a qualified command name: readable part plus a digest (names may hold any character)."""
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in command)[:60]
    return f"{safe}-{hashlib.sha256(command.encode()).hexdigest()[:8]}"


# ---------------------------------------------------------------- the workflow through the framework

@dataclasses.dataclass
class Command:
    name: str
    signature: Any
    input_model: Any
    output_model: Any
    doc: str
    seeds: tuple
    planning: bool
    contexts: tuple
    fields: list = dataclasses.field(default_factory=list)
    problems: list = dataclasses.field(default_factory=list)


def load_workflow(workflow_folder: Path) -> tuple[list[Command], dict, Any]:
    """``(commands, report, routing definition)``: every command of every context of the workflow through the
    framework's routing definition (``RoutingRegistry.get_definition``), its ``Signature`` from the command's own module
    as the framework loads it, minus the framework's core commands (``workflow_agent.core_command_names``). A command
    whose file does not load is reported with the framework's error class, never silently dropped."""
    from fastworkflow import ModuleType   # noqa: PLC0415
    from fastworkflow.agent import workflow_agent   # noqa: PLC0415
    from fastworkflow.core.command_routing import RoutingRegistry   # noqa: PLC0415
    from fastworkflow.utils import python_utils   # noqa: PLC0415

    definition = RoutingRegistry.get_definition(str(workflow_folder))
    core = set(workflow_agent.core_command_names())
    contexts: dict[str, set] = collections.defaultdict(set)
    planning: set = set()
    for context in definition.contexts:
        for name in definition.get_command_names(context):
            contexts[name].add(context)
        for name in definition.get_planning_command_names(context):
            contexts[name].add(context)
            planning.add(name)
    report = {"contexts": sorted(definition.contexts), "core_left_out": sorted(n for n in contexts if n in core),
              "not_loading": {}, "no_signature": []}
    directory = definition.command_directory
    commands = []
    for name in sorted(n for n in contexts if n not in core):
        try:
            input_model = definition.get_command_class(name, ModuleType.COMMAND_PARAMETERS_CLASS)
            directory.ensure_command_hydrated(name)
            metadata = directory.get_command_metadata(name)
            report.setdefault("module_files", []).extend(
                p for p in (metadata.response_generation_module_path,
                            metadata.parameter_extraction_signature_module_path) if p)
            module = python_utils.get_module(metadata.response_generation_module_path,
                                             metadata.workflow_folderpath or str(workflow_folder))
        except Exception as error:   # noqa: BLE001  the framework's load error, reported per command
            report["not_loading"][name] = f"{type(error).__name__}: {error}"     # whole: a value, never a grouping key
            continue
        signature = getattr(module, "Signature", None) if module is not None else None
        if signature is None:
            report["no_signature"].append(name)
            continue
        commands.append(Command(name, signature, input_model, getattr(signature, "Output", None),
                                F.command_description(signature), tuple(getattr(signature, "plain_utterances", ()) or ()),
                                name in planning, tuple(sorted(contexts[name]))))
    return commands, report, definition


def make_workflow(workflow_folder: Path) -> Any:
    """A real ``fastworkflow.Workflow`` of the folder, the object the validators see at run time."""
    import fastworkflow   # noqa: PLC0415
    return fastworkflow.Workflow.create(str(workflow_folder), workflow_id_str=f"shared-utterances-{_slug(str(workflow_folder))}")


# ---------------------------------------------------------------- extraction pairs: the framework's own prompt

def _normal_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", str(text)).casefold().split())


def _demo_text(demo: Any) -> str:
    """A labelled demo's request text, normalised: the values of its input keys (``dspy.Example.inputs``)."""
    keys = list(demo.inputs().keys()) if hasattr(demo, "inputs") else []
    return _normal_text(" ".join(str(demo[k]) for k in keys))


class ExtractorParts(NamedTuple):
    """``demos``: the labelled examples the framework's extractor is shown for a command, held-out texts left out;
    ``report``: their count, how many were held out and a digest of the ones kept (in the trainset's order)."""
    demos: list
    report: dict


def _extractor_parts(input_model: Any, command: str, workflow_folder: Path,
                     heldout_texts: Sequence[str] = (), conventions: Any = None) -> ExtractorParts:
    """The demos the framework's extractor is shown for *command* (``signatures.get_trainset``), less every demo whose
    request text (``_demo_text``) contains a held-out text or is contained in one: the SAME check both views make
    (``dataset.Decontaminator``, words by *conventions*; bd fix-0iuo.24 G24) (``report["demos_heldout_removed"]``);
    ``report["demos_digest"]`` digests the demos kept."""
    get_trainset = F.framework_function("fastworkflow.parameters.signatures", "get_trainset", R.NEEDED_DEMOS)
    deco = D.Decontaminator(heldout_texts, conventions)
    trainset = get_trainset(command, str(workflow_folder))
    kept = [d for d in trainset if not (len(deco) and deco.contaminated(_demo_text(d)))]
    digest = hashlib.sha256(json.dumps([dict(d) if hasattr(d, "keys") else str(d) for d in kept], sort_keys=True,
                                       default=str, ensure_ascii=False).encode()).hexdigest()[:16]
    report = {"demos": len(kept), "demos_heldout_removed": len(trainset) - len(kept), "demos_digest": digest}
    return ExtractorParts(kept, report)


def extraction_messages(input_model: Any, command: str, workflow_folder: Path, text: str, parts=None) -> list[dict]:
    """The chat messages the framework's extractor sends for *text* (the framework's public
    ``signatures.extraction_messages``, shown the demos of *parts*)."""
    messages_of = F.framework_function("fastworkflow.parameters.signatures", "extraction_messages", R.NEEDED_PROMPT)
    parts = parts or _extractor_parts(input_model, command, workflow_folder)
    return messages_of(input_model, command, str(workflow_folder), text, parts.demos)


def stated_values(row: Mapping[str, Any]) -> dict:
    """The arguments a row's text states: its label without the arguments it leaves absent (``not_given``)."""
    absent = set(row.get("not_given") or ())
    return {k: v for k, v in (row.get("arguments") or {}).items() if k not in absent}


def extraction_target(input_model: Any, row: Mapping[str, Any]) -> tuple[str, dict]:
    """``(assistant message, values)``: the row's label as the extractor's answer, in its adapter's own output format
    (the framework's public ``signatures.extraction_answer``): ``labels.target`` of the row's stated values (every asked
    argument, its stated value or what the extractor's prompt says for it when unmentioned). The reasoning field is
    empty."""
    answer_of = F.framework_function("fastworkflow.parameters.signatures", "extraction_answer", R.NEEDED_ANSWER)
    values = L.target(input_model, stated_values(row))
    return answer_of(input_model, values), values


# ---------------------------------------------------------------- inputs: held-out file, recordings, privacy

@dataclasses.dataclass
class HeldOut:
    texts: list
    ids: dict            # {Exclusions field: [ids]}
    report: dict


def read_heldout(path: Optional[Path], text_keys: Sequence[str] = ("text",),
                 id_keys: Optional[Mapping[str, str]] = None) -> HeldOut:
    """The held-out requests of the JSON or JSON-lines file at *path*: every string under one of *text_keys* (a plain list
    of strings is a list of texts) and every id under one of *id_keys* (``{key: Exclusions field}``, the field one of
    ``HELDOUT_ID_KINDS``). ``report``: counts, and ``unexpected_keys`` (every key the file holds that is neither, names
    only). A non-empty file that yields no text and no id raises ``GenerationError``: a wrong key must never pass
    silently. Nothing is logged."""
    id_keys = dict(id_keys or {})
    bad = sorted(k for k, kind in id_keys.items() if kind not in HELDOUT_ID_KINDS)
    if bad:
        raise GenerationError(f"held-out id keys {bad} name no Exclusions field ({', '.join(HELDOUT_ID_KINDS)})")
    if path is None:
        return HeldOut([], {}, {"file": None, "texts": 0, "ids": {}})
    raw = Path(path).read_text(encoding="utf-8")
    try:
        docs = [json.loads(raw)]
    except json.JSONDecodeError:
        docs = [json.loads(line) for line in raw.splitlines() if line.strip()]
    texts: list[str] = []
    ids: dict[str, list] = collections.defaultdict(list)
    seen_keys: collections.Counter = collections.Counter()

    def walk(node, key=None):
        if isinstance(node, dict):
            for k, v in node.items():
                seen_keys[k] += 1
                walk(v, k)
        elif isinstance(node, list):
            for v in node:
                if isinstance(v, str) and key is None:
                    texts.append(v)
                else:
                    walk(v, key)
        elif key in id_keys and isinstance(node, (str, int)) and not isinstance(node, bool):
            ids[id_keys[key]].append(str(node))
        elif isinstance(node, str) and key in text_keys:
            texts.append(node)

    for doc in docs:
        walk(doc)
    texts = list(dict.fromkeys(t for t in texts if t.strip()))
    unexpected = sorted(k for k in seen_keys if k not in text_keys and k not in id_keys)
    report = {"file": str(path), "texts": len(texts), "ids": {k: len(set(v)) for k, v in ids.items()},
              "text_keys": list(text_keys), "id_keys": id_keys, "unexpected_keys": unexpected}
    if raw.strip() and not texts and not ids:
        raise GenerationError(f"the held-out file {path} holds no text under {list(text_keys)} and no id under "
                              f"{sorted(id_keys)}; keys found: {sorted(seen_keys)[:20]}")
    return HeldOut(texts, {k: sorted(set(v)) for k, v in ids.items()}, report)


def _verify_private_outputs(out: Path, allow: bool) -> dict:
    """With recordings: the output directory must be git-ignored, or in no git work tree; otherwise
    ``PrivateOutputError`` unless *allow* (recorded). Writes the privacy marker into *out* and its cache folder."""
    from . import harvest as H   # noqa: PLC0415
    ignored = H.git_ignored(out)
    state = {True: R.OUTPUTS_IGNORED, None: R.OUTPUTS_NO_TREE, False: R.OUTPUTS_TRACKED}[ignored]
    if ignored is False and not allow:
        raise PrivateOutputError(f"recordings were given and {out} is not git-ignored: every output can hold harvested "
                                 "values. Add it to .gitignore, choose another directory, or pass "
                                 "allow_unignored_outputs (recorded in the manifest).")
    for folder in (out, out / CACHE_DIR):
        H.private_dir(folder)
    return {"outputs": state, "override": bool(allow and ignored is False), "marker": H.PRIVATE_MARKER_FILE}


# ---------------------------------------------------------------- the run

@dataclasses.dataclass
class _State:
    """One command's progress through the stages."""
    command: Command
    record: dict = dataclasses.field(default_factory=dict)
    pool: Any = None
    #: The pool without harvested values: every text a model reads is filled from it (no recorded value in a prompt).
    prompt_pool: Any = None
    #: ``{phrasing id: text}``: the text the command check reads for a phrasing (filled from ``prompt_pool``).
    prompt_texts: dict = dataclasses.field(default_factory=dict)
    dependencies: dict = dataclasses.field(default_factory=dict)
    value_forms: dict = dataclasses.field(default_factory=dict)
    patterns: list = dataclasses.field(default_factory=list)
    phrasings: dict = dataclasses.field(default_factory=dict)      # pattern key -> (pattern, source, [Phrasing])
    distractors: list = dataclasses.field(default_factory=list)
    rows: list = dataclasses.field(default_factory=list)
    skips: list = dataclasses.field(default_factory=list)
    stand_ins: dict = dataclasses.field(default_factory=dict)
    implied: list = dataclasses.field(default_factory=list)
    #: ``{pattern key: [phrasing text]}``: every phrasing kept for the pattern so far (the first round and its one
    #: regeneration); a later round's repeat of one of them is removed in code (``generate``'s top-up).
    written: dict = dataclasses.field(default_factory=lambda: collections.defaultdict(list))
    #: ``{pattern key: [{"text", "reason"}]}``: what the writer stage refused for a pattern of the first round (the
    #: regeneration of a pattern that stage left empty is told these).
    writer_refused: dict = dataclasses.field(default_factory=dict)
    #: ``{pattern key: Counter(refusal identifier)}``: every refusal of the writer stage, parse refusals included (the
    #: coverage report's reason for a shape the writer never wrote).
    writer_refusals: dict = dataclasses.field(default_factory=lambda: collections.defaultdict(collections.Counter))
    #: ``{pattern key: rows}``: the written rows the per-command budget's plan gives each pattern (``budget_plan``); the
    #: writer is asked for that many (``writer_count``) and the fill takes them over the kept phrasings first
    #: (``more_fills``).
    budget_rows: dict = dataclasses.field(default_factory=dict)
    #: ``{pattern key: rows}``: the part A rows the plan gives each pattern (``agent_rows.Builder.take``).
    agent_quota: dict = dataclasses.field(default_factory=dict)
    #: ``{pattern key: phrasings}``: what the writer was asked for each pattern, first request and top-ups (round 11G).
    asked: collections.Counter = dataclasses.field(default_factory=collections.Counter)
    #: ``{phrasing id: fills made}`` (fill indices 0..n-1) of every written phrasing filled so far: its other fills are
    #: the pattern's spare rows (``spare_fills``), the material a shortfall is taken from before any writer call.
    fills_used: dict = dataclasses.field(default_factory=dict)


def _skip(state: _State, stage: str, reason: str, **detail) -> None:
    state.skips.append({"stage": stage, "reason": reason, **detail})


def _git(path: Path, *args: str) -> Optional[str]:
    try:
        out = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def package_digest() -> str:
    """A digest of the package's own source files (which code made the set)."""
    h = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def save_package_source(out: Path, digest: str) -> Path:
    """A tarball of the package's source files named by *digest* beside the run's outputs (the package is untracked in
    git, so this is how the code that made a set is recovered). Deterministic: sorted names, zero times."""
    target = out / f"package-{digest}.tar.gz"
    if target.exists():
        return target
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz", format=tarfile.PAX_FORMAT) as tar:
        for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
            data = path.read_bytes()
            info = tarfile.TarInfo(f"shared_utterances/{path.name}")
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            tar.addfile(info, io.BytesIO(data))
    target.write_bytes(buffer.getvalue())
    return target


def _framework_identity() -> dict:
    import fastworkflow   # noqa: PLC0415
    root = Path(fastworkflow.__file__).resolve().parent
    try:
        from importlib.metadata import version   # noqa: PLC0415
        ver = version("fastworkflow")
    except Exception as error:   # noqa: BLE001  reported
        ver = f"unknown ({type(error).__name__})"
    status = _git(root, "status", "--porcelain")
    return {"path": str(root), "version": ver, "commit": _git(root, "rev-parse", "HEAD"),
            "dirty": None if status is None else bool(status),
            "modified_files": None if status is None else len(status.splitlines())}


def _library_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version   # noqa: PLC0415
    out = {"python": sys.version.split()[0]}
    for name in ("dspy", "pydantic", "litellm"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def generate(workflow_folder: str | Path, out_dir: str | Path, *, complete: Callable[[str], str], model_id: str,
             recordings: Optional[str | Path] = None, heldout: Optional[str | Path] = None,
             heldout_text_keys: Sequence[str] = ("text",), heldout_id_keys: Optional[Mapping[str, str]] = None,
             options: Options = Options(), run_info: Optional[Mapping[str, Any]] = None,
             given_options: Iterable[str] = (), decision: Optional[DR.DecisionModel] = None,
             calibration: Optional[str | Path] = None) -> dict:
    """Generate the shared set for the workflow at *workflow_folder* into *out_dir*; returns the manifest.

    *complete*: the model, ``complete(prompt) -> text``. *model_id*: the model's id WITH every sampling setting (part of
    every cache key). *recordings*: the workflow's observability store (None: day zero). *heldout*: a JSON or JSON-lines
    file of held-out requests: its texts (under *heldout_text_keys*) and ids (``{key: Exclusions field}``,
    *heldout_id_keys*) are kept out of the recordings (``harvest.harvest_workflow(exclude=, heldout_texts=)``), out of
    both views, and out of the extraction pairs' demos. *run_info*: what the caller used to make *complete* (env files and
    their digests, role), recorded in the manifest. *given_options*: the ``Options`` fields the caller set explicitly.
    *decision*: a decision model (``decision_reader.DecisionModel``) for the points the caller gives to it
    (``Options.reader_*``); None: those points are read by the LLM reader, and the manifest says so. *calibration*: a
    JSON-lines file of labelled recorded training cases (``{"command", "text", "arguments"}``, an optional ``"id"``) a
    decision reader's thresholds are calibrated on, used only with ``Options.decision_calibration`` (held-out ids and
    texts never count).
    Raises ``GenerationError`` when the framework lacks the generator's contract, no command loads, or the held-out file
    yields nothing; ``PrivateOutputError`` (see the module doc)."""
    digest_at_start = package_digest()
    ins = options.instructions
    folder = Path(workflow_folder).resolve()
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / CACHE_DIR
    for stage in ("", "proposals", "dependencies"):
        (cache_dir / stage).mkdir(parents=True, exist_ok=True)
    missing = F.framework_contract_missing()
    if missing:
        raise GenerationError("the framework lacks the generator's contract: " + ", ".join(missing))
    privacy = _verify_private_outputs(out, options.allow_unignored_outputs) if recordings is not None \
        else {"outputs": R.NO_RECORDINGS}
    started = datetime.datetime.now(datetime.timezone.utc)
    ledger = cache_dir / "calls.log"
    calls = _Calls(complete, options.budget, ledger, model_id, cache_dir / "answers.jsonl")
    settings: dict = {}
    warnings: list[str] = []

    def setting(name, value, source, basis):
        settings[name] = {"value": value, "source": source, "basis": basis}

    defaults = Options()
    for f in dataclasses.fields(Options):
        value = getattr(options, f.name)
        given = f.name in set(given_options) or value != getattr(defaults, f.name)
        if isinstance(value, I.Instructions):
            value = {"language": value.language, "digest": value.digest()}
        setting(f.name, list(value) if isinstance(value, tuple) else value, CALLER if given else DEFAULT,
                R.GIVEN if given else SETTING_BASIS[f.name])
    derived = per_pattern_counts(options)
    values_per_slot = derived["values_per_slot"]
    setting("derived_counts", derived, DERIVED, R.DERIVED_COUNTS)

    commands, load_report, definition = load_workflow(folder)
    docs = {c.name: c.doc for c in commands}
    by_context: dict[str, list[str]] = collections.defaultdict(list)
    for c in commands:
        for ctx in c.contexts:
            by_context[ctx].append(c.name)
    loaded = list(commands)
    if options.commands:
        unknown = sorted(set(options.commands) - {c.name for c in commands})
        if unknown:
            raise GenerationError(f"unknown command(s): {', '.join(unknown)}")
        commands = [c for c in commands if c.name in set(options.commands)]
    if not commands:
        raise GenerationError("no command of the workflow loads: " + json.dumps(load_report))
    workflow = make_workflow(folder)
    states = {c.name: _State(c) for c in commands}
    all_names = sorted({n for ctx in definition.contexts for n in definition.get_command_names(ctx)}
                       | {c.name for c in commands})

    def context_of(c: Command) -> VP.WorkflowContext:
        siblings = sorted({n for ctx in c.contexts for n in by_context[ctx] if n != c.name})
        if options.sibling_commands is not None:
            siblings = siblings[:options.sibling_commands]
        return VP.WorkflowContext(tuple((n, docs.get(n, "")) for n in siblings))

    # -- declarations
    for state in states.values():
        c = state.command
        if c.input_model is None:
            c.fields = []
            state.record["input"] = R.NO_INPUT
            continue
        try:
            c.fields = F.read_fields(c.input_model, c.problems, ins.conventions)
        except F.DeclarationRefused as error:
            _skip(state, "declarations", R.DECLARATION_REFUSED, error=str(error))
            c.fields = None
    outputs = {c.name: c.output_model for c in commands if c.output_model is not None}

    # -- held-out file and recordings
    held = read_heldout(Path(heldout) if heldout else None, heldout_text_keys, heldout_id_keys)
    if held.report.get("unexpected_keys"):
        warnings.append(R.unexpected_keys_warning(held.report["unexpected_keys"]))
    heldout_texts = held.texts
    statistics, harvested, recordings_report = None, None, {"store": None}
    if recordings is not None:
        from . import harvest as H   # noqa: PLC0415
        private = H.private_dir(out / "private", root=out)
        extra = {}
        if options.statistics_rules:
            extra["statistics_rules"] = H.StatisticsRules(**dict(options.statistics_rules))
        run = H.harvest_workflow(recordings, folder, private, exclude=H.Exclusions.of(**held.ids),
                                 heldout_texts=heldout_texts, conventions=ins.conventions, **extra)
        statistics, harvested = run.statistics, run.harvest
        warnings += [str(w) for w in getattr(run, "warnings", ()) or ()]
        recordings_report = {"store": str(recordings), "harvest_files": sorted(Path(p).name for p in run.paths.values()),
                             "excluded_calls": statistics.get("excluded_calls", 0),
                             "excluded_by_rule": statistics.get("excluded_by_rule"),
                             "heldout": run.report.get("heldout"), "rules": run.report.get("rules"),
                             "commands_with_calls": sum(1 for v in statistics.get("commands", {}).values() if v["calls"]),
                             "privacy": run.report.get("privacy")}
        if (held.texts or held.ids) and not statistics.get("excluded_calls"):
            warnings.append(R.HELDOUT_NOT_EXCLUDED)

    # -- register and quoting: the workflow's own splitter examples decide
    style = REG.splitter_examples(folder)
    if options.register == "auto":
        variant = PH.SUBTASK if style.texts else PH.SEEDS
        setting("register_decided", variant, WORKFLOW,
                R.register_basis(len(style.texts)) if style.texts else R.REGISTER_NONE)
    else:
        variant = PH.SUBTASK if options.register == "subtask" else PH.SEEDS
        setting("register_decided", variant, CALLER, R.GIVEN)
    style_examples = style if variant == PH.SUBTASK and style.texts else ()
    quote = None
    declared_values = [str(e) for c in commands for f in (c.fields or ()) if f.is_slot for e in f.examples]
    if options.quoting == "auto" and style.texts:
        quote, quote_report = REG.quote_policy_from_examples(style, declared_values,
                                                             min_observations=options.min_quote_observations,
                                                             bounds=options.quote_length_bounds,
                                                             conventions=ins.conventions)
        setting("quoting_decided", repr(quote) if quote else None, WORKFLOW,
                json.dumps(quote_report, default=str))
    else:
        setting("quoting_decided", None, DEFAULT if options.quoting == "auto" else CALLER,
                R.QUOTING_NONE if options.quoting == "auto" else R.QUOTING_OFF)
    typed = {c.name: PH.seeds_write_typed_form(c.seeds, [f.name for f in c.fields or ()], ins.conventions)
             for c in commands}
    setting("typed_form", sorted(n for n, t in typed.items() if t), WORKFLOW, R.TYPED_FORM)
    proposal_settings = VP.ProposalSettings(count=values_per_slot, examples_shown=options.examples_shown,
                                            instructions=ins)
    from .workflow_vocabulary import text_words   # noqa: PLC0415
    public_words = frozenset(text_words(_public_text(loaded, ins, style, all_names, style_texts=False)))
    writer = PH.WriterSettings(max_listed_choices=options.max_listed_choices,
                               style_examples_shown=options.style_examples_shown, instructions=ins,
                               style_leak=options.style_leak, public_words=public_words,
                               absent_arguments=options.absent_arguments, value_wording=options.value_wording)
    setting("style_leak_public_words", len(public_words), DERIVED, R.STYLE_LEAK_PUBLIC_WORDS)

    # -- the answer targets (bd fix-0iuo.23 round 8), before any pattern is enumerated: per argument the share of rows
    # stating it (recorded, else 1 for a required argument and the day-zero rate for an optional one) and, for a
    # choice, the share of each declared value (recorded shares, else uniform). A recorded statistic moves the plan's
    # weights, never removes a declared level and never zeroes a declared value (``_answer_targets``).
    fields_by_command = {c.name: c.fields for c in commands if c.fields is not None}
    targets, target_basis = _answer_targets(fields_by_command, statistics if options.recorded_targets else None,
                                            options.day_zero_stated_rate,
                                            recorded_shares=options.recorded_choice_shares)
    # "Required argument not given" (round 11): every pattern holding a required argument absent is in the product. While
    # that argument's target is the declaration's (every row: no recorded rate below 1) such a pattern is covered but
    # never allowed to dominate: the plan gives it its minimum only, and its rows stay out of the stated-rate accounting.
    minimum_only_of = {c: frozenset(f.name for f in fs if f.required and targets.get(c, {}).get(f.name, 1.0) >= 1.0)
                       for c, fs in fields_by_command.items()}

    def minimum_only(command: str, pattern: Any) -> bool:
        """Whether *pattern* holds absent a required argument whose target is every row (``minimum_only_of``)."""
        return bool(set(P.required_absent(fields_by_command.get(command) or (), pattern)) & minimum_only_of.get(command,
                                                                                                                frozenset()))

    def is_coverage_row(row: Mapping) -> bool:
        """A row of a "required argument not given" shape (its pattern holds a required argument absent)."""
        return bool(P.required_absent(fields_by_command.get(row["command"]) or (), _pattern_of(row["pattern_key"])))

    def rate_rows(rows_: Sequence[Mapping]) -> list:
        """The rows of the stated-rate accounting: all but the rows of a minimum-only pattern."""
        return [r for r in rows_ if not minimum_only(r["command"], _pattern_of(r["pattern_key"]))]

    # -- per command: dependencies, pool, joint proposals, patterns (stage 1)
    def stage_one(state: _State) -> None:
        c = state.command
        if c.fields is None:
            return
        context = context_of(c)
        state.record["workflow_context"] = {"siblings_shown": len(context.siblings)}
        cache = cache_dir / "proposals" / f"{_slug(c.name)}.json"
        has_pair = any(f.is_slot for f in c.fields) and any(f.kind == F.CHOICE for f in c.fields)
        # A dependency the author declares (``examples_by`` names the choice) is the only one that reshapes the pool and
        # the prompts (``DEPENDENCY_RULES``); a model's reading of the declarations is asked only when the caller says so.
        declared = {f.name: f.examples_by[0] for f in c.fields if f.examples_by}
        state.dependencies = dict(declared)
        if has_pair and options.proposals and options.dependency_proposals != "off":
            try:
                deps, rec = VP.find_dependencies(c.name, c.doc, c.fields, complete=calls.bound("dependencies"),
                                                 model=model_id, context=context, ins=ins,
                                                 cache_path=cache_dir / "dependencies" / f"{_slug(c.name)}.json")
                if options.dependency_proposals == "apply":
                    state.dependencies = {**(deps or {}), **declared}
                    state.value_forms = {k: on for k, on in (rec.get("value_forms") or {}).items()
                                         if state.dependencies.get(k) == on}
                else:
                    state.record["dependencies_suggested"] = {
                        "dependencies": {k: on for k, on in sorted((deps or {}).items()) if declared.get(k) != on},
                        "value_forms": dict(sorted((rec.get("value_forms") or {}).items()))}
                if rec.get("unreadable"):
                    _skip(state, "dependencies", R.UNREADABLE)
            except CallRefused as refused:
                _skip(state, "dependencies", refused.reason)
        harvest_values = harvested.values_for(c.name) if harvested is not None else None
        pool = V.build_pool(c.fields, constraint_values=values_per_slot, outputs=outputs, harvested=harvest_values,
                            seed=options.seed)
        state.stand_ins = PR.stand_ins_for(c.fields, pool)
        by_name = {f.name: f for f in c.fields}
        proposed: dict = {}
        records: list = []
        conditional: dict = {}
        proposal_record: dict = {}
        thin_main: list = []
        if options.proposals:
            # Thinness is judged on the PUBLIC pool (no harvested value): every text a model reads is filled from it, so
            # a slot whose only values are recorded ones needs proposals for its public twins, since no prompt may hold a
            # recorded value (bd fix-0iuo.23 round 7). The proposals of a slot that the recordings already fill go to
            # the public pool only; the rows keep the recorded values as before.
            public = pool if harvest_values is None else V.build_pool(c.fields, constraint_values=values_per_slot,
                                                                      outputs=outputs, seed=options.seed)
            thin = sorted(n for n in public.needs_proposals(c.fields) if n not in state.dependencies)
            thin_main = [n for n in thin if n in pool.needs_proposals(c.fields)]
            if thin:
                try:
                    found, rec = VP.suggest_records(c.name, c.doc, [by_name[n] for n in thin], c.fields,
                                                    complete=calls.bound("proposals"), model=model_id,
                                                    settings=proposal_settings, context=context, cache_path=cache)
                except CallRefused as refused:
                    _skip(state, "proposals", refused.reason, arguments=thin)
                    found, rec = [], {}
                if rec.get("unreadable"):
                    _skip(state, "proposals", R.UNREADABLE, arguments=thin)
                kept_records, refused_by_validation = [], 0
                for record in found:
                    ok = True
                    if options.validate and c.input_model is not None:
                        for name, value in record.items():
                            good, _ = PR.valid_values(c.input_model, c.name, c.fields, by_name[name],
                                                      [V.PoolValue(value, V.PROPOSED)], stand_ins=state.stand_ins,
                                                      workflow=workflow)
                            ok = ok and bool(good)
                    if ok:
                        kept_records.append(record)
                    else:
                        refused_by_validation += 1
                records = [{n: V.PoolValue(v, V.RECORD) for n, v in r.items()} for r in kept_records]
                for n in thin:
                    proposed[n] = [r[n] for r in kept_records if n in r]
                proposal_record = {"joint_arguments": thin, "records_asked": values_per_slot,
                                   "public_only_arguments": [n for n in thin if n not in thin_main],
                                   "records_kept": len(kept_records),
                                   "records_refused": {**(rec.get("refused") or {}),
                                                       "refused_by_validation": refused_by_validation}}
            for slot, on in sorted(state.dependencies.items()):
                if slot not in by_name or on not in by_name or not by_name[on].choices:
                    continue
                lists = {}
                for value in by_name[on].choices:
                    try:
                        values, rec = VP.suggest_conditional(c.name, c.doc, by_name[slot], by_name[on], str(value),
                                                             c.fields, complete=calls.bound("proposals"),
                                                             model=model_id, settings=proposal_settings,
                                                             context=context, cache_path=cache)
                    except CallRefused as refused:
                        _skip(state, "proposals", refused.reason, argument=slot, on=f"{on}={value}")
                        continue
                    refusals = proposal_record.setdefault("conditional_refused", collections.Counter())
                    refusals.update(rec.get("refused") or {})
                    proposed_values = [V.PoolValue(v, V.PROPOSED) for v in values]
                    kept, _ = PR.valid_values(c.input_model, c.name, c.fields, by_name[slot], proposed_values,
                                              given={on: value}, stand_ins=state.stand_ins, workflow=workflow) \
                        if options.validate and c.input_model is not None else (proposed_values, [])
                    refusals["refused_by_validation"] += len(proposed_values) - len(kept)
                    if kept:
                        lists[str(value)] = kept
                if lists:
                    conditional[slot] = (on, lists)
        if proposal_record:
            state.record["proposals"] = proposal_record
        main_proposed = {n: v for n, v in proposed.items() if harvest_values is None or n in thin_main}
        pool = V.build_pool(c.fields, constraint_values=values_per_slot, outputs=outputs, proposed=main_proposed,
                            harvested=harvest_values, seed=options.seed)
        pool.records = list(records) if harvest_values is None else \
            [p for p in ({n: v for n, v in r.items() if n in thin_main} for r in records) if p]
        V.merge_conditional(pool, conditional)
        if harvested is not None:
            from . import harvest as H   # noqa: PLC0415
            V.merge_conditional(pool, H.harvested_conditional(c.fields, harvested.conditional_for(c.name)))
        state.pool = state.prompt_pool = pool
        if harvested is not None:
            state.prompt_pool = V.build_pool(c.fields, constraint_values=values_per_slot, outputs=outputs,
                                             proposed=proposed, seed=options.seed)
            state.prompt_pool.records = list(records)
            V.merge_conditional(state.prompt_pool, conditional)
        state.stand_ins = PR.stand_ins_for(c.fields, pool)
        dependent_absent = _absent_choice_gaps(pool)
        state.record["pool"] = {"by_tier": pool.by_tier(), "notes": {k: list(v) for k, v in sorted(pool.notes.items())},
                                "thin": pool.thin(),
                                "joint_records": len(records), "absent_choice_without_default_values": dependent_absent}
        report: dict = {}
        patterns = P.enumerate_patterns(c.fields, seed=options.seed, drop_null_required=options.drop_null_required,
                                        max_patterns=options.max_patterns, report=report)
        kept, _probes, counts = PR.probe_all(c.input_model, c.name, c.fields, patterns, pool,
                                             stand_ins=state.stand_ins, workflow=workflow, seed=options.seed,
                                             value_forms=state.value_forms, fills=options.fills) \
            if c.input_model is not None and options.validate else (patterns, {}, collections.Counter())
        state.patterns = kept
        state.record["patterns"] = {"enumerated": len(patterns), "kept": len(kept), "plan": report,
                                    "probe": dict(counts)}
        if len(kept) < len(patterns):
            _skip(state, "patterns", R.PROBE_EMPTY, count=len(patterns) - len(kept))
        if options.implied_share > 0:
            state.implied = P.implied_sources(c.fields, kept, PH.conditional_index(pool))
        state.record["implied"] = P.implied_report(c.fields, PH.conditional_index(pool))

    _run_parallel(stage_one, list(states.values()), options.workers)
    private_check: dict = {"rule": R.PRIVATE_PUBLIC_RULE, "min_chars": options.private_check_min_chars}
    if harvested is not None:
        candidates = _private_values(states, options.private_check_min_chars)
        public = _public_values(candidates, _public_text(loaded, ins, style, all_names))
        calls.set_private(candidates - public)
        private_check.update({"harvested_values_checked": len(candidates) - len(public),
                              "exempted_as_public": len(public)})

    # -- the plan of phrasings per pattern (before any phrasing is written): every pattern its minimum, the rest of the
    # total by the targets (recorded) or uniform
    recorded = any(b.get("recorded") for per in target_basis.values() for b in per.values())
    setting("stated_rate_target", {c: dict(sorted(v.items())) for c, v in sorted(targets.items())},
            RECORDINGS if recorded else DEFAULT,
            R.TARGET_RECORDED if recorded else R.target_basis(options.day_zero_stated_rate))
    setting("answer_target_basis", {c: dict(sorted(v.items())) for c, v in sorted(target_basis.items())},
            RECORDINGS if recorded else DEFAULT, R.TARGET_RECORDED if recorded
            else R.target_basis(options.day_zero_stated_rate))
    plans: dict[str, dict] = {}
    agent_plans: dict[str, dict] = {}
    for name, state in states.items():
        if state.command.fields is None or not state.patterns:
            continue
        minimum = [p.key() for p in state.patterns if minimum_only(name, p)]
        counts, plan = plan_phrasings(state.command.fields, state.patterns, targets.get(name, {}),
                                      derived["phrasings_per_pattern"] * len(state.patterns), options.fills,
                                      min_rows=options.min_rows_per_shape, minimum_only=minimum)
        plans[name] = counts
        state.record["plan"] = plan
        # Part A follows the SAME rule (round 11 fix 1, owner's decision of 2026-11-25): the same plan over the
        # patterns an agent row can be built for, each agent row one text of one row (fills 1), the same mean per
        # pattern, the same minimum-only shapes held at their minimum
        if options.agent_rows and state.command.input_model is not None:
            eligible = [p for p in state.patterns if AR.eligible(state.command.fields, p)]
            if eligible:
                agent_plans[name], state.record["agent_plan"] = plan_phrasings(
                    state.command.fields, eligible, targets.get(name, {}),
                    derived["phrasings_per_pattern"] * len(eligible), 1, min_rows=options.min_rows_per_shape,
                    minimum_only=[k for k in minimum if k in {p.key() for p in eligible}])

    # -- the per-command row budget (round 11 fix 2, owner's decision of 2026-11-25, option b): every command the same
    # most planned rows, written and part A together, each pattern's minimum first (budget_plan). Round 11G: it decides
    # what the writer is asked (writer_count: one phrasing per planned row, never more than the plan without a budget;
    # none for a pattern planned no row), what is filled and read, and how many part A rows are built
    unbudgeted = {name: sum(plans[name][p.key()] * rows_per_phrasing(p, options.fills) for p in states[name].patterns)
                  + sum((agent_plans.get(name) or {}).values()) for name in plans}
    budget_value, budget_source, budget_basis = command_budget(options.command_row_budget, unbudgeted)
    setting("command_row_budget_used", budget_value, budget_source, budget_basis)
    budget_report: dict = {"budget": budget_value, "planned_rows_without_budget": sum(unbudgeted.values()),
                           "commands": len(unbudgeted)}
    for name in plans:
        state = states[name]
        minimum = [p.key() for p in state.patterns if minimum_only(name, p)]
        state.budget_rows, state.agent_quota, state.record["budget"] = budget_plan(
            state.command.fields, state.patterns, targets.get(name, {}), plans[name], agent_plans.get(name) or {},
            budget_value, options.fills, min_rows=options.min_rows_per_shape, minimum_only=minimum,
            missing_shape=options.missing_shape_minimum)
    budget_report.update({
        "planned_rows": sum(s.record["budget"]["planned_rows"]["total"] for n, s in states.items() if n in plans),
        "commands_cut": sorted(n for n in plans if states[n].record["budget"]["binding"]),
        "commands_minimums_over_budget": sorted(n for n in plans
                                                if states[n].record["budget"]["minimums_exceed_budget"])})

    # -- the ONE example request each writer's call is shown (round 11): a seed utterance, rotating through the unused
    # ones first and preferring one that writes no argument the pattern holds absent (judged in code against the
    # argument's names and the PUBLIC pool's values, so no recorded value reaches the prompt), else the docstring's first
    # sentence; chosen in the plan's order so the choice is deterministic
    examples: dict[tuple, Optional[PH.Example]] = {}
    example_counts: dict[str, collections.Counter] = {}
    for name, state in sorted(states.items()):
        c = state.command
        if c.fields is None:
            continue
        used: dict = {}
        values = _pool_values_by_argument(state.prompt_pool)
        for pattern in [*state.patterns, *(src.pattern for src in state.implied)]:
            if (name, pattern.key()) not in examples:
                examples[(name, pattern.key())] = PH.choose_example(c.fields, pattern, c.seeds, c.doc, values, used,
                                                                    ins.conventions)
        found = [examples[(name, p.key())] for p in state.patterns]
        example_counts[name] = collections.Counter(
            "none" if e is None else R.EXAMPLE_LEAVE_OUT.format(source=e.source) if e.leave_out else e.source
            for e in found)
        state.record["examples"] = {"by_source": dict(example_counts[name]), "seeds": len(c.seeds),
                                    "seeds_used": len(used)}

    # -- phrasings, in rounds across commands so a budget is spread over every command (stage 2)
    phrase_options = dict(variant=variant, style_examples=style_examples, command_names=all_names,
                          settings=writer, max_attempts=options.max_attempts)

    def options_for(command: str, pattern: Any) -> dict:
        """``phrase_options`` for one pattern: its example request, and the required arguments it holds absent named as
        unsaid when ``required_not_given`` is ``named`` (``phrasings.WriterSettings.unsaid``)."""
        unsaid = tuple(P.required_absent(fields_by_command.get(command) or (), pattern)) \
            if options.required_not_given == "named" else ()
        out = {**phrase_options, "example": examples.get((command, pattern.key()))}
        return {**out, "settings": dataclasses.replace(writer, unsaid=unsaid)} if unsaid else out
    caches: dict[str, dict[str, _Cache]] = collections.defaultdict(dict)
    cache_lock = threading.Lock()

    def cache_for(stage: str, command: str) -> _Cache:
        with cache_lock:
            if stage not in caches[command]:
                (cache_dir / stage).mkdir(exist_ok=True)
                caches[command][stage] = _Cache(cache_dir / stage / f"{_slug(command)}.json")
            return caches[command][stage]

    def phrase_one(task) -> None:
        state, pattern, source, count = task
        c = state.command
        key = pattern.key() if source is None else f"implied:{pattern.key()}"
        # a run with no budget (or a larger one) asked this same prompt for the plan's count: a cached answer of it
        # serves this request by its first lines, with no call (phrasings.phrase(longer=)); never a halved part (its
        # parent's lines kept nothing, so a longer answer's lines would keep nothing again)
        longer = plans.get(c.name, {}).get(pattern.key()) if source is None else None
        state.asked[key] += count

        def ask(first: int, lines: int, part: bool):
            found_, rec_ = PH.phrase(c.name, c.doc, c.fields, pattern, c.seeds,
                                     complete=calls.bound(SPLIT_STAGES["phrasings"] if part else "phrasings"),
                                     model=model_id, cache=cache_for("phrasings", c.name), count=lines, first=first,
                                     dependencies=state.dependencies, typed=typed[c.name],
                                     longer=longer if not part and longer and longer > lines else None,
                                     **options_for(c.name, pattern))
            return found_, rec_
        found, recs = split_parts(state, key, "phrasings", count,
                                  *ask_halving(ask, count, refusals=(CallRefused,), halve_on=(PrivateValueInPrompt,)))
        if not recs:
            return
        refused = [r for rec in recs for r in rec.get("refused", ())]
        state.phrasings[key] = (pattern, source, found)
        state.written[key] += [ph.text for ph in found]
        state.writer_refused[key] = [{"text": r["text"], "reason": r.get("reason", "?")} for r in refused
                                     if r.get("text") and r.get("reason") not in PH.PARSE_REFUSALS]
        state.writer_refusals[key].update(str(r.get("reason", "?")) for r in refused)
        stats = state.record.setdefault("phrasings", {"asked": 0, "kept": 0, "refused": collections.Counter(),
                                                      "served_from_longer": 0, "refusals_unplaced": 0})
        stats["asked"] += count
        stats["kept"] += len(found)
        stats["refused"].update(r.get("reason", "?") for r in refused)
        stats["served_from_longer"] += any(bool(rec.get("served_from")) for rec in recs)
        stats["refusals_unplaced"] += sum(rec.get("refusals_unplaced", 0) for rec in recs)
        if not found:
            _skip(state, "phrasings", R.NO_PHRASING_KEPT, pattern=pattern.key())

    rounds: list = []
    todo_of = {name: [(p, None, writer_count(s.budget_rows.get(p.key(), 0), plans.get(name, {}).get(p.key(), 0)))
                      for p in s.patterns]
               + [(src.pattern, src, derived["implied_phrasings"]) for src in s.implied]
               for name, s in states.items()}
    todo_of = {name: [t for t in todo if t[2] > 0] for name, todo in todo_of.items()}
    width = max((len(t) for t in todo_of.values()), default=0)
    for i in range(width):
        for name, state in states.items():
            if i < len(todo_of[name]):
                rounds.append((state, *todo_of[name][i]))
    _run_parallel(phrase_one, rounds, options.workers)

    # -- distractor clauses (optional)
    if options.distractors > 0:
        def distract(state: _State) -> None:
            c = state.command
            try:
                found, rec = PH.write_distractors(c.name, c.doc, c.fields, c.seeds, complete=calls.bound("distractors"),
                                                  model=model_id, cache=cache_for("distractors", c.name),
                                                  count=options.distractors, variant=variant,
                                                  style_examples=style_examples,
                                                  forbidden=_pool_texts(state.prompt_pool),
                                                  max_attempts=options.max_attempts, settings=writer)
            except CallRefused as refused:
                _skip(state, "distractors", refused.reason)
                return
            state.distractors = [d.text.replace("{" + PH.DISTRACTOR_SLOT + "}", "{v}") for d in found]
            state.record["distractors"] = {"kept": len(found), "refused": len(rec.get("refused", ()))}
        _run_parallel(distract, list(states.values()), options.workers)

    # -- the readers of the second verification step (round 11): per decision point the LLM blind reader or a decision
    # model; a decision model's thresholds are the caller's, else calibrated on recorded training cases when the caller
    # turns calibration on for this workflow, else the neutral majority rule
    readers = {DR.ABSENT_POINT: options.reader_absent, DR.CHOICE_POINT: options.reader_choice,
               DR.FLAG_POINT: options.reader_flag}
    reader_report: dict = {"asked": dict(readers)}
    if any(r == DR.DECISION for r in readers.values()) and decision is None:
        warnings.append(R.NO_DECISION_MODEL)
        reader_report["fallback"] = R.NO_DECISION_MODEL
        readers = {p: DR.LLM for p in readers}
    reader_report["used"] = dict(readers)
    llm_points = {p for p, r in readers.items() if r == DR.LLM}
    decision_points = {p for p, r in readers.items() if r == DR.DECISION}
    decision_cache = _Cache(cache_dir / "decision.json")
    thresholds = {p: DR.NEUTRAL_THRESHOLD for p in decision_points}
    threshold_basis = {p: R.DECISION_NEUTRAL for p in decision_points}
    calibration_report: dict = {"enabled": options.decision_calibration, "file": str(calibration) if calibration else None}
    if decision_points:
        if options.decision_thresholds is not None:
            for point, t in options.decision_thresholds:
                if point in decision_points:
                    thresholds[point], threshold_basis[point] = float(t), R.GIVEN
        elif options.decision_calibration and calibration:
            cases, cal_counts = _calibration_cases(Path(calibration), held)
            calibration_report.update(cal_counts)
            specs = {c.name: (c.fields, c.input_model, DR.job_of(c.doc, ins.conventions)) for c in loaded
                     if c.fields and c.input_model is not None}
            cal_reader = DR.Reader(decision, decision_points, {}, cache=decision_cache,
                                   charge=lambda stage, text: calls.charge("calibration", text, private=False), ins=ins)
            try:
                rows_by_point = DR.calibration_rows(cal_reader, cases, specs)
            except CallRefused as refused:
                rows_by_point = {}
                calibration_report["stopped"] = refused.reason
            calibration_report["points"] = {}
            for point in sorted(decision_points):
                best = DR.choose_threshold(rows_by_point.get(point) or ())
                calibration_report["points"][point] = best
                if best is not None:
                    thresholds[point], threshold_basis[point] = best["threshold"], R.DECISION_CALIBRATED
            calibration_report["calls"] = dict(cal_reader.stats)
        elif options.decision_calibration:
            calibration_report["skipped"] = R.CALIBRATION_NO_FILE
    reader_report.update(thresholds=thresholds, threshold_basis=threshold_basis, calibration=calibration_report)
    decider = DR.Reader(decision, decision_points, thresholds, cache=decision_cache,
                        charge=lambda stage, text: calls.charge(stage, text), ins=ins,
                        refusals=(PrivateValueInPrompt,)) if decision_points else None

    # -- fill, then the two verification steps of every kept fill (stage 3): the code check, then the reader(s)
    pool_pairs: dict[str, list] = {n: _pool_pairs(s.pool) for n, s in states.items()}

    def fill_phrasings(state: _State, pattern, source, found, counts,
                       indices_of: Optional[Mapping[str, Sequence[int]]] = None) -> list[tuple[Any, list, list]]:
        """``[(phrasing, rows, prompt rows)]``: the fills of each phrasing (*indices_of*: ``{phrasing id: fill
        indices}``, ``more_fills``; a phrasing not in it is not filled; None: every fill), from the pool and from the
        prompt pool. The fills made are recorded in ``state.fills_used``."""
        c = state.command
        side = _side_values(states, c.name, options.side_values_per_field) if state.distractors else ()
        out_rows = []
        for phrasing in found:
            intent_only = []
            if phrasing.intent_only:
                intent_only.append(R.FREE_ARGUMENTS)
            if c.input_model is None:
                intent_only.append(R.NO_EXTRACTION)
            indices = None if indices_of is None else list(indices_of.get(phrasing.id, ()))
            if indices is not None and not indices:
                continue
            per = rows_per_phrasing(pattern, options.fills)
            if source is None:
                state.fills_used[phrasing.id] = max([state.fills_used.get(phrasing.id, 0),
                                                     *(i + 1 for i in (range(per) if indices is None else indices))])
            common = dict(fills=options.fills, seed=options.seed, stand_ins=state.stand_ins, workflow=workflow,
                          **({} if indices is None else {"fill_indices": indices}),
                          quote=quote, style=variant, intent_only=tuple(intent_only),
                          validate_rows=options.validate and c.input_model is not None,
                          example_share=options.max_example_share, conventions=ins.conventions)

            def fill_from(pool, **more):
                if source is None:
                    return FL.fill_phrasing(c.name, c.input_model, c.fields, pattern, phrasing, pool, **common, **more)
                return FL.fill_implied(c.name, c.input_model, c.fields, source, phrasing, pool,
                                       weights=_choice_weights(statistics, c.name, source.choice), **common, **more)
            rows, got = fill_from(state.pool, side_values=side, distractor_phrasings=state.distractors,
                                  distractor_rate=options.distractor_rate,
                                  distractor_back_share=options.distractor_back_share)
            counts.update(got)
            prompt_rows = rows if state.prompt_pool is state.pool else fill_from(state.prompt_pool)[0]
            prompt_plain = [r for r in prompt_rows if r.kind == "plain"]
            if prompt_plain:            # the command check reads a phrasing's FIRST filled text, whatever is filled later
                state.prompt_texts.setdefault(phrasing.id, prompt_plain[0].text)
            out_rows.append((phrasing, rows, prompt_plain))
        return out_rows

    def code_check(state: _State, rows: Iterable[Any], stats) -> None:
        """The first verification step of every row (``verify.code_check``): a row that fails is marked unusable for
        extraction (``report.CODE``, the argument names only) and is not read."""
        for r in rows:
            if r.kind == AR.KIND:
                continue
            found = VF.code_check(r.text, r.written, pool_pairs.get(state.command.name, ()))
            if found is None:
                continue
            reason = R.code_failed(found)
            r.extraction_unusable = list(dict.fromkeys([*r.extraction_unusable, reason]))
            r.blind_check = {"reader": R.CODE, "ok": False, "code": found}
            stats[R.CODE_MISSING if found["missing"] else R.CODE_OTHER] += r.kind != "distractor"

    def read_fills(state: _State, filled_by, stats, reader: str = "a") -> dict:
        """``{id(row): verdict or reason}`` for every row of *filled_by* (``[(pattern, [(phrasing, rows, prompt rows)])]``,
        every pattern of one command) the code check passed (and its distractor variants): the reading of the prompt-pool
        twin of each fill (the same fill index; with no recordings the row itself), by the LLM blind reader at its
        decision points and by the decision reader at its own. The LLM reader reads the requests of the whole COMMAND in
        one ``B.check`` (round 11, owner's option B): its batches of ``blind_batch_size`` take requests of several
        patterns, in pattern order then phrasing and fill order, so a pattern with few requests does not cost a call of
        its own. Each result is keyed and cached per request (``B.reading_key``) and judged against its own pattern; only
        the requests with no cached result are batched (round 11J), so batching changes which requests share a call and
        nothing else, and a request added to a command is asked alone with the other new ones. A request whose prompt the
        private-value check refuses is asked alone and, if refused again, gets a ``refused`` verdict
        (``B.check(refusals=)``); every other request keeps its reading. A budget stop leaves the requests not yet read
        ``not read`` (``B.check(stops=)``) and keeps every reading made."""
        c = state.command
        checked = [f for f in c.fields if not f.classifier_decides]
        items, owners, twins, pattern_of = [], {}, {}, {}
        out: dict[int, Any] = {}
        by_point = {f.name: (lambda lv: DR.point_of(f, lv)) for f in checked}
        for pattern, phrasing, rows, prompt_plain in ((p, *f) for p, filled in filled_by for f in filled):
            groups: list[list] = []
            for r in rows:
                if r.kind != "distractor" or not groups:
                    groups.append([r])
                else:
                    groups[-1].append(r)
            for k, group in enumerate(groups):
                if (group[0].blind_check or {}).get("reader") == R.CODE:
                    continue                    # the code check refused it: not read
                if options.blind_fills is not None and k >= options.blind_fills:
                    for r in group:
                        out[id(r)] = R.not_read(f"blind_fills={options.blind_fills}")
                    continue
                if k >= len(prompt_plain):
                    for r in group:
                        out[id(r)] = R.NOT_READ_NO_TWIN
                    continue
                twin = prompt_plain[k]
                twin_pattern = P.Pattern.from_key(twin.pattern_key)
                points = {n: by_point[n](lv) for n, lv in twin_pattern.levels if n in by_point}
                unchecked = tuple(dict.fromkeys([*phrasing.free, *(n for n, pt in points.items()
                                                                   if pt is None or pt not in llm_points)]))
                item = B.BlindItem(f"{phrasing.id}#{k}", phrasing.text, twin.text, twin_pattern,
                                   implied=tuple(twin.implied), unchecked=unchecked)
                owners[item.id] = group
                twins[item.id] = (twin, phrasing)
                pattern_of[item.id] = pattern
                if any(f.name not in unchecked for f in checked):
                    items.append(item)
                else:
                    out_ok = {"ok": True, "answers": {}, "mismatches": [], "llm": R.NOTHING_TO_READ}
                    for r in group:
                        out[id(r)] = out_ok
        verdicts: dict = {}
        if items:
            stage = "blind_check" if reader == "a" else "second_reader"
            verdicts, st = B.check(c.name, c.doc, checked, items, complete=calls.bound(stage), model=model_id,
                                   cache=cache_for("blind_check", c.name), reader=reader,
                                   batch_size=options.blind_batch_size, max_attempts=options.max_attempts, ins=ins,
                                   refusals=(PrivateValueInPrompt,), stops=(CallRefused,),
                                   reread=B.misread_declared_word(checked) if reader == "a" else None)
            stats.update({f"{reader}:{k}": v for k, v in st.items() if isinstance(v, int)})
            stopped_patterns: dict = {}
            for item in items:
                v = verdicts.get(item.id) or {"ok": False, "unanswered": True, "mismatches": []}
                if v.get("stopped"):            # the budget stopped the reading before this request: not read
                    stopped_patterns.setdefault(pattern_of[item.id].key(), v["stopped"])
                    v = R.not_read(v["stopped"])
                for r in owners[item.id]:
                    out[id(r)] = v
            for key, reason in stopped_patterns.items():
                _skip(state, stage, reason, pattern=key)
        if decider is not None and reader == "a" and c.input_model is not None:
            job = DR.job_of(c.doc, ins.conventions)
            tally: dict = {}                    # THIS command's decision counts (the reader's stats run over the run)
            for item_id, group in owners.items():
                first = out.get(id(group[0]))
                if not (isinstance(first, dict) and first.get("ok")):
                    continue                    # not read, or already refused by the LLM reader
                twin, phrasing = twins[item_id]
                try:
                    found = decider.read(twin.text, checked, P.Pattern.from_key(twin.pattern_key), c.input_model, job,
                                         implied=twin.implied, unchecked=phrasing.free, tally=tally)
                except CallRefused as refused:
                    for r in group:
                        out[id(r)] = {"ok": False, "answers": None, "refused": True, "mismatches": []} \
                            if refused.reason == R.PRIVATE else R.not_read(refused.reason)
                    continue
                if not found["ok"]:
                    v = {"ok": False, "answers": first.get("answers"), "decision": found["scores"],
                         "mismatches": [{"argument": m["argument"], "expected": [m["point"]], "answered": m["score"],
                                         "slot": m["point"] == DR.ABSENT_POINT} for m in found["mismatches"]]}
                    for r in group:
                        out[id(r)] = v
            stats.update({f"decision:{k}": v for k, v in tally.items()})
        return out

    def mark(rows: Iterable[Any], verdicts: Mapping[int, Any], stats, label: str, fields: Sequence[Any] = ()) -> int:
        """Mark each row the reading did not pass as unusable for extraction, with ONE reason: misread (the names of
        the arguments read differently, and what the LLM reader read for each: ``_declared_reading``), unanswered (no
        reading: a generator-side failure), refused (its request's prompt was not sent) or not read (why); returns how
        many plain fills passed. A row the code check refused keeps that mark. *fields*: the command's."""
        by_name = {f.name: f for f in fields}
        passed = 0
        for r in rows:
            if (r.blind_check or {}).get("reader") == R.CODE:
                continue
            v = verdicts.get(id(r))
            ok = bool(isinstance(v, dict) and v.get("ok"))
            r.blind_check = {"reader": label, "ok": ok}
            if ok:
                passed += r.kind != "distractor"
                continue
            if isinstance(v, dict) and v.get("refused"):
                r.blind_check["refused"] = True
                kind = R.REFUSED_READ
                reason = f"{label}: {kind}"
            elif isinstance(v, dict) and v.get("unanswered"):
                r.blind_check["unanswered"] = True
                kind = R.UNANSWERED
                reason = f"{label}: {kind}"
            elif isinstance(v, dict):
                names = sorted({m.get("argument", "*") for m in v.get("mismatches", ())})
                r.blind_check["misread"] = names
                if v.get("decision") is not None:
                    r.blind_check["decision"] = True
                else:
                    r.blind_check["read"] = {m["argument"]: _declared_reading(by_name.get(m["argument"]), m)
                                             for m in v.get("mismatches", ()) if m.get("argument") in by_name}
                kind = R.MISREAD
                reason = f"{label}: {R.MISREAD} {', '.join(names)}"
            else:
                r.blind_check["not_read"] = str(v)
                kind = R.NOT_READ
                reason = f"{label}: {v}" if v else f"{label}: {R.NOT_READ}"
            stats[f"{label}: {kind}"] += r.kind != "distractor"
            r.extraction_unusable = list(dict.fromkeys([*r.extraction_unusable, reason]))
        return passed

    def verify(state: _State, filled_by, blind_stats) -> list:
        """Both verification steps of *filled_by* (``[(pattern, [(phrasing, rows, prompt rows)])]``, one command's
        patterns); returns its rows in that order."""
        rows = [r for _, filled in filled_by for _, rs, _ in filled for r in rs]
        code_check(state, rows, blind_stats)
        if options.blind_check and rows:
            verdicts = read_fills(state, filled_by, blind_stats)
            blind_stats[R.FILLS_PASSED] += mark(rows, verdicts, blind_stats, R.BLIND, state.command.fields or ())
            if options.second_reader:
                first_ok = [r for r in rows if not any(u.startswith((R.BLIND, R.CODE)) for u in r.extraction_unusable)]
                keep = {id(r) for r in first_ok}
                keep_by = [(p, [(ph, [r for r in rs if id(r) in keep], pp) for ph, rs, pp in filled])
                           for p, filled in filled_by]
                verdicts = read_fills(state, keep_by, blind_stats, reader="b")
                blind_stats[R.SECOND_PASSED] += mark(first_ok, verdicts, blind_stats, R.SECOND,
                                                     state.command.fields or ())
        return rows

    def fill_and_verify(state: _State, work: Sequence[tuple], record: str = "") -> list[dict]:
        """Fill *work* (``[(pattern, source, phrasings, indices_of)]``, ``fill_phrasings``), then verify the rows of
        every pattern together (``verify``: the readers read the command's requests in shared batches). A row whose text
        repeats one its pattern already has is not made again. The rows are added to ``state.rows`` and returned. The
        counts go to ``state.record[record + "blind_check"]`` and ``[record + "fill"]`` (added to what is there)."""
        fill_counts = collections.Counter(state.record.get(record + "fill") or {})
        blind_stats = collections.Counter(state.record.get(record + "blind_check") or {})
        have = {(r["pattern_key"], r["text"]) for r in state.rows}
        filled_by = []
        for pattern, source, found, indices_of in work:
            filled = fill_phrasings(state, pattern, source, found, fill_counts, indices_of)
            if have:
                filled = [(ph, [r for r in rs if (r.pattern_key, r.text) not in have], pp) for ph, rs, pp in filled]
            filled_by.append((pattern, filled))
        rows = verify(state, filled_by, blind_stats)
        made = [dataclasses.asdict(r) if dataclasses.is_dataclass(r) else dict(r) for r in rows]
        state.rows += made
        state.record[record + "blind_check"] = dict(blind_stats)
        state.record[record + "fill"] = dict(fill_counts)
        return made

    def first_fill(state: _State) -> None:
        """The first fill of every phrasing the writer kept: a pattern's planned rows (``state.budget_rows``) over its
        phrasings first, then their fills (``more_fills``); an implied pattern's phrasings every fill."""
        work = []
        for key, (pattern, source, found) in sorted(state.phrasings.items()):
            indices_of = None
            if source is None:
                indices_of = more_fills({ph.id: 0 for ph in found}, state.budget_rows.get(key, 0),
                                        rows_per_phrasing(pattern, options.fills), _fill_seed(options.seed,
                                                                                              state.command.name, key))
            work.append((pattern, source, found, indices_of))
        fill_and_verify(state, work)

    _run_parallel(first_fill, list(states.values()), options.workers)

    # -- the shortfall (round 11G): a pattern whose usable rows fall below its planned rows takes the rest from its own
    # kept phrasings' other fills first (no writer call), then the coverage loop asks the writer for the shortfall
    # only, up to coverage_attempts times, then the re-plan gives what is still missing to the other patterns of the
    # command that have rows to spare; drops are reported per shape and stage, the rows per command (fill_report)
    unstated_flags = {c: [f.name for f in fs if f.classifier_decides] for c, fs in fields_by_command.items()}
    required_choices = {c: F.null_required_choices(fs) for c, fs in fields_by_command.items()} \
        if options.drop_null_required else {}

    def usable_rows(rows_: Sequence[Mapping]) -> list:
        """The rows of *rows_* that are extraction rows before the command check and sampling (``dataset``)."""
        return D.usable_for_extraction(rows_, unstated_flags=unstated_flags, required_choices=required_choices,
                                       keep_unvalidated=options.keep_unvalidated, conventions=ins.conventions)[0]

    def usable_written(state: _State) -> collections.Counter:
        """``{pattern key: usable written rows}``, the rows its plan counts (``budget_rows``): the plain rows of each
        pattern that are extraction rows before the command check (``usable_rows``), or, for a row that is an intent
        row by construction (its command has no ``Input`` or a required argument no value can be written for, or its
        phrasing states free arguments), one no check refused (the blind check, which then reads nothing it cannot)."""
        c = state.command
        by_construction = c.input_model is None or bool(_required_unsupported(c.fields or ()))
        free = {ph.id for _p, s, found in state.phrasings.values() if s is None for ph in found if ph.intent_only}
        usable = {D.row_id(r) for r in usable_rows(state.rows)}
        return collections.Counter(
            r["pattern_key"] for r in state.rows if not r.get("phrased_as") and r.get("kind", "plain") == "plain"
            and (D.row_id(r) in usable or ((by_construction or r.get("phrasing_id") in free)
                                           and (r.get("blind_check") or {}).get("ok", True))))

    def spare(state: _State, key: str) -> int:
        """The rows *key*'s kept phrasings can still give (``spare_fills``)."""
        entry = state.phrasings.get(key)
        if entry is None or entry[1] is not None:
            return 0
        return spare_fills([ph.id for ph in entry[2]], state.fills_used, rows_per_phrasing(entry[0], options.fills))

    def give_more(state: _State, wants: Mapping[str, int], record: str) -> collections.Counter:
        """Fill *wants* (``{pattern key: rows}``) more rows from each pattern's kept phrasings' other fills
        (``more_fills``: phrasings first), verify them, and return ``{pattern key: usable rows made}``."""
        before = usable_written(state)
        work = []
        for key, n in sorted(wants.items()):
            if n <= 0 or key not in state.phrasings:
                continue
            pattern, source, found = state.phrasings[key]
            indices = more_fills({ph.id: state.fills_used.get(ph.id, 0) for ph in found}, n,
                                 rows_per_phrasing(pattern, options.fills), _fill_seed(options.seed, state.command.name, key))
            if indices:
                work.append((pattern, None, [ph for ph in found if ph.id in indices], indices))
        if work:
            fill_and_verify(state, work, record)
        after = usable_written(state)
        return collections.Counter({k: after[k] - before[k] for k in wants if after[k] > before[k]})

    def refill_own(state: _State) -> None:
        """A pattern below its planned rows takes the missing rows from its OWN kept phrasings' other fills, again
        while some are left and it is still short (each round uses up fills, so it ends): no writer call, the plan's
        frequency kept exactly. Counted per pattern in ``state.record["refill"]["own"]``."""
        own = state.record.setdefault("refill", {}).setdefault("own", collections.Counter())
        while True:
            have = usable_written(state)
            wants = {k: min(r - have[k], spare(state, k)) for k, r in state.budget_rows.items() if r > have[k]}
            wants = {k: n for k, n in wants.items() if n > 0}
            if not wants:
                return
            own.update(give_more(state, wants, "refill_"))

    def short_of_plan(state: _State) -> list[tuple[Any, int]]:
        """``[(pattern, rows missing)]``: the command's patterns, in the plan's order, whose usable rows are below their
        planned rows (``budget_rows``; a pattern planned no row is never asked for, round 11G), whose own kept phrasings
        have no fill left (``refill_own`` came first), and that a new phrasing can help: the writer kept fewer
        phrasings than the rows need, or a row of it was refused for what its text says (the code check, a reader's
        misreading, the command's validation). A pattern whose missing rows were lost only on the generator's side (no
        reading, a refused prompt, not read: ``report.LOSS_*``) is not written again: its phrasings were not refused."""
        if not state.command.fields:
            return []
        have = usable_written(state)
        written = collections.defaultdict(list)
        for r in state.rows:
            if not r.get("phrased_as") and r.get("kind", "plain") == "plain":
                written[r["pattern_key"]].append(r)
        out = []
        for p in state.patterns:
            key = p.key()
            missing = state.budget_rows.get(key, 0) - have[key]
            if missing <= 0 or spare(state, key) > 0:
                continue
            mine = written[key]
            if len(mine) >= state.budget_rows[key] and not any(_row_loss(r, set(), None) in TEXT_LOSSES for r in mine):
                continue                # every row was made, and none was refused for its text
            out.append((p, missing))
        return out

    def failures_of(state: _State, pattern) -> list[dict]:
        """What the next writer's call of *pattern* is told: the texts the writer checks refused (none kept) or the
        phrasings whose rows the code check or a reader refused, each with why."""
        mine = [r for r in state.rows if r["pattern_key"] == pattern.key() and not r.get("phrased_as")
                and r.get("kind") == "plain"]
        texts = {ph.id: ph.text for _p, _s, found in [state.phrasings.get(pattern.key(), (None, None, []))]
                 for ph in found}
        out, seen = [], set()
        for r in mine:
            check = r.get("blind_check") or {}
            why = rejection_reason(check, pattern, ins) if (check.get("reader") == R.CODE or check.get("misread")) \
                else None
            text = texts.get(r.get("phrasing_id"))
            if why and text and text not in seen:
                seen.add(text)
                out.append({"text": text, "reason": why})
        if not out:
            out = [{"text": r["text"], "reason": I.fill(ins.rejected_check_reason, check=ins.check_text(r["reason"]))}
                   for r in state.writer_refused.get(pattern.key()) or []]
        return out

    _run_parallel(refill_own, list(states.values()), options.workers)
    coverage_loop: dict = {"min_rows_per_shape": options.min_rows_per_shape, "attempts": options.coverage_attempts,
                           "rounds": []}
    for attempt in range(1, options.coverage_attempts + 1):
        todo = [(state, p, missing) for state in states.values() for p, missing in short_of_plan(state)]
        coverage_loop["rounds"].append({"attempt": attempt, "patterns": len(todo),
                                        "rows_missing": sum(t[2] for t in todo)})
        if not todo:
            break
        made_now: dict[str, dict] = collections.defaultdict(dict)
        made_lock = threading.Lock()

        def again_one(task) -> None:
            state, pattern, missing = task
            c = state.command
            count = writer_count(missing, plans.get(c.name, {}).get(pattern.key(), 0))
            if count <= 0:
                return
            state.asked[pattern.key()] += count
            failures = failures_of(state, pattern)

            def ask(first: int, lines: int, part: bool):
                found_, rec_ = PH.regenerate(
                    c.name, c.doc, c.fields, pattern, c.seeds, failures,
                    complete=calls.bound(SPLIT_STAGES["regenerate"] if part else "regenerate"), model=model_id,
                    cache=cache_for("phrasings", c.name), dependencies=state.dependencies, count=lines, first=first,
                    typed=typed[c.name], tag=str(attempt), round=attempt, **options_for(c.name, pattern))
                return found_, rec_
            asked = ask_halving(ask, count, refusals=(CallRefused,), halve_on=(PrivateValueInPrompt,))
            with made_lock:
                found, recs = split_parts(state, pattern.key(), "regenerate", count, *asked)
            if not recs:
                return
            with made_lock:
                kept_before = {_phrasing_text_key(t) for t in state.written[pattern.key()]}
                new = [ph for ph in found if _phrasing_text_key(ph.text) not in kept_before]
                state.written[pattern.key()] += [ph.text for ph in new]
                state.writer_refusals[pattern.key()].update(str(r.get("reason", "?")) for rec in recs
                                                            for r in rec.get("refused", ()))
                old = state.phrasings.get(pattern.key(), (pattern, None, []))[2]
                state.phrasings[pattern.key()] = (pattern, None, [*old, *new])
                made_now[c.name][pattern.key()] = (pattern, new, missing)
                regen = state.record.setdefault("regenerated", {})
                entry = regen.setdefault(pattern.key(), {"attempts": 0, "asked": 0, "kept": 0, "rows_missing": 0})
                entry["attempts"] += 1
                entry["asked"] += count
                entry["kept"] += len(new)
                entry["rows_missing"] += missing

        def top_up(state: _State) -> None:
            """The new phrasings fill the missing rows (phrasings first, ``more_fills``); their other fills are the
            pattern's spare (``refill_own`` next)."""
            work = [(pattern, None, new, more_fills({ph.id: 0 for ph in new}, missing,
                                                    rows_per_phrasing(pattern, options.fills),
                                                    _fill_seed(options.seed, state.command.name, key)))
                    for key, (pattern, new, missing) in sorted(made_now[state.command.name].items()) if new]
            if work:
                before = usable_written(state)
                fill_and_verify(state, work, record="regenerated_")
                after = usable_written(state)
                topped = state.record.setdefault("refill", {}).setdefault("top_up", collections.Counter())
                topped.update({k: after[k] - before[k] for k in made_now[state.command.name] if after[k] > before[k]})
        _run_parallel(again_one, todo, options.workers)
        _run_parallel(lambda st: top_up(st) if made_now.get(st.command.name) else None, list(states.values()),
                      options.workers)
        _run_parallel(refill_own, list(states.values()), options.workers)
    coverage_loop["still_short"] = sum(len(short_of_plan(s)) for s in states.values())

    # -- the re-plan (round 11G): rows a pattern still cannot fill go to the other patterns of the SAME command that
    # have rows to spare, in proportion to their planned rows (the plan's frequency rule; a pattern held at its minimum
    # gets none); the command's planned total is never passed, and a command whose patterns cannot reach it ends below
    # it, counted (fill_report)
    def replan_written(state: _State) -> None:
        planned = {k: r for k, r in state.budget_rows.items() if r > 0}
        if not planned:
            return
        minimum = {p.key() for p in state.patterns if minimum_only(state.command.name, p)}
        state.record.setdefault("refill", {})["replan"] = replan(
            planned, usable_written(state), [k for k in planned if k not in minimum],
            lambda k: spare(state, k), lambda alloc: give_more(state, alloc, "replan_"))
    _run_parallel(replan_written, list(states.values()), options.workers)

    # -- part A (round 11): agent-format rows built in code with exact labels and no model call, extraction view only
    agent_report: dict = {"on": options.agent_rows, "views": R.AGENT_ROWS_VIEWS}
    if options.agent_rows:
        def agent_one(state: _State) -> None:
            """Each pattern's planned part A rows (``agent_quota``), then the re-plan of what a pattern could not give
            (the same rule as the written rows: ``replan``; a pattern that has not run out has rows to spare)."""
            c = state.command
            if not c.fields or c.input_model is None or not state.patterns:
                return
            builder = AR.Builder(c.name, c.input_model, c.fields, state.patterns, state.pool, seed=options.seed,
                                 stand_ins=state.stand_ins, workflow=workflow, validate_rows=options.validate,
                                 conventions=ins.conventions)
            rows = [r for p in state.patterns for r in builder.take(p.key(), state.agent_quota.get(p.key(), 0))]
            first = builder.plain_record()
            planned = {k: q for k, q in state.agent_quota.items() if q > 0 and k in builder.patterns}

            def give(alloc: Mapping[str, int]) -> collections.Counter:
                got = collections.Counter()
                for k, n in sorted(alloc.items()):
                    new = builder.take(k, n)
                    rows.extend(new)
                    got[k] += sum(1 for r in new if not r.extraction_unusable)
                return got
            minimum = {p.key() for p in state.patterns if minimum_only(c.name, p)}
            moved = replan(planned, builder.usable, [k for k in planned if k not in minimum],
                           lambda k: 0 if k in builder.exhausted else None, give)
            state.rows += [dataclasses.asdict(r) for r in rows]
            state.record["agent_rows"] = {**first, "replan": moved, "after_replan": builder.plain_record(),
                                          "short_patterns": sum(1 for k, q in planned.items() if builder.usable[k] < q)}
        _run_parallel(agent_one, list(states.values()), options.workers)
        agent_report["built"] = dict(collections.Counter(
            r["style"] for s in states.values() for r in s.rows if r.get("kind") == AR.KIND))

    def flush_caches() -> None:
        for per in caches.values():
            for cache in per.values():
                cache.flush()
        decision_cache.flush()
    flush_caches()

    # -- command check (stage 4): what the matcher sees, through the framework
    command_cache = _Cache(cache_dir / "command_check.json")
    cc_setup: dict = {}
    cc_policy = CC.default_policy(options.command_check_extraction, options.command_check_intent)
    verdict_by_key: dict = {}          # {phrasing key: verdict} over every command-check call of the run
    cc_suspect: dict = {}

    def settled_actions() -> dict:
        """The actions of every verdict so far, recomputed from ``verdict_by_key``. The check is always applied unless
        the caller sets ``command_check_suspect_share``: then the commands ``CC.suspect_commands`` finds at that share
        (with ``command_check_suspect_min_reads``) are not checked (``CC.suspend``). Either way every command whose read
        phrasings were ALL read as something else is recorded for the author (``applied`` says whether the check was
        applied to it)."""
        unanimous = CC.suspect_commands(verdict_by_key, 1.0)
        suspended = {} if options.command_check_suspect_share is None else CC.suspect_commands(
            verdict_by_key, options.command_check_suspect_share, min_reads=options.command_check_suspect_min_reads)
        found = {**unanimous, **suspended}
        infos = cc_setup.get("infos") or {}
        weights = CC.word_weights(infos) if infos else None
        for name, rec in found.items():
            rec["applied"] = name not in suspended
            if name in infos:       # how near the commands it was read as are declared (for the author to act on)
                rec["nearest_declarations"] = {n: round(CC.similarity(infos[name], infos[n], weights), 3)
                                               for n in rec["read_as"] if n in infos}
        cc_suspect.clear()
        cc_suspect.update(found)
        return CC.suspend(CC.actions_of(verdict_by_key, policy=cc_policy), verdict_by_key, suspended)

    def command_check() -> tuple[Optional[dict], dict]:
        """``(actions or None, report)``: the command check of each phrasing's prompt text."""
        if not cc_setup:
            cc_setup["infos"], cc_setup["info_report"] = CC.infos_from_framework(folder)
            cc_setup["candidates"], cc_setup["cand_report"] = CC.routing_candidates(definition=definition)
        infos = cc_setup["infos"]
        items = [CC.CommandItem(pid, name, text, {"phrasing_id": pid})
                 for name, state in sorted(states.items()) for pid, text in sorted(state.prompt_texts.items())
                 if name in infos]
        try:
            verdicts, stats = CC.check(items, infos, complete=calls.bound("command_check"), model=model_id,
                                       cache=command_cache, candidates=cc_setup["candidates"],
                                       seed=options.seed, workers=options.workers, examples=CC.matcher_examples(),
                                       cap=options.command_candidates, batch_size=options.command_batch_size,
                                       max_attempts=options.max_attempts, ins=ins, refusals=(PrivateValueInPrompt,))
        except CallRefused as refused:
            return None, {"run": False, "reason": refused.reason}
        finally:
            command_cache.flush()
        verdict_by_key.update(CC.verdict_keys(verdicts, items))
        return settled_actions(), {
            "run": True, "items": len(items), "candidates": cc_setup["cand_report"], "infos": cc_setup["info_report"],
            "examples_shown": CC.matcher_examples(),
            "stats": {k: v for k, v in stats.items() if isinstance(v, (int, str, bool))},
            "verdicts": dict(collections.Counter(v.get("verdict", "?") for v in verdicts.values()))}

    rows = [r for s in states.values() for r in s.rows]
    actions = None
    command_report: dict = {"run": False}
    if options.command_check and rows:
        actions, command_report = command_check()

    # -- style variations (round 11, owner's decision of 2026-11-25): an ADDITIONAL, UNCHECKED step for the INTENT view
    # only. Each phrasing with a row that passed every check (usable for extraction, and not dropped from the intent view
    # by the command check) is rewritten persona_variations times in other users' voices (the framework's personas) and
    # filled with each of its passed rows' own written values. No code check, reader, validation or command check: the
    # rows are kind "persona", an intent-only kind (dataset.INTENT_ONLY_KINDS), never extraction rows or pairs.
    variation_report: dict = {"per_row": options.persona_variations, "batch_size": options.variation_batch_size,
                              "checked": False, "views": R.VARIATION_VIEWS}
    if options.persona_variations > 0:
        intent_actions = (actions or {}).get("intent") or {}

        def vary_one(state: _State) -> None:
            c = state.command
            passed = collections.defaultdict(list)          # phrasing id -> its passed plain rows, in row order
            for r in usable_rows(state.rows):
                if r.get("kind") == "plain" and \
                        intent_actions.get(D.phrasing_key(c.name, r["phrasing_id"]), D.KEEP) != D.DROP:
                    passed[r["phrasing_id"]].append(r)
            phrasing_of = {ph.id: (pattern, source, ph) for pattern, source, found in state.phrasings.values()
                           for ph in found}
            ids = [pid for pid in sorted(passed) if pid in phrasing_of and phrasing_of[pid][1] is None]
            if not ids:
                return
            try:
                personas, source_rec = VA.personas_for(folder, options.persona_variations * len(ids), options.seed,
                                                       c.name)
            except Exception as error:   # noqa: BLE001  the framework's persona source failed: reported, no variation
                _skip(state, "variations", R.PERSONAS_FAILED, error=type(error).__name__)
                return
            if not personas:
                _skip(state, "variations", R.PERSONAS_NONE_DRAWN)
                return
            asked = [VA.Asked(phrasing_of[pid][2], personas[(i * options.persona_variations + j) % len(personas)],
                              phrasing_of[pid][0])
                     for i, pid in enumerate(ids) for j in range(options.persona_variations)]
            found, rec = VA.vary(c.name, c.doc, asked, complete=calls.bound("variations"), model=model_id,
                                 cache=cache_for("variations", c.name), ins=ins, max_attempts=options.max_attempts,
                                 batch_size=options.variation_batch_size, refusals=(PrivateValueInPrompt,),
                                 stops=(BudgetExhausted,))
            if rec["refused"].get(VA.STOPPED):
                _skip(state, "variations", R.BUDGET, requests=rec["refused"][VA.STOPPED])
            made = [dataclasses.asdict(_variation_row(r, var)) for item, var in found for r in passed[item.phrasing.id]]
            state.rows += made
            state.record["variations"] = {"source": source_rec, **rec, "rows": len(made)}
        _run_parallel(vary_one, list(states.values()), options.workers)
        flush_caches()
        done = [s.record["variations"] for s in states.values() if s.record.get("variations")]
        variation_report.update({k: sum(v[k] for v in done) for k in ("asked", "kept", "calls", "cached", "rows")})
        variation_report["refused"] = dict(sum((collections.Counter(v["refused"]) for v in done), collections.Counter()))
        rows = [r for s in states.values() for r in s.rows]

    def extraction_view(all_rows: Sequence[dict], view_actions: Optional[dict]) -> dict:
        """The extraction view of *all_rows* under the command check's *view_actions*: every usable row, nothing
        trimmed toward a rate."""
        ext_rows, filter_counts = (all_rows, {}) if view_actions is None else \
            CC.filter_rows(all_rows, view_actions["extraction"])
        usable, usable_counts = D.usable_for_extraction(ext_rows, unstated_flags=unstated_flags,
                                                        required_choices=required_choices, test_inputs=heldout_texts,
                                                        keep_unvalidated=options.keep_unvalidated,
                                                        conventions=ins.conventions)
        by_cmd = collections.defaultdict(list)
        for r in usable:
            by_cmd[r["command"]].append(r)
        floor_report: dict = {}
        if options.extraction_floor is not None:
            for c in sorted(by_cmd):
                if len(by_cmd[c]) < options.extraction_floor:
                    floor_report[c] = len(by_cmd.pop(c))
        implied_report: dict = {}
        extraction: list = []
        for c in sorted(by_cmd):
            mine = by_cmd[c]
            extraction += D.sample_per_command(mine, len(mine), options.seed,
                                               implied_share=options.implied_share, report=implied_report)
        return {"rows": extraction, "usable_counts": usable_counts, "filter_counts": filter_counts,
                "floor": floor_report, "implied": implied_report}

    plan_records = {n: s.record.get("plan") for n, s in states.items()}
    budget_report["left_out_rows"] = {kind: sum(sum(((s.record.get("budget") or {}).get("left_out") or {})
                                                    .get(kind, {}).values()) for s in states.values())
                                      for kind in ("written", "agent")}
    # -- the rows each command was planned and got (round 11G, no silent path): planned, asked, kept, filled, moved by
    # the re-plan, unfilled with the stage, per kind; the run's totals and the commands that end below their plan
    for state in states.values():
        if state.budget_rows or state.agent_quota:
            state.record["rows_plan"] = fill_report(state, usable_written(state), fills=options.fills)
    budget_report["rows_plan"] = rows_plan_summary({n: s.record["rows_plan"] for n, s in states.items()
                                                     if "rows_plan" in s.record})

    # -- views (stage 6): every usable row; nothing is trimmed toward a rate
    if verdict_by_key:              # every row carries its phrasing's command-check verdict (round 9)
        for r in rows:
            v = verdict_by_key.get(D.phrasing_key(r["command"], r.get("phrasing_id", "")))
            if v is not None:
                not_applied = r["command"] in cc_suspect and not cc_suspect[r["command"]]["applied"]
                r["command_check"] = {"verdict": v["verdict"], "answer": v.get("answer"),
                                      **({"suspect": True} if not_applied else {})}
    if actions is not None:
        command_report["suspect"] = {"share": options.command_check_suspect_share,
                                     "min_reads": options.command_check_suspect_min_reads,
                                     "commands": {n: r for n, r in cc_suspect.items() if not r["applied"]}}
        command_report["unanimous"] = {n: r for n, r in cc_suspect.items() if r["read"] and not r["agree"]}
        command_report["extraction_rule"] = options.command_check_extraction
        command_report["intent_rule"] = options.command_check_intent
        for name, rec in cc_suspect.items():
            if name in states:
                states[name].record["command_check_suspect"] = rec
    coverage_rows = collections.Counter(r["command"] for r in rows if is_coverage_row(r))
    _write_jsonl(out / ROWS_FILE, rows)
    intent_rows, intent_counts = D.usable_for_intent(rows, command_check=(actions or {}).get("intent"),
                                                     held_out=heldout_texts, distractors=options.distractors > 0,
                                                     conventions=ins.conventions)
    intent_view, intent_report = D.sample_for_intent(intent_rows, options.intent_cap, options.seed,
                                                     fills_per_phrasing=options.intent_fills_per_phrasing)
    _write_jsonl(out / INTENT_FILE, intent_view)
    variation_ids = {D.row_id(r) for r in rows if r.get("kind", "plain") in D.INTENT_ONLY_KINDS}
    variation_report["in_intent_view"] = sum(r["source_row"] in variation_ids for r in intent_view)
    view = extraction_view(rows, actions)
    extraction = view["rows"]
    implied_report = view["implied"]
    _write_jsonl(out / EXTRACTION_FILE, extraction)
    realised = _realised_rates(rate_rows(extraction), fields_by_command, targets, plan_records)

    # -- extraction training pairs (stage 7)
    pairs_report: dict = {"written": 0, "commands": 0, "date_stamped": datetime.date.today().isoformat(),
                          "date_note": R.DATE_NOTE, "demos": {}, "answer_builder": R.ANSWER_BUILDER,
                          "targets_multi_line": 0, "by_kind": {}}
    if options.pairs and extraction:
        by_name = {c.name: c for c in commands}
        by_kind: collections.Counter = collections.Counter()
        with (out / PAIRS_FILE).open("w", encoding="utf-8") as handle:
            for name in sorted({r["command"] for r in extraction}):
                c = by_name[name]
                if c.input_model is None:
                    pairs_report.setdefault("skipped", {})[name] = R.NO_EXTRACTION_PAIRS
                    continue
                parts = _extractor_parts(c.input_model, name, folder, heldout_texts, ins.conventions)
                pairs_report["demos"][name] = parts.report
                pairs_report["commands"] += 1
                for row in (r for r in extraction if r["command"] == name):
                    target, _values = extraction_target(c.input_model, row)
                    handle.write(json.dumps({"id": D.row_id(row), "command": name, "text": row["text"],
                                             "kind": row.get("kind", "plain"),
                                             "messages": extraction_messages(c.input_model, name, folder, row["text"],
                                                                             parts),
                                             "target": target}, ensure_ascii=False) + "\n")
                    pairs_report["written"] += 1
                    pairs_report["targets_multi_line"] += "\n" in target
                    by_kind[row.get("kind", "plain")] += 1
        pairs_report["by_kind"] = dict(sorted(by_kind.items()))

    # -- manifest and author report
    example_share = _example_share(extraction, fields_by_command, states)
    usable_ids = {D.row_id(r) for r in extraction}
    per_command = {}
    coverage_all: dict = {}
    blind_suspect_all: dict = {}
    for name, state in sorted(states.items()):
        c = state.command
        mine = [r for r in rows if r["command"] == name]
        if c.fields:
            asked = collections.Counter({k: n for k, n in state.asked.items() if not k.startswith("implied:")})
            coverage_all[name] = coverage_report(c.fields, state, usable_ids, (actions or {}).get("extraction"), asked,
                                                 drop_null_required=options.drop_null_required)
            state.record["shapes"] = shape_report(state, usable_ids, (actions or {}).get("extraction"), asked)
            by_level, suspect = _blind_level_report(c.fields, _blind_by_level(state.rows))
            state.record["blind_check_by_level"] = by_level
            if suspect:
                state.record["blind_check_suspect"] = suspect
                blind_suspect_all[name] = suspect
            state.record["coverage"] = coverage_all[name]
        per_command[name] = {
            "kind": "planning" if c.planning else "execution", "contexts": list(c.contexts),
            "fields_by_kind": dict(collections.Counter(f.kind for f in (c.fields or ()))),
            "fields": [{"name": f.name, "kind": f.kind, "required": f.required, "asked": f.asked,
                        **({"unsupported": f.unsupported_reason} if f.unsupported_reason else {})}
                       for f in (c.fields or ())],
            "declaration_problems": [str(p) for p in c.problems],
            "dependencies": state.dependencies, "skips": state.skips,
            **{k: _jsonable(v) for k, v in state.record.items()},
            "rows": {"filled": len(mine), "intent": sum(r["command"] == name for r in intent_view),
                     "intent_variations": sum(r["command"] == name and r["source_row"] in variation_ids
                                              for r in intent_view),
                     "extraction": sum(r["command"] == name for r in extraction),
                     "extraction_by_kind": dict(sorted(collections.Counter(
                         r.get("kind", "plain") for r in extraction if r["command"] == name).items())),
                     "not_given_coverage": {"filled": coverage_rows.get(name, 0),
                                            "extraction": sum(r["command"] == name and is_coverage_row(r)
                                                              for r in extraction)}},
            "stated_rates": realised.get(name, {}),
            "example_share": example_share.get(name, {}),
            "template_duplication": _template_duplication([r for r in extraction if r["command"] == name]),
            "verification": verification_by_values(
                state.rows, c.fields or (), {ph.id for _p, _s, found in state.phrasings.values() for ph in found
                                             if getattr(ph, "regenerated", False)}),
            "implied_in_sample": implied_report.get(name, {}),
        }
    digest_at_end = package_digest()
    tarball = save_package_source(out, digest_at_start)
    manifest = {
        "workflow": str(folder), "workflow_inputs": _workflow_digest(folder, load_report.get("module_files", ())), "out_dir": str(out),
        "started": started.isoformat(),
        "finished": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "framework": _framework_identity(), "libraries": _library_versions(),
        "package_digest": digest_at_start, "package_digest_at_end": digest_at_end,
        "valid": digest_at_start == digest_at_end,
        "invalid_reason": None if digest_at_start == digest_at_end else R.SOURCE_CHANGED,
        "package_source": tarball.name,
        "model_id": model_id, "run_info": dict(run_info or {}), "seed": options.seed,
        "calls": {"made": dict(calls.counts), "total": calls.total, "budget": options.budget,
                  "refused_by_budget": dict(calls.refused), "refused_private": dict(calls.refused_private),
                  "replayed_from_cache": dict(calls.replayed),
                  "every_run_into_this_cache": dict(collections.Counter(
                      ledger.read_text(encoding="utf-8").split()) if ledger.is_file() else {})},
        "rerun": R.RERUN,
        "constants": _constants(),
        "settings": settings, "load": {k: v for k, v in load_report.items() if k != "module_files"}, "recordings": recordings_report, "privacy": privacy,
        "private_check": {**private_check, "degraded_per_request": _refusal_counts(states, command_report)},
        "heldout": held.report, "warnings": warnings,
        "register": {"splitter_examples": len(style.texts), "source": style.source},
        "instructions": {"language": ins.language, "digest": ins.digest(),
                         "conventions_digest": ins.conventions.digest(),
                         "conventions": dataclasses.asdict(ins.conventions),
                         "tokenisation_warning": _tokenisation_warning(commands, style, ins.conventions)},
        "labels": R.LABELS,
        "command_check": command_report,
        "readers": reader_report,
        "coverage_loop": coverage_loop,
        "writer_requests": _split_totals(states),
        "variations": variation_report,
        "agent_rows": agent_report,
        "command_row_budget": budget_report,
        "views": {"rows": len(rows), "intent": intent_report | {"usable_counts": _jsonable(intent_counts)},
                  "extraction": {"usable": _jsonable(view["usable_counts"]), "rows": len(extraction),
                                 "command_check_filter": _jsonable(view["filter_counts"]),
                                 "floor_left_out": view["floor"],
                                 "stated_rate_gap": _gap_summary(realised),
                                 "value_share_gap": _gap_summary(realised, key="values"),
                                 "coverage": {"declared_shapes": sum(v["declared"] for v in coverage_all.values()),
                                              "shapes_with_rows": sum(v["with_rows"] for v in coverage_all.values()),
                                              "shapes_without_rows": sum(len(v["zero"]) for v in coverage_all.values()),
                                              "by_stage": dict(collections.Counter(
                                                  z["stage"] for v in coverage_all.values() for z in v["zero"].values())),
                                              "patterns": sum(len(s.patterns) for s in states.values()),
                                              "patterns_with_rows": sum(
                                                  sum(1 for e in (s.record.get("shapes") or {}).values() if e["usable"])
                                                  for s in states.values()),
                                              "patterns_without_rows_by_stage": dict(collections.Counter(
                                                  e["stage"] for s in states.values()
                                                  for e in (s.record.get("shapes") or {}).values() if not e["usable"]))},
                                 "blind_check_suspect_values": sum(len(v) for v in blind_suspect_all.values()),
                                 "funnel": _funnel(rows, {D.row_id(r) for r in extraction},
                                                   (actions or {}).get("extraction"))},
                  "pairs": pairs_report},
        "scaffolding_refusals": _scaffold_counts(states),
        "verification": _verification_totals(per_command),
        "commands": per_command,
    }
    (out / MANIFEST_FILE).write_text(json.dumps(_jsonable(manifest), indent=1, ensure_ascii=False, sort_keys=True),
                                     encoding="utf-8")
    (out / AUTHOR_REPORT_FILE).write_text(R.author_report(
        commands, states, style, statistics, per_command, realised, options, dict(calls.refused_private),
        framework_keys=_framework_keys(), private_exempted=private_check.get("exempted_as_public")), encoding="utf-8")
    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    return manifest


# ---------------------------------------------------------------- helpers

def verification_by_values(rows: Sequence[Mapping], fields: Sequence[Any], regenerated: Collection[str] = ()) -> dict:
    """Round 12 (bd fix-0iuo.28): where the verification of a command's written rows (plain, not style variations)
    drops them, for the author: ``by_given_values`` (``{k: {rows, passed, misread, code}}``, k the number of choice and
    flag values the row's pattern gives, the ones a reader judges by wording), ``by_round`` (the same for phrasings of
    the first writer's call and of a rewrite, *regenerated* phrasing ids) and ``misread_arguments`` (``{argument:
    rows}``, with the argument's state in the pattern: ``given`` or ``absent``). Declared names only, no text."""
    kinds = {f.name: f.kind for f in fields if not getattr(f, "classifier_decides", False)}
    by_k: dict = collections.defaultdict(collections.Counter)
    by_round: dict = collections.defaultdict(collections.Counter)
    misread: collections.Counter = collections.Counter()
    for r in rows:
        if r.get("kind", "plain") != "plain" or r.get("phrased_as") or not r.get("pattern_key"):
            continue
        pattern = P.Pattern.from_key(r["pattern_key"])
        levels = dict(pattern.levels)
        k = sum(1 for n, lv in pattern.levels if lv.state == P.VALUE and kinds.get(n) in (F.CHOICE, F.FLAG))
        check = r.get("blind_check") or {}
        stage = ("passed" if check.get("ok") else "code" if check.get("reader") == R.CODE
                 else "misread" if check.get("misread") else "other")
        for counter in (by_k[str(k)], by_round["regenerated" if r.get("phrasing_id") in regenerated else "first"]):
            counter["rows"] += 1
            counter[stage] += 1
        for n in check.get("misread") or ():
            state = "absent" if n in levels and levels[n].state == P.ABSENT else "given"
            misread[f"{n} ({state})"] += 1
    return {"by_given_values": {k: dict(v) for k, v in sorted(by_k.items())},
            "by_round": {k: dict(v) for k, v in sorted(by_round.items())},
            "misread_arguments": dict(misread.most_common())}


def _verification_totals(per_command: Mapping[str, Mapping]) -> dict:
    """The run's ``verification_by_values`` (``by_given_values`` and ``by_round`` added over the commands)."""
    out: dict = {"by_given_values": collections.defaultdict(collections.Counter),
                 "by_round": collections.defaultdict(collections.Counter)}
    for entry in per_command.values():
        for part in ("by_given_values", "by_round"):
            for k, counts in ((entry.get("verification") or {}).get(part) or {}).items():
                out[part][k].update(counts)
    return {part: {k: dict(v) for k, v in sorted(d.items())} for part, d in out.items()}


def _declared_reading(field: Any, mismatch: Mapping[str, Any]) -> Optional[str]:
    """What the LLM reader read for *field* in a misread, kept only when it is no filled value (round 12): a declared
    choice value, ``true`` / ``false`` for a flag, or ``blind_check.NOT_STATED``; None for a text, number or date
    argument (the reader read SOME value: which one is never kept) and for anything else."""
    got = mismatch.get("answered")
    if field is None or mismatch.get("slot") or not isinstance(got, str):
        return None
    if got == B.NOT_STATED:
        return got
    if field.kind == F.FLAG:
        return got if got in ("true", "false") else None
    if field.kind == F.CHOICE:
        declared = {B._norm_text(v): str(v) for v in field.choices}
        return declared.get(B._norm_text(got))
    return None


def rejection_reason(check: Mapping[str, Any], pattern: Any, ins: I.Instructions) -> Optional[str]:
    """Why the coverage loop's rewrite of *pattern* is told an earlier phrasing was refused (round 12, bd fix-0iuo.28;
    the one rule since the round 11 sentence, "a reader read its arguments differently", was measured and deleted), from
    the row's ``blind_check`` record: per argument, what the code check found (a given value missing, a value of an
    argument held absent written, a second value written) or what the reader read (``_declared_reading``: a declared
    choice value, a flag value, "not stated", or "given a value" for a text argument, never a filled value) against what
    the pattern gives. Declared names and values only (``Instructions.rejected_*``); None when the record names no
    argument."""
    levels = dict(pattern.levels)

    def want(name: str) -> str:
        level = levels.get(name)
        if level is None or level.state == P.ABSENT:
            return I.fill(ins.rejected_want_absent)
        if level.state == P.VALUE:
            value = json.dumps(level.value) if isinstance(level.value, bool) else str(level.value)
            return I.fill(ins.rejected_want_value, value=value)
        return I.fill(ins.rejected_want_value, value="{" + name + "}")
    sep = ins.rejected_detail_separator
    if check.get("reader") == R.CODE:
        code = check.get("code") or {}
        parts = [I.fill(ins.rejected_code_missing, name=n) for n in code.get("missing", ())]
        for n in code.get("other", ()):
            held = levels.get(n) is None or levels[n].state == P.ABSENT
            parts.append(I.fill(ins.rejected_code_absent if held else ins.rejected_code_second, name=n))
        return I.fill(ins.rejected_code_named_reason, details=sep.join(parts)) if parts else None
    read = check.get("read") or {}
    parts = []
    for n in check.get("misread") or ():
        got = read.get(n)
        shown = (I.fill(ins.rejected_read_unstated) if got == B.NOT_STATED
                 else I.fill(ins.rejected_read_value, value=got) if got is not None
                 else I.fill(ins.rejected_read_some_value))
        parts.append(I.fill(ins.rejected_argument_read, name=n, read=shown, want=want(n)))
    return I.fill(ins.rejected_named_reason, details=sep.join(parts)) if parts else None


def _pool_values_by_argument(pool: Any) -> dict:
    """``{argument: [value texts]}`` of *pool* (its values and its per-choice lists): what ``phrasings.absent_words``
    looks for in an example request. Read from the PROMPT pool, so no recorded value reaches a prompt through it."""
    out: dict = collections.defaultdict(list)
    if pool is None:
        return {}
    for name, values in pool.values.items():
        out[name] += [str(V.plain(v.value)) for v in values]
    for name, (_on, lists) in pool.conditional.items():
        out[name] += [str(V.plain(v.value)) for values in lists.values() for v in values]
    return {k: list(dict.fromkeys(v)) for k, v in out.items()}


def _pool_pairs(pool: Any) -> list[tuple[str, str]]:
    """``(argument, value text)`` of every value of *pool* (``_pool_values_by_argument``): the values the code check
    refuses a row for writing when its pattern does not give them (``verify.code_check``)."""
    return [(name, value) for name, values in _pool_values_by_argument(pool).items() for value in values]


def _variation_row(parent: Mapping, phrasing: Any) -> Any:
    """The row of a style variation (``variations``) of the passed row *parent*: the variation's template filled with
    the parent's own written values, kind ``persona`` (intent view only, ``dataset.INTENT_ONLY_KINDS``). It carries the
    parent's command and pattern; it is not checked (no code check, reader, validation or command check), so it holds
    no reading and no validation mark of its own."""
    text = VA.filled(phrasing.text, parent.get("written") or {})
    keep = {k: v for k, v in parent.items() if k in {f.name for f in dataclasses.fields(FL.Row)}}
    row = FL.Row(**{**keep, "text": text, "phrasing_id": phrasing.id, "persona": phrasing.persona, "kind": "persona",
                    "blind_check": None, "extraction_unusable": [], "distractor": None, "unvalidated": ""})
    return row


def _calibration_cases(path: Path, held: "HeldOut") -> tuple[list[dict], dict]:
    """``(cases, counts)``: the labelled recorded training cases of the JSON-lines file at *path* (``{"command",
    "text", "arguments"}``, optional ``"id"``) less every case whose id is a held-out id or whose text contains a
    held-out text or is contained in one (``dataset.Decontaminator``): held-out cases never calibrate. Counts only."""
    cases, counts = [], collections.Counter()
    deco = D.Decontaminator(held.texts)
    held_ids = {str(i) for ids in held.ids.values() for i in ids}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        counts["read"] += 1
        if not isinstance(case, dict) or not {"command", "text", "arguments"} <= set(case):
            counts["not_a_case"] += 1
            continue
        if str(case.get("id")) in held_ids or (len(deco) and deco.contaminated(case["text"])):
            counts["held_out_left_out"] += 1
            continue
        cases.append(case)
    counts["used"] = len(cases)
    return cases, dict(counts)


def _split_totals(states: Mapping[str, "_State"]) -> dict:
    """The run's totals of the halving rule (``commands.<c>.writer_split``): requests, split requests, halves asked,
    lines asked, one-line requests that kept nothing with their reasons (``REFUSED_PRIVATE`` included), and apart the
    requests the private-value check refused and halved (round 11I): ``refused_split_requests``, ``refused_split_kept``,
    ``refused_halves``."""
    total, reasons = collections.Counter(), collections.Counter()
    for state in states.values():
        rec = state.record.get("writer_split") or {}
        total.update({k: rec.get(k, 0) for k in ("requests", "split_requests", "halves", "lines_asked", "ended_at_one",
                                                 "refused_split_requests", "refused_split_kept", "refused_halves")})
        reasons.update(rec.get("ended_at_one_reasons") or {})
    return {**dict(total), "ended_at_one_reasons": dict(sorted(reasons.items()))}


def _refusal_counts(states: Mapping[str, "_State"], command_report: Mapping[str, Any]) -> dict:
    """How the private-value check's refusals degraded (counts only): per stage, the batches asked again one request per
    call and the requests left unread (``refused``), over the first round and the top-up."""
    out: dict = {}
    for stage, prefix in (("blind_check", "a:"), ("second_reader", "b:")):
        for key in ("refused_batches", "refused_items"):
            n = sum((s.record.get(rec) or {}).get(prefix + key, 0) for s in states.values()
                    for rec in ("blind_check", "top_up_blind_check"))
            if n:
                out.setdefault(stage, {})[key] = n
    for report in (command_report, command_report.get("top_up") or {}):
        for key in ("refused_batches", "refused_items"):
            n = (report.get("stats") or {}).get(key, 0)
            if n:
                out.setdefault("command_check", {})[key] = out.get("command_check", {}).get(key, 0) + n
    return out


def _phrasing_text_key(text: str) -> str:
    """How two phrasings are compared for a repeat: the package's normalisation (``workflow_vocabulary.normal``) with
    every run of spaces as one space (the writer's parser compares the same way)."""
    from .workflow_vocabulary import normal   # noqa: PLC0415
    return " ".join(normal(text).split())


def _run_parallel(fn: Callable[[Any], None], items: Sequence[Any], workers: int) -> None:
    if workers <= 1 or len(items) <= 1:
        for item in items:
            fn(item)
        return
    from concurrent.futures import ThreadPoolExecutor   # noqa: PLC0415
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in [pool.submit(fn, item) for item in items]:
            future.result()


def _constants() -> dict:
    """The package's remaining fixed settings that influence output (identifiers and the numerical settings of the
    solvers, no tuned number and no language table: the recognition tables are ``Options.instructions.conventions``,
    recorded under ``instructions``), with their values (the code's digest also covers them). Every policy number is an
    ``Options`` field."""
    return {"phrasings.SCAFFOLD_KINDS": list(PH.SCAFFOLD_KINDS),
            "plan_phrasings": R.PLAN_SOLVER.format(iterations=PLAN_ITERATIONS, step=PLAN_STEP, tolerance=PLAN_TOLERANCE),
            "patterns.COVER_STRENGTHS": list(P.COVER_STRENGTHS),
            "decision_reader.GRID": R.DECISION_GRID.format(low=DR.GRID[0], high=DR.GRID[-1], step=DR.GRID[1])}


def _tokenisation_warning(commands: Sequence[Command], style: Any, conventions: Any) -> Optional[str]:
    """A warning when the workflow's own texts are written in a script without spaces between words (a letter run of more
    than ``Conventions.unspaced_run_letters`` letters in one word of the run's tokeniser, ``Conventions.words``): word
    counts and word-level checks treat such a run as one word, and the warning names the setting that changes it
    (``Conventions.word_pattern`` / ``word_separator``). None otherwise, or once the tokeniser already cuts such runs."""
    texts = [c.doc for c in commands] + [s for c in commands for s in c.seeds] + list(getattr(style, "texts", ()) or ())
    texts += [f.description for c in commands for f in (c.fields or ())]
    letters = conventions.unspaced_run_letters
    long_runs = sum(1 for t in texts for w in conventions.words(t) if sum(ch.isalpha() for ch in w) > letters)
    return R.tokenisation_warning(long_runs, letters) if long_runs else None


#: ``plan_phrasings``: the most gradient rounds, the change below which the weights have settled, and the step size of the
#: exponentiated gradient (a numerical setting of the solver, not a policy: any step that converges gives the same plan).
PLAN_ITERATIONS, PLAN_TOLERANCE, PLAN_STEP = 20000, 1e-9, 0.5


@functools.lru_cache(maxsize=None)
def _pattern_of(key: str) -> Any:
    """``patterns.Pattern.from_key``, cached (rows share few keys)."""
    return P.Pattern.from_key(key)


def value_feature(name: str, value: Any) -> str:
    """The target key of one choice value (``"<argument>=<repr(value)>"``, the pattern key's own spelling): an argument
    name is a Python identifier, so such a key never equals an argument's own key."""
    return f"{name}={value!r}"


def _is_value_feature(key: str) -> bool:
    return "=" in key


def pattern_features(fields: Sequence[F.FieldSpec], pattern: Any, targets: Mapping[str, float]) -> frozenset:
    """The target keys *pattern* counts toward: every argument it states (``patterns.stated_names``) and, for a stated
    choice value with a value target in *targets*, that value's key (``value_feature``)."""
    stated = P.stated_names(fields, pattern)
    out = set(stated)
    for name, level in pattern.levels:
        if level.state == P.VALUE and name in stated:
            key = value_feature(name, level.value)
            if key in targets:
                out.add(key)
    return frozenset(out)


def _row_features(row: Mapping, defaults: Mapping[str, Any], targets: Mapping[str, float]) -> frozenset:
    """``pattern_features`` of a row: the arguments it states (``dataset.row_stated``) and its stated choice values that
    have a target."""
    stated = D.row_stated(row, defaults)
    out = set(stated)
    for name, level in P.Pattern.from_key(row["pattern_key"]).levels:
        if level.state == P.VALUE and name in stated:
            key = value_feature(name, level.value)
            if key in targets:
                out.add(key)
    return frozenset(out)


def per_pattern_counts(options: "Options") -> dict:
    """THE rule of every count derived from the run's two size options (bd fix-0iuo.24 G7), recorded in the manifest
    (``settings.derived_counts``). ``phrasings_per_pattern`` and ``fills`` are the caller's SIZE policy (no basis but
    the size of the run wanted; their defaults are ``phrasings.DEFAULT_COUNT`` and ``fill.FILLS_DEFAULT``):

    - ``phrasings_per_pattern``: the plan's MEAN; a command's plan spreads ``mean x its patterns`` phrasings
      (``plan_phrasings``: each pattern its minimum first);
    - ``implied_phrasings`` (an implied pattern): one pattern of the plan's mean, ``phrasings_per_pattern``;
    - ``values_per_slot``: ``Options.values_per_slot`` when given, else ``phrasings_per_pattern x fills``, the most
      draws one pattern's rows make of a slot (so no fill of a pattern of mean size repeats a value): the values asked
      per proposal call and made per constraint."""
    mean = options.phrasings_per_pattern
    return {"phrasings_per_pattern": mean, "implied_phrasings": mean,
            "values_per_slot": options.values_per_slot if options.values_per_slot is not None else mean * options.fills}


def uniform_stated_share(field: F.FieldSpec) -> float:
    """The day-zero stated rate of an OPTIONAL argument when the caller gives none (``Options.day_zero_stated_rate``
    None, bd fix-0iuo.24 G8): uniform over the levels the enumeration gives it (``patterns.levels_of``), the share of
    them that state it (``patterns.stated_names``: a value that is not its default). A text slot: 1 of 2 (absent,
    given); a flag whose default is False: 1 of 3 (absent, True, False); a choice of k values with no default: k of
    k + 1. Each enumerated level then gets the same share of rows (a choice's values share the rate evenly)."""
    levels = P.levels_of(field)
    if not levels:
        return 0.0
    stated = sum(1 for lv in levels if field.name in P.stated_names([field], P.Pattern(((field.name, lv),))))
    return stated / len(levels)


def _succession(successes: int, trials: int) -> float:
    """The rule of succession, ``(successes + 1) / (trials + 2)``: the expected rate after the trials under a uniform
    prior, never 0 or 1."""
    return (successes + 1) / (trials + 2)


def _answer_targets(fields_by_command: Mapping[str, Sequence[F.FieldSpec]], statistics: Optional[dict],
                    day_zero: Optional[float] = None, recorded_shares: bool = False) -> tuple[dict, dict]:
    """``(targets, basis)`` per command (bd fix-0iuo.23 round 8). ``targets``: ``{argument: share of rows stating it}``
    for every argument the extractor is asked for (``classifier_decides`` ones left out) and, for a choice,
    ``{value_feature: share of rows stating that value}``. A stated rate is the recorded one where the recordings' rules
    accept it (``harvest.recorded_statistics``: ``stated_rate.used``), else 1.0 for a required argument (it is stated)
    and *day_zero* for an optional one (``Options.day_zero_stated_rate``; None: ``uniform_stated_share``, uniform over
    its enumerated levels). A choice's values share its stated rate uniformly over its declared values that are not the
    default (round 13: the extractor must READ which value a text gives, so a skewed share of values in the training
    rows only teaches it to guess the majority value); with *recorded_shares* (``Options.recorded_choice_shares``) by
    their recorded shares (``choice_weights.used``; smoothed by the recordings' ``choice_prior`` when one is set), and
    uniformly where none is recorded.

    A recorded statistic never ZEROES a declared level or value (bd fix-0iuo.24 G2/H1): a recorded rate that would leave
    a level of the argument with no row (0, or 1 for an optional argument, whose absent level is declared) and recorded
    shares that would give a declared value 0 are replaced by the rule of succession (``_succession``; one pseudo-call
    of each outcome), and the basis says so (``zero_guard``). ``basis``: ``{argument: {"stated": why, "rate",
    "recorded": bool, "values": why, "zero_guard"?: [...]}}``."""
    targets: dict = {}
    basis: dict = {}
    prior = float((((statistics or {}).get("rules") or {}).get("choice_prior")) or 0.0)
    for command, fields in fields_by_command.items():
        recorded = (((statistics or {}).get("commands") or {}).get(command) or {}).get("arguments") or {}
        t, b = {}, {}
        for f in fields:
            if not f.asked or f.classifier_decides:
                continue
            rate_rec = (recorded.get(f.name) or {}).get("stated_rate") or {}
            guard = []
            if rate_rec.get("used") and rate_rec.get("rate") is not None:
                rate = float(rate_rec["rate"])
                why = R.BASIS_RECORDED.format(stated=rate_rec.get("stated"), calls=rate_rec.get("calls"))
                if rate <= 0.0 or (rate >= 1.0 and not f.required):
                    rate = round(_succession(int(rate_rec.get("stated") or 0), int(rate_rec.get("calls") or 0)), 6)
                    why = R.BASIS_RECORDED_SUCCESSION.format(stated=rate_rec.get("stated"),
                                                             calls=rate_rec.get("calls"), rate=rate)
                    guard.append("stated_rate")
            elif f.required:
                rate, why = 1.0, R.BASIS_REQUIRED
            elif day_zero is None:
                rate = round(uniform_stated_share(f), 6)
                why = R.BASIS_OPTIONAL_UNIFORM.format(rate=rate, levels=len(P.levels_of(f)))
            else:
                rate, why = day_zero, R.BASIS_OPTIONAL.format(rate=day_zero)
            t[f.name] = rate
            entry = {"stated": why, "rate": rate, "recorded": bool(rate_rec.get("used"))}
            if f.kind == F.CHOICE and f.choices:
                default = f.default if f.has_default else None
                values = [v for v in f.choices if D.value_is_stated(v, default)]
                weights_rec = (recorded.get(f.name) or {}).get("choice_weights") or {}
                counts = weights_rec.get("counts") or {}
                total = sum(counts.get(str(v), 0) for v in values)
                if recorded_shares and weights_rec.get("used") and total > 0:
                    zero = sum(1 for v in values if counts.get(str(v), 0) + prior <= 0)
                    p = 1.0 if zero else prior
                    shares = {v: (counts.get(str(v), 0) + p) / (total + p * len(values)) for v in values}
                    entry["values"] = (R.BASIS_VALUES_SUCCESSION.format(calls=total, zero=zero) if zero else
                                       R.BASIS_VALUES_PRIOR.format(calls=total, prior=prior) if prior else
                                       R.BASIS_VALUES_RECORDED.format(calls=total))
                    entry["recorded"] = True
                    if zero:
                        guard.append("values")
                else:
                    shares = {v: 1 / len(values) for v in values} if values else {}
                    entry["values"] = (R.BASIS_VALUES_UNIFORM_NOT_USED.format(n=len(values), calls=total)
                                       if weights_rec.get("used") and total > 0 else
                                       R.BASIS_VALUES_UNIFORM.format(n=len(values)))
                for v, share in shares.items():
                    t[value_feature(f.name, v)] = round(rate * share, 6)
            if guard:
                entry["zero_guard"] = guard
            b[f.name] = entry
        targets[command], basis[command] = t, b
    return targets, basis


def rows_per_phrasing(pattern: Any, fills: int) -> int:
    """The rows one phrasing of *pattern* gives: *fills* when it has a slot, else one (``fill.fill_phrasing``)."""
    return fills if any(lv.state == P.SLOT for _n, lv in pattern.levels) else 1


def plan_phrasings(fields: Sequence[F.FieldSpec], patterns: Sequence[Any], targets: Mapping[str, float],
                   total: int, fills: int = 1, *, min_rows: int = 1,
                   minimum_only: Collection[str] = (), unguaranteed: Collection[str] = (),
                   caps: Optional[Mapping[str, int]] = None) -> tuple[dict[str, int], dict]:
    """``({pattern key: phrasings to ask}, plan record)`` (round 11: which shapes exist is apart from how often each
    appears). Every pattern first gets its MINIMUM: the phrasings that give at least *min_rows* rows
    (``Options.min_rows_per_shape``; ``rows_per_phrasing``). The rest of *total* goes to the patterns not in
    *minimum_only* (pattern keys: a "required argument not given" shape whose argument's target is every row, covered
    but never allowed to dominate), spread so that the share of rows stating each target of *targets* lands as close to
    it as those patterns allow: the recorded rate or share where there is one, else the day-zero target, which is
    uniform over the levels (``_answer_targets``). A target is an argument (the share of rows stating it) or a choice
    value (``value_feature``); "stated" is ``patterns.stated_names``.

    The weights minimise the squared distance between the planned and the target shares over the simplex of pattern
    weights, by exponentiated gradient steps from the uniform weights (the plain even spread), so among the weights that
    meet the targets the plan stays near the even spread; when the patterns cannot meet every target at once, it is the
    least-squares compromise and the record says so (``residual``). The rest is the largest-remainder apportionment of
    the weights (shares of ROWS: each pattern's phrasings are its rows divided by its rows per phrasing). A target no
    pattern states, or every pattern states, cannot be moved (``unreachable``). When *total* is below the minimums, every
    pattern gets its minimum and nothing more (``total_below_minimum``). The record holds, per target, ``target`` and
    ``planned`` (of the rows of the patterns not in *minimum_only*: the stated-rate accounting's).

    *caps* (``{pattern key: most phrasings}``; None: no cap): the per-command row budget's plan (``budget_plan``) is this
    same plan over a smaller total, held at most at what the plan without a budget gives each pattern. A pattern at its
    cap takes no more and the rest goes to the others by the same weights (``_apportion``); only when every pattern not
    in *minimum_only* is full does the rest go to those held at their minimum.

    *unguaranteed* (pattern keys of *minimum_only*): patterns with NO guaranteed minimum (``budget_plan`` under
    ``Options.missing_shape_minimum``): they get rows only from the rest that goes to the patterns held at their
    minimum, after every other pattern is full."""
    keys = [p.key() for p in patterns]
    stated = [pattern_features(fields, p, targets) for p in patterns]
    n = len(patterns)
    per = [rows_per_phrasing(p, fills) for p in patterns]
    no_floor = set(unguaranteed)
    floors = [0 if k in no_floor else math.ceil(max(0, min_rows) / r) for k, r in zip(keys, per)]
    fixed = [k in set(minimum_only) or k in no_floor for k in keys]
    free = [i for i in range(n) if not fixed[i]]
    names = sorted(targets)
    unreachable = {}
    for a in names:
        m = sum(a in stated[i] for i in free)
        if m == 0:
            unreachable[a] = "no_pattern_states_it"
        elif m == len(free):
            unreachable[a] = "every_pattern_states_it"
    movable = [a for a in names if a not in unreachable]
    sub = [stated[i] for i in free]
    solved = [1.0 / len(free)] * len(free) if free else []
    rounds = 0
    for rounds in range(1, PLAN_ITERATIONS + 1):
        if not free:
            break
        shares = {a: sum(w for w, s in zip(solved, sub) if a in s) for a in movable}
        error = {a: shares[a] - targets[a] for a in movable}
        if max((abs(e) for e in error.values()), default=0.0) < PLAN_TOLERANCE:
            break
        grads = [sum(2 * error[a] for a in movable if a in s) for s in sub]
        new = [w * math.exp(-PLAN_STEP * g) for w, g in zip(solved, grads)]
        norm = sum(new)
        new = [w / norm for w in new]
        if max(abs(x - y) for x, y in zip(new, solved)) < PLAN_TOLERANCE:
            solved = new
            break
        solved = new
    rest = max(0, total - sum(floors))
    counts = list(floors)
    if free and rest:
        room = None if caps is None else {i: max(0, caps.get(keys[i], 0) - floors[i]) for i in free}
        for i, x in _apportion({i: w / per[i] for w, i in zip(solved, free)}, rest, keys, room).items():
            counts[i] += x
        if room is not None and sum(counts) - sum(floors) < rest:
            # the patterns not held at their minimum are full (their caps): the rest goes to the minimum-only ones
            held = {i: max(0, caps.get(keys[i], 0) - floors[i]) for i in range(n) if fixed[i]}
            for i, x in _apportion({i: 1.0 / per[i] for i in held}, rest - (sum(counts) - sum(floors)), keys,
                                   held).items():
                counts[i] += x
    rows = [c * r for c, r in zip(counts, per)]
    rated_rows = [0 if fixed[i] else rows[i] for i in range(n)]

    def share(a, by):
        return round(sum(c for c, s in zip(by, stated) if a in s) / sum(by), 4) if sum(by) else None
    planned = {a: share(a, rated_rows) for a in names}
    residual = max((abs(planned[a] - targets[a]) for a in movable if planned[a] is not None), default=0.0)
    plan = {"phrasings": sum(counts), "rows": sum(rows), "patterns": n, "min_rows": min_rows,
            "minimum_phrasings": sum(floors), "total_below_minimum": total < sum(floors),
            "unguaranteed": len(no_floor & set(keys)),
            "minimum_only": sum(fixed), "rounds": rounds, "residual": round(residual, 4), "unreachable": unreachable,
            "arguments": {a: {"target": targets[a], "planned": planned[a]} for a in names}}
    return dict(zip(keys, counts)), plan


#: ``Options.command_row_budget`` 0: no budget (every command keeps the rows its plan gives it).
NO_BUDGET = 0


def command_budget(given: Optional[int], unbudgeted: Mapping[str, int]) -> tuple[Optional[int], str, str]:
    """``(budget, source, basis)`` of the per-command row budget. *given*: ``Options.command_row_budget`` (None: derived;
    ``NO_BUDGET``: none). *unbudgeted*: ``{command: rows its plan gives without a budget}`` (written rows, phrasings x
    their rows per phrasing, plus part A rows). Derived: the run's own planned total spread equally over its commands,
    ``floor(total / commands)``, so the budget never makes the run larger than its plan without one."""
    if given == NO_BUDGET:
        return None, CALLER, R.BUDGET_OFF
    if given is not None:
        return given, CALLER, R.GIVEN
    if not unbudgeted:
        return None, DERIVED, R.BUDGET_NO_PLAN
    total = sum(unbudgeted.values())
    value = max(1, total // len(unbudgeted))
    return value, DERIVED, R.BUDGET_DERIVED.format(total=total, commands=len(unbudgeted), value=value)


def budget_plan(fields: Sequence[F.FieldSpec], patterns: Sequence[Any], targets: Mapping[str, float],
                phrasings: Mapping[str, int], agent: Mapping[str, int], budget: Optional[int], fills: int, *,
                min_rows: int = 1, minimum_only: Collection[str] = (),
                missing_shape: str = MISSING_SHAPE_DEFAULT) -> tuple[dict, dict, dict]:
    """``(written rows, agent rows, record)`` of one command under the per-command row *budget* (round 11 fix 2), made
    before the writer is asked: it decides what the writer is asked (round 11G, ``writer_count``), what is filled and
    read, and how many part A rows are built. *phrasings*: the plan without a budget (``plan_phrasings``: phrasings per
    pattern), each giving ``rows_per_phrasing`` rows; *agent*: the part A plan without a budget (rows per pattern).

    When the plan's rows (written and part A) fit the budget (or there is none), each pattern keeps them. Otherwise each
    kind keeps its minimums, the rest of the budget is split between the kinds in the proportion of the plan's rows
    beyond the minimums, and each kind's rows are the SAME plan
    (``plan_phrasings``, rows as units) over that smaller total, held at most at the rows the plan without a budget
    gives it (``caps``: a budget never gives a pattern more than no budget would, and the patterns held at their minimum
    get rows only when every other pattern holds that many; this bounds the plan, not what the writer keeps, which the
    re-plan after the writer handles, ``replan``): every pattern first gets its minimum (*min_rows* rows), a pattern of *minimum_only* (a required argument
    held absent) only that, and the rest goes by the same weights as without a budget, so the frequency rule holds under
    the budget. When the minimums alone pass the budget the command keeps them (``minimums_exceed_budget``).

    *missing_shape* (``Options.missing_shape_minimum``, ``MISSING_SHAPE_RULES``): which patterns of *minimum_only* keep
    that minimum under a binding budget: every one (``pattern``), or only the missing shapes (``single``, ``set``:
    ``patterns.missing_shapes``); the others get no guaranteed row and take rows only after every other pattern holds
    its plan's rows. A complete request keeps its minimum under every rule; one rule for both kinds of row.

    ``record``: ``budget``, ``binding``, ``planned_rows_without_budget`` and ``planned_rows`` (``written``, ``agent``,
    ``total``), ``minimum_rows``, ``minimums_exceed_budget``, ``missing_shape_minimum`` with ``missing_shapes`` (the
    shapes among the patterns; None for ``pattern``) and ``unguaranteed`` (``{"written"|"agent": patterns with no
    guaranteed row}``) and ``left_out`` (``{"written"|"agent": {pattern key: rows
    the budget leaves out of the plan}}``, nonzero only)."""
    per = {p.key(): rows_per_phrasing(p, fills) for p in patterns}
    written = {p.key(): phrasings.get(p.key(), 0) * per[p.key()] for p in patterns}
    agent = dict(agent)
    W, A = sum(written.values()), sum(agent.values())
    shapes = None if missing_shape == "pattern" else set(P.missing_shapes(fields, patterns, sets=missing_shape == "set"))
    unguaranteed = set() if shapes is None else {k for k in minimum_only if k not in shapes}
    floor_w = sum(min(min_rows, v) for k, v in written.items() if k not in unguaranteed)
    floor_a = sum(min(min_rows, v) for k, v in agent.items() if k not in unguaranteed)
    floors = floor_w + floor_a
    record = {"budget": budget, "binding": False,
              "planned_rows_without_budget": {"written": W, "agent": A, "total": W + A},
              "minimum_rows": floors, "minimums_exceed_budget": budget is not None and floors > budget,
              "missing_shape_minimum": missing_shape, "missing_shapes": None if shapes is None else len(shapes),
              "unguaranteed": {"written": len(unguaranteed & set(written)), "agent": len(unguaranteed & set(agent))},
              "left_out": {"written": {}, "agent": {}}}
    if budget is None or W + A <= budget:
        record["planned_rows"] = dict(record["planned_rows_without_budget"])
        return written, agent, record
    record["binding"] = True
    extra = max(0, budget - floors)              # the rows beyond every minimum, split in the plan's proportion
    budget_written = floor_w + (round(extra * (W - floor_w) / (W + A - floors)) if W + A > floors else 0)
    rows_w, _ = plan_phrasings(fields, patterns, targets, budget_written, 1, min_rows=min_rows,
                               minimum_only=minimum_only, unguaranteed=unguaranteed & set(written), caps=written)
    rows_a: dict = {}
    if agent:
        mine = [p for p in patterns if p.key() in agent]
        rows_a, _ = plan_phrasings(fields, mine, targets, budget - budget_written, 1, min_rows=min_rows,
                                   minimum_only=[k for k in minimum_only if k in agent],
                                   unguaranteed=unguaranteed & set(agent), caps=agent)
    record["planned_rows"] = {"written": sum(rows_w.values()), "agent": sum(rows_a.values()),
                              "total": sum(rows_w.values()) + sum(rows_a.values())}
    record["left_out"] = {"written": {k: written[k] - rows_w[k] for k in written if written[k] > rows_w[k]},
                          "agent": {k: agent[k] - rows_a[k] for k in agent if agent[k] > rows_a[k]}}
    return rows_w, rows_a, record


def writer_count(rows: int, plan_phrasings: int) -> int:
    """The phrasings a writer's request for one pattern asks (round 11G: ask for what is needed): one per *rows* the
    plan gives it (the fill takes a pattern's rows over its phrasings first, ``more_fills``, so each planned row is one
    phrasing's first fill when the writer keeps them all, and the other fills are the pattern's spare), never more than
    the plan without a budget asks (*plan_phrasings*, ``plan_phrasings``; then every phrasing gives every fill); 0, no
    request, for a pattern the plan gives no row. No margin for verification drops: what verification drops is taken
    from the spare fills first, then asked for again (``generate``'s coverage loop: the shortfall only)."""
    return max(0, min(rows, plan_phrasings))


# ---------------------------------------------------------------- the halving rule (round 11H)
#
# The owner's rule of 2026-11-26 (bd fix-0iuo.25, R11G triage T1): a writer request that keeps NO phrasing (none passed
# parsing and the writer checks, ``phrasings.parse_phrasings``) is split into two requests of ceil(n/2) and
# n - ceil(n/2) lines, each under the same rule, down to a request of one line; a request of one line that keeps nothing
# ends its branch, and its rows are reported unfilled at the writer stage with the refusal's reason. A request that keeps
# any phrasing is never split. The first round and the coverage loop alike. No number is added.
#
# Round 11I (the owner's decision of 2026-11-26, R11H triage T4 option b): a request the private-value check refuses
# (``PrivateValueInPrompt``: the prompt was not sent) is halved by the same rule, since a part's prompt writes only its
# own lines (their notes, numbers and count), so a part may pass; a one-line request still refused ends its branch, reported at the writer stage with the
# reason ``REFUSED_PRIVATE``. A request the call budget refuses is never split (a half would be refused the same way).

#: The call stage of a part of a split request, by the stage of the request it is a part of (counted apart).
SPLIT_STAGES = {"phrasings": "phrasings_split", "regenerate": "regenerate_split"}

#: The reason a one-line writer request the private-value check refused ends its branch with (``ended_at_one_reasons``).
REFUSED_PRIVATE = "refused_private"


def split_parts(state: _State, key: str, stage: str, count: int, found: list, parts: list[dict]) -> tuple[list, list]:
    """``(phrasings, records)`` of one request asked under the halving rule (``ask_halving``): a part the call
    budget or the private-value check refused and that ends its branch (not halved) is skipped with its reason; a
    phrasing whose text repeats an earlier part's is refused as a duplicate (``phrasings.DUPLICATE``); the split is
    counted in ``state.record["writer_split"]`` (requests, split requests, halves asked, lines asked, one-line
    requests that kept nothing and their reasons, a one-line request the private-value check refused as
    ``REFUSED_PRIVATE``; apart, the requests the private-value check refused and halved: ``refused_split_requests``,
    ``refused_split_kept`` (those whose parts kept a phrasing), ``refused_halves`` (halves asked below a refusal);
    and the requests of each split pattern: first line, lines, kept, and its refused parts)."""
    recs = [p["record"] for p in parts if "record" in p]
    for p in parts:
        if "refused" in p and not p.get("halved"):
            _skip(state, stage, p["refused"], pattern=key)
    seen, out, dup = set(), [], []
    for ph in found:
        k = _phrasing_text_key(ph.text)
        if k in seen:
            dup.append({"text": ph.text, "reason": PH.DUPLICATE})
        else:
            seen.add(k)
            out.append(ph)
    if dup and recs:
        recs[-1] = {**recs[-1], "refused": [*recs[-1].get("refused", ()), *dup]}
    split = state.record.setdefault("writer_split", {
        "requests": 0, "split_requests": 0, "halves": 0, "lines_asked": 0, "ended_at_one": 0,
        "ended_at_one_reasons": collections.Counter(), "refused_split_requests": 0, "refused_split_kept": 0,
        "refused_halves": 0, "patterns": {}})
    split["requests"] += 1
    split["lines_asked"] += sum(p["count"] for p in parts)
    for p in parts:
        if p["count"] == 1 and not p["kept"] and "record" in p:
            split["ended_at_one"] += 1
            split["ended_at_one_reasons"].update(
                str(r.get("reason", "?")) for r in p["record"].get("refused", ()) if r.get("reason") != PH.DUPLICATE)
        elif p["count"] == 1 and p.get("refused") == PrivateValueInPrompt.reason:
            split["ended_at_one"] += 1
            split["ended_at_one_reasons"][REFUSED_PRIVATE] += 1
    refused_at = [p for p in parts if p.get("halved")]
    if refused_at:
        split["refused_split_requests"] += 1
        split["refused_split_kept"] += bool(out)
        split["refused_halves"] += sum(1 for p in parts if p["part"] and any(
            r["first"] <= p["first"] and p["first"] + p["count"] <= r["first"] + r["count"] and r is not p
            for r in refused_at))
    if len(parts) > 1:
        split["split_requests"] += 1
        split["halves"] += sum(1 for p in parts if p["part"])
        entry = {"stage": stage, "lines": count, "parts": [[p["first"], p["count"], p["kept"]] for p in parts]}
        if refused_at:
            entry["refused_parts"] = sum(1 for p in parts if "refused" in p)
        split["patterns"].setdefault(key, []).append(entry)
    return out, recs


def ask_halving(ask: Callable[[int, int, bool], tuple[list, dict]], count: int,
                refusals: tuple = (), halve_on: tuple = ()) -> tuple[list, list[dict]]:
    """``(phrasings, parts)``: one writer request of *count* lines under the halving rule. ``ask(first, lines, part)``
    asks the lines ``first .. first + lines - 1`` of the request (``part`` False for the whole request, True for a half
    of a request that kept nothing or was refused) and returns ``(phrasings, record)``. *parts*: one entry per request
    asked, in order: ``first``, ``count``, ``part``, ``kept``, and the ``record`` (or ``refused``: the reason of a
    *refusals* or *halve_on* exception, with ``halved``). A *halve_on* exception (the private-value check's) halves a
    request of more than one line like one that kept nothing; any other *refusals* exception (the call budget's) ends
    that branch without a split."""
    parts: list[dict] = []

    def go(first: int, lines: int, part: bool) -> list:
        try:
            found, rec = ask(first, lines, part)
        except tuple(refusals) + tuple(halve_on) as refused:
            halve = isinstance(refused, tuple(halve_on)) and lines > 1
            parts.append({"first": first, "count": lines, "part": part, "kept": 0,
                          "refused": str(getattr(refused, "reason", type(refused).__name__)), "halved": halve})
            if not halve:
                return []
        else:
            parts.append({"first": first, "count": lines, "part": part, "kept": len(found), "record": rec})
            if found or lines <= 1:
                return list(found)
        half = (lines + 1) // 2
        return go(first, half, True) + go(first + half, lines - half, True)
    return go(0, count, False), parts


def _fill_seed(seed: int, command: str, key: str) -> str:
    """The seed of a pattern's choice of which phrasings are filled first (``more_fills``)."""
    return f"{seed}:{command}:{key}:budget"


def more_fills(used: Mapping[str, int], rows: int, per: int, seed: str) -> dict[str, list[int]]:
    """``{phrasing id: [fill indices]}`` for *rows* more rows of one pattern from its kept phrasings (*used*:
    ``{phrasing id: fills already made}``, the fill indices ``0 .. n - 1``; *per*: the fills of one phrasing,
    ``rows_per_phrasing``): one fill at a time to the phrasing with the fewest fills made, ties by a seeded order of the
    phrasings, never past *per*. So a pattern's rows spread over its phrasings first, then their fills, and a later call
    goes on where an earlier one stopped. Fewer than *rows* when the phrasings run out (``spare_fills``); a phrasing not
    in the result is not filled."""
    order = sorted(used)
    random.Random(seed).shuffle(order)
    rank = {pid: i for i, pid in enumerate(order)}
    made = {pid: min(per, max(0, n)) for pid, n in used.items()}
    out: dict[str, list[int]] = {}
    for _ in range(max(0, rows)):
        open_ = [pid for pid in order if made[pid] < per]
        if not open_:
            break
        pid = min(open_, key=lambda p: (made[p], rank[p]))
        out.setdefault(pid, []).append(made[pid])
        made[pid] += 1
    return out


def spare_fills(phrasing_ids: Iterable[str], used: Mapping[str, int], per: int) -> int:
    """The rows a pattern's kept phrasings can still give: the fills of each not made yet (*used*, ``more_fills``)."""
    return sum(max(0, per - used.get(pid, 0)) for pid in phrasing_ids)


#: The row losses a new phrasing can help (``_row_loss``): a row refused for what its text says (the code check, a
#: reader's misreading, the command's validation). Every other loss is on the generator's side.
TEXT_LOSSES = (R.LOSS_CODE, R.LOSS_MISREAD, R.LOSS_LABEL)


def replan(planned: Mapping[str, int], have: Mapping[str, int], receivers: Sequence[str],
           room: Callable[[str], Optional[int]], give: Callable[[Mapping[str, int]], Mapping[str, int]]) -> dict:
    """The re-plan after the rows are made (round 11G), ONE rule for written and part A rows: the rows the patterns of a
    command still miss (*planned* ``{pattern key: rows}`` less *have*, usable rows, over the whole command) go to the
    *receivers* that have rows to spare (*room*: ``room(key)`` rows, None when unknown until asked, 0 when none), in
    proportion to their planned rows (the plan's own frequency, ``plan_phrasings``: recorded or uniform targets), each
    at most its room (``_apportion``). The receivers are the patterns the plan weighs beyond their minimum: a pattern
    held at its minimum (a required argument held absent: covered, never allowed to dominate) has no frequency beyond
    it, so it gets no moved row. *give* ``({key: rows}) -> {key: usable rows made}`` makes them; a pattern that gives
    fewer than asked with no known room has run out. Again until nothing is missing or no receiver has room (every
    round uses room up, so it ends). The command's planned total is never passed. Returns counts: ``rows_missing``
    (before), ``assigned`` (rows asked of the receivers), ``moved`` (usable rows they made), ``by_pattern``,
    ``rounds``, ``unfilled`` (after)."""
    have = collections.Counter({k: have.get(k, 0) for k in planned})
    total = sum(planned.values())
    before = max(0, total - sum(have.values()))
    moved, assigned, rounds, done = collections.Counter(), 0, 0, set()
    while total - sum(have.values()) > 0:
        rest = total - sum(have.values())
        rooms = {k: room(k) for k in receivers if k in planned and planned[k] > 0 and k not in done}
        keys = sorted(k for k, r in rooms.items() if r is None or r > 0)
        got = _apportion({i: float(planned[k]) for i, k in enumerate(keys)}, rest, keys,
                         {i: rest if rooms[k] is None else rooms[k] for i, k in enumerate(keys)}) if keys else {}
        alloc = {keys[i]: n for i, n in got.items() if n > 0}
        if not alloc:
            break
        made = give(alloc)
        rounds += 1
        assigned += sum(alloc.values())
        for k, n in alloc.items():
            have[k] += made.get(k, 0)
            moved[k] += made.get(k, 0)
            if made.get(k, 0) < n and room(k) is None:
                done.add(k)
    return {"rows_missing": before, "assigned": assigned, "moved": sum(moved.values()),
            "by_pattern": {k: v for k, v in sorted(moved.items()) if v}, "rounds": rounds,
            "unfilled": max(0, total - sum(have.values()))}


def _apportion(weights: Mapping[int, float], rest: int, keys: Sequence[str],
               room: Optional[Mapping[int, int]] = None) -> dict[int, int]:
    """``{index: whole share}`` of *rest* by *weights*: the largest-remainder apportionment (ties by ``keys[index]``).
    *room* (None: no limit): the most each index may take; an index whose share passes it is held at it and the rest is
    apportioned again over the others (so the result never passes *room*, and sums to *rest* while room is left)."""
    out = {i: 0 for i in weights}
    active = {i: w for i, w in weights.items() if room is None or room[i] > 0}
    while rest > 0 and active:
        total_w = sum(active.values())
        if total_w <= 0:
            active = {i: 1.0 for i in active}
            total_w = float(len(active))
        scale = rest / total_w
        raw = {i: w * scale for i, w in active.items()}
        over = [i for i, x in raw.items() if room is not None and x > room[i]]
        if over:
            for i in over:
                out[i] += room[i]
                rest -= room[i]
                del active[i]
            continue
        extra = {i: math.floor(x) for i, x in raw.items()}
        for i in sorted(raw, key=lambda i: (-(raw[i] - extra[i]), keys[i]))[:rest - sum(extra.values())]:
            extra[i] += 1
        for i, x in extra.items():
            out[i] += x
        break
    return out


def _pool_texts(pool: Any) -> list[str]:
    """Every value of *pool* as text (its values and its per-choice lists): what a distractor clause may not state."""
    if pool is None:
        return []
    out = {str(v.value) for values in pool.values.values() for v in values}
    out |= {str(v.value) for _on, lists in pool.conditional.values() for values in lists.values() for v in values}
    return sorted(out)


def _workflow_digest(folder: Path, module_files: Iterable[str] = ()) -> dict:
    """A digest of the workflow's own inputs to generation, with no path of the framework's layout written here (bd
    fix-0iuo.24 G23): the source roots are the folders the FRAMEWORK loads the commands' modules from (*module_files*:
    ``load_workflow``'s ``report["module_files"]``, from the command directory's metadata), each widened to its
    outermost folder inside *folder* (a context's folder lies in the commands folder, whose other files, the context
    model and the workflow's settings among them, are inputs too); a module outside *folder* (a base workflow's) adds
    its own folder. Every file under the roots counts (``__pycache__`` and hidden entries aside), and the personas file
    the framework reads for the workflow (``personas.persona_config_path``) when present. ``roots`` lists the roots relative to *folder*."""
    folder = Path(folder).resolve()
    roots: set[Path] = set()
    for module in module_files:
        parent = Path(module).resolve().parent
        try:
            rel = parent.relative_to(folder)
            roots.add(folder / rel.parts[0] if rel.parts else parent)
        except ValueError:
            roots.add(parent)
    h = hashlib.sha256()
    files = sorted({p for root in roots for p in root.rglob("*") if p.is_file()
                    and not any(part == "__pycache__" or part.startswith(".") for part in p.relative_to(root).parts)})
    persona_file = Path(F.framework_function("fastworkflow.train.personas", "persona_config_path",
                                             R.NEEDED_PERSONAS)(str(folder)))
    files += [p for p in (persona_file,) if p.is_file() and p not in files]
    for p in files:
        h.update((str(p.relative_to(folder)) if p.is_relative_to(folder) else str(p)).encode())
        h.update(p.read_bytes())
    return {"files": len(files), "sha256": h.hexdigest()[:16],
            "roots": sorted(str(r.relative_to(folder)) if r.is_relative_to(folder) else str(r) for r in roots)}


def _absent_choice_gaps(pool: Any) -> list[dict]:
    """``{"slot", "on"}`` for each slot whose values depend on a choice with no per-choice values for the value an
    ABSENT choice means (its default, or none): rows leaving the choice absent get no value for the slot. Structured:
    the author report renders it (no reader parses a text; bd fix-0iuo.24 M13)."""
    out = []
    for slot, (on, lists) in sorted(pool.conditional.items()):
        default = pool.choice_defaults.get(on)
        if default is None or not lists.get(default):
            out.append({"slot": slot, "on": on})
    return out


def _private_values(states: Mapping[str, "_State"], min_chars: int) -> set:
    """The harvested values of every pool that no prompt pool holds (a value an author declared, or the model proposed,
    is not private), at least *min_chars* long. Held only in memory."""
    public, private = set(), set()
    for state in states.values():
        for pool, into in ((state.prompt_pool, public), (state.pool, private)):
            if pool is None:
                continue
            for values in pool.values.values():
                into.update(str(v.value) for v in values if pool is state.prompt_pool or v.tier == V.HARVESTED)
            for _on, lists in pool.conditional.values():
                for values in lists.values():
                    into.update(str(v.value) for v in values if pool is state.prompt_pool or v.tier == V.HARVESTED)
    return {v for v in private - public if len(v) >= min_chars}


def _public_text(commands: Sequence[Command], ins: I.Instructions, style: Any, command_names: Sequence[str],
                 style_texts: bool = True) -> str:
    """Every public text a prompt of the run is built from, normalised as the private-value check reads a prompt
    (Unicode NFKC, case folded), one text per line: the instruction templates and conventions in force (every string of
    the ``Instructions`` object, nested ones included) and the workflow's own declarations (command names and
    descriptions, seed utterances, each argument's name, description, choices, declared and per-choice examples, choice
    words and meanings, a text default; the splitter examples). Nothing in it comes from the
    recordings. *style_texts* False leaves the splitter examples out (the words the style-leak rule allows,
    ``phrasings.WriterSettings.public_words``)."""
    texts: list[str] = []

    def strings(value: Any) -> None:
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, (tuple, list)):
            for v in value:
                strings(v)
        elif dataclasses.is_dataclass(value):
            for f in dataclasses.fields(value):
                strings(getattr(value, f.name))
    strings(ins)
    texts += list(command_names) + (list(getattr(style, "texts", ()) or ()) if style_texts else [])
    for c in commands:
        texts += [c.name, c.doc or "", *c.seeds]
        for f in c.fields or ():
            texts += [f.name, f.description or "", *map(str, f.choices), *map(str, f.examples),
                      *(str(e) for _v, es in (f.examples_by[1] if f.examples_by else ()) for e in es),
                      *(w for _v, ws in f.words for w in ws), *(m for _v, m in f.meanings)]
            if f.has_default and isinstance(f.default, str):
                texts.append(f.default)
    return "\n".join(unicodedata.normalize("NFKC", t).casefold() for t in texts if t)


def _public_values(values: Iterable[str], public_text: str) -> set:
    """The *values* (harvested, at least the check's length) that the public text already writes, matched by the private-
    value check's own rule (``_Calls.set_private``: NFKC, case folded, whole words at Unicode ``\\w`` boundaries): a
    prompt word that is public is in the day-zero prompt too, so nothing learned from the recordings reaches a model
    through it. A value with a word token the public text never writes cannot match and is not searched."""
    words = set(re.findall(r"\w+", public_text))
    out = set()
    for value in values:
        v = unicodedata.normalize("NFKC", value).casefold()
        if not v.strip() or not set(re.findall(r"\w+", v)) <= words:
            continue
        if re.search(r"(?<!\w)" + re.escape(v) + r"(?!\w)", public_text):
            out.add(value)
    return out


def _side_values(states: Mapping[str, _State], command: str, per_field: Optional[int]) -> list:
    """Values of OTHER commands' slots (their pools), for distractor clauses: never a value of this command."""
    out = []
    for name, state in sorted(states.items()):
        if name == command or state.pool is None:
            continue
        for field in state.command.fields or ():
            if field.is_slot:
                values = state.pool.values_for(field.name)
                for value in (values if per_field is None else values[:per_field]):
                    out.append(FL.SideValue(value.value, field.name, field.kind, f"{name}.{field.name}"))
    return out


def _choice_weights(statistics: Optional[dict], command: str, choice: str) -> Optional[dict]:
    """The recorded weights of a choice's values when the recordings' rules accept them (``used``), else None."""
    if not statistics:
        return None
    entry = ((statistics.get("commands", {}).get(command) or {}).get("arguments", {}).get(choice) or {})
    weights = (entry.get("choice_weights") or {})
    return weights.get("weights") if weights.get("calls") and weights.get("used") else None


def _realised_rates(rows: Sequence[Mapping], fields_by_command: Mapping[str, Sequence[F.FieldSpec]],
                    targets: Mapping[str, Mapping[str, float]], plans: Mapping[str, Optional[dict]]) -> dict:
    """``{command: {"rows", "arguments": {argument: {"target", "planned", "stated", "rate", "gap"}}, "choice_values":
    {choice: {value: rows}}}}`` of the extraction view. "Stated" is ``dataset.row_stated`` against the arguments'
    defaults (the framework's ``is_given_value``: a flag or choice at its default is not stated), the same definition as
    the targets and the plan; ``gap`` = rate - target."""
    out = {}
    by = collections.defaultdict(list)
    for r in rows:
        by[r["command"]].append(r)
    for command, fields in fields_by_command.items():
        mine = by.get(command, [])
        defaults = {f.name: f.default for f in fields if f.has_default and f.default is not None}
        stated_sets = [D.row_stated(r, defaults) for r in mine]
        planned = ((plans.get(command) or {}).get("arguments") or {})
        args, choices = {}, {}
        for f in fields:
            if not f.asked:
                continue
            n = sum(f.name in s for s in stated_sets)
            rate = round(n / len(mine), 4) if mine else None
            target = (targets.get(command) or {}).get(f.name)
            args[f.name] = {"target": target, "planned": (planned.get(f.name) or {}).get("planned"), "stated": n,
                            "rate": rate, "gap": round(rate - target, 4) if rate is not None and target is not None
                            else None}
            if f.kind == F.CHOICE:
                counts = collections.Counter(str((r.get("arguments") or {}).get(f.name))
                                             for r, s in zip(mine, stated_sets) if f.name in s)
                choices[f.name] = {str(v): counts.get(str(v), 0) for v in f.choices}
        values = {}
        command_targets = targets.get(command) or {}
        for key, target in sorted(command_targets.items()):
            if not _is_value_feature(key):
                continue
            n = sum(key in _row_features(r, defaults, command_targets) for r in mine)
            rate = round(n / len(mine), 4) if mine else None
            values[key] = {"target": target, "planned": (planned.get(key) or {}).get("planned"), "stated": n,
                           "rate": rate, "gap": round(rate - target, 4) if rate is not None else None}
        out[command] = {"rows": len(mine), "arguments": args, "choice_values": choices, "values": values}
    return out


def _gap_summary(realised: Mapping[str, dict], key: str = "arguments") -> dict:
    """Over every argument with a target and rows (*key* ``"values"``: every choice value with a target): how many, the
    min / median / max of realised rate - target, the largest absolute gap (``worst``), and how many are on target."""
    gaps = sorted(e["gap"] for r in realised.values() for e in (r.get(key) or {}).values() if e.get("gap") is not None)
    if not gaps:
        return {"arguments": 0}
    return {"arguments": len(gaps), "min": gaps[0], "median": gaps[len(gaps) // 2], "max": gaps[-1],
            "worst": max(gaps, key=abs), "on_target": sum(g == 0 for g in gaps)}


def _example_share(rows: Sequence[Mapping], fields_by_command: Mapping[str, Sequence[F.FieldSpec]],
                   states: Mapping[str, "_State"]) -> dict:
    """``{command: {slot: {"stated", "declared_example", "share", "pool_values", "pool_declared", "why"}}}``: how many
    stated values of a slot (in the extraction view) are verbatim declared values (``FieldSpec.examples``,
    ``examples_by``), and how many of the slot's pool values are; ``why`` (only when every stated value is one) says why
    the pool held nothing else (an identifier: ``no_proposals_asked``, ``proposals_refused``, ``budget`` ...)."""
    out = {}
    for command, fields in fields_by_command.items():
        mine = [r for r in rows if r["command"] == command]
        state = states.get(command)
        per = {}
        for f in fields:
            if not f.is_slot:
                continue
            declared = {str(e) for e in f.examples} | {str(e) for _v, es in (f.examples_by[1] if f.examples_by else ())
                                                       for e in es}
            stated = [r for r in mine if f.name not in (r.get("not_given") or ())]
            copies = sum(1 for r in stated if str((r.get("arguments") or {}).get(f.name)) in declared)
            pool = state.pool.values_for(f.name) if state is not None and state.pool is not None else []
            entry = {"stated": len(stated), "declared_example": copies,
                     "share": round(copies / len(stated), 4) if stated else None,
                     "pool_values": len(pool), "pool_declared": sum(str(v.value) in declared for v in pool)}
            if stated and copies == len(stated):
                entry["why"] = _why_only_examples(state, f.name)
            per[f.name] = entry
        out[command] = per
    return out


def _why_only_examples(state: Optional["_State"], slot: str) -> str:
    """Why a slot's pool held only declared values: an identifier for the author report."""
    if state is None:
        return "unknown"
    skips = [s for s in state.skips if s["stage"] == "proposals" and slot in (s.get("arguments") or [s.get("argument")])]
    if any(s["reason"] == BudgetExhausted.reason for s in skips):
        return "budget"
    if skips:
        return "proposals_not_readable"
    rec = state.record.get("proposals") or {}
    if slot not in (rec.get("joint_arguments") or ()) and slot not in state.dependencies:
        return "no_proposals_asked"
    refused = {k: v for k, v in (rec.get("records_refused") or {}).items() if v and not k.startswith("values_")}
    refused.update({k: v for k, v in (rec.get("conditional_refused") or {}).items() if v and not k.startswith("values_")})
    if refused:
        return "proposals_refused:" + ",".join(f"{k}={v}" for k, v in sorted(refused.items()))
    return "no_proposal_kept"


def _template_duplication(rows: Sequence[Mapping]) -> dict:
    """How many rows share their phrasing (the same template filled with other values) with another row."""
    per = collections.Counter(r.get("phrasing_id") for r in rows)
    shared = sum(n for n in per.values() if n > 1)
    return {"rows": len(rows), "phrasings": len(per), "rows_sharing_a_template": shared,
            "share": round(shared / len(rows), 4) if rows else None}


def _scaffold_counts(states: Mapping[str, _State]) -> dict:
    """Phrasings refused for writing the prompt's own scaffolding, by kind, over every command."""
    total = collections.Counter()
    for state in states.values():
        for reason, n in ((state.record.get("phrasings") or {}).get("refused") or {}).items():
            if str(reason).startswith("scaffolding:"):
                total[reason] += n
    return dict(total)


def _write_jsonl(path: Path, rows: Iterable[Mapping]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_jsonable(row), ensure_ascii=False, sort_keys=True) + "\n")


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_jsonable(v) for v in value]
        return sorted(items, key=str) if isinstance(value, (set, frozenset)) else items
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _jsonable(dataclasses.asdict(value))
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _framework_keys() -> frozenset:
    from .fields import framework_function   # noqa: PLC0415
    return frozenset(framework_function("fastworkflow.planning.planning_commands", "PLANNING_COMMAND_FIELD_KEYS"))


def _row_loss(row: Mapping, usable: set, view_actions: Optional[Mapping[str, str]]) -> str:
    """Why a row is not in the extraction view, ONE category (``report.LOSS_*``), or ``report.LOSS_USABLE`` when it is
    (*usable*: the ``dataset.row_id`` of the view's rows). An intent-only row (an unchecked style variation) is
    ``report.LOSS_INTENT_ONLY``. Otherwise read from the row's own marks in order: the blind check's
    (the code check's, then misread, unanswered, refused, no public twin, not read), any other label mark (a validator's refusal, no
    ``Input``), the command check's drop (*view_actions*), else one of the view's other filters."""
    if D.row_id(row) in usable:
        return R.LOSS_USABLE
    if row.get("kind", "plain") in D.INTENT_ONLY_KINDS:
        return R.LOSS_INTENT_ONLY
    for mark in row.get("extraction_unusable") or ():
        label, _, rest = str(mark).partition(": ")
        if label == R.CODE:
            return R.LOSS_CODE
        if label in (R.BLIND, R.SECOND):
            if rest.startswith(R.MISREAD):
                return R.LOSS_MISREAD
            if rest == R.UNANSWERED:
                return R.LOSS_UNANSWERED
            if rest == R.REFUSED_READ or R.PRIVATE in rest:
                return R.LOSS_REFUSED
            if rest == R.NOT_READ_NO_TWIN:
                return R.LOSS_NO_TWIN
            return R.LOSS_NOT_READ
    if row.get("extraction_unusable"):
        return R.LOSS_LABEL
    if view_actions is not None and \
            view_actions.get(D.phrasing_key(row["command"], row.get("phrasing_id", ""))) == D.DROP:
        return R.LOSS_COMMAND_CHECK
    return R.LOSS_FILTERED


def _funnel(rows: Sequence[Mapping], usable: set, view_actions: Optional[Mapping[str, str]]) -> dict:
    """Every row by its one loss category (``_row_loss``), overall and per command (counts only)."""
    total, per = collections.Counter(), collections.defaultdict(collections.Counter)
    for r in rows:
        why = _row_loss(r, usable, view_actions)
        total[why] += 1
        per[r["command"]][why] += 1
    return {"rows": len(rows), "by_reason": dict(sorted(total.items())),
            "by_command": {c: dict(sorted(v.items())) for c, v in sorted(per.items())}}


# ---------------------------------------------------------------- declared answer shapes (bd fix-0iuo.23 round 8)

#: The answer shape of a slot argument a row gives a value for, and of an argument a row leaves without a value.
GIVEN_SHAPE, NOT_GIVEN_SHAPE = "given", "not given"


def _shape_label(field: F.FieldSpec, value: Any) -> str:
    return ("true" if value else "false") if field.kind == F.FLAG else str(value)


def shape_of(field: F.FieldSpec, level: Any) -> str:
    """The answer shape a row of a pattern at *level* teaches for *field*, read from its label (what the extractor is to
    answer): a slot's value ``given``; a choice's value or a flag's state (``true``/``false``); for an absent argument its
    default when it has one that is not None (a flag or a choice: the label holds that value), else ``not given``."""
    if level.state == P.ABSENT:
        if field.kind in (F.FLAG, F.CHOICE) and field.has_default and field.default is not None:
            return _shape_label(field, field.default)
        return NOT_GIVEN_SHAPE
    if level.state == P.SLOT:
        return GIVEN_SHAPE
    return _shape_label(field, level.value)


def answer_shapes(fields: Sequence[F.FieldSpec]) -> list[tuple[str, str]]:
    """The declared answer shapes of a command, from its declarations only: for every argument the extractor is asked for
    (``classifier_decides`` ones are not), every declared value of a choice (``Literal`` members), both states of a flag,
    ``given`` for any other argument, and the shape an absent argument teaches (``shape_of``: ``not given``, or its
    default value, which a choice or flag already lists). For a REQUIRED argument that is ``not given`` (bd fix-0iuo.23
    round 9: the framework asks the user for a missing required value at run time, so it is an answer shape of every
    workflow)."""
    out: list[tuple[str, str]] = []
    for f in fields:
        if not f.asked or f.classifier_decides:
            continue
        if f.kind == F.FLAG:
            shapes = ["true", "false"]
        elif f.kind == F.CHOICE and f.choices:
            shapes = [_shape_label(f, v) for v in f.choices]
        else:
            shapes = [GIVEN_SHAPE]
        absent = shape_of(f, P.Level(P.ABSENT))
        if absent not in shapes:
            shapes.append(absent)
        out += [(f.name, sh) for sh in dict.fromkeys(shapes)]
    return out


def _row_shapes(fields: Sequence[F.FieldSpec], row: Mapping) -> dict[str, str]:
    """``{argument: answer shape}`` a row's label teaches (``shape_of`` of its pattern's levels)."""
    pattern = P.Pattern.from_key(row["pattern_key"])
    levels = dict(pattern.levels)
    return {f.name: shape_of(f, levels[f.name]) for f in fields if f.name in levels}


def _level_label(level: Any) -> str:
    return level.state if level.state != P.VALUE else repr(level.value)


def _plain_read_rows(rows: Iterable[Mapping]) -> Iterable[tuple[Mapping, dict]]:
    """``(row, blind_check record)`` of every plain row a blind reader read (passed or misread)."""
    for r in rows:
        if r.get("phrased_as") or r.get("kind", "plain") != "plain":
            continue
        check = r.get("blind_check") or {}
        if check.get("ok") or check.get("misread"):
            yield r, check


def _blind_by_level(rows: Iterable[Mapping]) -> dict[tuple[str, str], dict]:
    """``{(argument, level): {"read", "passed", "agreed", "others": Counter}}`` over the plain rows a blind reader read:
    how many rows held the argument at that pattern level (``absent``, ``slot`` or the value's repr), how many of them
    passed the check, in how many the reader agreed on THIS argument (whatever it read for the others), and which other
    arguments it read differently in the rows that failed. A slot argument of a row whose slot count alone was checked
    (``*slots*``) counts as not agreed."""
    out: dict[tuple[str, str], dict] = {}
    for r, check in _plain_read_rows(rows):
        misread = set(check.get("misread") or ())
        for name, level in P.Pattern.from_key(r["pattern_key"]).levels:
            entry = out.setdefault((name, _level_label(level)), {"read": 0, "passed": 0, "agreed": 0,
                                                                  "others": collections.Counter()})
            entry["read"] += 1
            entry["passed"] += bool(check.get("ok"))
            this = name in misread or (level.state == P.SLOT and "*slots*" in misread)
            entry["agreed"] += not this
            if not check.get("ok"):
                entry["others"].update(m for m in misread if m != name)
    return out


def _blind_level_report(fields: Sequence[F.FieldSpec], stats: Mapping[tuple[str, str], dict]) -> tuple[dict, dict]:
    """``(by level, suspect)`` for the manifest. *by level*: ``{"<argument> <level>": {"read", "passed", "agreed",
    "pass_rate", "agreement"}}``. *suspect*: the declared VALUES (a choice value or a flag state written in words) the
    blind check refused in EVERY row it read (``read`` > 0, ``passed`` 0): such a check is reported, never applied
    silently, with why: the reader never read the value as written (``SUSPECT_NEVER_READ``), or it read it as written but
    each of those rows failed on other arguments (``SUSPECT_OTHERS``, naming them)."""
    by = {f.name: f for f in fields}
    table, suspect = {}, {}
    for (name, label), e in sorted(stats.items()):
        key = f"{name} {label}"
        table[key] = {"read": e["read"], "passed": e["passed"], "agreed": e["agreed"],
                      "pass_rate": round(e["passed"] / e["read"], 4) if e["read"] else None,
                      "agreement": round(e["agreed"] / e["read"], 4) if e["read"] else None}
        field = by.get(name)
        if field is None or label in (P.ABSENT, P.SLOT) or field.kind not in (F.CHOICE, F.FLAG):
            continue
        if e["read"] and not e["passed"]:
            others = [n for n, _k in e["others"].most_common(3)]
            reason = R.SUSPECT_NEVER_READ.format(read=e["read"]) if not e["agreed"] else \
                R.SUSPECT_OTHERS.format(agreed=e["agreed"], read=e["read"], others=", ".join(others) or "-")
            suspect[f"{name}={label}"] = {"read": e["read"], "agreed": e["agreed"],
                                          "other_arguments": dict(e["others"].most_common(5)), "reason": reason}
    return table, suspect


def _required_unsupported(fields: Sequence[F.FieldSpec]) -> list[str]:
    """The REQUIRED arguments no value can be written for: every row of such a command is an intent row only."""
    return [f.name for f in fields if f.required and f.unsupported_reason and f.asked]


def _unproducible_reason(field: F.FieldSpec, shape: str, drop_null_required: bool) -> str:
    if field.unsupported_reason:
        return R.SHAPE_UNSUPPORTED.format(why=field.unsupported_reason)
    if shape == NOT_GIVEN_SHAPE and drop_null_required and field.null_when_absent:
        return R.SHAPE_DROP_NULL
    return R.SHAPE_NO_LEVEL


def coverage_report(fields: Sequence[F.FieldSpec], state: "_State", usable: set,
                    view_actions: Optional[Mapping[str, str]], asked: Mapping[str, int], *,
                    drop_null_required: bool = False) -> dict:
    """What the extraction view teaches of the command's declared answer shapes (``answer_shapes``): rows per shape,
    the distinct joint shapes (every argument's shape of a row together), the shape pairs of two arguments realised of
    those declared, and, for every shape with NO row, the stage that lost it with a reason an author can act on
    (``zero``): not producible (``_unproducible_reason``), no pattern carries it, no phrasing asked or kept (the writer
    checks' dominant refusal), or the dominant loss of its rows (``_row_loss``; a blind misread split into this argument
    read differently and other arguments read differently, named). *asked*: ``{pattern key: phrasings asked}`` over every
    round."""
    by = {f.name: f for f in fields}
    shapes = answer_shapes(fields)
    mine = [r for r in state.rows if not r.get("phrased_as") and r.get("kind", "plain") == "plain"]
    view = [r for r in state.rows if D.row_id(r) in usable and r.get("kind") != AR.KIND]     # written rows only
    shaped = [_row_shapes(fields, r) for r in view]
    have = collections.Counter((a, sh) for row in shaped for a, sh in row.items())
    names = [a for a in dict.fromkeys(a for a, _ in shapes)]
    joint = {tuple(row.get(a) for a in names) for row in shaped}
    per_arg = collections.defaultdict(list)
    for a, sh in shapes:
        per_arg[a].append(sh)
    declared_pairs = sum(len(per_arg[x]) * len(per_arg[y]) for i, x in enumerate(names) for y in names[i + 1:])
    realised_pairs = {(x, row.get(x), y, row.get(y)) for row in shaped for i, x in enumerate(names) for y in names[i + 1:]}
    zero = {}
    blocking = _required_unsupported(fields)
    for a, sh in shapes:
        if have[(a, sh)]:
            continue
        f = by[a]
        if blocking and not (f.unsupported_reason and sh == GIVEN_SHAPE):
            zero[f"{a}={sh}"] = {"stage": "patterns",
                                 "reason": R.SHAPE_REQUIRED_UNSUPPORTED.format(names=", ".join(blocking))}
            continue
        allowed = P.levels_of(f, held_absent=f.classifier_decides, drop_null_required=drop_null_required)
        key = f"{a}={sh}"
        if not any(shape_of(f, lv) == sh for lv in allowed):
            zero[key] = {"stage": "patterns", "reason": _unproducible_reason(f, sh, drop_null_required)}
            continue
        carrying = [p for p in state.patterns if shape_of(f, p[a]) == sh]
        if not carrying:
            zero[key] = {"stage": "patterns", "reason": R.SHAPE_NOT_ENUMERATED}
            continue
        keys = {p.key() for p in carrying}
        n_asked = sum(asked.get(k, 0) for k in keys)
        rows = [r for r in mine if r.get("pattern_key") in keys]
        if not n_asked:
            zero[key] = {"stage": "plan", "reason": R.SHAPE_NOT_PLANNED, "patterns": len(keys)}
            continue
        if not rows:
            refusals = collections.Counter()
            for k in keys:
                refusals.update(state.writer_refusals.get(k) or {})
            top = refusals.most_common(1)
            zero[key] = {"stage": "writer", "patterns": len(keys), "phrasings_asked": n_asked,
                         "writer_refusals": dict(refusals.most_common(5)),
                         "reason": R.SHAPE_WRITER.format(why=top[0][0].replace("_", " ") if top else R.NOT_RUN)}
            continue
        losses = collections.Counter(_row_loss(r, usable, view_actions) for r in rows)
        dominant = _dominant(losses) or R.LOSS_FILTERED
        entry = {"stage": dominant, "patterns": len(keys), "phrasings_asked": n_asked, "rows": len(rows),
                 "losses": dict(sorted(losses.items()))}
        if dominant == R.LOSS_MISREAD:
            misread = [set((r.get("blind_check") or {}).get("misread") or ()) for r in rows
                       if (r.get("blind_check") or {}).get("misread")]
            this = sum(a in m for m in misread)
            others = collections.Counter(n for m in misread for n in m if n != a)
            entry["this_argument_misread"] = this
            entry["other_arguments_misread"] = dict(others.most_common(5))
            entry["reason"] = R.SHAPE_MISREAD_SELF.format(n=this, of=len(misread), argument=a, shape=sh) if this \
                else R.SHAPE_MISREAD_OTHERS.format(of=len(misread), others=", ".join(n for n, _ in others.most_common(3)))
        else:
            entry["reason"] = R.SHAPE_LOST.format(why=dominant)
        zero[key] = entry
    return {"declared": len(shapes), "with_rows": sum(1 for sh in shapes if have[sh]),
            "rows_by_shape": {f"{a}={sh}": have[(a, sh)] for a, sh in shapes},
            "joint_shapes": len(joint), "shape_pairs": {"declared": declared_pairs, "realised": len(realised_pairs)},
            "zero": zero}


def shape_report(state: "_State", usable: set, view_actions: Optional[Mapping[str, str]],
                 asked: Mapping[str, int]) -> dict:
    """Per pattern (an answer shape: every argument's state together; round 11): ``{pattern key: {"asked", "phrasings",
    "rows", "usable", "losses", "regenerated", "stage", "agent_rows", "intent_variations", "budget_left_out"?}}``: the
    phrasings asked (plan and coverage loop)
    and kept, its written rows (plain and distractor; part A's agent rows are counted apart in ``agent_rows``, usable
    ones, and the unchecked intent-only style variations in ``intent_variations``), how many are in the extraction view, every other row's loss category (``_row_loss``:
    the code check, a reader, a validator, the command check, ...), the coverage loop's attempts, and, for a pattern
    with no written row in the view, the stage that lost it (``budget``: the per-command budget planned it no written row,
    ``budget_plan``, so the writer was not asked; ``plan``: no phrasing asked; ``writer``: none kept; else the dominant
    loss). ``budget_left_out`` (only when nonzero): ``{"written": written rows, "agent": part A rows}`` the per-command
    budget's plan leaves out of the plan without a budget (``budget_plan``). ``planned``: its planned written rows;
    ``refill``: usable rows it got from its own kept phrasings' other fills (``own``), from the coverage loop's new
    phrasings (``top_up``) and from the re-plan of other patterns' missing rows (``moved_in``) (round 11G)."""
    out = {}
    regen = state.record.get("regenerated") or {}
    for pattern in state.patterns:
        key = pattern.key()
        mine = [r for r in state.rows if r.get("pattern_key") == key and not r.get("phrased_as")]
        rows = [r for r in mine if r.get("kind") != AR.KIND and r.get("kind", "plain") not in D.INTENT_ONLY_KINDS]
        losses = collections.Counter(_row_loss(r, usable, view_actions) for r in rows)
        kept = len((state.phrasings.get(key) or (None, None, []))[2])
        entry = {"asked": asked.get(key, 0), "phrasings": kept, "rows": len(rows), "usable": losses[R.LOSS_USABLE],
                 "losses": {k: v for k, v in sorted(losses.items()) if k != R.LOSS_USABLE},
                 "regenerated": (regen.get(key) or {}).get("attempts", 0),
                 "agent_rows": sum(1 for r in mine if r.get("kind") == AR.KIND and D.row_id(r) in usable),
                 "intent_variations": sum(1 for r in mine if r.get("kind", "plain") in D.INTENT_ONLY_KINDS)}
        budget = state.record.get("budget") or {}
        cut = {kind: ((budget.get("left_out") or {}).get(kind) or {}).get(key, 0) for kind in ("written", "agent")}
        if any(cut.values()):
            entry["budget_left_out"] = cut
        refill = state.record.get("refill") or {}
        entry["planned"] = state.budget_rows.get(key, 0)
        entry["refill"] = {"own": (refill.get("own") or {}).get(key, 0),
                           "top_up": (refill.get("top_up") or {}).get(key, 0),
                           "moved_in": ((refill.get("replan") or {}).get("by_pattern") or {}).get(key, 0)}
        if not entry["usable"]:
            entry["stage"] = (R.BUDGET if not entry["planned"] and cut["written"] else "plan" if not entry["asked"]
                              else "writer" if not kept else _dominant(losses) or R.LOSS_NONE_WRITTEN)
        out[key] = entry
    return out


#: The stage a pattern's missing planned rows were lost at (``fill_report``): its writer call was not made (the call
#: budget or the private-value check refused it), the writer kept fewer phrasings than its rows need, verification
#: refused rows for their text (``TEXT_LOSSES``), the generator could not read them (no reading, a refused prompt, not
#: read: the call budget included), and, for part A, no distinct text reaching the model was left.
WRITER_NOT_CALLED, WRITER_SHORT, VERIFICATION, NOT_READ_STAGE, NO_TEXT_LEFT = (
    "writer_not_called", "writer_kept_too_few", "verification", "not_read", "no_distinct_text_left")


def fill_report(state: "_State", have: Mapping[str, int], *, fills: int = 1) -> dict:
    """What each kind of row of one command was planned and got (round 11G; no silent path), counts only:

    - ``written``: ``planned`` rows (``budget_rows``), phrasings ``asked`` (first request and top-ups) and ``kept``,
      ``made`` (plain rows filled), ``filled`` (usable before the command check, *have*), and how the missing rows were
      found: ``own`` (other fills of the pattern's kept phrasings), ``top_up`` (the coverage loop's new phrasings),
      ``moved`` (the re-plan: other patterns of the command); ``unfilled`` (planned - filled, never below 0),
      ``short_patterns`` and ``missing_by_stage`` (each short pattern's missing rows by the stage they were lost at:
      ``WRITER_NOT_CALLED``, ``WRITER_SHORT``, ``VERIFICATION``, ``NOT_READ_STAGE``; before the re-plan moved rows to
      other patterns), ``spare_unused`` (fills of kept phrasings never made), ``ended_at_one`` and
      ``ended_at_one_reasons`` (round 11H: the one-line writer requests that kept nothing, which end their branch of the
      halving rule, and the writer checks' reasons, ``REFUSED_PRIVATE`` for one the private-value check refused; their
      rows are in ``WRITER_SHORT``, or ``WRITER_NOT_CALLED`` when no part of the pattern's request was sent);
    - ``agent``: ``planned``, ``filled`` (usable part A rows), ``moved``, ``unfilled``, ``short_patterns`` and
      ``missing_by_stage`` (``NO_TEXT_LEFT``)."""
    refill = state.record.get("refill") or {}
    split = state.record.get("writer_split") or {}
    written_keys = [k for k, r in state.budget_rows.items() if r > 0]
    plain = collections.defaultdict(list)
    for r in state.rows:
        if not r.get("phrased_as") and r.get("kind", "plain") == "plain":
            plain[r["pattern_key"]].append(r)
    stages: collections.Counter = collections.Counter()
    short = 0
    for key in written_keys:
        rows_planned = state.budget_rows[key]
        missing = rows_planned - have.get(key, 0) + ((refill.get("replan") or {}).get("by_pattern") or {}).get(key, 0)
        if missing <= 0:
            continue
        short += 1
        if key not in state.phrasings:
            stages[WRITER_NOT_CALLED] += missing
            continue
        made = plain[key]
        never = max(0, rows_planned - len(made))
        losses = collections.Counter(_row_loss(r, set(), None) for r in made)
        text = sum(losses[k] for k in TEXT_LOSSES)
        for stage, n in ((WRITER_SHORT, never), (VERIFICATION, text), (NOT_READ_STAGE, missing)):
            take = min(missing, n)
            if take:
                stages[stage] += take
                missing -= take
    found = [ph.id for k in written_keys for ph in (state.phrasings.get(k) or (None, None, []))[2]]
    per = {ph.id: rows_per_phrasing(state.phrasings[k][0], fills) for k in written_keys if k in state.phrasings
           for ph in state.phrasings[k][2]}
    planned_w = sum(state.budget_rows[k] for k in written_keys)
    filled_w = sum(have.get(k, 0) for k in written_keys)
    written = {"planned": planned_w, "asked": sum(state.asked.get(k, 0) for k in written_keys),
               "kept": len(found), "made": sum(len(plain[k]) for k in written_keys), "filled": filled_w,
               "own": sum((refill.get("own") or {}).values()), "top_up": sum((refill.get("top_up") or {}).values()),
               "moved": (refill.get("replan") or {}).get("moved", 0), "unfilled": max(0, planned_w - filled_w),
               "short_patterns": short, "missing_by_stage": dict(sorted(stages.items())),
               "spare_unused": sum(max(0, per[pid] - state.fills_used.get(pid, 0)) for pid in found),
               "ended_at_one": split.get("ended_at_one", 0),
               "ended_at_one_reasons": dict(sorted((split.get("ended_at_one_reasons") or {}).items()))}
    agent_rec = state.record.get("agent_rows") or {}
    planned_a = sum(q for q in state.agent_quota.values() if q > 0)
    filled_a = sum(1 for r in state.rows if r.get("kind") == AR.KIND and not r.get("extraction_unusable"))
    agent = {"planned": planned_a, "filled": filled_a, "moved": (agent_rec.get("replan") or {}).get("moved", 0),
             "unfilled": max(0, planned_a - filled_a),
             "short_patterns": agent_rec.get("short_patterns", 0),
             "missing_by_stage": {NO_TEXT_LEFT: agent_rec.get("not_built", 0)} if agent_rec.get("not_built") else {}}
    return {"written": written, "agent": agent}


def rows_plan_summary(per_command: Mapping[str, dict]) -> dict:
    """The run's totals of ``fill_report`` per kind, and the commands that end below their planned rows, with how many
    rows each misses (``commands_below_plan``)."""
    out: dict = {}
    for kind in ("written", "agent"):
        total: collections.Counter = collections.Counter()
        stages: collections.Counter = collections.Counter()
        for rec in per_command.values():
            entry = rec.get(kind) or {}
            total.update({k: v for k, v in entry.items() if isinstance(v, int) and not isinstance(v, bool)})
            stages.update(entry.get("missing_by_stage") or {})
        out[kind] = {**dict(sorted(total.items())), "missing_by_stage": dict(sorted(stages.items()))}
    out["commands_below_plan"] = {name: {k: rec[k]["unfilled"] for k in ("written", "agent") if rec[k]["unfilled"]}
                                  for name, rec in sorted(per_command.items())
                                  if rec["written"]["unfilled"] or rec["agent"]["unfilled"]}
    return out


def _dominant(losses: Mapping[str, int]) -> Optional[str]:
    """The loss category with the most rows (ties by name), or None when nothing was lost."""
    lost = {k: v for k, v in losses.items() if v and k != R.LOSS_USABLE}
    return min(lost, key=lambda k: (-lost[k], k)) if lost else None
