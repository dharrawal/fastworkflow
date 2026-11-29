"""The decision-model reader of a row (round 11, bd fix-0iuo.25): the optional second reader of the verification step.

The second verification step reads what code cannot judge (``verify``): an argument the pattern holds absent (does the
request give a value for it anyway?), a choice carried by wording (which declared value does it mean?), and a flag
(does it ask for what the flag describes?). These are its three decision points (``POINTS``). The default reader of
every point is the LLM blind reader (``blind_check``; ``generate.Options.reader_*``, chosen by the round 11 measurement);
this module is the other one: a DECISION model that answers a typed choice with a probability for each option, one call
per (request, argument). A row is kept at a point when the model's probability of the pattern's answer is at least the
point's threshold.

The caller gives the model as a ``DecisionModel`` (``from_framework`` builds it from the framework's remote decision
model; without its key there is none, and the run reads every point with the LLM reader and says so). Its questions
are ``Instructions.decision_*``, except the absent point, which is the framework's own runtime check that a statement
gives a value for an argument. Answers are cached under the model id and the whole question.

Thresholds: the caller's (``generate.Options.decision_thresholds``), else per-workflow CALIBRATED ones when the caller
turns calibration on (``generate.Options.decision_calibration``, off by default: the owner's decision) and gives
labelled recorded training cases (``calibrate``; held-out cases never count), else the neutral rule: the pattern's answer
must have at least even odds (``NEUTRAL_THRESHOLD``: the model's own majority answer, no number fitted). The manifest
records which, with its basis.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import threading
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from .fields import CHOICE, FLAG, FieldSpec
from .instructions import ENGLISH, Instructions, fill as _fill
from .patterns import ABSENT, SLOT, VALUE, Pattern
from .phrasings import JsonCache

#: The decision points of the second verification step.
ABSENT_POINT, CHOICE_POINT, FLAG_POINT = "absent", "choice", "flag"
POINTS = (ABSENT_POINT, CHOICE_POINT, FLAG_POINT)
#: The readers a point can be read by (``generate.Options.reader_absent`` / ``reader_choice`` / ``reader_flag``).
LLM, DECISION = "llm", "decision"
READERS = (LLM, DECISION)
#: The neutral threshold: the pattern's answer has at least even odds (the decision model's majority answer).
NEUTRAL_THRESHOLD = 0.5
#: The internal value of a choice the request does not settle (the option a choice question adds).
NOT_STATED = "not stated"
#: The grid a calibrated threshold is chosen from (a numerical setting of the search, not a policy).
GRID = tuple(round(k * 0.01, 2) for k in range(101))
PROMPT_VERSION = 1


@dataclasses.dataclass(frozen=True)
class DecisionModel:
    """A decision model: ``not_given(statement, input_model, argument) -> probability`` that the statement gives no
    value for the argument; ``choose(request, job, question, options) -> {option value: probability}`` with
    *options* ``((value, meaning), ...)``; ``model``: its id (part of every cache key)."""
    not_given: Callable[[str, Any, str], float]
    choose: Callable[[str, str, str, tuple], Mapping[str, float]]
    model: str


def point_of(field: FieldSpec, level: Any) -> Optional[str]:
    """The decision point that reads *field* at pattern *level*: an absent slot is ``absent``, a choice ``choice``, a
    flag ``flag``; a slot the pattern gives is the code check's (None)."""
    if field.is_slot:
        return ABSENT_POINT if level.state == ABSENT else None
    if field.kind == CHOICE:
        return CHOICE_POINT
    if field.kind == FLAG:
        return FLAG_POINT
    return None


def job_of(doc: str, conventions: Any) -> str:
    """The job a request is planned as: the first sentence of the command's docstring (``phrasings.first_sentence``)."""
    from .phrasings import first_sentence   # noqa: PLC0415
    return first_sentence(doc, conventions)


def _choice_options(field: FieldSpec, ins: Instructions) -> tuple:
    meanings = dict(field.meanings)
    return tuple((str(v), str(meanings.get(str(v), v))) for v in field.choices) + (
        (NOT_STATED, _fill(ins.decision_not_stated, name=field.name)),)


def expected_answers(field: FieldSpec, level: Any, implied: bool = False) -> set:
    """The answers of the decision model that agree with *level* (``blind_check.expected``'s rule): an absent choice
    is not stated or its default; a choice value is that value (and not stated when it is the default, or when the
    phrasing leaves it unwritten, *implied*); a flag is its value, an absent flag its default (``false`` when it has
    none); an absent slot is ``not_given``."""
    if field.is_slot:
        return {"not_given"}
    if field.kind == FLAG:
        value = level.value if level.state == VALUE else (field.default if field.has_default else False)
        return {"true" if value else "false"}
    if level.state == ABSENT:
        return {NOT_STATED, str(field.default)} if field.has_default and field.default is not None else {NOT_STATED}
    out = {str(level.value)}
    if (field.has_default and level.value == field.default) or implied:
        out.add(NOT_STATED)
    return out


class Reader:
    """Reads requests with a ``DecisionModel`` at the decision points it is given (*points*), with *thresholds*
    (``{point: threshold}``). *charge(stage, text)*: the run's call guard (counts the call, refuses one over the budget
    or holding a private value: it raises); *cache*: a ``JsonCache``. ``stats`` counts ``calls``, ``cached``,
    ``failed`` (a call that raised other than the guard: no score, the row is not kept), over the reader's life; one
    ``read``'s own counts go to its *tally* too (round 12, bd fix-0iuo.28: a caller that reads several commands with one
    reader reports each command's tally, never the running total, which added earlier commands' counts again)."""

    def __init__(self, model: DecisionModel, points: Iterable[str], thresholds: Mapping[str, float], *,
                 cache: Optional[JsonCache] = None, charge: Optional[Callable[[str, str], None]] = None,
                 ins: Instructions = ENGLISH, refusals: tuple = ()):
        self.model, self.points, self.thresholds = model, frozenset(points), dict(thresholds)
        self.cache, self.charge, self.ins, self.refusals = cache, charge, ins, tuple(refusals)
        self.stats = {"calls": 0, "cached": 0, "failed": 0, "refused": 0}
        self._lock = threading.Lock()

    def _count(self, key: str, tally: Optional[dict]) -> None:
        with self._lock:
            self.stats[key] += 1
            if tally is not None:
                tally[key] = tally.get(key, 0) + 1

    def _key(self, *parts: str) -> str:
        return hashlib.sha256("|".join([str(PROMPT_VERSION), self.model.model, *parts]).encode()).hexdigest()[:24]

    def probabilities(self, point: str, text: str, field: FieldSpec, input_model: Any, job: str,
                      tally: Optional[dict] = None) -> Optional[dict]:
        """``{answer: probability}`` of one (request, argument) question at *point*, cached; None when the call was
        refused (``refusals``) or failed. *tally*: a dict this question's counts are added to as well (``stats``)."""
        ins = self.ins
        if point == ABSENT_POINT:
            question, options = field.name, ()
        elif point == CHOICE_POINT:
            question, options = _fill(ins.decision_choice_question, name=field.name,
                                      description=field.description or "").strip(), _choice_options(field, ins)
        else:
            description = field.description or field.name
            question = _fill(ins.decision_flag_question, description=description)
            options = (("true", _fill(ins.decision_flag_yes, description=description)),
                       ("false", _fill(ins.decision_flag_no)))
        key = self._key(point, text, job, question, json.dumps(options, ensure_ascii=False))
        hit = self.cache.get(key) if self.cache else None
        if hit is not None:
            self._count("cached", tally)
            return dict(hit["probabilities"])
        try:
            if self.charge is not None:
                self.charge("decision", "\n".join([text, job, question, *(m for _v, m in options)]))
            self._count("calls", tally)
            if point == ABSENT_POINT:
                p = float(self.model.not_given(text, input_model, field.name))
                found = {"not_given": p, "given": 1.0 - p}
            else:
                found = {str(k): float(v) for k, v in dict(self.model.choose(text, job, question, options)).items()}
        except self.refusals:
            self._count("refused", tally)
            raise
        except Exception:   # noqa: BLE001  a failed call is counted; the row has no score and is not kept
            self._count("failed", tally)
            return None
        if self.cache:
            self.cache.set(key, {"point": point, "argument": field.name, "probabilities": found})
        return found

    def read(self, text: str, fields: Sequence[FieldSpec], pattern: Pattern, input_model: Any, job: str,
             implied: Iterable[str] = (), unchecked: Iterable[str] = (), tally: Optional[dict] = None) -> dict:
        """``{"ok", "mismatches": [{argument, point, score, threshold}], "scores": {argument: score}}`` of *text* at
        this reader's points: a point's score is the probability of the pattern's answers (``expected_answers``); the
        row is kept when every score is at least its point's threshold. A refused call raises (*refusals*). *tally*:
        a dict this reading's counts are added to as well (``stats``)."""
        implied, skip = set(implied), set(unchecked)
        bad, scores = [], {}
        for field in fields:
            if field.name in skip or field.classifier_decides:
                continue
            level = pattern[field.name]
            point = point_of(field, level)
            if point is None or point not in self.points:
                continue
            found = self.probabilities(point, text, field, input_model, job, tally)
            want = expected_answers(field, level, field.name in implied)
            score = None if found is None else sum(found.get(a, 0.0) for a in want)
            scores[field.name] = score
            threshold = self.thresholds.get(point, NEUTRAL_THRESHOLD)
            if score is None or score < threshold:
                bad.append({"argument": field.name, "point": point, "score": score, "threshold": threshold})
        return {"ok": not bad, "mismatches": bad, "scores": scores}


# ---------------------------------------------------------------- per-workflow calibration (off by default)

def truth_level(field: FieldSpec, value: Any) -> Any:
    """The pattern level a labelled recorded value stands for: a slot is given when its value is one the runtime reads
    as given (``fill.given_value``) and is not the extraction default; a choice is its value (absent for none, the
    runtime's not-given value or its default when the default is not None); a flag its value (absent when not a bool)."""
    from .fill import given_value   # noqa: PLC0415
    from .patterns import Level   # noqa: PLC0415
    if field.is_slot:
        given = value is not None and given_value(field, value) and value != field.extraction_default
        return Level(SLOT) if given else Level(ABSENT)
    if field.kind == FLAG:
        return Level(VALUE, value) if isinstance(value, bool) else Level(ABSENT)
    if value is None or str(value) not in {str(c) for c in field.choices}:
        return Level(ABSENT)
    return Level(VALUE, next(c for c in field.choices if str(c) == str(value)))


def calibration_rows(reader: Reader, cases: Sequence[Mapping], specs: Mapping[str, tuple]) -> dict:
    """``{point: [(score, bad)]}`` over labelled *cases* (``{"command", "text", "arguments"}``; *specs*: ``{command:
    (fields, input_model, job)}``): for each argument at each point, the pattern holding the case's own answer is a good
    row and every other declared answer a bad one (the absent point: one row, bad when the case gives the argument)."""
    from .patterns import Level   # noqa: PLC0415
    rows: dict = {p: [] for p in POINTS}
    for case in cases:
        spec = specs.get(case.get("command"))
        if spec is None:
            continue
        fields, input_model, job = spec
        labels = case.get("arguments") or {}
        for field in fields:
            if field.classifier_decides or field.name not in labels:
                continue
            truth = truth_level(field, labels[field.name])
            if field.is_slot:
                if ABSENT_POINT in reader.points:
                    found = reader.probabilities(ABSENT_POINT, case["text"], field, input_model, job)
                    score = None if found is None else found.get("not_given", 0.0)
                    if score is not None:
                        rows[ABSENT_POINT].append((score, truth.state == SLOT))
                continue
            point = CHOICE_POINT if field.kind == CHOICE else FLAG_POINT if field.kind == FLAG else None
            if point is None or point not in reader.points:
                continue
            found = reader.probabilities(point, case["text"], field, input_model, job)
            if found is None:
                continue
            levels = [Level(ABSENT)] + [Level(VALUE, c) for c in field.choices] if point == CHOICE_POINT \
                else [Level(VALUE, True), Level(VALUE, False)]
            truth_answers = expected_answers(field, truth)
            for level in levels:
                want = expected_answers(field, level)
                rows[point].append((sum(found.get(a, 0.0) for a in want), not (truth_answers & want)))
    return rows


def choose_threshold(rows: Sequence[tuple[float, bool]]) -> Optional[dict]:
    """The threshold of *rows* (``(score, bad)``; a row is kept when its score is at least the threshold) that minimises
    the share of good rows dropped plus the share of bad rows kept (each class weighed equally: no prevalence or cost
    ratio is assumed), the smallest on a tie (``GRID``); None without both good and bad rows."""
    good = [s for s, b in rows if not b]
    bad = [s for s, b in rows if b]
    if not good or not bad:
        return None
    best = None
    for t in GRID:
        dropped = sum(s < t for s in good) / len(good)
        kept = sum(s >= t for s in bad) / len(bad)
        if best is None or dropped + kept < best["cost"] - 1e-12:
            best = {"threshold": t, "cost": round(dropped + kept, 6), "good_dropped": round(dropped, 4),
                    "bad_kept": round(kept, 4)}
    return {**best, "good": len(good), "bad": len(bad)}


def from_framework(ins: Instructions = ENGLISH) -> Optional[DecisionModel]:
    """The framework's remote decision model as a ``DecisionModel``, or None when the framework has none configured
    (no key). The absent point asks the framework's own runtime check of whether a statement gives a value for an
    argument; a choice or flag question is a typed choice (``Instructions.decision_*``). The framework exposes neither
    the model nor the check publicly: this reads ``workflow_agent._jev_lm`` and ``signatures._check_field_given``, the
    narrowest calls (proposed framework additions: a public accessor of each)."""
    from .fields import framework_function   # noqa: PLC0415
    lm = framework_function("fastworkflow.agent.workflow_agent", "_jev_lm")()
    if lm is None:
        return None
    check = framework_function("fastworkflow.parameters.signatures", "_check_field_given")
    import dspy   # noqa: PLC0415
    from dspy.experimental import Choice   # noqa: PLC0415

    def not_given(statement: str, input_model: Any, name: str) -> float:
        verdict, probability = check(lm, statement, name, input_model.model_fields[name])
        return float(probability) if verdict == "not_given" else 1.0 - float(probability)

    def choose(request: str, job: str, question: str, options: tuple) -> dict:
        signature = dspy.make_signature({
            "request": (str, dspy.InputField(desc=ins.decision_request)),
            "job": (str, dspy.InputField(desc=ins.decision_job)),
            "value": (Choice[tuple(options)], dspy.OutputField(desc=question)),
        }, ins.decision_instruction)
        with dspy.context(lm=lm):
            choice = dspy.Predict(signature)(request=request, job=job).value
        probabilities = {str(k): float(v) for k, v in (choice.probabilities or {}).items()}
        return probabilities or {str(choice.value): float(choice.confidence)}

    return DecisionModel(not_given, choose, f"decision:{type(lm).__name__}")
