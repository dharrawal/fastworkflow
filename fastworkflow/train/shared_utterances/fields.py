"""What a command's ``Signature.Input`` declares about each argument.

Read from the pydantic model only: no model call, no workflow needed.

The framework contract (bd fix-0iuo.23). The generator writes labels and keeps rows by the RUNTIME's rules, so it calls
the framework for them and never copies them:

- the value an argument holds when nothing gives it (``not_given_for``: ``fastworkflow.parameters.signatures.not_given_value``);
- the one validation driver (``fill.check_row``: ``fastworkflow.parameters.validate.validate``);
- the readers of the field options (``fastworkflow.planning.planning_commands.option_params`` and the key names of
  ``fastworkflow.parameters.field_options``), where the running framework has them.

A framework without the first two raises ``FrameworkContractMissing`` naming what is needed, at the point of use (never
a fallback). ``framework_contract_missing()`` lists what is missing, for a driver to check before it starts.
"""
from __future__ import annotations

import dataclasses
import datetime
import enum
import importlib
import inspect
import logging
import math
from types import UnionType
from typing import Any, Literal, Optional, Union, get_args, get_origin

from pydantic_core import PydanticUndefined

from .conventions import ENGLISH as ENGLISH_CONVENTIONS, Conventions

log = logging.getLogger(__name__)


# --- the framework contract ---------------------------------------------------------------------------------------------

class FrameworkContractMissing(RuntimeError):
    """The running ``fastworkflow`` lacks an API the generator calls to label or check a row the way the runtime does.

    The generator targets the framework that has ``fastworkflow.parameters`` (the one validation driver) and
    ``fastworkflow.parameters.signatures.not_given_value``; an older framework cannot be used, and nothing falls back."""


#: ``(module, attribute, what the generator needs it for)``: the framework functions without which no row can be labelled
#: or checked as the runtime would.
FRAMEWORK_CONTRACT = (
    ("fastworkflow.parameters.signatures", "not_given_value",
     "the value an argument holds when the request does not give it (the label of an absent argument)"),
    ("fastworkflow.parameters.validate", "validate",
     "the one validation driver of an Input (refusals and rewrites of a row's values)"),
)


def framework_function(module: str, name: str, needed_for: str = "") -> Any:
    """``module.name`` of the running framework, or ``FrameworkContractMissing`` naming it and why it is needed."""
    try:
        found = getattr(importlib.import_module(module), name, None)
    except ImportError as exc:
        raise FrameworkContractMissing(
            f"the generator needs {module}.{name} ({needed_for or 'framework contract'}); this fastworkflow has no "
            f"{module} ({exc}). Run it with the current fastworkflow (the one with fastworkflow.parameters).") from exc
    if found is None:
        raise FrameworkContractMissing(
            f"the generator needs {module}.{name} ({needed_for or 'framework contract'}); this fastworkflow's {module} "
            "has no such function. Run it with the current fastworkflow (the one with fastworkflow.parameters).")
    return found


def framework_contract_missing() -> list[str]:
    """The ``module.name`` of each ``FRAMEWORK_CONTRACT`` function the running framework lacks ([] when it has all)."""
    missing = []
    for module, name, why in FRAMEWORK_CONTRACT:
        try:
            framework_function(module, name, why)
        except FrameworkContractMissing:
            missing.append(f"{module}.{name}")
    return missing


def not_given_for(field: "FieldSpec") -> Any:
    """What the RUNTIME holds for *field* when the request does not give it: the framework's own
    ``not_given_value(field_info)`` (a declared default, a default factory's value, else the framework's marker for the
    type: a text, int or float marker, ``[]`` for a list, None for anything else and for an Optional). Raises
    ``FrameworkContractMissing`` on a framework without it, and ``ValueError`` for a ``FieldSpec`` that carries no pydantic
    ``FieldInfo`` (``read_fields`` always gives one)."""
    if field.info is None:
        raise ValueError(f"{field.name}: a FieldSpec built without its pydantic FieldInfo has no not-given value; "
                         "read the fields with fields.read_fields")
    fn = framework_function(*FRAMEWORK_CONTRACT[0])
    return fn(field.info)


def command_description(signature: Any) -> str:
    """A command's description by the framework's rule: its ``Signature`` docstring, cleaned and on one line
    (``inspect.cleandoc``, whitespace runs joined; the rule of ``planning_commands`` and ``intent_detector``). "" when the
    Signature has none: a caller must report that, never send an empty description to a model."""
    return " ".join(inspect.cleandoc(getattr(signature, "__doc__", None) or "").split())

#: How an argument is carried by a request: a value written in it (a slot the generator fills),
#: or its wording (a choice or a flag, which no slot can carry).
TEXT, INT, FLOAT, DATE, CHOICE, FLAG, OTHER = "text", "int", "float", "date", "choice", "flag", "other"
#: A ``datetime.datetime`` argument: a date with a time of day (a ``date`` argument has none).
DATETIME = "datetime"
SLOT_KINDS = (TEXT, INT, FLOAT, DATE, DATETIME)
@dataclasses.dataclass(frozen=True)
class FieldSpec:
    name: str
    kind: str
    required: bool
    default: Any                       # None when the field has none
    has_default: bool
    choices: tuple = ()
    examples: tuple = ()
    pattern: Optional[str] = None
    low: Optional[float] = None        # bounds of a number, when declared (inclusive unless the flag below says not)
    high: Optional[float] = None
    low_exclusive: bool = False        # ``gt`` on a float: ``low`` itself is not a value (an int's ``gt`` is stored as ``gt + 1``)
    high_exclusive: bool = False       # ``lt`` on a float
    description: str = ""
    sources: tuple[str, ...] = ()      # "Context/command.output_field" this input is fed by
    annotation: Any = None
    metadata: tuple = ()
    classifier_decides: bool = False   # ``json_schema_extra={"classifier_decides": True}``: not the extractor's job
    meanings: tuple = ()               # ((value, meaning), ...) from ``classifier_confirms.meanings``
    optional: bool = False             # the annotation allows None
    #: The framework's copy mark: ``"copied"`` (``copied_from_command_text``), ``"record"``
    #: (``record_named_in_command_text``) or None. A marked value is compared with the request at run time.
    mark: Optional[str] = None
    #: The mark's ``ignore`` words: words the runtime strips from either end of a value before it matches it
    #: (``strip_ignore_words``), so a request may write a value with such a word around it.
    ignore: tuple = ()
    #: TRAINING-ONLY author declarations (bd fix-0iuo.16); nothing at run time reads them.
    #: ``words``: ``((choice value, (word, ...)), ...)`` from ``classifier_confirms.words`` of a choice: the words or short
    #: phrases users write for that value (in declared order, the value's own name not added).
    words: tuple = ()
    #: ``examples_by``: ``(choice field, ((choice value, (example, ...)), ...))`` from the top-level ``examples_by`` key of a
    #: slot field: example values of THIS field for each declared value of ONE choice field of the same ``Input``; ``()``
    #: when none is declared (or none survives the checks of ``read_fields``).
    examples_by: tuple = ()
    #: ``command_text_after_command_name``: at run time a typed call gives this field the text after the command name, so
    #: a request writes its value LAST. Read so a phrasing stage can keep the slot last; nothing here moves it.
    after_command_name: bool = False
    #: The ``json_schema_extra`` keys of the field that neither the generator reads nor the framework knows (not one of
    #: ``planning_commands.PLANNING_COMMAND_FIELD_KEYS``: the author options and the resolver's ``available_from``).
    #: Reported by ``read_fields``.
    ignored_keys: tuple = ()
    #: What the framework extractor's prompt tells it to return when a request does not mention this argument
    #: (``labels.extraction_defaults``); the label of an absent argument. None also for an argument the extractor is not
    #: asked for (``asked`` False).
    extraction_default: Any = None
    #: Whether the framework extractor is asked for this argument (False for ``classifier_decides``).
    asked: bool = True
    #: The pydantic ``FieldInfo`` the spec was read from: the framework's own functions take it (``not_given_for``).
    info: Any = dataclasses.field(default=None, compare=False, repr=False)
    #: The writing conventions the field's values are recognised by (``conventions.Conventions``: the date forms and
    #: number marks an author's example may write): the run's, given to ``read_fields``.
    conventions: Conventions = dataclasses.field(default=ENGLISH_CONVENTIONS, compare=False, repr=False)

    def words_for(self, value: Any) -> tuple:
        """The declared words of choice *value* (``words``), () when it has none."""
        return dict(self.words).get(str(value), ())

    def examples_for(self, on: str, value: Any) -> tuple:
        """The declared example values of this field when choice *on* is *value* (``examples_by``), () when it has none."""
        if not self.examples_by or self.examples_by[0] != on:
            return ()
        return dict(self.examples_by[1]).get(str(value), ())

    @property
    def is_slot(self) -> bool:
        return self.kind in SLOT_KINDS

    @property
    def bounds_problem(self) -> Optional[str]:
        """Why the declared bounds leave no value at all (``gt=0, lt=0``, ``ge=5, le=1``), else None."""
        if self.low is None or self.high is None:
            return None
        if self.low > self.high or (self.low == self.high and (self.low_exclusive or self.high_exclusive)):
            low = f"{'>' if self.low_exclusive else '>='} {self.low}"
            high = f"{'<' if self.high_exclusive else '<='} {self.high}"
            return f"its bounds ({low} and {high}) leave no value"
        return None

    @property
    def unsupported_reason(self) -> Optional[str]:
        """Why the generator cannot write a value for this argument, else None. Such an argument is held absent in
        every pattern (``patterns.levels_of``), and a REQUIRED one makes its command's rows unusable for extraction
        (intent rows only: ``patterns.plan_patterns``)."""
        if self.kind == OTHER:
            return f"its type {_type_name(self.annotation)} is not generated ({_other_why(_base(self.annotation))})"
        return self.bounds_problem

    @property
    def null_when_absent(self) -> bool:
        """A required argument (no default, not Optional) whose extraction default (``extraction_default``, read from
        the framework extractor's signature) is None: a choice, a flag, a date, any type the framework has no marker
        for. The prompt tells the extractor to return None for it when the request does not mention it."""
        return not self.has_default and not self.optional and self.extraction_default is None


def _base(annotation: Any) -> Any:
    """The annotation without ``Optional``."""
    if get_origin(annotation) in (Union, UnionType):
        rest = [a for a in get_args(annotation) if a is not type(None)]
        if len(rest) == 1:
            return rest[0]
    return annotation


def _kind(base: Any) -> tuple[str, tuple]:
    if get_origin(base) is Literal:
        return CHOICE, tuple(get_args(base))
    if isinstance(base, type):
        if issubclass(base, enum.Enum):
            return CHOICE, tuple(member.value for member in base)
        if issubclass(base, bool):
            return FLAG, ()
        if issubclass(base, int):
            return INT, ()
        if issubclass(base, float):
            return FLOAT, ()
        if issubclass(base, datetime.datetime):        # before date: a datetime IS a date subclass
            return DATETIME, ()
        if issubclass(base, datetime.date):
            return DATE, ()
        if issubclass(base, str):
            return TEXT, ()
    return OTHER, ()


def _type_name(annotation: Any) -> str:
    return getattr(annotation, "__name__", None) if isinstance(annotation, type) else str(annotation).replace("typing.", "")


def _other_why(base: Any) -> str:
    """A short reason for an ``OTHER`` type. A list is named apart: ``list[str]`` marked ``copied_from_command_text`` is a
    framework form, and a list kind would plug in here (a ``LIST`` kind, its levels in ``patterns.levels_of``, its pool in
    ``value_pool.build_pool`` and its rendering in ``fill.render``); it is not generated yet."""
    origin = get_origin(base)
    if origin in (list, tuple, set, frozenset) or base in (list, tuple, set, frozenset):
        return "a list of values; list generation is not implemented"
    if origin is dict or base is dict:
        return "a mapping"
    if origin in (Union, UnionType):
        return "a union of several types"
    if isinstance(base, type) and hasattr(base, "model_fields"):
        return "a nested model"
    return "no value generator for this type"


#: The plain JSON Schema keys an Input field may carry in ``json_schema_extra`` that the generator reads.
_SCHEMA_KEYS_READ = ("examples", "description")


def _option_keys() -> dict:
    """``{short: key name}`` from the framework's own constants (``fastworkflow.parameters.field_options``); the short name of each
    copy mark is how ``FieldSpec.mark`` holds it."""
    fo = "fastworkflow.parameters.field_options"
    return {"copied": framework_function(fo, "COPIED_FROM_COMMAND_TEXT"),
            "record": framework_function(fo, "RECORD_NAMED_IN_COMMAND_TEXT"),
            "confirms": framework_function(fo, "CLASSIFIER_CONFIRMS"),
            "after_command_name": framework_function(fo, "COMMAND_TEXT_AFTER_COMMAND_NAME"),
            "from_output": framework_function(fo, "FROM_COMMAND_OUTPUT"),
            "examples_by": framework_function(fo, "EXAMPLES_BY")}


class DeclarationRefused(ValueError):
    """The framework's option reader refuses a field declaration of an ``Input`` (its load error): the runtime would not
    load the command, so nothing is generated for it. The message is the framework's."""


def _framework_params(input_model: Any) -> dict:
    """``{field: Param}`` from the framework's option reader (``fastworkflow.planning.planning_commands.option_params``) for the
    fields that carry a check option (a copy mark, ``classifier_confirms``, ``classifier_decides``). The reader also runs
    the framework's load checks of ``classifier_confirms`` ``words`` and ``examples_by``. Raises ``DeclarationRefused``
    with the framework's message when it refuses a field."""
    reader = framework_function("fastworkflow.planning.planning_commands", "option_params", "the readers of the field options")
    where = getattr(input_model, "__qualname__", None) or getattr(input_model, "__name__", "Input")
    try:
        return {p.name: p for p in reader(input_model, where)}
    except ValueError as exc:            # PlanningCommandFormatError is a ValueError
        raise DeclarationRefused(str(exc)) from exc


def strip_ignore_words(text: str, words) -> str:
    """*text* without the *words* at either end, as the runtime stores a marked value that declares ``ignore`` words: the
    framework's own ``fastworkflow.planning.planning_commands.strip_words`` (``FrameworkContractMissing`` on a framework without
    it; it is called only for a field that declares ignore words)."""
    words = tuple(words)
    if not words:
        return text
    strip = framework_function("fastworkflow.planning.planning_commands", "strip_words",
                               "the label of a marked value that declares ignore words")
    return strip(text, words)


def ignore_words_only(text: str, words) -> bool:
    """Whether *text* holds no value of its own once the runtime strips the ignore *words*: decided on the framework's
    own result (``strip_ignore_words``, the framework's ``strip_words``), never on a word split of the package's. The
    framework strips ignore words from either end and keeps a text of one word whole, so a text made only of ignore
    words comes back as ONE of them: the stored value is then a word the author declared not to be a value. Compared
    case-folded (``"group"``, ``"the group"`` for ``["the", "group"]``). False with no ignore words or an empty text."""
    words = tuple(words)
    if not words or not str(text).strip():
        return False
    left = strip_ignore_words(str(text), words)
    return left.strip().casefold() in {str(w).casefold() for w in words}


def _bounds(metadata, kind: str = INT) -> tuple[Optional[float], Optional[float], bool, bool]:
    """``(low, high, low_exclusive, high_exclusive)``. An int's bounds are stored as the whole numbers they allow, so they
    are inclusive (``gt=0`` is ``low=1``, ``gt=0.5`` is ``low=1``, ``ge=0.5`` is ``low=1``, ``lt=3.5`` is ``high=3``);
    any other number keeps an exclusive bound with the flag set."""
    low = high = None
    low_x = high_x = False
    for meta in metadata:
        if getattr(meta, "ge", None) is not None:
            low, low_x = (math.ceil(meta.ge), False) if kind == INT else (meta.ge, False)
        if getattr(meta, "gt", None) is not None:
            low, low_x = (math.floor(meta.gt) + 1, False) if kind == INT else (meta.gt, True)
        if getattr(meta, "le", None) is not None:
            high, high_x = (math.floor(meta.le), False) if kind == INT else (meta.le, False)
        if getattr(meta, "lt", None) is not None:
            high, high_x = (math.ceil(meta.lt) - 1, False) if kind == INT else (meta.lt, True)
    return low, high, low_x, high_x


def _read_words(choices: tuple, confirms: Any) -> tuple:
    """``FieldSpec.words`` from ``classifier_confirms.words``, in the order of the choices. The framework's loader has
    already checked the declaration (``planning_commands.check_confirms_words``, run by ``option_params``)."""
    raw = confirms.get("words") if isinstance(confirms, dict) else None
    if not raw:
        return ()
    order = [str(c) for c in choices]
    return tuple(sorted(((str(v), tuple(" ".join(w.split()) for w in words)) for v, words in raw.items()),
                        key=lambda e: order.index(e[0])))


def _read_examples_by(raw: Any, choices_of: dict) -> tuple:
    """``FieldSpec.examples_by`` from a field's ``examples_by`` key. The framework's loader has already checked it
    (``planning_commands.check_examples_by``, run by ``option_params``: one choice field of the same Input, its values,
    each example a valid value of this field)."""
    [(on, by_value)] = raw.items()
    order = [str(c) for c in choices_of[on]]
    return (on, tuple(sorted(((str(v), tuple(str(e) for e in examples)) for v, examples in by_value.items()),
                             key=lambda e: order.index(e[0]))))


def read_fields(input_model: Any, problems: Optional[list] = None,
                conventions: Conventions = ENGLISH_CONVENTIONS) -> list[FieldSpec]:
    """The arguments of *input_model* (a ``Signature.Input``), in declaration order. None, or a model with no fields,
    gives [] (a command with no argument: ``patterns.enumerate_patterns`` gives it one plain pattern).

    Declarations are read by the framework's own readers: the check options (copy marks with their ``ignore`` words,
    ``classifier_decides``, ``classifier_confirms`` meanings) through ``fastworkflow.planning.planning_commands.option_params``,
    which also runs the framework's load checks of every option (``words``, ``examples_by`` included); a field it refuses
    raises ``DeclarationRefused`` with its message (the runtime would not load the command). Every other key is read by
    the names of ``fastworkflow.parameters.field_options``. A framework without them raises ``FrameworkContractMissing``.

    A field's default is any declared default, a ``default_factory`` included (``has_default``; ``default`` is the
    factory's value). ``sources`` is the framework resolver's qualified ``available_from`` when the loaded Input carries
    it, else the raw ``from_command_output``. A key that neither the generator reads nor the framework knows is in
    ``FieldSpec.ignored_keys`` and named in *problems*. ``extraction_default`` and ``asked`` come from the framework
    extractor's signature (``labels``). *conventions*: the writing conventions every spec carries
    (``FieldSpec.conventions``; a run passes ``Options.instructions.conventions``)."""
    from . import labels   # noqa: PLC0415  (labels imports this module)

    found_problems: list[str] = []
    specs = []
    model_fields = getattr(input_model, "model_fields", None) or {}
    if not model_fields:
        return []
    keys = _option_keys()
    params = _framework_params(input_model)
    known = set(framework_function("fastworkflow.planning.planning_commands", "PLANNING_COMMAND_FIELD_KEYS"))
    read_keys = {*keys.values(), *_SCHEMA_KEYS_READ}
    defaults = labels.extraction_defaults(input_model)
    choices_of = {n: _kind(_base(i.annotation))[1] for n, i in model_fields.items()}
    for name, info in model_fields.items():
        kind, choices = _kind(_base(info.annotation))
        extra = info.json_schema_extra if isinstance(info.json_schema_extra, dict) else {}
        pattern = next((m.pattern for m in info.metadata if getattr(m, "pattern", None)), None)
        sources = extra.get("available_from") or extra.get(keys["from_output"]) or ()
        has_default = info.default is not PydanticUndefined or info.default_factory is not None
        low, high, low_x, high_x = _bounds(info.metadata, kind)
        confirms = extra.get(keys["confirms"])
        param = params.get(name)
        mark = None if param is None else ("record" if param.subject else "copied" if param.in_request else None)
        ignore = tuple(param.ignore) if param is not None and mark else ()
        decides = bool(param is not None and param.alone)
        meanings = tuple((str(k), str(v)) for k, v in param.means) if param is not None else ()
        ignored = tuple(k for k in extra if k not in read_keys and k not in known)
        for key in ignored:
            found_problems.append(f"{name}: json_schema_extra key {key!r} is read neither by the generator nor by "
                                  "the framework's option reader")
        specs.append(FieldSpec(
            name=name, kind=kind, required=info.is_required(),
            default=info.get_default(call_default_factory=True) if has_default else None, has_default=has_default,
            choices=choices,
            examples=tuple(info.examples or extra.get("examples") or ()),
            pattern=pattern, low=low, high=high, low_exclusive=low_x, high_exclusive=high_x,
            description=info.description or extra.get("description", "") or "",
            sources=(sources,) if isinstance(sources, str) else tuple(sources),
            annotation=info.annotation, metadata=tuple(info.metadata),
            classifier_decides=decides, meanings=meanings,
            optional=_base(info.annotation) is not info.annotation,
            mark=mark, ignore=ignore, words=_read_words(choices, confirms),
            examples_by=_read_examples_by(extra[keys["examples_by"]], choices_of) if extra.get(keys["examples_by"])
            else (),
            after_command_name=extra.get(keys["after_command_name"]) is True, ignored_keys=ignored,
            extraction_default=defaults.get(name), asked=name in defaults, info=info, conventions=conventions))
    if found_problems:
        log.warning("%d declaration notes for %s", len(found_problems), getattr(input_model, "__qualname__", "Input"))
        if problems is not None:
            problems.extend(found_problems)
    return specs


def null_required_choices(fields) -> list[str]:
    """The names of the choices a request that leaves them out would leave without a value."""
    return [f.name for f in fields if f.null_when_absent]


def unsupported_arguments(fields) -> dict[str, str]:
    """``{argument: why}`` for the arguments the generator cannot write a value for (``FieldSpec.unsupported_reason``)."""
    return {f.name: f.unsupported_reason for f in fields if f.unsupported_reason}
