"""``python -m fastworkflow.train.shared_utterances <workflow_folder> --out <dir> [options]``: ``generate.generate`` from
the command line. The model is the framework's LM of one role (``--role``, default the synthetic-data role
``SYNDATA_GEN``: ``LLM_SYNDATA_GEN`` and ``LITELLM_API_KEY_SYNDATA_GEN``), read from the env files given the way
``fastworkflow train`` takes them (``--env``, ``--passwords``; default the framework's own defaults for the workflow,
``fastworkflow.cli.find_default_env_files``), built by ``fastworkflow.utils.dspy_utils.get_lm``. Sampling settings
(``--temperature``, ``--max-tokens``, ``--lm-option KEY=JSON``) go to the LM and into the model id of every cache key.
The env files used (paths and sha256 digests, never their contents), the role and the model string are recorded in the
manifest (``run_info``), and so is every option given on the command line (``given_options``). A decision point
given to the decision reader (``--reader-absent decision`` and the like) reads with the framework's remote decision model
(``decision_reader.from_framework``; none without its key, and the run says so); ``--calibration FILE`` is the labelled
recorded training cases its thresholds are calibrated on with ``--decision-calibration``.

A programmatic caller of ``generate.generate`` builds its own ``complete``; ``model_from_env`` is the command line's
(it calls ``fastworkflow.init`` with the env files' values, which the framework needs before any command loads).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import typing
from pathlib import Path
from typing import Any

from . import decision_reader as DR
from . import instructions as I
from .generate import REGISTERS, Options, generate


#: Options the parser builds by hand (they are not one plain value each).
_SPECIAL = {"commands", "statistics_rules", "instructions"}
#: Older spellings of two flags, kept as aliases.
_ALIASES = {"validate": "--no-validation"}


def _flag(name: str) -> str:
    return "--" + name.replace("_", "-")


def _json_tuple(text: str) -> tuple:
    return tuple(json.loads(text))


def _field_type(name: str) -> tuple[Any, bool]:
    """``(base type, optional)`` of an ``Options`` field, read from its ANNOTATION (``typing.get_type_hints``; bd
    fix-0iuo.24 G22: never guessed from the field's name): ``Optional[X]`` is ``(X, True)``."""
    hint = typing.get_type_hints(Options)[name]
    args = [a for a in typing.get_args(hint) if a is not type(None)]
    if typing.get_origin(hint) is typing.Union and len(args) == 1:
        return args[0], True
    return hint, False


def _value_type(default, name: str, optional: bool = False):
    """The argparse type of the ``Options`` field *name*: its annotated type (``_field_type``; a tuple: a JSON list).
    An ``Optional`` field also takes ``none`` (its None)."""
    base, annotated_optional = _field_type(name)
    optional = optional or annotated_optional
    if base is tuple or isinstance(default, tuple) or typing.get_origin(base) is tuple:
        base = _json_tuple
    if not optional:
        return base

    def read(text: str):
        return None if text.strip().casefold() == "none" else base(text)
    read.__name__ = base.__name__
    return read


def _parser() -> argparse.ArgumentParser:
    """Every ``Options`` field is a flag, made from the dataclass itself (so a new option is on the command line at
    once): a flag that defaults to on is ``--no-<name>``, one that defaults to off is ``--<name>``, any other field
    ``--<name> VALUE``."""
    p = argparse.ArgumentParser(prog="python -m fastworkflow.train.shared_utterances", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("workflow_folder")
    p.add_argument("--out", required=True, help="output folder (its cache/ subfolder holds every model answer)")
    p.add_argument("--env", help="env file (default: the framework's, fastworkflow.cli.find_default_env_files)")
    p.add_argument("--passwords", help="passwords env file (default: the framework's, find_default_env_files)")
    p.add_argument("--temperature", type=float)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--lm-option", action="append", default=[], metavar="KEY=JSON",
                   help="another sampling setting for the LM (part of every cache key)")
    p.add_argument("--recordings", help="the workflow's observability store (default: none, day zero)")
    p.add_argument("--heldout", help="JSON or JSON-lines file of held-out requests")
    p.add_argument("--heldout-text-key", action="append", default=None,
                   help="a key whose string values are held-out texts (default: text)")
    p.add_argument("--heldout-id-key", action="append", default=[], metavar="KEY=KIND",
                   help="a key whose values are held-out ids of an Exclusions field (tasks, traces, span_ids, turn_keys)")
    p.add_argument("--statistics-rule", action="append", default=[], metavar="NAME=JSON",
                   help="a harvest.StatisticsRules field (default: all off)")
    p.add_argument("--instructions-file", help="a JSON object of instructions.Instructions fields (another language); "
                                               "its conventions object replaces the recognition tables")
    p.add_argument("--commands", nargs="*", default=(), help="qualified command names (default: every command)")
    p.add_argument("--calibration", help="JSON-lines labelled recorded training cases ({command, text, arguments}) a "
                                         "decision reader is calibrated on (only with --decision-calibration)")
    for field in dataclasses.fields(Options):
        if field.name in _SPECIAL:
            continue
        default = field.default
        if isinstance(default, bool):
            flags = [_flag(field.name) if not default else "--no-" + field.name.replace("_", "-")]
            flags += [_ALIASES[field.name]] if field.name in _ALIASES else []
            p.add_argument(*flags, dest=field.name, action="store_false" if default else "store_true", default=default)
        elif field.name == "register":
            p.add_argument(_flag(field.name), choices=REGISTERS, default=default)
        elif field.name == "quoting":
            p.add_argument(_flag(field.name), choices=("auto", "off"), default=default)
        else:
            p.add_argument(_flag(field.name), type=_value_type(default, field.name, "Optional" in str(field.type)),
                           default=default)
    return p


def model_from_env(folder: Path, env: str | None, passwords: str | None, role: str, sampling: dict):
    """``(complete, model_id)``: the framework's LM of *role* from the workflow's env files."""
    from dotenv import dotenv_values

    import fastworkflow
    from fastworkflow.utils import dspy_utils

    # the framework's own defaults (``fastworkflow.cli.find_default_env_files``), never file names copied here
    from fastworkflow.cli import find_default_env_files
    default_env, default_passwords = find_default_env_files(folder)
    env_path = Path(env) if env else Path(default_env)
    pw_path = Path(passwords) if passwords else Path(default_passwords)
    if not env_path.is_file():
        raise SystemExit(f"env file not found: {env_path}")
    values = {**dotenv_values(env_path), **(dotenv_values(pw_path) if pw_path.is_file() else {})}
    fastworkflow.init(env_vars=values)
    model = fastworkflow.get_env_var(f"LLM_{role}", default=None)
    if not model:
        raise SystemExit(f"LLM_{role} is not set in {env_path}")
    lm = dspy_utils.get_lm(f"LLM_{role}", cache=False, **sampling)   # the framework resolves the role's key

    def complete(prompt: str) -> str:
        answer = lm(prompt)[0]
        if isinstance(answer, dict):         # a dspy LM answers a dict when it carries more than the text
            if "text" not in answer:
                raise ValueError(f"the LM answered a dict without 'text' (keys: {sorted(answer)})")
            return answer["text"]
        return str(answer)

    info = {"role": role, "model": model, "sampling": sampling,
            "env_files": {str(path): hashlib.sha256(path.read_bytes()).hexdigest()[:16]
                          for path in (env_path, pw_path) if path.is_file()}}
    return complete, f"{model}|{json.dumps(sampling, sort_keys=True)}", info


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    folder = Path(args.workflow_folder).resolve()
    sampling = {}
    if args.temperature is not None:
        sampling["temperature"] = args.temperature
    if args.max_tokens is not None:
        sampling["max_tokens"] = args.max_tokens
    for option in args.lm_option:
        key, _, raw = option.partition("=")
        sampling[key] = json.loads(raw)
    complete, model_id, info = model_from_env(folder, args.env, args.passwords, args.role, sampling)
    id_keys = dict(item.partition("=")[::2] for item in args.heldout_id_key)
    rules = tuple((k, json.loads(v)) for k, _, v in (item.partition("=") for item in args.statistics_rule)) or None
    tokens = {a.split("=", 1)[0] for a in (argv if argv is not None else sys.argv[1:]) if a.startswith("--")}
    given = sorted({action.dest for action in _parser()._actions for flag in action.option_strings if flag in tokens})
    values = {f.name: getattr(args, f.name) for f in dataclasses.fields(Options) if f.name not in _SPECIAL}
    instructions = I.ENGLISH
    if args.instructions_file:
        instructions = I.Instructions.from_mapping(json.loads(Path(args.instructions_file).read_text(encoding="utf-8")))
        given.append("instructions")
    options = Options(commands=tuple(args.commands), statistics_rules=rules, instructions=instructions, **values)
    given_options = [g for g in given if g in Options.__dataclass_fields__]
    wants_decision = DR.DECISION in (options.reader_absent, options.reader_choice, options.reader_flag)
    decision = DR.from_framework(instructions) if wants_decision else None
    manifest = generate(folder, args.out, complete=complete, model_id=model_id, recordings=args.recordings,
                        heldout=args.heldout, heldout_text_keys=tuple(args.heldout_text_key or ("text",)),
                        heldout_id_keys=id_keys, options=options, run_info=info, given_options=given_options,
                        decision=decision, calibration=args.calibration)
    print(json.dumps({"calls": manifest["calls"], "rows": manifest["views"]["rows"],
                      "intent": manifest["views"]["intent"].get("rows"),
                      "extraction": manifest["views"]["extraction"]["rows"],
                      "pairs": manifest["views"]["pairs"]["written"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
