"""The first verification step of a row: the code check (round 11, bd fix-0iuo.25). Free and exact; no model call.

A filled row passes when every value its pattern GIVES for a text, number or date argument is written in its text, and
no OTHER value of its command's pool is (a value of an argument the pattern holds absent is a leak; another value of a
given argument makes the request ambiguous). "Written" is the framework's own rule (``parameters.rules.written_at`` on
the text folded as the framework folds a request, ``parameters.rules.fold`` and lower case: dashes and case set aside, at
word boundaries); a given value's own occurrences are set aside before the other values are looked for, so a pool value
that is part of a given value ("Ann" in "Ann Lee") is not a leak. What code cannot judge (a choice or a flag carried by
wording, an absent argument written in words that are no pool value) is the reader's (``generate``'s second step).

The result names arguments only, never a value (a value can be a recorded one).
"""
from __future__ import annotations

from typing import Iterable, Mapping, Optional

from .fields import framework_function

#: What the check needs of the framework.
NEEDED = "the framework's rule for a value written in a request"


def _rules():
    fold = framework_function("fastworkflow.parameters.rules", "fold", NEEDED)
    written_at = framework_function("fastworkflow.parameters.rules", "written_at", NEEDED)
    return fold, written_at


def folded(text: str) -> str:
    """*text* as the framework compares a written value against a request (``rules.fold``, lower case)."""
    fold, _ = _rules()
    return fold(str(text)).lower()


def _has_word(value: str) -> bool:
    return any(ch.isalnum() for ch in value)


def code_check(text: str, given: Mapping[str, str], others: Iterable[tuple[str, str]]) -> Optional[dict]:
    """None when the row passes; else ``{"missing": [arguments whose given value is not written], "other": [arguments
    one of whose other pool values is written]}`` (names only). *given*: ``{argument: the value as the text writes
    it}`` (``fill.Row.written``). *others*: ``(argument, value text)`` of every value of the command's pool (values equal
    to a given value, and values with no letter or digit, are not looked for)."""
    fold, written_at = _rules()
    masked = folded(text)
    missing = []
    for name, value in given.items():
        value = str(value)
        at = written_at(value, masked)
        if at < 0:
            missing.append(name)
            continue
        width = len(fold(value).lower())
        while at >= 0:
            masked = masked[:at] + "\0" * width + masked[at + width:]
            at = written_at(value, masked)
    own = {folded(v) for v in given.values()}
    other = sorted({name for name, value in others
                    if _has_word(str(value)) and folded(str(value)) not in own and written_at(str(value), masked) >= 0})
    if not missing and not other:
        return None
    return {"missing": sorted(missing), "other": other}
