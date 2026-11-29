"""THE label of a request: what the framework's extractor is instructed to answer for a command, given the values the
request states (bd fix-0iuo.23, round 2).

One rule, read from the framework's own objects, never copied: the extractor's signature is the framework's
``signatures.extraction_signature`` (the one ``extract_parameters`` builds its signature with), and every output field of that
signature carries the value the prompt tells the model to return when the request does not mention the field (the
``default`` of its ``dspy.OutputField``: a declared default, else the framework's marker for the type, ``NOT_FOUND`` for a
text, the int and float markers for numbers, also for an ``Optional`` text or number, and None for anything else).

So, for a command and a set of stated values:

- an argument the request states holds its value;
- an argument it leaves out holds the signature's value for it (``extraction_default``);
- an argument the extractor is never asked for (``classifier_decides``) is not in the target at all.

The framework has a second function with a different answer for four shapes: ``signatures.not_given_value`` (what the
runtime holds) gives None for an ``Optional`` text or number, where the prompt says the marker, and ``[]`` for a list
with no default or a ``default_factory``, where the prompt says None (the signature builder reads ``default`` only). The label follows the
PROMPT (what the extractor is told to produce). Proposed framework addition: one ``extraction_default(field_info)`` that
both the signature builder and ``not_given_value`` call, so the two cannot disagree.
"""
from __future__ import annotations

import functools
from typing import Any, Mapping

from .fields import framework_function


@functools.lru_cache(maxsize=None)
def extractor_signature(input_model: Any) -> Any:
    """The framework extractor's signature for *input_model* (without the chain-of-thought field): the framework's
    public ``signatures.extraction_signature``, the one ``extract_parameters`` builds its signature with."""
    build = framework_function("fastworkflow.parameters.signatures", "extraction_signature",
                               "the extractor's signature (its fields and their not-mentioned values)")
    return build(input_model)


def asked_fields(input_model: Any) -> tuple[str, ...]:
    """The arguments the extractor is asked for, in its signature's order (``classifier_decides`` ones left out)."""
    if input_model is None:
        return ()
    fields = getattr(input_model, "model_fields", {}) or {}
    return tuple(n for n in extractor_signature(input_model).output_fields if n in fields)


def extraction_defaults(input_model: Any) -> dict[str, Any]:
    """``{argument: value}``: what the extractor's prompt tells it to return for each asked argument the request does not
    mention (the signature's output-field default)."""
    if input_model is None:
        return {}
    out = extractor_signature(input_model).output_fields
    return {n: out[n].default for n in asked_fields(input_model)}


def target(input_model: Any, stated: Mapping[str, Any]) -> dict[str, Any]:
    """The extractor's answer for a request that states *stated* (``{argument: value}``): every asked argument, its
    stated value or ``extraction_default``. A stated argument the extractor is not asked for is left out; a name that is
    not an argument raises ``KeyError``."""
    fields = getattr(input_model, "model_fields", {}) or {}
    unknown = [n for n in stated if n not in fields]
    if unknown:
        raise KeyError(f"not arguments of {getattr(input_model, '__name__', input_model)}: {unknown}")
    defaults = extraction_defaults(input_model)
    return {n: (stated[n] if n in stated else default) for n, default in defaults.items()}
