"""The package's one text normalisation and word rule (bd fix-0iuo.17, made generic in fix-0iuo.23).

- ``normal``: Unicode NFKC, then case folded: every language-neutral comparison of the package reads text this way.
- ``text_words``: the word tokens of running text (Unicode ``\\w`` runs, digits kept).

Nothing here is hand-listed for one workflow or one language, and nothing calls a model. (The earlier helpers that
derived a reference vocabulary and normalised pools had no caller and were deleted in round 2 of fix-0iuo.23.)
"""
from __future__ import annotations

import re
import unicodedata


def normal(text) -> str:
    """*text* as every language-neutral comparison of the package reads it: Unicode NFKC, then case folded."""
    return unicodedata.normalize("NFKC", str(text)).casefold()


def text_words(text) -> list[str]:
    """The word tokens of running text, normalised (``normal``): Unicode ``\\w`` runs, digits kept (``"SKU 42"`` ->
    ``sku``, ``42``). The token rule of the style-leak, scaffolding and distractor checks."""
    return re.findall(r"\w+", normal(text))
