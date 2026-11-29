"""The writing conventions the package RECOGNISES in text, in ONE replaceable object (bd fix-0iuo.23 round 5).

The package reads some marks of how text is written: which marks quote a value, which marks group the digits of a
number or end its whole part, which date forms an author's example may be written in, which marks end a sentence or
ask a question, which marks are a colon or a comma. These are conventions of writing systems, not facts about a
workflow, so none of them is a module constant anywhere else in the package (``tests/test_shared_utterances_r5.py``
scans for such tables). ``Conventions`` holds them; ``ENGLISH`` holds the values the package has always used (the
default behaviour); a caller replaces them through the SAME path as the instruction templates:
``instructions.Instructions.conventions`` (``generate.Options.instructions``, ``--instructions-file`` with a
``"conventions"`` object). The manifest records their digest.

Every table only decides what can be RECOGNISED (in a declared example, a splitter example, a reader's answer, a
template); nothing here is ever written into a request unless an author's own example writes it.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from typing import Any, Mapping


@dataclasses.dataclass(frozen=True)
class Conventions:
    """The recognition tables. Every field is data; the readers that use one name it in their docstring."""
    #: Quote marks a request may put around a value: (opening, closing) (``fill``: whether a value is already quoted,
    #: whether a template already quotes a slot; ``blind_check`` and ``command_check`` strip them from an answer).
    quote_pairs: tuple = (("'", "'"), ('"', '"'), ("`", "`"), ("‘", "’"), ("“", "”"))
    #: Marks that also stand inside a word as an apostrophe ("person's"): such a mark quotes only where it is not
    #: between two letters (``fill.slot_in_quotes``).
    apostrophe_marks: tuple = ("'",)
    #: ``(mark, regular expression)``: how a value written inside quote marks is recognised in a text, group 1 the
    #: value (``register.quoted_spans``; the order breaks ties between marks used equally often).
    quoted_value_patterns: tuple = (
        ("'", r"(?<![\w'])'([^'\n]*?\w[^'\n]*?)'(?![\w])"),
        ('"', r'"([^"\n]+)"'),
        ("`", r"`([^`\n]+)`"),
        ("‘", r"‘([^’\n]+)’"),
        ("“", r"“([^”\n]+)”"),
        ("«", r"«\s*([^»\n]+?)\s*»"),
        ("„", r"„([^“”\n]+)[“”]"),
        ("「", r"「([^」\n]+)」"),
    )
    #: The quote mark and the second mark a quoting policy uses when the workflow's texts quote with none of
    #: ``quoted_value_patterns`` (``register.quote_policy_from_examples``; the second is used when the first is the mark
    #: itself, then the first one is the second's).
    fallback_quote_marks: tuple = ("'", '"')
    #: (group mark, decimal mark) pairs an author's declared example may write a number with; a number is WRITTEN in a
    #: form only when an example shows it (``fill.value_formats``).
    number_marks_written: tuple = ((",", "."), (".", ","), (" ", ","), (" ", "."), (" ", ","), (" ", ","),
                                   ("'", "."))
    #: (group mark, decimal mark) pairs a READER's answer may use for a number: each reading is tried
    #: (``blind_check.values_match``).
    number_marks_read: tuple = ((",", "."), (".", ","), (" ", "."), (" ", ","), ("'", "."), (" ", "."),
                                (" ", ","), (" ", "."), (" ", ","))
    #: Marks that may stand between digit groups of a text that is a number, and marks that may follow it (a text that
    #: is a number is never quoted: ``fill.QuotePolicy``).
    number_text_marks: str = ".,'’   "
    number_suffix_marks: str = "%"
    #: The date forms a declared text example is matched against (strftime directives with digits only: a month name
    #: or AM/PM would depend on the running locale), the marks between a date and a time, and the time forms
    #: (``value_pool.written_date_formats``: only a form that reproduces an author's own example is ever written).
    date_formats: tuple = ("%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%d.%m.%Y", "%Y/%m/%d", "%d-%m-%Y", "%m-%d-%Y", "%Y%m%d")
    datetime_separators: tuple = (" ", "T", ", ")
    time_formats: tuple = ("%H:%M", "%H:%M:%S")
    #: Marks that end a sentence, mark a question, are a colon, are a comma (``register.register_profile``; the colon
    #: marks also end an instruction label, ``instructions.Instructions.labels``).
    sentence_end_marks: str = ".?!。？！؟।"
    question_marks: str = "?？؟"
    colon_marks: str = ":："
    comma_marks: str = ",，、"
    #: Marks that join an argument name to a value in a typed request besides the colon marks (``name=value``:
    #: ``phrasings.scaffolding_problem``'s argument label).
    assignment_marks: str = "=＝"
    #: A letter run longer than this with no space marks a script written without spaces between words
    #: (``generate``'s tokenisation warning: a report, it changes no output). A policy number, recorded with this table.
    unspaced_run_letters: int = 40
    #: What a WORD is for every word count of the package (``words``: register lengths, quote length buckets, value
    #: word counts of the harvest and the near-duplicate rule): a regular expression whose matches are the words.
    #: The default, a run of non-space characters, is right for scripts written with spaces between words; a script
    #: written without them needs another (``generate``'s tokenisation warning says when the workflow's texts look so).
    word_pattern: str = r"\S+"
    #: The scaffolding check's two word-count rules (``phrasings.scaffolding_problem``, ``scaffold_for``), policy numbers
    #: recorded with this table: a state word of the prompt is scaffolding when an argument name is within this many
    #: words of it, and an argument description is refused as a label only when its head has at least this many words
    #: (a one-word head is an ordinary word).
    state_word_window: int = 3
    description_label_min_words: int = 2
    #: What is written between two words, or between a request and a clause joined to it (``join``: the distractor
    #: clause of ``fill.distractor``, the values text of ``probe``): a space for a script written with spaces between
    #: words, "" for one written without them (set it with ``word_pattern``).
    word_separator: str = " "

    def words(self, text: str) -> list:
        """The words of *text* (``word_pattern``)."""
        return re.findall(self.word_pattern, str(text))

    def join(self, *parts) -> str:
        """*parts* (texts) written one after the other as one text, ``word_separator`` between them; each part's outer
        whitespace removed and an empty part left out."""
        return self.word_separator.join(p.strip() for p in map(str, parts) if p.strip())

    def decimal_marks(self) -> str:
        """Every decimal mark of ``number_marks_read`` and ``number_marks_written``, once each, in order."""
        return "".join(dict.fromkeys(d for _g, d in (*self.number_marks_read, *self.number_marks_written)))

    def datetime_formats(self) -> tuple:
        """Every ``date_formats`` x ``datetime_separators`` x ``time_formats`` form, in that order."""
        return tuple(f"{d}{sep}{t}" for d in self.date_formats for sep in self.datetime_separators
                     for t in self.time_formats)

    def quote_marks(self) -> str:
        """Every mark of ``quote_pairs`` (opening and closing), once each, in order."""
        return "".join(dict.fromkeys(m for pair in self.quote_pairs for m in pair))

    def digest(self) -> str:
        """A digest of every table (the manifest records it)."""
        return hashlib.sha256(json.dumps(dataclasses.asdict(self), sort_keys=True, ensure_ascii=False).encode()
                              ).hexdigest()[:16]

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "Conventions":
        """A ``Conventions`` from a JSON object of its fields (lists read back as tuples, nested ones too); a key that
        is not a field raises ``TypeError``."""
        return cls(**{k: _tuples(v) for k, v in values.items()})


def _tuples(value: Any) -> Any:
    return tuple(_tuples(v) for v in value) if isinstance(value, list) else value


#: The default conventions: the values the package has always recognised.
ENGLISH = Conventions()
