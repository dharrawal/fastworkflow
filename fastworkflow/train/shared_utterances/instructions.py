"""Every instruction the package sends to a model, in ONE place (bd fix-0iuo.23 round 3).

The package writes prompts from two kinds of text: what the workflow being generated for declares (its command names,
docstrings, field descriptions, declared values and examples, seed utterances, splitter examples, personas), read at run
time, and the fixed instructions about the FORM of each task, which live here and nowhere else. ``Instructions`` holds
them as named templates (``str.format`` fields in braces; a literal brace is doubled); ``ENGLISH`` is the default. A
caller who wants another language passes its own ``Instructions`` object wholesale (``generate.Options.instructions``):
nothing else in the package holds a sentence a model reads (``tests/test_shared_utterances_r3.py`` checks it by an AST
scan of every other module and by running the generator with a replaced object).

No template holds a domain noun, an example sentence or an example value: they speak of commands, arguments, values,
requests and forms only. The scaffolding check (``phrasings.scaffold_for``) refuses a request that copies a label or a
state word of these templates; it reads them from the object in use, so a replaced object is checked by its own words.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from typing import Any, Mapping

from .conventions import ENGLISH as ENGLISH_CONVENTIONS, Conventions


@dataclasses.dataclass(frozen=True)
class Instructions:
    """The instruction templates. Every field is text (or a tuple of texts) in one language; the ``{name}`` fields are
    filled by the stage that uses the template. ``language``: a tag recorded in the manifest."""
    language: str = "en"
    #: The writing conventions the package recognises (``conventions.Conventions``): replaced with the templates, through
    #: the same ``Options.instructions`` / ``--instructions-file`` path (a ``"conventions"`` object in the file).
    conventions: Conventions = ENGLISH_CONVENTIONS

    # --- shared pieces ---------------------------------------------------------------------------------------------
    no_description: str = "(no description)"
    no_seeds: str = "(none)"
    none_listed: str = "(none)"
    command_line: str = "Command: {command}"
    described_line: str = "What it does: {doc}"
    #: The workflow context of a command (``generate``: its contexts and the commands beside it there).
    workflow_context: str = ("The workflow this command belongs to, for context only (other commands of the same part "
                             "of the workflow and what they do):\n{siblings}")
    sibling_line: str = "- {name}: {doc}"
    #: How each argument kind of ``fields`` (text, int, float, date, datetime, choice, flag, other) is named in a prompt.
    kind_names: tuple = (("text", "text"), ("int", "int"), ("float", "float"), ("date", "date"),
                         ("datetime", "datetime"), ("choice", "choice"), ("flag", "flag"), ("other", "other"))
    #: One shown sub-task example (``k`` from 1) and the name a writer's line uses for it (``subtask_form``).
    style_example_line: str = "S{k}. {text}"
    #: How a prompt writes a list (bd fix-0iuo.24 M18: no list or join mark is built outside this object): an item of a
    #: bulleted list, a numbered item (``n`` from 1), a quoted value listed under a heading (its JSON form), a value with
    #: its meaning, and the mark that joins several such pairs on one line.
    list_item: str = "- {text}"
    numbered_item: str = "{n}. {text}"
    listed_value: str = "  - {value}"
    meaning_pair: str = "{value}: {meaning}"
    pair_separator: str = "; "

    # --- the writer (phrasings) ----------------------------------------------------------------------------------
    #: ONE example request is shown per writer's call (round 11, ``phrasings.choose_example``): a seed utterance, or the
    #: first sentence of the docstring when there is none (a ``list_item``), with the words of it that write an argument
    #: this request leaves out (``example_leave_out``). Each line follows its sentence shape (``seed_form``); with no
    #: example at all, ``seed_free_form``.
    example_leave_out: str = ("\n  It writes {words}, which THIS request gives no value for: leave those out of your "
                              "requests.")
    seed_form: str = "the sentence shape of the example request"
    seed_free_form: str = "as a user of this command would write it"
    typed_form: str = ("typed form, as the example requests write it: the arguments listed above as `name: value` "
                       "pairs, using each argument's real name exactly as listed above")
    subtask_free_form: str = "one sentence"
    subtask_form: str = "the sentence shape of sub-task example S{k}"
    voice_label: str = "voice"
    form_label: str = "form"
    request_label: str = "IN THIS REQUEST"
    impossible_key: str = "impossible"
    free_word: str = "free"
    no_arguments: str = "None: a request only asks for what the command does."
    #: ``phrasings.WriterSettings.absent_arguments == "named"`` only: the arguments a request gives no value for.
    absent_arguments_line: str = ("\nThis request gives NO value for these arguments, in any words (leave them unsaid): "
                                  "{arguments}.")
    absent_argument_item: str = "`{name}` ({description})"
    argument_head: str = "- `{name}` ({kind}{choices}): {description}"
    choices_listed: str = ", one of: {values}"
    choices_more: str = " and {more} more not listed"
    meanings_line: str = "\n  Meanings: {meanings}"
    slot_kind_note: str = " The value fits `{on}` = {value}, so word the request to fit that."
    slot_example_note: str = (" A value that will fill it looks like {example}: that is only its shape (it may be that "
                              "long); the request writes the slot `{{{name}}}`, never this value.")
    slot_last_note: str = " Write this slot after every other slot: it ends the request's values."
    slot_rule_line: str = ("\n  {label}: write a slot `{{{name}}}` exactly once where the value goes. Never write a "
                           "real value in its place.{notes}")
    value_rule_line: str = "\n  {label}: {rule}{note}"
    flag_default_value: str = ("{value}, which is the command's default: the request must say so in words (never as a "
                               "slot), and must never ask for the opposite.")
    flag_true: str = "true: the request must ask, in words, for what the description above says (never as a slot)."
    flag_false: str = ("false: the request must ask, in words, for the opposite of what the description above says, so "
                       "that a reader can tell it is false (never as a slot).")
    choice_value: str = ("the value '{value}'{meant}: the request must make clear, by wording alone, that this is what "
                         "is meant (never as a slot). Do not leave it out and do not hint at any other value of {name}.")
    choice_meant: str = " (that is: {meaning})"
    #: ``WriterSettings.value_wording == "explicit"`` (round 12, bd fix-0iuo.28): each given choice or flag value is
    #: stated with its declared meaning (the argument's description) and must be unmistakable in the request's own
    #: words; a flag at its default must not invite the opposite reading (``{opposite}``: ``flag_opposite_*``).
    flag_true_explicit: str = ("true: the request must ask, unmistakably and in its own words, for this: {description} "
                               "(never as a slot).")
    flag_false_explicit: str = ("false: the request must say, unmistakably and in its own words, that it does NOT want "
                                "this: {description} (never as a slot).")
    flag_default_explicit: str = ("{value}, which is the command's default: the request may leave it unsaid, but must "
                                  "write nothing a reader could take as {opposite} (never as a slot).")
    flag_opposite_of_false: str = "asking for this: {description}"
    flag_opposite_of_true: str = "declining this: {description}"
    choice_value_explicit: str = ("the value '{value}'{meant} of {name} ({description}): the request must make it "
                                  "unmistakable, in its own words, that this value is meant (never as a slot); a reader "
                                  "who sees only the request must not be able to read any other value of {name}, or "
                                  "none, from it.")
    free_rule: str = ("{word}: the request may give a value for it or not, written in plain words as a user would "
                      "(never as a slot); it is not checked.")
    choice_words_note: str = (" Users call this value by any of these words: {words}. Each numbered line below that "
                              "says 'call `{name}` \"...\"' names the one word to use for it in that request (its own "
                              "name is only one of them); write that word as a user would, in a natural place.")
    line_call_word: str = 'call `{name}` "{word}"'
    slot_rule_with_slots: str = ("Every request contains each of these slots exactly once, spelled exactly like this: "
                                 "{slots}. No other braces anywhere.")
    slot_rule_no_slots: str = "No request contains braces: this pattern has no slots."
    rejected_attempts: str = ("\n\nEarlier attempts for this exact pattern were rejected; do not repeat their "
                              "mistakes:\n{attempts}")
    rejected_attempt_line: str = '- "{text}" -> {reason}'
    #: Why a phrasing was rejected (round 12, bd fix-0iuo.28; ``generate.rejection_reason``), per argument: what a
    #: reader read (or the code check found) against what THIS request gives. Declared names and values only.
    rejected_named_reason: str = "a reader who saw only the request read it differently: {details}"
    rejected_argument_read: str = "`{name}` was read as {read}, but THIS request gives {want}"
    rejected_read_value: str = "{value}"
    rejected_read_unstated: str = "not stated"
    rejected_read_some_value: str = "given a value"
    rejected_want_value: str = "{value}"
    rejected_want_absent: str = "no value for it (leave it unsaid)"
    rejected_detail_separator: str = "; "
    rejected_code_named_reason: str = "filled with values, it was refused: {details}"
    rejected_code_missing: str = "the value of `{name}` was not written as given"
    rejected_code_absent: str = "a value of `{name}` was written, but THIS request gives no value for it"
    rejected_code_second: str = "a second value of `{name}` was written"
    #: Why a check of the request text refused an attempt (``phrasings`` refusal identifier, underscores as spaces).
    rejected_check_reason: str = "a check of the request text refused it: {check}"
    #: What each writer check (``phrasings`` refusal identifier) says, for ``rejected_check_reason``'s ``{check}``
    #: (``check_text``): an identifier is never shown to a model (round 8: "no json array" reached a prompt).
    check_empty: str = "the request is empty"
    check_slot_for_absent_argument: str = "it writes a slot that is not one of the slots listed"
    check_unknown_slot: str = "it writes a slot that is not one of the slots listed"
    check_repeated_slot: str = "it writes a slot more than once"
    check_missing_slot: str = "it leaves out a slot it must write"
    check_braces_left_over: str = "it writes braces that are not a listed slot"
    check_after_command_name_slot_not_last: str = "the slot that must come last is not last"
    check_example_value_copied: str = "it writes a shown example value instead of its slot"
    check_style_example_word_copied: str = "it copies a word of a sub-task example"
    check_duplicate: str = "it repeats another request"
    check_scaffolding: str = "it copies a label or word of these instructions"
    check_other: str = "see the rules above"
    writer_rules: str = """Rules:
- Every request follows the argument instructions above, all of them.
- A value written by wording (a choice, a flag) must be unambiguous to a reader who sees only the request.
- Vary the wording and the order of the arguments; do not reuse the same frame twice.
- A slot stands for one value. Write it where the value goes, with no descriptive words inside the braces, no quote
  marks around it and no surrounding text that is part of the value.
- Write only the request text: no explanations, no numbering, no quotes around the whole request.
- If a line cannot be written without breaking one of the instructions above (they contradict each other for this
  request), write {{"{impossible}": "<one sentence on why>"}} in its place instead of a request that breaks one."""
    writer_answer: str = ("Answer with one JSON array of {count} items (each a string, or an impossible object), in the "
                          "order of the lines above, and nothing else.")
    numbered_form: str = "{label}: {form}"
    writer_prompt: str = """You are writing test requests for a software command that users call in plain language.

{command_line}
{described_line}

The arguments THIS request gives and what it must do with each (the descriptions are the command's own rules; follow them):
{arguments}

{slot_rule}

An example request for this command (follow its sentence shape and vocabulary; it does not follow this pattern):
{seeds}{again}

Write {count} different requests, one for each line below:
{numbered}

{rules}

{answer}"""
    subtask_whose_workflow: str = "this workflow's splitter"
    subtask_style_block: str = ("\n\nSub-task example texts of {whose}. They are about other commands: take from them "
                                "only their sentence shape, length and punctuation, never their words or values:"
                                "\n{examples}")
    #: The writer's leak rule (``phrasings.WriterSettings.style_leak``): ``example_content`` and ``prompt``.
    subtask_leak_rule: str = ("\n- Use no word that only one sub-task example writes (its content words), unless this "
                              "command's description, arguments or example requests above use it.")
    subtask_leak_rule_prompt: str = ("\n- Use no word of the sub-task examples that this command's description, arguments "
                                     "and example requests above do not use.")
    subtask_prompt: str = """You are writing test requests for a software command. A request does not reach this command as a user typed it: a planner first splits the user's message into separate sub-tasks and writes each one out on its own, and the command reads one sub-task's text. Write such sub-task texts.

{command_line}
{described_line}

The arguments THIS request gives and what it must do with each (the descriptions are the command's own rules; follow them):
{arguments}

{slot_rule}

An example request a user typed for this command (for vocabulary only: its register is not the one to write, and it does not follow this pattern):
{seeds}{style}{again}{register}

Write {count} different requests, one for each line below (each line names the form to use):
{numbered}

{rules}{leak_rule}

{answer}"""
    register_head: str = ("The register of a sub-task text, measured on the {n} sub-task example texts shown above "
                          "(follow it; the argument instructions win where they differ):")
    register_length: str = "- Length: {low} to {high} words (median {median})."
    register_shape: str = ("- {multi} of {n} have more than one sentence; {colon} of {n} contain a colon; {comma} of {n} "
                           "contain a comma; {question} of {n} end as a question; {quoted} of {n} put a value in quote "
                           "marks.")
    register_rules: str = ("- One self-contained request per text, on one line: no list, no markdown, no line break.\n"
                           "- Write each slot bare, with no quote marks around it: quoting is added afterwards where "
                           "this workflow quotes.")

    # --- distractor clauses (phrasings.write_distractors) ------------------------------------------------------------
    distractor_argument_line: str = "- `{name}` ({kind}): {description}"
    distractor_style: str = ("\n\nSub-task example texts of {whose} (take only their sentence shape, length and "
                             "punctuation, never their words):\n{examples}\n\n{register}")
    distractor_prompt: str = """You are writing side clauses for test requests of a software command. A side clause stands beside a request and mentions one other value in passing, a value that is NOT what the request is about.

{command_line}
{described_line}
Its arguments:
{arguments}

Example requests for this command (for vocabulary only):
{seeds}{style}

Write {count} different side clauses. Each one:
- contains the slot {{{slot}}} exactly once, where the other value goes, and no other braces;
- makes clear that {{{slot}}} is not the value of any argument of this command;
- states no value of any argument of this command, and no value from the example requests;
- is one short sentence or clause, with no explanation, numbering or quotes around it.

Answer with one JSON array of {count} strings and nothing else."""

    # --- style variations of rows that passed (variations, round 11; intent view only, unchecked) ----------------------
    #: One line per request to rewrite: the voice to write it in (a persona) and the request with its slots.
    variation_line: str = "{n}. {label}: {persona}\n   Request: {text}"
    variation_prompt: str = """You are rewriting test requests for a software command in the voices of other users.

{command_line}
{described_line}

Rewrite each numbered request below as the user described on its line would write it. Keep what it asks for and every
slot exactly as written: each slot in braces (such as {slot_example}) stays once, spelled exactly the same, and stands
where its value goes; write no other braces, no value of your own and no other request, and leave out nothing it asks
for. A request with no slot gets none.

{numbered}

Answer with one JSON array of {count} strings, in the order of the requests above, and nothing else."""

    # --- the decision model (decision_reader, round 11) ---------------------------------------------------------------
    #: The questions a decision model answers with a probability for each option (``decision_reader``): which declared
    #: value of a choice a request means (or none), and whether it asks for what a flag describes.
    decision_instruction: str = "Decide one argument of the job from what the request says."
    decision_request: str = "the user's request"
    decision_job: str = "the job the request is planned as"
    decision_choice_question: str = "Which {name} does the request mean? {description}"
    decision_not_stated: str = "the request does not say which {name}"
    decision_flag_question: str = "Does the request ask for this: {description}?"
    decision_flag_yes: str = "yes: {description}"
    decision_flag_no: str = "no: the request does not ask for this, or says not to"

    # --- the blind reader (blind_check) -------------------------------------------------------------------------------
    blind_meanings: str = " Meanings: {meanings}."
    blind_words: str = " Users also call a value by other words: {words}."
    #: ONE answer shape for every argument and both readers (``blind_check.read_entry``): an object with the words that
    #: settle the argument and its value.
    blind_choice: str = "- `{name}`: {description}{meanings} Values: {values}. Answer an object {shape}."
    blind_choice_shape: str = ('{{"words": "<the words of the request that settle it, copied exactly, or empty when none '
                               'do>", "value": <one of the values, or null when the request\'s words do not settle it>}}')
    blind_flag: str = "- `{name}`: {description} Answer an object {shape}."
    blind_flag_shape: str = ('{{"words": "<the words of the request that settle it, copied exactly, or empty when none '
                             'do>", "value": <true when the request asks for exactly this, false when it clearly asks '
                             'for the opposite, otherwise null>}}')
    blind_slot: str = ('- `{name}`: {description} Answer an object {{"words": "<the words of the request that refer to '
                       'this argument, copied exactly, or empty when none do>", "value": <the value a program should '
                       'receive for this argument from this request, as text, or null when the request does not give '
                       'one and it would have to be asked>}}.')
    blind_prompt: str = """You are checking what requests say. Each numbered request below was typed by a user for the command
`{command}`: {doc}

For each request, answer from its own words what it says about each argument listed here. A choice has the value whose
meaning the request's words express, also when they express it in other words than the value's name (read the
meanings). Answer null only when nothing in the request points to any value of that argument; do not assume a value
because it is the usual one.
{questions}

Requests:
{numbered}

Answer with one JSON object whose keys are the request numbers ("1", "2", ...) and whose values are objects
with one entry per argument above, each entry an object with "words" and "value" as described, and nothing else."""
    blind_prompt_confirm: str = """Command `{command}`: {doc}

Below are user requests. For each one, decide what it says about every argument listed. For each argument first copy
the exact words of the request that settle it (or "" when no words do), then give the answer. A choice is the value
whose meaning those words express, even in other words than the value's name; when no words point to any value the
answer is null. Never answer from what would be usual or likely.
{questions}

Requests:
{numbered}

Answer with one JSON object: keys are the request numbers ("1", "2", ...), values are objects with one entry per
argument, each entry an object with "words" and "value" as described above. Nothing else."""

    # --- the command reader (command_check) -------------------------------------------------------------------------
    command_arguments: str = " Arguments: {names}."
    command_prompt: str = """Users send requests to a workflow, and each request is run by one of the workflow's commands. These are
the commands (name, what it does, and example requests):

{listing}

For each numbered request below, decide from its own words which commands above fit it. List exactly one command name
when one command fits the request better than every other; list two or more when they fit it equally well; list none
when no command above fits it. Write each name exactly as it is listed above.

Requests:
{numbered}

Answer with one JSON object whose keys are the request numbers ("1", "2", ...) and whose values are JSON arrays of
command names, and nothing else."""

    # --- the value proposer (value_proposals) ------------------------------------------------------------------------
    proposal_intro: str = "You are preparing test data for a software command that users call in plain language."
    proposal_argument: str = "- `{name}` ({kind}): {description}{choices}{pattern}{examples}"
    proposal_choices: str = " One of: {values}."
    proposal_pattern: str = ("\nEvery value must match this regular expression as a whole (the entire value, start to "
                             "end): {pattern}")
    proposal_examples: str = ("\n  Its declared example values, shown as evidence of SHAPE only (length, casing, "
                              "punctuation): write values of that shape that are DIFFERENT from all of them:\n{listed}")
    proposal_not_repeat: str = "\n  Values not to repeat (already declared): {values}"
    proposal_other_line: str = "- {name}: {description}"
    records_prompt: str = """{intro}

{command_line}
{described_line}
{context}
Arguments to write values for, together:
{blocks}

The command's other arguments, for context only:
{rest}

Write {count} different records. Each record is the values ONE user's request could give for all of these arguments at
once, so the values of one record must belong together and be consistent with each other.
- Make them realistic for this command and this workflow, as they would be written inside a sentence.
- Vary the records: different values, and only as much variety of shape as each argument's examples show.
- Each value is the value alone: no surrounding quotes, no explanation, no placeholder text.
- Never repeat a declared example value: every value must differ from the values listed as not to repeat.

Answer with one JSON array of {count} objects, each with exactly the keys {keys}, and nothing else."""
    conditional_general_examples: str = ("\nValues of this argument in general look like these (casing, punctuation). "
                                         "They may be of a different kind than the one asked for here: write values of "
                                         "the kind asked for, with the length and form that fits that kind, and do not "
                                         "reuse these:\n{listed}")
    conditional_choice_examples: str = ("\nIts declared example values when `{on}` is {value}, shown as evidence of SHAPE "
                                        "only: write others of the same shape and length that are DIFFERENT from all "
                                        "of them:\n{listed}")
    conditional_vary_free: str = "- Vary them in length and form, as values of this argument plausibly vary."
    conditional_vary_like: str = ("- Vary them only as much as the examples vary in length and form, and vary "
                                  "everything else (the values themselves).")
    conditional_vary_kind: str = ("- Vary the values themselves; keep to the length and form that values of the kind "
                                  "asked for usually have.")
    conditional_prompt: str = """{intro}

{command_line}
{described_line}
{context}
Argument to write values for: {name} ({kind})
Its description: {description}{pattern}{examples}{not_repeat}

This request has {on} = {value}{meant}. {on_description}
So every value must fit `{on}` = {value} and must not fit any other value of `{on}` ({choices}) instead.

The command's other arguments, for context only:
{rest}

Write {count} different values a user's request could give for `{name}` in this case.
- Realistic for this command and this workflow, as they would be written inside a sentence.
{vary}
- Each value alone: no surrounding quotes, no explanation, no placeholder.
- No two alike, none that is a description of the argument instead of a value, and none of the values not to repeat.

Answer with one JSON array of {count} strings and nothing else."""
    conditional_meant: str = " ({meaning})"
    dependency_text_line: str = "- {name}: {description}"
    dependency_choice_line: str = "- {name}: {description} Values: {values}"
    dependency_prompt: str = """You are reading the declaration of a software command that users call in plain language.

{command_line}
{described_line}
{context}
Text arguments (a value is written in the request):
{texts}

Choice arguments (a value is picked from a fixed list):
{choices}

For each text argument, say which ONE choice argument decides what its values look like, or null when no choice
argument does. Only a choice whose values change what the text value looks like counts (different kinds of value, or
different forms of the value). NOT a dependency: a choice whose values do not change what the text value looks like.

Also say, for each dependency, whether the choice describes the VALUE as written (a choice saying which form the written
value has), so that a request cannot state the choice without also writing the value; or not (a request can state the
kind without writing any value).

Answer with one JSON object whose keys are the text arguments above (all of them) and whose values are either null
or an object {{"on": "<choice argument>", "describes_the_written_value": true or false}}, and nothing else."""

    def check_text(self, identifier: str) -> str:
        """What the writer check *identifier* (a ``phrasings`` refusal reason; ``scaffolding:<kind>`` for every
        scaffolding kind) says to a writer: the ``check_<identifier>`` field, else ``check_other``."""
        name = "check_" + str(identifier).split(":", 1)[0]
        value = getattr(self, name, None) if name in {f.name for f in dataclasses.fields(self)} else None
        return value if isinstance(value, str) else self.check_other

    def kind(self, kind: str) -> str:
        """The name of argument kind *kind* in a prompt (``kind_names``; the kind itself when it is not listed)."""
        return dict(self.kind_names).get(kind, kind)

    def digest(self) -> str:
        """A digest of every template (the manifest records it; a replaced object has its own)."""
        return hashlib.sha256(json.dumps(dataclasses.asdict(self), sort_keys=True, ensure_ascii=False).encode()
                              ).hexdigest()[:16]

    def labels(self) -> tuple:
        """The instruction labels a request may not carry followed by a colon (``phrasings.scaffold_for``): the line
        labels of the writer's prompt and the labels of its forms (the words before a colon, at most three)."""
        forms = [self.seed_form, self.seed_free_form, self.typed_form]
        heads = [h for h in (self.label_head(f) for f in forms) if h]
        return tuple(dict.fromkeys([self.voice_label, self.form_label, self.request_label, self.impossible_key, *heads]))

    def label_head(self, text: str) -> str:
        """The label *text* opens with: its words before the first colon mark (``Conventions.colon_marks``) when they
        are no more than the words of the longest fixed label of these instructions (``label_words``); "" otherwise."""
        marks = self.conventions.colon_marks
        found = re.search("[" + re.escape(marks) + "]", text) if marks else None
        if found is None:
            return ""
        head = text[:found.start()].strip()
        return head if len(self.conventions.words(head)) <= self.label_words() else ""

    def label_words(self) -> int:
        """The word count of the longest fixed label of the writer's prompt (``voice_label``, ``form_label``,
        ``request_label``, ``impossible_key``; words by ``Conventions.words``): how long a form's label may be (bd
        fix-0iuo.24 M23: derived from the labels in use, not a fixed number)."""
        return max(len(self.conventions.words(t)) for t in (self.voice_label, self.form_label, self.request_label,
                                                              self.impossible_key))

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "Instructions":
        """An ``Instructions`` from a JSON object of its fields (``--instructions-file``): lists are read as tuples
        (nested ones too) and a ``conventions`` object as ``Conventions.from_mapping``; a key that is not a field raises
        ``TypeError``. A field the object leaves out keeps its default."""
        def tuples(v):
            return tuple(tuples(x) for x in v) if isinstance(v, list) else v
        out = {k: (Conventions.from_mapping(v) if k == "conventions" else tuples(v)) for k, v in values.items()}
        return cls(**out)

    def placeholders(self) -> tuple:
        """The texts the prompts write for what a command lacks (a request writing only their words is scaffolding)."""
        return (self.no_seeds, self.no_description, self.none_listed, self.no_arguments)


#: The default instructions (English).
ENGLISH = Instructions()


def fill(template: str, **values: Any) -> str:
    """*template* with its ``{name}`` fields filled (``str.format``)."""
    return template.format(**values)
