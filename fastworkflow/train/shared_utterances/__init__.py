"""One synthetic set for intent detection and parameter extraction (bd fix-0iuo; made generic in fix-0iuo.23).

Staged here, imported by nothing in the framework yet. ONE entry point runs it for a workflow:
``generate.generate(workflow_folder, out_dir, complete=..., model_id=...)``, or from the command line
``python -m fastworkflow.train.shared_utterances <workflow_folder> --out <dir>`` (``__main__``: the model of the
framework's synthetic-data role from the workflow's env files). It writes the filled rows, the intent view, the
extraction view, extraction training pairs whose prompt is the framework extractor's own, ``manifest.json`` (every
setting with its source, call counts, per-command skips) and ``author_report.md``; every model answer is cached in one
folder, so a rerun with the same inputs makes no model call. The package holds NO application knowledge: no application,
domain, command or field name, no field-name pattern, no example sentence, no model vendor and no default fitted on one
data set. Every fact it uses comes from one of four places, in this order: the workflow's own declarations, the
framework's own code (called, never copied), the workflow's recordings when a store is given, and an explicit input of
the caller (a file of the workflow or a named parameter with a neutral default). Anything it cannot handle is raised as a
specific error or recorded in a structured report the caller receives (counts and names, never a recorded text).

**What a workflow must provide.** Its command files: each command's ``Signature`` with an ``Input`` model (a command with
no ``Input`` has no fields and is still a command), descriptions on the ``Signature`` and its fields. The current
framework (the one with ``fastworkflow.parameters`` and ``fastworkflow.parameters.signatures.not_given_value``): the stages
that label or check a row call it and raise ``fields.FrameworkContractMissing`` on an older one.

**What is optional, and what it adds.**

- Field declarations the framework already defines: ``examples``, ``Literal`` choices with ``classifier_confirms``
  (``meanings``, ``words``), ``examples_by``, ``from_command_output``, the copy marks, bounds and ``pattern``; an
  ``Output`` model, whose ``ui.table`` groups say which list fields are columns of one table (``harvest.Declarations``).
- The splitter examples the workflow declares (``split_examples``, read through the framework's
  ``workflow_agent.split_examples(folder, workflow_only=True)``): with them requests are written as sub-task lines in the register and quoting
  measured on those examples (quoting from the workflow's declared values found written there); without them, like the
  seed utterances, unquoted. The framework's own splitter examples are never used as a workflow's.
- A recordings store (the framework's ``observability.sqlite3``, default location ``harvest.default_store_path``) and the
  held-out ids and texts to keep out of it (``harvest.Exclusions``, ``heldout_texts``).
- A confirmations file, ``<workflow>/harvest_confirmations.json`` (``harvest.Confirmations``): links, id fields, label/id
  pairs and marker fields a person confirmed after reading ``links.md``. Recorded evidence alone never applies a link.

**Which shapes exist, and how often each appears** (round 11, bd fix-0iuo.25). Every combination of argument STATES
of a command is a pattern (an answer shape: absent or given for a text, number or date argument, each declared value of
a choice, each flag state, required and optional alike; ``patterns.enumerate_patterns``): the full product, unless the
CALLER gives a budget (``Options.max_patterns``), when the plainest pattern, every single-argument variation, a 2-wise and
a 3-wise cover are kept and what was left out is reported. Every pattern gets a minimum of rows
(``Options.min_rows_per_shape``); beyond it, the plan (``generate.plan_phrasings``) spreads the rest of the run's size
over the patterns so that the share of rows STATING each argument (a value that is not its default, the framework's
``parameters.check.is_given_value``, flags included), and of each choice VALUE, lands on its target
(``generate._answer_targets``): the recorded rate where the recordings show one (``Options.recorded_targets``), else
a required argument in every row and an optional one at ``Options.day_zero_stated_rate`` (default: uniform over its
enumerated levels); a choice's values uniform (recorded value shares only with ``Options.recorded_choice_shares``). A pattern
that holds a required argument absent is covered by its minimum but never allowed to dominate (its argument's target is
every row). Under a binding per-command row budget (``Options.command_row_budget``, ``generate.budget_plan``) a
complete request keeps its minimum for every pattern, but of the patterns holding a required argument absent only the
"missing shapes" do (``Options.missing_shape_minimum``, default one per required argument, the others plain:
``patterns.missing_shapes``); the rest get rows only after every other pattern holds its plan's rows without the
budget. A recorded
statistic moves the plan's weights, never removes a declared level, and never zeroes a declared value.

**One writer's call per pattern** (``phrasings.phrase``): it is shown ONE example request (``phrasings.choose_example``:
a seed utterance, the unused ones first, preferring one that writes no argument the pattern holds absent, judged in
code; else told which words to leave out; the docstring's first sentence when there is no seed), and told which
required arguments the request must not mention (``Options.required_not_given``). **Every row is verified in two
steps**: the code check (``verify.code_check``: every given value written, no other pool value written; free and
exact), then a reader of what code cannot judge, an absent argument, a choice or a flag carried by wording: the LLM
blind reader (``blind_check``) or a decision model (``decision_reader``), per decision point (``Options.reader_*``).
**The planned rows are filled** (round 11G): the writer is asked for one phrasing per planned row of a pattern, never
more than the plan without a budget, and nothing for a pattern planned no row (``generate.writer_count``); a request
that keeps no phrasing, or that the private-value check refuses (round 11I), is halved until a part keeps or a
one-line part ends the branch (round 11H, ``generate.ask_halving``; a call-budget refusal is not split); its rows
come from its phrasings first, then their other fills (``generate.more_fills``). A pattern whose usable rows fall below
its planned rows takes the rest from its own phrasings' other fills, then is written again for the shortfall only,
told what was refused (the coverage loop, ``Options.coverage_attempts``), then the rows still missing go to the other
patterns of the command that have rows to spare, by the plan's frequency (``generate.replan``; part A rows too); a
command never passes its planned rows and one that cannot reach them is reported with the count and the stage
(manifest ``commands.<c>.rows_plan``, ``command_row_budget.rows_plan``). The LLM reader reads a command's requests
in shared batches (requests of several patterns per call, each cached and judged on its own). Rows that passed every
check may get style variations in the voices of the framework's personas (``variations``,
``Options.persona_variations``): an additional, UNCHECKED step whose rows go to the intent view only. Part A
(``agent_rows``, ``Options.agent_rows``): agent-format texts built in code with exact labels, for the forms the
framework's code parsers leave to the extraction model; extraction view only. Nothing is trimmed afterwards; the
manifest records, per argument, the target and its basis, the planned share and the realised share in the extraction
view, per command and pattern the rows, losses and the stage that lost an empty one, and the blind check's pass and
agreement rates per argument level, with a check that refused every row of a declared value reported as suspect.

**Day zero** (no recordings): every stage works. The harvested tier is empty, the recorded statistics are the documented
defaults (``harvest.recorded_statistics(None, ...)``: no stated rate, uniform choice weights, no value-shape
reference).

**Recordings** (``harvest``, ``value_dedup``, ``value_links``): read READ-ONLY through the framework's own store contract
(schema version, span name and attributes, terminal statuses); which commands are planning commands and which commands
their steps call is what the framework says (``harvest.workflow_declarations``); which Output fields hold record ids is
what the workflow declares or confirms. What recordings supply to generation is computed in one place, with counts and a
stated minimum-evidence rule: values per field, per-field stated rates, per-choice weights and value-shape distributions,
all from records outside the caller's held-out set (the number left out is reported).

**Privacy.** Harvested files hold real values: they are written only inside the caller-given directory, which gets a
marker file (``harvest.PRIVATE_MARKER_FILE``). With recordings, ``generate`` treats EVERY output it writes (the rows, both
views, the pairs, the caches, the logs) as private: it writes them only under an output directory it has verified git
ignores (or that is in no git work tree), each folder with the marker, and refuses otherwise unless the caller passes
``Options.allow_unignored_outputs``, which the manifest records. No function logs or prints a value, no recorded value is
put in a prompt (``generate.PrivateValueInPrompt``: a prompt holding a whole word equal to a harvested value of
``Options.private_check_min_chars`` characters or more, default 1, the strictest: every harvested value, unless the
workflow's own public text writes it, which puts it in the day-zero prompts too; such a prompt is not sent and is
counted), and no manifest or report key is derived from refusal or recorded text.

**Proposed values fit the workflow.** Every proposal prompt carries the command's description, the commands beside it in
its contexts and what they do, and the field's own description and declared examples; declared examples are shown as
shape evidence and listed as values not to repeat; a proposed value that repeats one is refused in code (a jointly proposed record
is refused when every value it gives repeats one, and keeps a repeated value beside new ones, counted; a value at its
field's default means the field is not given).

**Every policy is an option.** Each number or switch that shapes the output is an ``Options`` field with a stated basis
(``generate.SETTING_BASIS``); every value is in the manifest with its source (``report.SETTING_BASIS`` holds the basis
texts). Most defaults are neutral (off, uniform, all, one); the ones that are not say so in their basis: the SIZE
policies (``phrasings_per_pattern``, ``fills``, ``persona_variations``; every count derived from them by one rule,
``generate.per_pattern_counts``, recorded as ``settings.derived_counts``) and the owner's policies
(``required_not_given``, ``recorded_targets`` with ``statistics_rules``, ``agent_rows``). The
writing conventions the package recognises (quote marks, number marks, date forms recognised in an author's examples,
sentence, question, colon, comma and assignment marks, what a word is, and the scaffolding check's word-count rules)
are ONE replaceable object, ``conventions.Conventions``, carried by ``Instructions.conventions`` and recorded, whole and
by digest, in ``manifest.instructions``; no other module holds such a table.

**Framework reads are public.** The extractor's prompt and answer format (``signatures.extraction_messages``,
``extraction_answer``, ``extraction_signature``), the splitter's examples (``workflow_agent.split_examples``), the store's
redaction text (``observability.store.REDACTED``) and the spans of given turns by name
(``ReadOnlyObservabilityStore.spans_for_turns(keys, name=)``) and the count of spans without a turn row
(``ReadOnlyObservabilityStore.count_spans_without_turn(name=)``) are called by name; a framework without one raises the
package's environment error naming it. The package reads no store table itself (round 5 deleted ``framework_adapter``).

Stages: ``fields`` (what a command's ``Input`` declares), ``patterns`` (value patterns, enumerated in code), ``value_pool``
(the values a slot is filled from, with their tier), ``value_proposals`` (the pool's model tier), ``phrasings`` (a model
writes requests with named slots), ``fill`` (slots filled, validation against the real ``Input``), ``probe`` (patterns and
values checked before any model call), ``blind_check`` (a second reading must agree), ``command_check`` (a reader picks
the command), ``register`` (the register and quoting of the workflow's own examples), ``dataset`` (the intent and
extraction views), ``workflow_vocabulary`` (the one text normalisation), ``instructions`` (every prompt sentence),
``conventions`` (the writing conventions recognised: quote and number marks, date forms, sentence marks),
``report`` (every text written for a person), ``harvest`` / ``value_dedup`` /
``value_links`` (recordings), ``measures`` (the word-count buckets and number summaries the recorded statistics use).
``generate`` runs every stage up to ``dataset`` (``harvest`` only with a store). ``labels`` is THE label
rule: what the framework extractor's prompt tells it to answer for an argument a request does not mention.

**Language.** Every sentence a model reads lives in ONE module, ``instructions`` (``Instructions``, default
``ENGLISH``); a caller who wants another language passes its own object (``Options.instructions``; on the command line
``--instructions-file`` with a JSON object of its fields), and no other module holds a prompt sentence (an AST scan and a
run with a replaced object check it). The generated requests follow the language of the prompt and of the workflow's own
texts. Text is compared Unicode-aware (NFKC, ``casefold``, ``\\w`` in Unicode mode). What a word is comes from ONE
replaceable tokeniser, ``Conventions.words`` (``word_pattern``; ``Conventions.join`` with ``word_separator`` writes two
texts as one): word counts, quote length buckets, the joining of a clause and the decontamination of both views read it.
Its default, a run of non-space characters, suits scripts written with spaces between words; for one written without
them (Chinese, Japanese, Thai) a caller sets a pattern that makes each character a word (decontamination is then a
character n-gram containment). The manifest's ``instructions.tokenisation_warning`` says when the workflow's own texts
look written that way. Number words are the
framework's table (``fastworkflow.parameters.rules.NUMBER_WORDS``); digits of any script and the group/decimal marks an
author's examples write are read and written.
"""
