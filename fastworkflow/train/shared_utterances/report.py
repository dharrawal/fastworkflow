"""Every text the generator writes for a PERSON, in one place (bd fix-0iuo.23 round 5): the manifest's basis and reason
texts, the row marks of the checks, the warnings, and the author report (``author_report.md``).

None of it is a prompt. Structurally (``tests/test_shared_utterances_r5.py``): this module imports no module that builds
a prompt (``instructions`` or a module importing it), calls no model, and no call of a prompt-building function anywhere
in the package is given one of its names. Every sentence a model reads is in ``instructions.Instructions``.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from .fields import TEXT

#: Where a setting's value came from (``manifest.json``).
DEFAULT, WORKFLOW, RECORDINGS, AUTHOR, CALLER, DERIVED = "package default", "derived from the workflow", \
    "derived from recordings", "author declaration", "caller option", "derived from other settings"
GIVEN = "given by the caller"

#: The reason identifiers of a refused model call (``generate.CallRefused.reason``).
BUDGET = "budget"
PRIVATE = "a harvested value would reach the model"

#: What a framework read is for (``fields.framework_function``'s message when the framework lacks it).
NEEDED_DEMOS = "the labelled examples the parameter extractor is shown"
NEEDED_PROMPT = "the parameter extractor's prompt for a request"
NEEDED_ANSWER = "the parameter extractor's answer format"
NEEDED_PERSONAS = "the workflow's personas file"

#: The privacy state of an output directory (``generate._verify_private_outputs``).
OUTPUTS_IGNORED, OUTPUTS_NO_TREE, OUTPUTS_TRACKED = "git-ignored", "in no git work tree (git cannot track it)", \
    "NOT git-ignored"
NO_RECORDINGS = "no recordings: no harvested value in any output"

#: Basis of the settings the run derives.
VALUES_PER_SLOT = ("phrasings_per_pattern x fills: the most draws one pattern's rows make of a slot, so no fill has to "
                   "repeat a value; it is the number of values asked per proposal call and made per constraint")
DERIVED_COUNTS = ("every count derived from the two size options, by ONE rule (generate.per_pattern_counts): a plan's "
                  "total is phrasings_per_pattern x its patterns (each pattern first gets its minimum, "
                  "min_rows_per_shape, plan_phrasings); an implied pattern is asked phrasings_per_pattern phrasings, the "
                  "plan's mean; values_per_slot: the caller's, else " + VALUES_PER_SLOT)
REGISTER_NONE = "the workflow declares no splitter examples: requests are written like its seed utterances"
QUOTING_NONE = "no splitter examples to read quoting from: values are not quoted"
QUOTING_OFF = "quoting off by the caller"
TYPED_FORM = "commands whose own seed utterances write `name: value`; only they are asked for the typed form"
TARGET_RECORDED = ("recorded stated rates and choice shares where harvest.StatisticsRules accepts them; elsewhere a "
                   "required argument stated in every row, an optional one at day_zero_stated_rate, choice values "
                   "uniform; stated = a value that is not the argument's default (parameters.check.is_given_value), flags "
                   "included; per argument in settings.answer_target_basis")
#: The basis of one argument's target (``settings.answer_target_basis``).
BASIS_RECORDED = "recorded: {stated} of {calls} recorded calls"
BASIS_REQUIRED = "required: stated in every row (no recorded rate)"
BASIS_OPTIONAL = "optional: day_zero_stated_rate {rate} (no recorded rate)"
BASIS_VALUES_RECORDED = "recorded shares of the declared values that are not the default ({calls} recorded calls)"
BASIS_VALUES_UNIFORM = "uniform over the {n} declared values that are not the default (no recorded shares)"
BASIS_VALUES_UNIFORM_NOT_USED = ("uniform over the {n} declared values that are not the default ({calls} recorded calls; "
                                 "recorded shares not used: recorded_choice_shares off)")
BASIS_OPTIONAL_UNIFORM = ("optional: {rate}, the share of its {levels} enumerated levels that state it (uniform over its "
                          "levels: day_zero_stated_rate None; no recorded rate)")
#: A recorded statistic never zeroes a declared level or value (bd fix-0iuo.24 G2/H1): when the recorded rate would
#: leave a level of the argument with no row (0, or 1 for an optional argument) or a declared value with no recorded
#: call would get share 0, the rule of succession is used instead (one pseudo-call of each outcome: the uniform prior).
BASIS_RECORDED_SUCCESSION = ("recorded: {stated} of {calls} recorded calls would leave a declared level with no row; "
                             "rule of succession (stated + 1) / (calls + 2) = {rate}")
BASIS_VALUES_SUCCESSION = ("recorded shares of the declared values that are not the default ({calls} recorded calls); "
                           "{zero} declared value(s) with no recorded call, so the rule of succession (+1 pseudo-call "
                           "per value) keeps every declared value above 0")
BASIS_VALUES_PRIOR = ("recorded shares of the declared values that are not the default ({calls} recorded calls), "
                      "smoothed with {prior} pseudo-call(s) per value (harvest.StatisticsRules.choice_prior)")

#: Per-command reasons and skips.
NO_INPUT = "none (no Input: a command with no arguments)"
DECLARATION_REFUSED = "the framework refuses a field declaration"
UNREADABLE = "the model's answer was not readable"
PROBE_EMPTY = "the probe found no valid fill"
NO_PHRASING_KEPT = "no phrasing kept"
FREE_ARGUMENTS = "free arguments: the text may state values the label holds absent"
NO_EXTRACTION = "no Input: the framework never extracts parameters for this command"
NO_EXTRACTION_PAIRS = "no Input: the framework never extracts for it"
NOT_READ = "not read"
NOT_READ_NO_TWIN = "not read (no fill without recorded values)"
PERSONAS_FAILED = "the framework's persona source could not draw personas (style variations skipped)"
PERSONAS_NONE_DRAWN = "the framework's persona source drew no persona (style variations skipped)"
#: The per-command row budget's basis (``generate.command_budget``; manifest ``settings.command_row_budget_used``).
BUDGET_DERIVED = ("derived: the run's planned rows without a budget ({total}, written and part A) spread equally over its "
                  "{commands} commands: floor({total} / {commands}) = {value} rows per command")
BUDGET_OFF = "0: the caller turned the budget off; every command keeps the rows its plan gives it"
BUDGET_NO_PLAN = "no command has a plan: no budget"
#: Part A rows (``agent_rows``): which views hold them (manifest ``agent_rows.views``).
AGENT_ROWS_VIEWS = ("extraction view only: agent-format texts (the command word and typed arguments) the framework's "
                    "code parsers leave to the extraction model; never intent rows; labels exact by construction, not "
                    "read by a reader")
#: Style variations (``variations``, round 11, owner's decision of 2026-11-25): which views hold them (manifest
#: ``variations.views``).
VARIATION_VIEWS = ("intent view only: style variations of rows that passed every check, in the voices of the "
                   "framework's personas, UNCHECKED (no code check, reader, validation or command check); never extraction "
                   "rows or pairs")
#: The decision reader (``decision_reader``): why a point's threshold is what it is, and what happens without a model.
DECISION_NEUTRAL = ("0.5 (neutral): the pattern's answer must have at least even odds, the decision model's majority "
                    "answer; no number fitted")
DECISION_CALIBRATED = ("calibrated on this workflow's labelled recorded training cases (decision_calibration on; "
                       "held-out cases left out): the threshold that minimises the share of good rows dropped plus the "
                       "share of bad rows kept, each class weighed equally")
CALIBRATION_NO_FILE = "decision_calibration is on but no calibration file was given: neutral thresholds"
NO_DECISION_MODEL = ("a decision reader was asked for but no decision model is configured (its key is not set): every "
                     "point is read by the LLM reader")
DECISION_GRID = "the calibrated threshold is searched on {low} to {high} in steps of {step}"
#: A pattern whose every argument is a given value: nothing for a reader to judge (the code check judged it).
NOTHING_TO_READ = "nothing to read"
#: The example request of a pattern was told words to leave out (``settings``' per-command ``examples`` counts).
EXAMPLE_LEAVE_OUT = "{source} (leave out)"
STYLE_LEAK_PUBLIC_WORDS = ("the words of every public text of the run, splitter examples excluded (the workflow's "
                           "declarations, personas and the instructions): the example_content style-leak rule allows "
                           "them")
#: The count key of the filled rows the command's own validation refused (``fill.fill_phrasing``; the per-reason keys
#: ``refused (intent only): <reason>`` say why, and no reader parses them).
REFUSED_ROWS = "refused_rows"

#: The marks the blind check writes on a row and the counters it keeps.
BLIND, SECOND = "blind check", "second reader"
FILLS_PASSED, SECOND_PASSED = "fills passed", "second reader passed"
#: The mark of the code check (``verify.code_check``), the first verification step (round 11).
CODE = "code check"
#: The code check's two counters (``generate``'s per-command ``blind_check`` counts).
CODE_MISSING, CODE_OTHER = f"{CODE}: missing", f"{CODE}: other value"
MISREAD = "misread"
#: A fill the reader gave no readable answer for (a generator-side failure, never a misreading), and one whose
#: request's prompt was refused by the private-value check.
UNANSWERED = "unanswered"
REFUSED_READ = "refused (its request held a recorded value)"

#: The ONE loss category of each row (``generate._row_loss``; manifest ``views.extraction.funnel``).
LOSS_USABLE, LOSS_MISREAD, LOSS_UNANSWERED, LOSS_REFUSED, LOSS_NO_TWIN, LOSS_NOT_READ = (
    "usable", "blind misread", "blind unanswered", "refused (private value)", "no public twin", "not read (other)")
LOSS_LABEL, LOSS_COMMAND_CHECK, LOSS_FILTERED, LOSS_NONE_WRITTEN, LOSS_CODE, LOSS_INTENT_ONLY = (
    "label unusable (validation or no Input)", "command check", "other extraction filter", "no row written",
    "code check", "intent view only (unchecked style variation)")

#: Manifest notes.
#: Who writes a pair's target text (byte for byte; bd fix-0iuo.23 round 8, measured 300/300 equal on round 7's set).
ANSWER_BUILDER = ("fastworkflow.parameters.signatures.extraction_answer, as returned (its adapter's own assistant format: "
                  "DSPy's JSONAdapter writes json.dumps(indent=2), so a target with more than one field is multi-line)")
DATE_NOTE = ("the extractor's prompt carries the date of generation (the framework writes today's date); regenerate the "
             "pairs to restamp them")
SOURCE_CHANGED = "the package's source changed during the run"
RERUN = ("a rerun with the same inputs and this cache folder makes no model call; a run from an empty cache differs, "
         "because the model samples")
LABELS = ("labels.target: what the framework extractor's prompt says for each argument (its signature's output-field "
          "defaults); every absent argument is listed in a row's not_given")
PLAN_SOLVER = ("least squares over pattern weights by exponentiated gradient from uniform weights, at most {iterations} "
               "rounds, step {step}, tolerance {tolerance}")
NOT_RUN = "not run"
#: The private-value check's rule (manifest ``private_check.rule``).
PRIVATE_PUBLIC_RULE = ("a harvested value of at least private_check_min_chars characters is private, and refuses any prompt "
                       "that writes it (NFKC, case folded, whole words), unless the run's public text writes it too: the "
                       "instruction templates and conventions in force and the workflow's own declarations (command names "
                       "and descriptions, seeds, argument names, descriptions, choices, examples, words and meanings, "
                       "splitter examples, personas), matched by the same rule; such a value is in the day-zero prompt "
                       "too (decision of 2026-11-23, bd fix-0iuo.23 round 6)")
#: Why a declared answer shape has no extraction row (``generate.coverage_report``), and a suspect blind check
#: (``generate._blind_level_report``).
SHAPE_UNSUPPORTED = "the generator cannot write a value for this argument ({why}): change its type or leave it to a classifier"
SHAPE_REQUIRED_UNSUPPORTED = ("the command's required argument(s) {names} hold a type the generator cannot write a "
                              "value for, so every row of it is an intent row only")
SHAPE_DROP_NULL = "drop_null_required leaves out every pattern without this required argument (a caller option)"
SHAPE_NO_LEVEL = "no pattern level teaches it under the run's rules (a classifier-decided argument is never stated)"
SHAPE_NOT_ENUMERATED = "no kept pattern carries it (the caller's pattern budget, max_patterns, left it out)"
SHAPE_NOT_PLANNED = "the plan asked no phrasing of the patterns that carry it (min_rows_per_shape is 0)"
SHAPE_WRITER = "the writer kept no phrasing of the patterns that carry it (dominant refusal: {why})"
SHAPE_MISREAD_SELF = ("the blind reader did not read `{argument}` as `{shape}` in {n} of the {of} misread rows: its "
                      "description, a choice's `meanings` or `words` can make it clearer to a reader")
SHAPE_MISREAD_OTHERS = ("each of its {of} misread rows failed on other arguments ({others}), never on this one: see their "
                        "notes")
SHAPE_LOST = "its rows were lost to: {why}"
SUSPECT_NEVER_READ = ("the blind reader never read this value as written in {read} reading(s): the writer does not "
                      "express it or a reader cannot tell it from the declarations (description, meanings, words)")
SUSPECT_OTHERS = ("read as written in {agreed} of {read} reading(s), but every such row failed on other arguments "
                  "({others}): the check removed the value with its neighbours")



#: Why each default is what it is (the manifest's ``basis`` of a package default).
SETTING_BASIS = {
    "commands": "every command the framework loads (no selection)",
    "budget": "no cap",
    "seed": "0: any fixed seed; the run is deterministic for a seed and a cache",
    "phrasings_per_pattern": ("phrasings.DEFAULT_COUNT: a SIZE policy of the caller, no basis but the size of the run "
                              "wanted (it is neither derived nor neutral): the mean phrasings per pattern; the plan "
                              "spreads their total over the patterns (plan_phrasings), and every other count derives "
                              "from it by one rule (settings.derived_counts)"),
    "max_patterns": ("None (neutral, the ONE default here and in patterns.enumerate_patterns): no budget, the full "
                     "product of every argument's states; a budget is the caller's: over it, the plainest pattern and "
                     "every single-argument variation, then a 2-wise and a 3-wise cover, and what was left out is "
                     "reported (plan.left_out, levels / pairs / triples not in the plan)"),
    "min_rows_per_shape": ("1: derived from the rule that a declared answer shape is never removed: every pattern the "
                           "plan guarantees gets at least this many planned rows; 0: no minimum (a pattern may then have "
                           "no row)"),
    "coverage_attempts": ("1: the attempt limit of the coverage loop (one regeneration of a pattern whose usable rows are "
                          "below its planned rows once its own kept phrasings have no fill left, asking for the "
                          "shortfall only; the earlier rule's one regeneration); a larger number is more calls for fewer "
                          "missing rows, a caller's choice; recorded with the patterns still short "
                          "(coverage_loop.still_short)"),
    "agent_rows": ("on (the owner's design, bd fix-0iuo.25): part A, the agent-format texts the round 11 pilot found reach "
                   "the extraction model (XML with a tag missing, name=value that is not plain, name: value with "
                   "several arguments or a multi-word value), built in code with exact labels, extraction view only"),
    "persona_variations": ("1: a SIZE policy with no neutral value (owner's decision of 2026-11-25: an additional, "
                           "UNCHECKED step whose rows go to the intent view only). Measured in round 11 at "
                           "variation_batch_size 12 on the framework's examples: library 266 variations asked in 26 "
                           "calls (223 kept, +599 intent-only rows), retail 455 asked in 40 calls (348 kept, +968 rows): "
                           "about one call per 11 passed phrasings for each unit of this setting, a small share of a "
                           "run's calls next to the writer (one call per pattern) and the reader. 1 is the smallest "
                           "setting that writes any variation; a larger number is a caller's choice; 0 writes none"),
    "variation_batch_size": ("1 (neutral): each style variation asked in a call of its own; a caller's cost setting "
                             "(several variations of one command, of any of its patterns, share a call; each keeps its "
                             "own pattern's slots)"),
    "reader_absent": ("llm (round 11 measurement, Phase 0: the LLM reader dropped fewer good and kept fewer bad rows than "
                      "the decision model at its recommended thresholds on 480 recorded training cases and on the "
                      "public rows): who reads whether a request gives a value for an argument its pattern holds "
                      "absent; decision: the decision model (decision_reader)"),
    "reader_choice": ("llm (round 11, Phase 0: the LLM reader is the default reader; the decision model kept as many bad "
                      "rows and dropped fewer good ones on the recorded cases, so decision is a measured option here): "
                      "who reads which declared value a request means"),
    "reader_flag": ("llm (round 11, Phase 0: the LLM reader dropped and kept far fewer wrong rows than the decision "
                    "model): who reads whether a request asks for what a flag describes; decision: the decision model"),
    "decision_thresholds": ("None: a decision reader's threshold per point is calibrated when decision_calibration is on "
                            "and a calibration file is given, else 0.5 (neutral: the decision model's majority answer)"),
    "decision_calibration": ("off (the owner's decision of 2026-11-25): recorded training cases calibrate a decision "
                             "reader's thresholds only when the caller turns this on for the workflow; held-out and "
                             "test cases never count"),
    "fills": ("fill.FILLS_DEFAULT: a SIZE policy of the caller, no basis but the size of the run wanted: value fills "
              "per phrasing"),
    "values_per_slot": "None: derived, phrasings_per_pattern x fills (settings.derived_counts)",
    "register": "auto: the sub-task register only when the workflow declares its own splitter examples (split_examples)",
    "quoting": "auto: from the workflow's own splitter examples (none: values are not quoted)",
    "min_quote_observations": "1 (neutral): any observation of the workflow's own quoting counts",
    "quote_length_bounds": "() (neutral): one quoting rate for values of every length",
    "implied_share": "0: no constructed implied rows (neutral)",
    "distractors": "0: no distractor rows (neutral)",
    "distractor_rate": "0: no distractor rows (neutral)",
    "distractor_back_share": "0.5 (uniform): no side of the request preferred",
    "second_reader": "off (neutral): one blind reading",
    "blind_check": "on: a fill a blind reader misreads is not an extraction row",
    "blind_fills": "None: every fill is read (the check stands behind every row it keeps)",
    "blind_batch_size": "1 (neutral): each request is read alone, as the runtime extractor reads one request",
    "command_check": "on: a phrasing a reader routes to another command is not kept for that view",
    "command_batch_size": "1 (neutral): each request is read alone, as the matcher reads one request",
    "command_candidates": "None: every candidate the framework's routing offers is shown",
    "command_check_extraction": ("drop_none (the owner's choice): the command check drops from the extraction view a "
                                 "request the reader found no candidate command for (it is not a request for this "
                                 "command at all); every other verdict is kept and recorded on the row, since a request "
                                 "two commands could serve still has correct labels for the command it was written "
                                 "for; record: no effect on the extraction view; filter: also drop a request read as "
                                 "another command"),
    "command_check_intent": ("filter: the command check is on (command_check), so a request read as another command, "
                             "as several commands equally or as none is not an intent row of this command; keep_several: "
                             "a request read as several commands equally is kept and flagged (commands whose requests "
                             "legitimately overlap); record: no effect on the intent view"),
    "command_check_suspect_share": ("None (neutral: the check is always applied): a command whose read phrasings were all "
                                    "read as other commands is reported to the author and checked like any other; a "
                                    "share (a caller's choice, no measured basis) makes the check NOT applied to a "
                                    "command at least that share of whose read phrasings were read as something else"),
    "command_check_suspect_min_reads": ("1: with command_check_suspect_share set, a command can be left unchecked after "
                                        "one read phrasing; a larger number asks for more evidence (no effect when the "
                                        "share is None)"),
    "max_attempts": "1 (neutral): an unreadable answer is not asked again (it is counted and never cached)",
    "max_listed_choices": "None: every value of a choice is listed",
    "style_examples_shown": "None: every splitter example is shown",
    "style_leak": ("off (neutral): no request is refused for a word it shares with a shown splitter example; "
                   "example_content: a request may not write a word that exactly one shown splitter example writes and "
                   "no public text of the run writes (one example's content); prompt: any example word this prompt does "
                   "not write (it also refuses the workflow's own vocabulary the prompt does not happen to write)"),
    "absent_arguments": ("hidden: round 6's rule (owner decision), the writer is told nothing of an argument its "
                         "pattern leaves absent; named: one line names them (round 8: an option, measured on the public "
                         "regression, not made the default)"),
    "value_wording": ("plain (the rule up to round 11, kept until measured): a given choice or flag value is told with "
                      "a rule that refers to the argument's description; explicit (round 12, an option): the "
                      "description is written into the rule, the value must be unmistakable in the request's own "
                      "words, and a flag at its default must invite no opposite reading"),
    "examples_shown": "None: every declared example is shown to the proposer",
    "sibling_commands": "None: every command of the command's contexts is shown to the proposer",
    "proposals": "on: thin slots get model-proposed values",
    "dependency_proposals": ("off (neutral, no model call): a slot's values depend on a choice only when its author "
                             "declares so (examples_by); report: a model's reading of the declarations is a suggestion "
                             "in the author report, never applied; apply: that reading is applied as if declared"),
    "command_row_budget": ("None: derived (round 11 fix 2, the owner's decision of 2026-11-25, option b): every command "
                           "gets the same budget of planned rows, written and part A together, the run's own planned "
                           "total spread equally over its commands (floor(total / commands)), so the budget never makes "
                           "the run larger; a command over it keeps every pattern's minimum first and the rest by the "
                           "plan's own weights (generate.budget_plan), and what it leaves out is counted per command "
                           "and pattern; a number is the caller's budget; 0: no budget"),
    "missing_shape_minimum": ("single: derived from the rule that a 'required argument not given' shape is covered but "
                              "never allowed to dominate (the owner's design step 2, option c of 2026-11-25): under a "
                              "binding per-command budget a complete request keeps its minimum for every pattern, a "
                              "pattern holding required arguments absent only when it is a missing shape, one per "
                              "required argument (it alone absent, the others plain: patterns.missing_shapes), so the "
                              "guaranteed rows grow with the number of required arguments, not with the product of the "
                              "other arguments' states; 'set' (one per set of absent required arguments, 2**k - 1) "
                              "grows exponentially and on a command with many required arguments guarantees nearly every "
                              "such pattern; 'pattern' guarantees every one (the rule before option c); no effect "
                              "without a binding budget (generate.MISSING_SHAPE_RULES, budget_plan)"),
    "extraction_floor": "None: no command is left out for having few rows",
    "intent_cap": "None: every usable row",
    "intent_fills_per_phrasing": "None (neutral): every distinct fill of a phrasing is an intent row",
    "pairs": "on",
    "validate": "on: every value and row goes through the framework's validation driver with a real workflow object",
    "keep_unvalidated": "off: a row no validator checked is not an extraction row (it stays an intent row)",
    "workers": "1: one call at a time",
    "role": "SYNDATA_GEN: the framework's synthetic-data role (LLM_SYNDATA_GEN)",
    "drop_null_required": "off (neutral): an absent required argument whose extraction default is None is labelled None, "
                          "which is what the framework's extractor prompt says",
    "day_zero_stated_rate": ("None (uniform, derived from the declarations): with nothing recorded, an OPTIONAL "
                             "argument is stated in the share of its enumerated levels that state it, so every level "
                             "gets an equal share of rows (a text slot 1/2, a flag whose default is False 1/3, a choice "
                             "of k values with no default k/(k+1)); a number is the caller's chosen rate for every "
                             "optional argument. A recorded rate replaces either. A required argument is stated in every "
                             "row (its declaration)"),
    "required_not_given": ("named: a POLICY of the owner (round 9), not a neutral setting: every pattern that holds a "
                           "required argument absent is in the enumeration (round 11), and its writer is told to leave "
                           "that argument unsaid (those prompts only); the plan gives such a pattern its minimum only "
                           "while the argument's target is every row; hidden: nothing said (absent_arguments alone "
                           "governs the writer's text)"),
    "max_example_share": "None (neutral): declared examples are drawn like any pool value; the realised share is reported",
    "side_values_per_field": "None (neutral): every pool value of another slot may be a distractor side value",
    "private_check_min_chars": ("1 (the strictest; owner decision of 2026-11-25, bd fix-0iuo.24): every harvested "
                                "value is matched (whole words) against every prompt, unless the workflow's own public "
                                "text writes it (then it is in the day-zero prompts too); refusals are counted"),
    "allow_unignored_outputs": "off: with recordings the outputs must be git-ignored",
    "statistics_rules": ("None: harvest.StatisticsRules defaults (a recorded stated rate and recorded choice shares are "
                         "used as soon as one recorded call shows them; no smoothing): a POLICY of the owner (round 8), "
                         "not a neutral setting; a recorded rate or share never removes a declared level or zeroes a "
                         "declared value (the rule of succession where it would, answer_target_basis.zero_guard)"),
    "recorded_targets": ("on: a POLICY of the owner (round 8), not a neutral setting: recorded stated rates and choice "
                         "shares (where statistics_rules accept them) replace the day-zero targets; off: the day-zero "
                         "targets whatever is recorded (the recordings still supply values)"),
    "recorded_choice_shares": ("off (round 13, bd fix-0iuo.25, owner decision 2026-11-28): a choice's values share its "
                               "stated rate uniformly over its declared values that are not the default, whatever is "
                               "recorded; the extractor must read which value a text gives, and a skewed share teaches "
                               "it to guess the majority value (a recorded stated rate still sets how often the "
                               "argument is given); on: the recorded shares (statistics_rules.choice_prior smoothing)"),
    "instructions": "instructions.ENGLISH: the package's English instruction templates and its recognition tables "
                    "(conventions.ENGLISH)",
}


def register_basis(count: int) -> str:
    return (f"{count} splitter example(s) the workflow declares (split_examples; auto: sub-task register when it declares "
            "any)")


def target_basis(rate) -> str:
    optional = (f"an optional one in {rate} of its command's rows (day_zero_stated_rate)" if rate is not None else
                "an optional one in the share of its enumerated levels that state it (uniform over its levels: "
                "day_zero_stated_rate None)")
    return (f"no recorded rate: a required argument stated in every row, {optional}; choice values uniform over the "
            "declared values that are not the default; stated = a "
            "value that is not the argument's default (parameters.check.is_given_value), flags included; per argument in "
            "settings.answer_target_basis")


def unexpected_keys_warning(keys: Sequence[str]) -> str:
    return f"held-out file: {len(keys)} key(s) are neither text nor id keys: " + ", ".join(keys[:20])


HELDOUT_NOT_EXCLUDED = "held-out ids and texts were given but no recorded call was excluded: check the keys"


def code_failed(found: Mapping[str, Any]) -> str:
    """The row mark of a code check that failed (``verify.code_check``'s result: argument names only)."""
    parts = []
    if found.get("missing"):
        parts.append("not written: " + ", ".join(found["missing"]))
    if found.get("other"):
        parts.append("another value of: " + ", ".join(found["other"]))
    return f"{CODE}: " + "; ".join(parts)


def not_read(reason: Any) -> str:
    """The mark of a fill the blind check did not read, with why."""
    return f"{NOT_READ} ({reason})"


def tokenisation_warning(long_runs: int, letters: int) -> str:
    return (f"{long_runs} word(s) of the workflow's own texts run over {letters} letters with no space: a script written "
            "without spaces between words is read as one word per run by every word-level check; set the conventions' "
            "word_pattern (and word_separator) so that the tokeniser cuts it (Instructions.conventions)")


def author_report(commands: Sequence[Any], states: Mapping[str, Any], style: Any, statistics: Optional[dict],
                  per_command: Mapping[str, dict], realised: Mapping[str, dict], options: Any,
                  refused_private: Mapping[str, int], *, framework_keys: frozenset,
                  private_exempted: Optional[int] = None) -> str:
    """What the workflow's author could declare to improve generation, in plain language, empty outputs first. Names and
    counts only: never a recorded value or text."""
    lines = ["# What the workflow could declare to improve its generated set", ""]
    empty = []
    for command in commands:
        name = command.name
        rows = per_command[name]["rows"]
        if command.input_model is not None and command.fields and rows["extraction"] == 0:
            reasons = sorted({s["reason"] for s in states[name].skips}) or ["no row passed the checks"]
            unsupported = [f.name for f in command.fields if f.required and f.unsupported_reason]
            if unsupported:
                reasons.append(f"required argument(s) {', '.join(unsupported)} hold a type the generator cannot write a "
                               "value for, so every row is an intent row only")
            empty.append(f"- `{name}`: 0 extraction rows ({'; '.join(reasons)}).")
        if rows["intent"] == 0:
            empty.append(f"- `{name}`: 0 intent rows.")
        for arg, entry in ((realised.get(name) or {}).get("arguments") or {}).items():
            if rows["extraction"] and entry["stated"] == 0:
                empty.append(f"- `{name}.{arg}`: stated in 0 of {rows['extraction']} extraction rows (target "
                             f"{entry['target']}, planned {entry['planned']}); see its notes below.")
        for shape, entry in sorted(((per_command[name].get("coverage") or {}).get("zero") or {}).items()):
            empty.append(f"- `{name}`: answer shape `{shape}` in 0 extraction rows (lost at {entry['stage']}: "
                         f"{entry['reason']}).")
    lines += ["## Empty outputs", "",
              "An answer shape is what a row teaches the extractor to answer for one argument: each declared value of a "
              "choice, each state of a flag, `given` for any other argument, and `not given` (or the default) for every "
              "argument, a required one included (the framework asks the user for a missing required value at run "
              "time). Each shape with no row names the stage that lost it.", "",
              *(empty or ["- None: every command, argument and declared answer shape has rows."]), ""]
    suspect_lines = []
    for command in commands:
        for value, entry in sorted((per_command[command.name].get("blind_check_suspect") or {}).items()):
            suspect_lines.append(f"- `{command.name}.{value}`: {entry['reason']}.")
    lines += ["## Blind checks that refused every row of a declared value", "",
              "Such a check is reported, not trusted: either the reader cannot read the value from the requests (the "
              "declarations can say it more clearly), or the value was removed only because of the arguments beside it "
              "(the coverage loop then asks its pattern again).", "",
              *(suspect_lines or ["- None."]), ""]
    cc_lines = []
    for command in commands:
        rec = per_command[command.name].get("command_check_suspect")
        if rec:
            read_as = ", ".join(f"{n} {k}" for n, k in (rec.get("read_as") or {}).items()) or "-"
            near = ", ".join(f"{n} ({v})" for n, v in (rec.get("nearest_declarations") or {}).items()) or "-"
            applied = rec.get("applied", True)
            cc_lines.append(f"- `{command.name}`: the command reader read {rec['not_agree']} of {rec['read']} "
                            f"phrasing(s) as not this command (read as: {read_as}); "
                            + ("the check was applied (those phrasings are not its intent rows). " if applied else
                               "the check was NOT applied to it (command_check_suspect_share). ")
                            + f"Declared similarity to the commands it was read as: {near}. If those commands overlap, "
                            "merge them or say in this command's docstring and seed utterances what only it does; if "
                            "the requests written for it are generic, its seeds can show the words that set it apart.")
    share = options.command_check_suspect_share
    lines += ["## Command checks that read a command's phrasings as other commands", "",
              "Every command whose read phrasings were ALL read as other commands is listed; the check is applied to "
              "it like any other"
              + (f", except to a command at least {share:.0%} of whose read phrasings (and at least "
                 f"{options.command_check_suspect_min_reads}) were read so (command_check_suspect_share), whose rows "
                 "keep their recorded verdicts" if share is not None else " (command_check_suspect_share is not set)")
              + ".", "", *(cc_lines or ["- None."]), ""]
    plan_lines = []
    shape_lines = []
    for command in commands:
        plan = ((per_command[command.name].get("patterns") or {}).get("plan") or {})
        if plan.get("strategy") == "covers" or plan.get("budget_exceeded"):
            plan_lines.append(f"- `{command.name}`: product {plan.get('product')}, budget {plan.get('budget')}, kept "
                              f"{plan.get('kept')}, left out {plan.get('left_out')}"
                              + (f" (the plainest pattern and its single-argument variations alone exceed the budget by "
                                 f"{plan.get('budget_exceeded_by')}; kept all of them)" if plan.get("budget_exceeded")
                                 else "")
                              + f"; declared levels not in the plan: {len(plan.get('levels_not_in_plan') or ())}, "
                                f"level pairs: {plan.get('pairs_not_in_plan_count', 0)}, level triples: "
                                f"{plan.get('triples_not_in_plan_count', 0)} (max_patterns is the caller's budget).")
        for key, entry in sorted((per_command[command.name].get("shapes") or {}).items()):
            if not entry.get("usable"):
                shape_lines.append(f"- `{command.name}` `{key}`: no usable row (lost at {entry.get('stage')}; asked "
                                   f"{entry.get('asked')}, kept {entry.get('phrasings')} phrasing(s), {entry.get('rows')} "
                                   f"row(s), {entry.get('regenerated')} regeneration(s)).")
    lines += ["## Pattern plans cut by the caller's budget", "",
              "With no budget every plan is the full product of the arguments' states; a budget keeps the plainest "
              "pattern and each single-argument variation of it (never cut), then a 2-wise and a 3-wise cover.", "",
              *(plan_lines or ["- None."]), ""]
    lines += ["## Answer shapes (patterns) with no usable row", "",
              "Each pattern is one answer shape (every argument's state together); a pattern short of its planned rows "
              "took them from its own phrasings' other fills, then was written again for the shortfall "
              "(coverage_attempts) before it is listed here, with the stage that lost it.", "",
              *(shape_lines or ["- None."]), ""]
    below = []
    for command in commands:
        plan = per_command[command.name].get("rows_plan") or {}
        for kind in ("written", "agent"):
            entry = plan.get(kind) or {}
            if entry.get("unfilled"):
                stages = ", ".join(f"{k} {v}" for k, v in sorted((entry.get("missing_by_stage") or {}).items()))
                ended = entry.get("ended_at_one") or 0
                why = ", ".join(f"{k} {v}" for k, v in sorted((entry.get("ended_at_one_reasons") or {}).items()))
                below.append(f"- `{command.name}` ({kind} rows): {entry.get('filled')} of {entry.get('planned')} "
                             f"planned rows ({entry.get('unfilled')} missing; lost at: {stages or '-'}; "
                             f"{entry.get('moved', 0)} moved to other patterns of the command"
                             + (f"; {ended} one-line writer request(s) kept nothing ({why or '-'})" if ended else "")
                             + ").")
    lines += ["## Commands below their planned rows", "",
              "After a pattern's own spare fills, the coverage loop and the re-plan to the command's other patterns "
              "with rows to spare, these commands still miss planned rows; the plan is never exceeded.", "",
              *(below or ["- None."]), ""]
    general = []
    if not style.texts:
        general.append("- No splitter examples (`split_examples` in the workflow's settings file): requests are written like the seed utterances; "
                       "examples there set the register and quoting of sub-task requests.")
    if refused_private:
        general.append(f"- {sum(refused_private.values())} prompt(s) were not sent because they held a word that is "
                       f"also a value recorded from real use (every harvested value of {options.private_check_min_chars} "
                       "character(s) or more is matched as a whole word; `private_check_min_chars` sets the length, "
                       "default 1, every value). By stage: "
                       + ", ".join(f"{k} {v}" for k, v in sorted(refused_private.items())) + ".")
    if private_exempted:
        general.append(f"- {private_exempted} recorded value(s) were not treated as private because the workflow's own "
                       "declarations or the generator's instructions already write them (they are in every day-zero "
                       "prompt too).")
    lines += ["## Workflow", "", *(general or ["- Nothing missing at the workflow level."]), ""]
    gap_lines = []
    for command in commands:
        for arg, e in sorted(((realised.get(command.name) or {}).get("arguments") or {}).items()):
            if e.get("gap"):
                gap_lines.append(f"- `{command.name}.{arg}`: target {e['target']}, planned {e['planned']}, realised "
                                 f"{e['rate']} ({e['stated']} of {(realised.get(command.name) or {}).get('rows')} rows).")
    lines += ["## Stated rates off target", "",
              "Stated means the request gives a value that is not the argument's default (a flag or choice at its "
              "default is not stated). The plan aims each pattern's phrasings at the target; rows lost to the checks "
              "move the realised rate.", "", *(gap_lines or ["- None."]), ""]
    copy_lines = []
    for command in commands:
        for slot, e in sorted((per_command[command.name].get("example_share") or {}).items()):
            over = options.max_example_share is not None and e.get("share") is not None \
                and e["share"] > options.max_example_share
            if e.get("why") or over:
                copy_lines.append(f"- `{command.name}.{slot}`: {e['declared_example']} of {e['stated']} stated values "
                                  f"are declared examples ({e['pool_declared']} of the {e['pool_values']} pool values)"
                                  + (f"; why: {e['why']}" if e.get("why") else "")
                                  + (f"; above the bound {options.max_example_share}" if over else "") + ".")
    lines += ["## Slots filled mostly from declared examples", "",
              "A slot whose stated values are all declared examples teaches copying. `proposals_refused:` names why the "
              "proposed values were refused (by the command's own validation, as a repeat of a declared example, ...): "
              "declare more examples, or validation that accepts other realistic values.", "",
              *(copy_lines or ["- None."]), ""]
    thin = sorted(commands, key=lambda c: per_command[c.name]["rows"]["extraction"])
    lines += ["## Rows per command (extraction view)", "",
              *(f"- `{c.name}`: {per_command[c.name]['rows']['extraction']} extraction, "
                f"{per_command[c.name]['rows']['intent']} intent, {per_command[c.name]['rows']['filled']} filled"
                for c in thin), ""]
    for command in commands:
        state = states[command.name]
        notes = []
        if not command.doc:
            notes.append("No description: the Signature has no docstring, so the writer and readers see only the name.")
        if not command.seeds:
            notes.append("No seed utterances (`plain_utterances`): the writer has no example of how this is asked.")
        by = {f.name: f for f in command.fields or ()}
        for f in command.fields or ():
            if not (f.description or "").strip():
                notes.append(f"`{f.name}`: no description.")
            if f.is_slot and f.kind == TEXT and not f.examples:
                notes.append(f"`{f.name}`: a free-text field with no `examples`; values are proposed by the model.")
            if f.pattern and not f.examples:
                notes.append(f"`{f.name}`: a `pattern` with no `examples`; only the model's proposals can fill it.")
            if f.unsupported_reason:
                notes.append(f"`{f.name}`: the generator cannot write a value for it ({f.unsupported_reason}); "
                             "its rows are intent rows only.")
            unknown = [k for k in f.ignored_keys if k not in framework_keys]
            if unknown:
                notes.append(f"`{f.name}`: key(s) {', '.join(f'`{k}`' for k in sorted(unknown))} in json_schema_extra "
                             "are read neither by the generator nor by the framework's option reader.")
        for slot, on in sorted(state.dependencies.items()):
            if slot in by and not by[slot].examples_by:
                notes.append(f"`{slot}` depends on the choice `{on}` but declares no `examples_by` for its values: "
                             f"declare `\"examples_by\": {{\"{on}\": {{<value>: [...]}}}}` on `{slot}`.")
            if on in by and not by[on].words:
                notes.append(f"The choice `{on}` classifies `{slot}` but declares no `words` for its values.")
        suggested = (state.record.get("dependencies_suggested") or {}).get("dependencies") or {}
        for slot, on in sorted(suggested.items()):
            notes.append(f"Suggestion (a model's reading of the declarations, not applied): the values of `{slot}` may "
                         f"depend on the choice `{on}`. If they do, declare "
                         f"`\"examples_by\": {{\"{on}\": {{<value>: [...]}}}}` on `{slot}`.")
        for gap in (state.record.get("pool") or {}).get("absent_choice_without_default_values", ()):
            slot, on = gap["slot"], gap["on"]
            default = by[on].default if on in by and by[on].has_default else None
            notes.append(f"`{slot}` depends on `{on}`: a request that leaves `{on}` out means "
                         + (f"its default `{default}`, which has no values for `{slot}`" if default is not None
                            else "no value of it (no default)")
                         + f", so no row leaves `{on}` out while stating `{slot}`. Declare `examples_by` values for "
                         + (f"`{default}`." if default is not None else "a default."))
        plan = state.record.get("plan") or {}
        if plan.get("unreachable"):
            notes.append("Stated-rate target not reachable for " + ", ".join(
                f"`{a}` ({why})" for a, why in sorted(plan["unreachable"].items())) + ".")
        implied = state.record.get("implied") or {}
        if isinstance(implied, dict):
            for choice, carriers in (implied.get("eligible") or {}).items():
                notes.append(f"implied rows possible for {choice} (carried by {', '.join(carriers)})")
            for choice, why in (implied.get("not_eligible") or {}).items():
                notes.append(f"no implied rows for {choice}: {why}")
        for problem in command.problems:
            notes.append(f"Declaration: {problem}")
        fill_counts = state.record.get("fill") or {}
        if fill_counts.get("rewritten"):
            notes.append(f"{fill_counts['rewritten']} filled row(s) had a value the command's own validation rewrote "
                         "(a rewritten label is not what the request writes, so those rows are intent rows only): "
                         "declare `examples` written as the validation keeps them.")
        refused_rows = fill_counts.get(REFUSED_ROWS, 0)
        if refused_rows:
            notes.append(f"{refused_rows} filled row(s) had a value the command's own validation refused (intent rows "
                         "only); the refusals are counted by kind and field in the manifest (`commands.*.fill`).")
        blind = state.record.get("blind_check") or {}
        misread = blind.get(f"{BLIND}: {MISREAD}")
        if misread:
            notes.append(f"{misread} fill(s) were read differently by the blind reader (the misread argument names are "
                         "on each row's `extraction_unusable`); a clearer `description` of those arguments, `words` for a "
                         "choice's values, or `examples` help the writer and the reader.")
        verification = (per_command.get(command.name) or {}).get("verification") or {}
        by_values = {k: v for k, v in (verification.get("by_given_values") or {}).items() if v.get("misread")}
        if by_values:
            notes.append("Written rows misread by the number of choice and flag values their pattern gives (a value "
                         "written by wording alone): " + ", ".join(
                             f"{k}: {v.get('misread', 0)} of {v.get('rows', 0)}" for k, v in sorted(by_values.items()))
                         + "; most often misread: " + ", ".join(
                             f"`{a}` {n}" for a, n in list((verification.get("misread_arguments") or {}).items())[:5])
                         + ". A `description` that says what each value means in a user's words helps the writer "
                         "and the reader.")
        coded = sum(v for k, v in blind.items() if str(k).startswith(f"{CODE}: "))
        if coded:
            notes.append(f"{coded} fill(s) failed the code check (a value the request gives is not written in it, or "
                         "it writes another value of the command's pool: the argument names are on each row's "
                         "`extraction_unusable`); a value written in another form than its examples, or an example "
                         "request that writes a value, is the usual cause.")
        generator_side = {k: blind.get(f"{BLIND}: {k}") for k in (UNANSWERED, REFUSED_READ, NOT_READ)}
        if any(generator_side.values()):
            notes.append("Not about the declarations: " + ", ".join(f"{n} fill(s) {k}" for k, n in generator_side.items()
                                                                     if n)
                         + " (the reader gave no readable answer, the request's prompt held a recorded value, or it was "
                         "not read); those rows are intent rows only.")
        for skip in state.skips:
            if skip["reason"] == BUDGET:
                continue
            what = skip.get("pattern") or skip.get("argument") or skip.get("arguments") or ""
            if skip["stage"] == "patterns":
                notes.append(f"{skip.get('count', 0)} pattern(s) had no value the command's validation accepts: give "
                             "the arguments `examples` that pass the validators.")
            elif skip["stage"] == "declarations":
                notes.append(f"The framework refuses a declaration: {skip.get('error', '')}")
            else:
                notes.append(f"Skipped at {skip['stage']} ({what}): {skip['reason']}.")
        budget = sum(1 for s in state.skips if s["reason"] == BUDGET)
        if budget:
            notes.append(f"{budget} stage step(s) were not run because the call budget ran out.")
        lines += [f"## {command.name}", "", *(f"- {n}" for n in dict.fromkeys(notes))] if notes else \
            [f"## {command.name}", "", "- Nothing missing."]
        lines.append("")
    if statistics is None:
        lines += ["## Recordings", "", "- None given: stated rates, choice weights and harvested values are not used.", ""]
    return "\n".join(lines)

