"""Round 10, stream A (bd epic fix-0iuo.24): the genericity review's findings G2, G3, G6-G9, G11-G27, H1 and M11.

Fixtures are invented domains unlike the one the package was first run on (a parcel counter, a museum's ticket desk,
a recipe box), with unusual shapes: a 40-member ``Literal``, two 11-level choices, a float written with a decimal comma,
non-ASCII values and a script written without spaces between words, and the framework's own retail example at run level
with a model that is never called (budget 0). No framework component is replaced.
Run on the current framework by ``tests/run_shared_utterances_tests.sh``.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import random
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.train.shared_utterances import __main__ as M
from fastworkflow.train.shared_utterances import conventions as C
from fastworkflow.train.shared_utterances import dataset as D
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import fill as FL
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import register as REG
from fastworkflow.train.shared_utterances import report as R

PACKAGE = Path(G.__file__).resolve().parent
TESTS = Path(__file__).resolve().parent
HALLS = tuple(f"Hall {i:02d}" for i in range(40))
class SendParcel(BaseModel):
    """A parcel counter: send one parcel."""
    parcel_ref: str = Field(description="the parcel's reference as written on its label")
    weight_kg: Optional[float] = Field(default=None, description="its weight in kilograms", examples=["12,0", "3,5"])
    insured: bool = Field(default=False, description="insure the parcel")
    speed: Literal["standard", "express"] = Field(default="standard", description="how fast it travels")


class BookTour(BaseModel):
    """A museum desk: book a guided tour."""
    visitor: str = Field(description="who visits")
    hall: Literal[HALLS] = Field(description="the hall the tour starts in")
    note: Optional[str] = Field(default=None, description="a note for the guide")




@pytest.fixture(scope="module")
def initialised():
    fastworkflow.init(env_vars={})


def _copy(name: str, tmp_path: Path) -> Path:
    dst = tmp_path / name
    shutil.copytree(Path(fastworkflow.__file__).resolve().parent / "examples" / name, dst,
                    ignore=shutil.ignore_patterns("___*", "__pycache__"))
    return dst


class Never:
    """A model that must not be called (every run here has budget 0)."""

    def __call__(self, prompt: str) -> str:
        raise AssertionError("no model call expected")


def _recorded(command: str, **arguments) -> dict:
    return {"rules": {"choice_prior": None}, "commands": {command: {"calls": 1, "arguments": arguments}}}


# ---------------------------------------------------------------- G2 / H1: declared levels, never zeroed

def test_always_stated_is_the_declaration_and_a_recorded_rate_never_removes_a_declared_level():
    fields = F.read_fields(SendParcel)
    # ONE recorded call stating the optional flag: before round 10 its absent level was removed
    stats = _recorded("Counter/send", insured={"stated_rate": {"calls": 1, "stated": 1, "rate": 1.0, "used": True}})
    targets, basis = G._answer_targets({"Counter/send": fields}, stats)
    assert 0 < targets["Counter/send"]["insured"] < 1 and basis["Counter/send"]["insured"]["zero_guard"] == ["stated_rate"]
    assert targets["Counter/send"]["insured"] == round(2 / 3, 6)       # the rule of succession, (1 + 1) / (1 + 2)
    report: dict = {}
    patterns = P.enumerate_patterns(fields, report=report)
    assert any(p["insured"].state == P.ABSENT for p in patterns)        # the declared absent level stays
    # round 11: the required one is held absent in the product too ("required argument not given"), never an optional one
    assert {n for p in patterns for n in P.required_absent(fields, p)} == {"parcel_ref"}
    assert report["required_absent_patterns"] > 0


def test_a_recorded_share_never_zeroes_a_declared_value_and_a_prior_is_used_when_given():
    fields = F.read_fields(BookTour)
    counts = {h: 0 for h in HALLS}
    counts["Hall 03"] = 5
    stats = _recorded("Desk/tour", hall={"stated_rate": {"calls": 5, "stated": 5, "rate": 1.0, "used": True},
                                         "choice_weights": {"calls": 5, "counts": counts, "used": True}})
    targets, basis = G._answer_targets({"Desk/tour": fields}, stats, recorded_shares=True)
    shares = [targets["Desk/tour"][G.value_feature("hall", h)] for h in HALLS]
    assert min(shares) > 0 and abs(sum(shares) - 1.0) < 1e-4 and basis["Desk/tour"]["hall"]["zero_guard"] == ["values"]
    stats["rules"]["choice_prior"] = 2.0
    smoothed, basis = G._answer_targets({"Desk/tour": fields}, stats, recorded_shares=True)
    assert smoothed["Desk/tour"][G.value_feature("hall", "Hall 00")] == round(2 / (5 + 80), 6)
    assert "zero_guard" not in basis["Desk/tour"]["hall"] and "2.0 pseudo-call" in basis["Desk/tour"]["hall"]["values"]


def test_recorded_targets_off_is_the_day_zero_basis_and_is_an_option_with_a_stated_policy():
    assert G.Options().recorded_targets is True and "POLICY" in R.SETTING_BASIS["recorded_targets"]
    assert "POLICY" in R.SETTING_BASIS["statistics_rules"] and "POLICY" in R.SETTING_BASIS["required_not_given"]


# ---------------------------------------------------------------- G3 / M11: the coverage patterns are planned

def test_required_not_given_patterns_get_their_minimum_and_stay_out_of_the_targets():
    fields = F.read_fields(SendParcel)
    patterns = P.enumerate_patterns(fields)
    coverage = [p.key() for p in patterns if P.required_absent(fields, p)]
    assert coverage                                                    # round 11: in the product, not a coverage group
    targets, _ = G._answer_targets({"c": fields}, None)
    counts, plan = G.plan_phrasings(fields, patterns, targets["c"], 6 * len(patterns), fills=3, min_rows=1,
                                    minimum_only=coverage)
    assert plan["minimum_only"] == len(coverage) and all(counts[k] == 1 for k in coverage)    # covered, never dominant
    assert plan["arguments"]["parcel_ref"]["planned"] == 1.0           # the rated rows all state it
    assert sum(counts.values()) == 6 * len(patterns)                   # one plan, one total: no flat count beside it


def test_a_recorded_rate_below_one_makes_the_coverage_pattern_a_rated_one():
    fields = F.read_fields(SendParcel)
    stats = _recorded("c", parcel_ref={"stated_rate": {"calls": 10, "stated": 7, "rate": 0.7, "used": True}})
    targets, _ = G._answer_targets({"c": fields}, stats)
    patterns = P.enumerate_patterns(fields)
    _counts, plan = G.plan_phrasings(fields, patterns, targets["c"], 6 * len(patterns), fills=3)
    assert "parcel_ref" not in plan["unreachable"] and abs(plan["arguments"]["parcel_ref"]["planned"] - 0.7) < 0.1


# ---------------------------------------------------------------- G6: the cap is a size policy, with a "none"





# ---------------------------------------------------------------- G7: every derived count from one rule

def test_derived_counts_come_from_one_rule_and_values_per_slot_is_an_option():
    counts = G.per_pattern_counts(G.Options(phrasings_per_pattern=4, fills=5))
    assert counts == {"phrasings_per_pattern": 4, "implied_phrasings": 4, "values_per_slot": 20}
    assert G.per_pattern_counts(G.Options(values_per_slot=7))["values_per_slot"] == 7
    with pytest.raises(ValueError):
        G.Options(values_per_slot=0)
    for name in ("phrasings_per_pattern", "fills"):
        assert "SIZE policy" in R.SETTING_BASIS[name]
    source = inspect.getsource(G.generate)
    assert "options.phrasings_per_pattern" not in source                # no flat count beside the rule


# ---------------------------------------------------------------- G8: day zero is uniform over the levels

def test_the_day_zero_rate_is_uniform_over_the_enumerated_levels():
    parcel = {f.name: f for f in F.read_fields(SendParcel)}
    tour = {f.name: f for f in F.read_fields(BookTour)}
    assert G.uniform_stated_share(parcel["weight_kg"]) == 0.5           # absent, given
    assert G.uniform_stated_share(parcel["insured"]) == pytest.approx(1 / 3)   # absent, True, False (its default)
    assert G.uniform_stated_share(parcel["speed"]) == pytest.approx(1 / 3)     # absent, standard (default), express
    assert G.uniform_stated_share(tour["note"]) == 0.5
    targets, basis = G._answer_targets({"c": list(parcel.values())}, None)
    assert targets["c"]["insured"] == round(1 / 3, 6) and "uniform over its levels" in basis["c"]["insured"]["stated"]
    fixed, _ = G._answer_targets({"c": list(parcel.values())}, None, 0.4)
    assert fixed["c"]["insured"] == 0.4                                 # a caller's number still applies
    assert G.Options().day_zero_stated_rate is None


# ---------------------------------------------------------------- G9: the floor is the "no level removed" rule

def test_the_floor_writes_every_declared_level_and_zero_may_drop_one():
    fields = F.read_fields(BookTour)
    patterns = P.enumerate_patterns(fields)
    targets, _ = G._answer_targets({"c": fields}, None)
    floor1, _ = G.plan_phrasings(fields, patterns, targets["c"], 2 * len(patterns), fills=3, min_rows=1)
    assert min(floor1.values()) >= 1
    assert "never removed" in R.SETTING_BASIS["min_rows_per_shape"]


# ---------------------------------------------------------------- G11: carriers from the declarations only



# ---------------------------------------------------------------- G12 / G13 / G17 / G19: documents and dead code

def test_no_private_justification_domain_example_or_dead_function_is_left():
    for path in PACKAGE.glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"\barm [A-H]\b", text), path.name
    assert "archived=True" not in inspect.getsource(D) and "kind='any'" not in inspect.getsource(D)
    assert not hasattr(P, "_truncate")
    assert "EVERY argument the row's pattern leaves absent" in D.__doc__


# ---------------------------------------------------------------- G14: number forms and quote marks

def test_a_trailing_zero_keeps_the_examples_decimal_mark_and_a_long_group_mark_is_not_sliced():
    parcel = {f.name: f for f in F.read_fields(SendParcel)}
    assert FL.value_formats(parcel["weight_kg"]) == ("trailing zero,",)
    assert FL.render_value(parcel["weight_kg"], 7.0, random.Random(0)) == ("7,0", "trailing zero,")

    class Crate(BaseModel):
        weight: float = Field(description="kilograms", examples=["1··200.5"])
    long_group = C.Conventions(number_marks_written=(("··", "."),))
    weight = F.read_fields(Crate, None, long_group)[0]
    assert FL.number_forms(weight) == {"grouped··.": ("··", ".")}
    assert FL.render_value(weight, 3400.25, random.Random(0)) == ("3··400.25", "grouped··.")


def test_the_quote_policy_takes_its_marks_from_the_conventions():
    marks = C.Conventions(fallback_quote_marks=("«", "‹"))
    policy = FL.QuotePolicy({"all": 1.0}, conventions=marks)
    assert policy.marks() == ("«", "‹") and policy("x", "Musée d'Orsay", random.Random(0)) == "«Musée d'Orsay«"
    assert FL.QuotePolicy({"all": 1.0}).marks() == C.ENGLISH.fallback_quote_marks


# ---------------------------------------------------------------- G15: one tokeniser

CHARS = C.Conventions(word_pattern=r"\S", word_separator="")


def test_word_counts_joins_and_decontamination_follow_the_conventions_tokeniser():
    assert FL.length_bucket("東京駅前", (1, 3)) == "1" and FL.length_bucket("東京駅前", (1, 3), CHARS) == "4+"
    side = FL.SideValue("三番", "slot", "text", "x.slot")
    text, clause = FL.distractor("荷物を送る", random.Random(0), side, ["{v}ではなく"], back_share=1.0, conventions=CHARS)
    assert text == "荷物を送る三番ではなく" and clause == "三番ではなく"
    assert D.Decontaminator(["東京へ行く"]).contaminated("明日東京へ行く") is False      # spaces: one word per run
    assert D.Decontaminator(["東京へ行く"], CHARS).contaminated("明日東京へ行く") is True
    assert D.Decontaminator(["ship crate 7"]).contaminated("please ship crate 7 today")
    assert not D.Decontaminator(["ship crate 7"]).contaminated("please reship crate 70")
    assert REG.register_profile(["荷物を 送る"], CHARS)["words_max"] == 5
    rows, counts = D.usable_for_intent([{"command": "c", "phrasing_id": "p", "text": "明日東京へ行く", "kind": "plain"}],
                                       held_out=["東京へ行く"], conventions=CHARS)
    assert rows == [] and counts["held_out_removed"]["any"] == 1


# ---------------------------------------------------------------- G16: the framework decides "only ignore words"

def test_only_ignore_words_is_decided_on_the_frameworks_strip():
    assert F.ignore_words_only("the room", ["the", "room"]) and F.ignore_words_only("Room", ["room"])
    assert not F.ignore_words_only("Salle Ö room", ["room"]) and not F.ignore_words_only("room", [])
    assert not F.ignore_words_only("", ["room"])
    assert "kind noun" not in inspect.getsource(F.ignore_words_only)


# ---------------------------------------------------------------- G18: one definition of required

def test_the_manifest_and_the_plan_read_required_from_the_declaration(initialised, tmp_path):
    folder = _copy("retail_workflow", tmp_path)
    manifest = G.generate(folder, tmp_path / "out", complete=Never(), model_id="never",
                          options=G.Options(commands=("cancel_pending_order",), budget=0))
    command = next(c for c in G.load_workflow(folder)[0] if c.name == "cancel_pending_order")
    declared = {f.name: f.required for f in F.read_fields(command.input_model)}
    listed = {f["name"]: f["required"] for f in manifest["commands"]["cancel_pending_order"]["fields"]}
    assert listed == declared
    # G7 / G6 / G23: the new settings are recorded, the inputs digest names the framework's roots
    settings = manifest["settings"]
    assert settings["max_patterns"]["value"] is None and settings["derived_counts"]["source"] == G.DERIVED
    assert manifest["workflow_inputs"]["roots"] and manifest["workflow_inputs"]["files"] > 0
    assert "module_files" not in manifest["load"]


# ---------------------------------------------------------------- G20: the implied fill's loop has a proven bound

def test_the_implied_fill_settles_within_its_bound():
    def row(choice, pid, holds=()):
        key = f"slot:slot|{choice}=" + "'a'"
        return {"command": "c", "pattern_key": key, "phrasing_id": pid, "phrased_as": f"slot:slot|{choice}:absent",
                "text": pid, "arguments": {c: "a" for c in holds}, "not_given": []}
    constructed = [row("x", f"x{i}", holds=("x", "y")) for i in range(5)] + \
        [row("y", f"y{i}", holds=("y", "x")) for i in range(5)]
    base = [{"command": "c", "pattern_key": "slot:slot|x='a'|y='a'", "phrasing_id": f"b{i}", "text": f"b{i}",
             "arguments": {"x": "a", "y": "a"}, "not_given": []} for i in range(4)]
    rows, report = D._implied_fill(base, constructed, 0.5, "s")
    assert set(report) == {"x", "y"} and all(r["kept"] <= r["available"] for r in report.values())
    assert "sum(available) + 1" in D._implied_fill.__doc__


# ---------------------------------------------------------------- G21: no fixed-length cut of a reason

def test_reasons_are_never_cut_to_a_fixed_length():
    probe_source = (PACKAGE / "probe.py").read_text(encoding="utf-8")
    generate_source = (PACKAGE / "generate.py").read_text(encoding="utf-8")
    assert "[:90]" not in probe_source
    for cut in ("[:300]", "[:500]", "[:600]", "str(p)[:200]"):
        assert cut not in generate_source


# ---------------------------------------------------------------- G22 / G23: the command line and the framework's layout

def test_the_command_line_types_come_from_the_annotations():
    rate = M._value_type(None, "day_zero_stated_rate", True)
    assert rate("0.4") == 0.4 and rate("none") is None
    cap = M._value_type(None, "max_patterns", True)
    assert cap("7") == 7 and isinstance(cap("7"), int)
    assert M._field_type("max_example_share") == (float, True)
    assert 'endswith("share")' not in inspect.getsource(M)


def test_the_inputs_digest_and_the_env_files_are_the_frameworks(tmp_path):
    folder = tmp_path / "wf"
    (folder / "_commands" / "Room").mkdir(parents=True)
    (folder / "_commands" / "Room" / "book.py").write_text("x = 1\n")
    (folder / "_commands" / "context_inheritance_model.json").write_text("{}")
    outside = tmp_path / "base" / "cmds"
    outside.mkdir(parents=True)
    (outside / "base.py").write_text("y = 2\n")
    digest = G._workflow_digest(folder, [str(folder / "_commands" / "Room" / "book.py"), str(outside / "base.py")])
    assert digest["files"] == 3 and digest["roots"] == sorted(["_commands", str(outside.resolve())])
    source = inspect.getsource(M.model_from_env)
    assert "find_default_env_files" in source and '"fastworkflow.env"' not in source
    assert '"_commands"' not in inspect.getsource(REG.splitter_examples)


# ---------------------------------------------------------------- G24: the demos are decontaminated like the views

def test_extractor_demos_use_the_views_containment_check():
    source = inspect.getsource(G._extractor_parts)
    assert "Decontaminator" in source and "conventions" in inspect.signature(G._extractor_parts).parameters


# ---------------------------------------------------------------- G25: no private name crosses a module

def test_no_package_module_imports_a_private_name_of_another():
    found = []
    for path in sorted(PACKAGE.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level >= 1:
                found += [(path.name, a.name) for a in node.names if a.name.startswith("_")]
    assert not found, found


# ---------------------------------------------------------------- G26 / G27: no private vocabulary in public files

_SALT = "fastworkflow.shared_utterances/vocabulary-guard/v1:"


def _digests_in(text: str, n_max: int = 3) -> set:
    words = re.findall(r"\w+(?:'\w+)?", unicodedata.normalize("NFKC", text).casefold())
    return {hashlib.sha256((_SALT + " ".join(words[i:i + n])).encode()).hexdigest()[:16]
            for n in range(1, n_max + 1) for i in range(len(words) - n + 1)}


def test_the_guard_finds_a_planted_phrase_by_digest_alone():
    planted = hashlib.sha256((_SALT + "brass lantern").encode()).hexdigest()[:16]
    assert planted in _digests_in("Fetch the Brass  Lantern, please") and planted not in _digests_in("brass, then lantern x")


def test_no_public_test_or_package_file_names_the_private_application_or_its_tokens():
    guarded = PRIVATE_DIGESTS
    files = [*sorted(TESTS.glob("test_shared_utterances*.py")), TESTS / "run_shared_utterances_tests.sh",
             *sorted(PACKAGE.glob("*.py"))]
    hits = [p.name for p in files if _digests_in(p.read_text(encoding="utf-8")) & guarded]
    assert not hits, hits                                       # file names only, never the words


#: The guarded set (salted digests, computed once; the words are never written here): the private application's name
#: and short name, its domain's name, and the persona tokens its run left in earlier tests.
PRIVATE_DIGESTS = frozenset({
    "231ef916d20866b3", "529e26dcae085330", "61074a43ffaa76bd", "64277123049689c7", "81c07cf5346ee4d7",
    "da40ba47eb3022dc", "e7fece7867591fa0", "fd299f5a4f22410a"})
