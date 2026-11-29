"""Round 11, option (c) of the required-unstated triage (bd fix-0iuo.25, owner's decision of 2026-11-25 to measure it):
under a binding per-command row budget, a complete request (every required argument given) keeps its guaranteed minimum
for every pattern, while the patterns that hold a required argument absent keep it only for the "missing shapes"
(``patterns.missing_shapes``: each required argument absent alone, or each SET of them absent together, the other
arguments in their plainest state). The other missing-argument patterns get no guaranteed row: they take rows only after
every other pattern holds its plan's rows. One rule in ``generate.budget_plan`` for written and part A rows
(``Options.missing_shape_minimum``); without a binding budget the rule changes nothing.

Fixtures are invented domains unlike the one the package was first run on: an observatory's telescope booking (three
required arguments of three kinds) and a greenhouse irrigation order (two required arguments, optional ones beside),
and the framework's library example at run level with a scripted model. No framework component is replaced.

    bash tests/run_shared_utterances_tests.sh
"""
from __future__ import annotations

import collections
import shutil
from pathlib import Path
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.train.shared_utterances import agent_rows as AR
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import report as R


class BookTelescope(BaseModel):
    """An observatory's desk: book observing time on a telescope."""
    target: str = Field(description="the object to observe", examples=["M31", "Jupiter"])
    instrument: Literal["imager", "spectrograph", "photometer"] = Field(description="the instrument mounted")
    nights: int = Field(description="how many nights", examples=[1, 3])
    remote: bool = Field(default=False, description="observe remotely")
    note: Optional[str] = Field(default=None, description="a note for the night assistant")


class WaterBeds(BaseModel):
    """A greenhouse: order an irrigation run for some beds."""
    beds: str = Field(description="which beds", examples=["north row", "B4-B7"])
    minutes: int = Field(description="how long the valves stay open", examples=[10, 45])
    mist: bool = Field(default=False, description="use the misting heads")
    fertiliser: Optional[Literal["none", "nitrogen", "potash"]] = Field(default=None, description="the feed added")
    after: Optional[str] = Field(default=None, description="start after this time")


def _plan(model, mean: int = 4, fills: int = 3):
    fields = F.read_fields(model)
    patterns = P.enumerate_patterns(fields)
    targets, _ = G._answer_targets({"c": fields}, None)
    minimum = [p.key() for p in patterns if P.required_absent(fields, p)]
    counts, _ = G.plan_phrasings(fields, patterns, targets["c"], mean * len(patterns), fills, minimum_only=minimum)
    eligible = [p for p in patterns if AR.eligible(fields, p)]
    agent, _ = G.plan_phrasings(fields, eligible, targets["c"], mean * len(eligible), 1,
                                minimum_only=[k for k in minimum if k in {p.key() for p in eligible}])
    return fields, patterns, targets["c"], minimum, counts, agent


def _required(fields):
    return [f.name for f in fields if f.required and f.asked and not f.classifier_decides and not f.unsupported_reason]


# ---------------------------------------------------------------- the missing shapes

@pytest.mark.parametrize("model", [BookTelescope, WaterBeds])
def test_a_missing_shape_is_one_way_a_required_argument_is_missing_with_every_other_argument_plain(model):
    fields = F.read_fields(model)
    patterns = P.enumerate_patterns(fields)
    required = _required(fields)
    k = len(required)
    singles = P.missing_shapes(fields, patterns, sets=False)
    sets = P.missing_shapes(fields, patterns, sets=True)
    assert len(singles) == k and len(sets) == 2 ** k - 1 and set(singles) <= set(sets)
    by_key = {p.key(): p for p in patterns}
    assert sorted(tuple(P.required_absent(fields, by_key[s])) for s in singles) == sorted((r,) for r in required)
    assert len({frozenset(P.required_absent(fields, by_key[s])) for s in sets}) == 2 ** k - 1
    for key in sets:
        gone = set(P.required_absent(fields, by_key[key]))
        for name, level in by_key[key].levels:
            f = next(f for f in fields if f.name == name)
            if name in gone:
                continue
            # a required argument at its first stated level, an optional one absent
            assert (level.state != P.ABSENT) if f.required else (level.state == P.ABSENT)
            if f.required:
                assert level == [lv for lv in P.levels_of(f) if lv.state != P.ABSENT][0]
    # a shape the plan does not hold has no key (a budget of patterns that keeps only the plainest and single variations)
    assert P.missing_shapes(fields, patterns[:1], sets=False) == []


# ---------------------------------------------------------------- the rule in budget_plan

def test_the_option_has_one_default_a_basis_and_is_validated():
    import inspect
    assert G.Options().missing_shape_minimum == G.MISSING_SHAPE_DEFAULT == "single"
    assert inspect.signature(G.budget_plan).parameters["missing_shape"].default == G.MISSING_SHAPE_DEFAULT
    assert G.MISSING_SHAPE_DEFAULT in G.MISSING_SHAPE_RULES
    assert "missing_shape_minimum" in G.SETTING_BASIS
    assert G.Options().missing_shape_minimum in G.SETTING_BASIS["missing_shape_minimum"]
    with pytest.raises(ValueError):
        G.Options(missing_shape_minimum="every")


@pytest.mark.parametrize("model", [BookTelescope, WaterBeds])
def test_without_a_binding_budget_every_rule_keeps_the_plan(model):
    fields, patterns, targets, minimum, counts, agent = _plan(model)
    for budget in (None, 10 ** 6):
        got = {rule: G.budget_plan(fields, patterns, targets, counts, agent, budget, 3, minimum_only=minimum,
                                   missing_shape=rule)[:2] for rule in G.MISSING_SHAPE_RULES}
        assert got["single"] == got["set"] == got["pattern"]


@pytest.mark.parametrize("model", [BookTelescope, WaterBeds])
@pytest.mark.parametrize("rule", ["single", "set"])
def test_under_a_binding_budget_complete_requests_and_missing_shapes_keep_the_minimum_and_nothing_else_is_guaranteed(
        model, rule):
    fields, patterns, targets, minimum, counts, agent = _plan(model)
    shapes = set(P.missing_shapes(fields, patterns, sets=rule == "set"))
    others = [k for k in minimum if k not in shapes]
    assert others                                    # the fixtures have missing-argument patterns beyond the shapes
    complete = [p.key() for p in patterns if p.key() not in minimum]
    agent_complete = [k for k in complete if k in agent]
    # the tightest budget that still holds every guaranteed minimum (one row per guaranteed pattern of each kind)
    budget = len(complete) + len(shapes) + len(agent_complete) + len(shapes & set(agent))
    w, a, rec = G.budget_plan(fields, patterns, targets, counts, agent, budget, 3, minimum_only=minimum,
                              missing_shape=rule)
    assert rec["binding"] and not rec["minimums_exceed_budget"] and rec["minimum_rows"] == budget
    assert rec["missing_shape_minimum"] == rule and rec["missing_shapes"] == len(shapes)
    assert rec["unguaranteed"] == {"written": len(others), "agent": len(set(others) & set(agent))}
    assert all(w[k] >= 1 for k in complete) and all(w[k] >= 1 for k in shapes)
    assert all(a[k] >= 1 for k in agent_complete) and all(a[k] >= 1 for k in shapes if k in a)
    assert all(w[k] == 0 for k in others) and all(a[k] == 0 for k in others if k in a)
    # every row left out is counted, the unguaranteed patterns' included
    full_w = {p.key(): counts[p.key()] * G.rows_per_phrasing(p, 3) for p in patterns}
    assert sum(rec["left_out"]["written"].values()) == sum(full_w.values()) - sum(w.values())
    assert all(rec["left_out"]["written"][k] == full_w[k] for k in others)
    # against the rule that guarantees every pattern, at the same budget: fewer rows hold a required argument absent
    pw, pa, prec = G.budget_plan(fields, patterns, targets, counts, agent, budget, 3, minimum_only=minimum,
                                 missing_shape="pattern")
    share = lambda x: sum(x[k] for k in minimum if k in x) / sum(x.values())        # noqa: E731
    assert share(w) < share(pw) and share(a) < share(pa)


def test_an_unguaranteed_pattern_gets_rows_only_after_every_other_pattern_holds_its_plan():
    fields, patterns, targets, minimum, counts, agent = _plan(BookTelescope)
    full_w = {p.key(): counts[p.key()] * G.rows_per_phrasing(p, 3) for p in patterns}
    total = sum(full_w.values()) + sum(agent.values())
    shapes = set(P.missing_shapes(fields, patterns, sets=False))
    others = [k for k in minimum if k not in shapes]
    # a budget a few rows short of the plan: everything else is full, the shortfall falls on the unguaranteed patterns
    w, a, rec = G.budget_plan(fields, patterns, targets, counts, agent, total - 3, 3, minimum_only=minimum,
                              missing_shape="single")
    assert rec["binding"]
    lost = {k: full_w[k] - w[k] for k in full_w if full_w[k] > w[k]}
    lost.update({("a", k): agent[k] - a[k] for k in agent if agent[k] > a[k]})
    assert sum(lost.values()) == 3
    assert all((k[1] if isinstance(k, tuple) else k) in minimum for k in lost)


# ---------------------------------------------------------------- run level: the library example, scripted model

@pytest.fixture(scope="module")
def initialised():
    fastworkflow.init(env_vars={})


def _copy(name: str, tmp_path: Path) -> Path:
    dst = tmp_path / name
    shutil.copytree(Path(fastworkflow.__file__).resolve().parent / "examples" / name, dst,
                    ignore=shutil.ignore_patterns("___*", "__pycache__"))
    return dst


def test_a_run_under_the_budget_guarantees_only_the_missing_shapes_and_reports_the_rest_as_the_budgets(
        initialised, tmp_path):
    from tests.test_shared_utterances_r11e import Scripted, _lines
    folder = _copy("library", tmp_path)

    def run(out, rule, budget):
        model = Scripted()
        manifest = G.generate(folder, tmp_path / out, complete=model, model_id="r11f",
                              options=G.Options(fills=2, phrasings_per_pattern=3, command_check=False,
                                                persona_variations=0, blind_batch_size=12, coverage_attempts=1,
                                                command_row_budget=budget, missing_shape_minimum=rule))
        return manifest, model
    # with no budget the rule changes nothing
    free_p, _ = run("free_p", "pattern", G.NO_BUDGET)
    free_s, _ = run("free_s", "single", G.NO_BUDGET)
    assert _lines(tmp_path / "free_p" / G.ROWS_FILE) == _lines(tmp_path / "free_s" / G.ROWS_FILE)
    # a budget that binds commands holding required arguments
    budget = 8
    cut, model = run("cut", "single", budget)
    assert cut["settings"]["missing_shape_minimum"]["value"] == "single"
    rows = _lines(tmp_path / "cut" / G.ROWS_FILE)
    loaded = {c.name: c for c in G.load_workflow(folder)[0]}
    seen = 0
    for name, c in cut["commands"].items():
        b = c.get("budget") or {}
        if not b.get("binding") or not b["unguaranteed"]["written"]:
            continue
        seen += 1
        fields = F.read_fields(loaded[name].input_model)
        patterns = [P.Pattern.from_key(k) for k in c["shapes"]]
        shapes = set(P.missing_shapes(fields, patterns, sets=False))
        missing = {p.key() for p in patterns if P.required_absent(fields, p)} - shapes
        have = collections.Counter(r["pattern_key"] for r in rows if r["command"] == name)
        # no row was filled or built for a pattern the budget planned none, and the report names the budget as its stage
        planned_none = [k for k in missing if (b["left_out"]["written"].get(k, 0) and not have[k])]
        assert planned_none
        for k in planned_none:
            entry = c["shapes"][k]
            assert entry["regenerated"] == 0 and entry["stage"] == R.BUDGET
    assert seen
