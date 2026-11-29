"""Round 13 (bd fix-0iuo.25): a choice's values share its stated rate UNIFORMLY over its declared values by default,
whatever the recordings show; recorded value shares only with ``Options.recorded_choice_shares``. A recorded stated rate
still sets how often the argument is given. Basis: the extractor must read which value a text gives, and a training
set whose rows give one value far more often than the others teaches it to guess that value.

Fixtures: invented Inputs of a greenhouse irrigation desk and a ferry ticket desk; recorded statistics are written as
the dictionaries ``harvest.recorded_statistics`` returns. No model call.

    bash tests/run_shared_utterances_tests.sh
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from fastworkflow.train.shared_utterances import __main__ as M
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import report as R


class WaterBed(BaseModel):
    """A greenhouse desk: water one bed."""
    bed: str = Field(description="the bed's label", examples=["B-7"])
    method: Literal["drip", "mist", "flood"] = Field(description="how the bed is watered")
    weekend: bool = Field(default=False, description="also water on the weekend")


class FerryTicket(BaseModel):
    """A ferry desk: sell a crossing."""
    passenger: str = Field(description="the passenger's name")
    deck: Optional[Literal["upper", "lower"]] = Field(default=None, description="which deck the seat is on")


def _stats(command: str, **arguments) -> dict:
    return {"rules": {"choice_prior": None}, "commands": {command: {"calls": 40, "arguments": arguments}}}


SKEWED = _stats("Greenhouse/water",
                method={"stated_rate": {"calls": 40, "stated": 40, "rate": 1.0, "used": True},
                        "choice_weights": {"calls": 40, "counts": {"drip": 38, "mist": 2, "flood": 0}, "used": True}})
FERRY = _stats("Ferry/sell",
               deck={"stated_rate": {"calls": 40, "stated": 10, "rate": 0.25, "used": True},
                     "choice_weights": {"calls": 10, "counts": {"upper": 9, "lower": 1}, "used": True}})


def _values(targets: dict, name: str) -> dict:
    return {k: v for k, v in targets.items() if k.startswith(name + "=")}


def test_skewed_recorded_shares_give_uniform_value_targets_by_default_and_the_basis_says_why():
    targets, basis = G._answer_targets({"Greenhouse/water": F.read_fields(WaterBed)}, SKEWED)
    values = _values(targets["Greenhouse/water"], "method")
    assert values == {G.value_feature("method", v): round(1 / 3, 6) for v in ("drip", "mist", "flood")}
    assert basis["Greenhouse/water"]["method"]["values"] == R.BASIS_VALUES_UNIFORM_NOT_USED.format(n=3, calls=40)
    assert "zero_guard" not in basis["Greenhouse/water"]["method"]


def test_the_recorded_stated_rate_still_applies_and_the_values_split_it_evenly():
    targets, basis = G._answer_targets({"Ferry/sell": F.read_fields(FerryTicket)}, FERRY)
    t = targets["Ferry/sell"]
    assert t["deck"] == 0.25 and basis["Ferry/sell"]["deck"]["recorded"]
    assert _values(t, "deck") == {G.value_feature("deck", "upper"): 0.125, G.value_feature("deck", "lower"): 0.125}


def test_recorded_choice_shares_on_restores_the_recorded_split():
    targets, _ = G._answer_targets({"Ferry/sell": F.read_fields(FerryTicket)}, FERRY, recorded_shares=True)
    t = targets["Ferry/sell"]
    assert t[G.value_feature("deck", "upper")] == round(0.25 * 0.9, 6)
    assert t[G.value_feature("deck", "lower")] == round(0.25 * 0.1, 6)


def test_with_no_recorded_shares_the_basis_is_the_plain_uniform_one():
    _, basis = G._answer_targets({"Greenhouse/water": F.read_fields(WaterBed)}, None)
    assert basis["Greenhouse/water"]["method"]["values"] == R.BASIS_VALUES_UNIFORM.format(n=3)


def test_the_plan_spreads_rows_evenly_over_values_despite_skewed_recordings():
    fields = F.read_fields(WaterBed)
    targets, _ = G._answer_targets({"c": fields}, _stats("c", **SKEWED["commands"]["Greenhouse/water"]["arguments"]))
    patterns = P.enumerate_patterns(fields)
    minimum = [p.key() for p in patterns if P.required_absent(fields, p)]
    _counts, plan = G.plan_phrasings(fields, patterns, targets["c"], 8 * len(patterns), fills=6, min_rows=1,
                                     minimum_only=minimum)
    shares = [plan["arguments"][G.value_feature("method", v)]["planned"] for v in ("drip", "mist", "flood")]
    assert max(shares) - min(shares) < 0.05


def test_the_option_is_off_by_default_on_the_command_line_and_has_a_stated_basis():
    assert G.Options().recorded_choice_shares is False
    assert "recorded_choice_shares" in R.SETTING_BASIS and "round 13" in R.SETTING_BASIS["recorded_choice_shares"]
    args = M._parser().parse_args(["wf", "--out", "o", "--recorded-choice-shares"])
    assert args.recorded_choice_shares is True
    assert M._parser().parse_args(["wf", "--out", "o"]).recorded_choice_shares is False
