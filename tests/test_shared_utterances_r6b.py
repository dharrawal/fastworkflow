"""Round 6 of the generic rewrite (bd fix-0iuo.23): two generator defects fixed at their cause.

1. (Round 11 deleted the stated-rate top-up, and its test with it.) The stated-rate top-up asked for more phrasings through the SAME writer's prompt builder as the first round
   (``phrasings.prompt_for``; its lines numbered on from the first round's) and shows nothing the first round wrote; a
   phrasing that repeats one already kept for the pattern is removed in code and counted. So no kept phrasing (which may
   hold a word that is also a harvested value) can put a top-up prompt in front of the private-value check.
2. The writer's prompt is given only what the row states: an argument the pattern holds absent is not shown at all (no
   name, description, values or rule about leaving it out), so no instruction about an absent argument can be copied
   into a request. A free argument (required, no value can be generated) is the one absent argument still shown.

Fixtures: invented Inputs of a retail order desk and a library loan desk with unusual shapes (a 40-member Literal, a
flag with a True default, an int, a date, a list, quotes, commas and slashes in examples, non-ASCII text), and the
framework's own library example (copied at test time). No framework component is replaced; the model is a scripted
``complete(prompt) -> text`` callable.

    bash tests/run_shared_utterances_tests.sh
"""
from __future__ import annotations

import dataclasses
import datetime
import json
import shutil
from pathlib import Path
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import instructions as I
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import phrasings as PH

BRANCHES = tuple(f"Zweigstelle {i:02d}" for i in range(40))


class ReturnOrder(BaseModel):
    """A retail order desk: return some lines of an order."""
    order_id: str = Field(description="the order's number, such as the one on the receipt", examples=["#W-2041/7"])
    reason: Literal["damaged", "wrong size", "no longer needed"] = Field(description="why it goes back")
    refund_to_card: bool = Field(default=True, description="refund to the card that paid")
    quantity: Optional[int] = Field(default=None, description="how many units")
    note: Optional[str] = Field(default=None, description="a note for the warehouse", examples=['box "A", shelf 3/4'])


class LoanBook(BaseModel):
    """A library loan desk: lend a book to a member."""
    title: str = Field(description="the book's title", examples=["Über Bäume, Band 2"])
    member_card: str = Field(description="the member's card number", examples=["LC-00917"])
    branch: Literal[BRANCHES] = Field(default="Zweigstelle 00", description="the branch lending it")   # type: ignore[valid-type]
    due: Optional[datetime.date] = Field(default=None, description="the day it is due back")


class ShipBundle(BaseModel):
    """A retail order desk: ship a bundle (its items are a list no value is generated for)."""
    address: str = Field(description="where it goes")
    items: list[str] = Field(description="the item codes in the bundle")


@pytest.fixture(scope="module")
def initialised():
    fastworkflow.init(env_vars={})


def _all_patterns(model):
    fields = F.read_fields(model)
    return fields, P.enumerate_patterns(fields)


# ---------------------------------------------------------------- defect 2: the writer is told only what the row states

@pytest.mark.parametrize("model", [ReturnOrder, LoanBook])
def test_an_absent_argument_is_never_shown_to_the_writer(model):
    fields, patterns = _all_patterns(model)
    assert patterns
    with_absent = 0
    for pattern in patterns:
        prompt = PH.prompt_for("desk", model.__doc__, fields, pattern, PH.Example("a request"))
        free = set(PH.free_arguments(fields, pattern))
        for f in fields:
            shown = f"`{f.name}`" in prompt
            if pattern[f.name].state == P.ABSENT and f.name not in free:
                with_absent += 1
                assert not shown, (pattern.key(), f.name)
                assert f.description not in prompt, (pattern.key(), f.name)
            else:
                assert shown, (pattern.key(), f.name)
        # one argument line per argument the row states, nothing for the others
        assert prompt.count(I.ENGLISH.request_label + ":") == sum(pattern[f.name].state != P.ABSENT for f in fields)
    assert with_absent                                                   # the fixture does hold absent arguments


def test_the_instructions_hold_no_rule_about_an_absent_argument():
    names = {f.name for f in dataclasses.fields(I.Instructions)}
    # bd fix-0iuo.23 round 8: the two templates of the OFF-by-default option absent_arguments="named" are the only ones;
    # under the default ("hidden") no prompt holds them (test_shared_utterances_r8)
    names -= {"absent_arguments_line", "absent_argument_item"}
    assert not {n for n in names if n.startswith("absent") or n.startswith("already_written")}
    assert not {"default_rule", "no_default_rule"} & names          # "when a request does not give it": gone too
    # every writer template the package fills, with every field it takes, names no absent argument
    ins = I.ENGLISH
    for text in (ins.writer_prompt, ins.subtask_prompt, ins.writer_rules, ins.typed_form, ins.argument_head):
        assert "absent" not in text.casefold()


def test_a_pattern_that_states_nothing_is_asked_with_no_argument_line():
    fields, patterns = _all_patterns(ReturnOrder)
    nothing = [p for p in patterns if not any(p[f.name].state != P.ABSENT for f in fields)]
    for pattern in nothing:
        prompt = PH.prompt_for("return_order", ReturnOrder.__doc__, fields, pattern, None)
        assert I.ENGLISH.no_arguments in prompt and not any(f"`{f.name}`" in prompt for f in fields)


def test_a_free_argument_is_still_shown_and_its_state_word_is_checked_only_where_shown():
    fields, patterns = _all_patterns(ShipBundle)
    by = {f.name: f for f in fields}
    assert by["items"].unsupported_reason and not by["items"].has_default
    pattern = next(p for p in patterns if p["address"].state == P.SLOT)
    assert PH.free_arguments(fields, pattern) == ("items",)
    prompt = PH.prompt_for("ship_bundle", ShipBundle.__doc__, fields, pattern, None)
    assert "`items`" in prompt and I.ENGLISH.free_rule.split(":")[1].split(",")[0].strip() in prompt
    scaffold = PH.scaffold_for(prompt, fields, [ShipBundle.__doc__])     # "items" is a word of the workflow's text
    assert scaffold.states == (I.ENGLISH.free_word,)
    assert PH.scaffolding_problem("ship to {address}, items free", scaffold) == "scaffolding:state_word"
    # a prompt that shows no free argument has no state word: the check reads only what the prompt itself wrote
    fields2, patterns2 = _all_patterns(ReturnOrder)
    plain = PH.prompt_for("return_order", "", fields2, patterns2[0], None)
    assert PH.scaffold_for(plain, fields2).states == ()


def test_a_cached_answer_of_today_s_prompt_is_checked_with_today_s_scaffold():
    fields, patterns = _all_patterns(LoanBook)
    pattern = P.Pattern(tuple((f.name, P.Level(P.SLOT) if f.name == "title" else P.Level(P.ABSENT)) for f in fields))
    answer = json.dumps(["lend {title} please", "lend {title} — member_card: later", "lend {title}, title: x"])
    phs, rec = PH.phrase("loan_book", LoanBook.__doc__, fields, pattern, [], complete=lambda p: answer, model="m",
                         count=3)
    assert [p.text for p in phs] == ["lend {title} please"]
    assert sorted(r["reason"] for r in rec["refused"]) == ["scaffolding:argument_label", "scaffolding:argument_label"]


# ---------------------------------------------------------------- defect 1: the top-up asks the first round's prompt

def test_a_later_round_is_a_new_ask_even_when_its_prompt_is_the_same():
    fields, patterns = _all_patterns(ReturnOrder)
    pattern = next(p for p in patterns if p["order_id"].state == P.SLOT)
    cache = PH.JsonCache(None)
    asked = []

    def writer(prompt):
        asked.append(prompt)
        return json.dumps([f"take back {{order_id}} no. {len(asked)}-{i}" for i in range(2)])

    first, rec1 = PH.phrase("return_order", "", fields, pattern, [], complete=writer, model="m", count=2, cache=cache)
    again, rec2 = PH.phrase("return_order", "", fields, pattern, [], complete=writer, model="m", count=2, cache=cache)
    assert rec1["asked"] and not rec2["asked"] and len(asked) == 1           # round 0 again: the cached answer
    later, rec3 = PH.phrase("return_order", "", fields, pattern, [], complete=writer, model="m", count=2, cache=cache,
                            round=1, tag="u")
    assert rec3["asked"] and len(asked) == 2 and asked[0] == asked[1]        # same prompt, a new ask
    assert {p.id for p in later}.isdisjoint({p.id for p in first})
    assert PH.cache_keys("m", "c", "", fields, [], "k", "p") != PH.cache_keys("m", "c", "", fields, [], "k", "p", 1)


def _copy(name: str, tmp_path: Path) -> Path:
    src = Path(fastworkflow.__file__).resolve().parent / "examples" / name
    dst = tmp_path / name
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("___*", "__pycache__"))
    return dst


# ---------------------------------------------------------------- the private-value check exempts public text (r6 decision)

from fastworkflow.train.shared_utterances import register as REG   # noqa: E402
from fastworkflow.train.shared_utterances import report as R   # noqa: E402
from fastworkflow.train.shared_utterances import value_pool as V   # noqa: E402


class _Pool:
    def __init__(self, values):
        self.values = {"x": values}
        self.conditional = {}


def _command(model, name="Desk/loan_book", seeds=("lend a book to a member",)):
    fields = F.read_fields(model)
    return G.Command(name, None, model, None, model.__doc__, tuple(seeds), False, ("Desk",), fields=fields)


def test_a_recorded_value_that_is_a_template_word_or_a_declared_text_is_not_private():
    library = _command(LoanBook)
    public = G._public_text([library], I.ENGLISH, REG.SplitterExamples(("check out the novel",), "workflow"),
                            ("a retired teacher",), [library.name])
    # (a) a word of the package's own templates, a declared example, a choice member (non-ASCII), a seed word, a splitter
    # word, a persona word: each is already in public text
    recorded = {"slot", "Über Bäume, Band 2", "ZWEIGSTELLE 07", "member", "novel", "teacher"}
    assert G._public_values(recorded, public) == recorded
    # (b) a recorded value the public text never writes stays private, also when it sits between public words or is
    # only part of a public word, and a public word inside a longer recorded value does not make it public
    private = {"Malmö-Süd", "Bandit", "Band 2 extra", "membership"}
    assert G._public_values(private, public) == set()


def test_the_exemption_keeps_refusing_a_private_value_wherever_it_appears():
    state = G._State(_command(ReturnOrder, name="Orders/return_order", seeds=("return my order",)))
    harvested = [V.PoolValue(v, V.HARVESTED) for v in ("damaged", "wrong size", "Kalmar Lagerhaus", "Ida")]
    state.pool, state.prompt_pool = _Pool(harvested), _Pool([])
    assert G._private_values({"x": state}, 4) == {"damaged", "wrong size", "Kalmar Lagerhaus"}   # "Ida" is shorter
    candidates = G._private_values({"x": state}, G.Options().private_check_min_chars) - {"Ida"}   # default: every value
    assert G._private_values({"x": state}, G.Options().private_check_min_chars) == candidates | {"Ida"}
    public = G._public_values(candidates, G._public_text([state.command], I.ENGLISH, (), (), ["Orders/return_order"]))
    assert public == {"damaged", "wrong size"}                                       # the Literal's own members
    calls = G._Calls(lambda p: "ok", None)
    calls.set_private(candidates - public)
    assert calls.bound("phrasings")("why it goes back: damaged, wrong size") == "ok"
    for prompt in ("return order #1 to Kalmar Lagerhaus", "damaged box,kalmar lagerhaus!", "(KALMAR LAGERHAUS)"):
        with pytest.raises(G.PrivateValueInPrompt):
            calls.bound("phrasings")(prompt)
    assert calls.refused_private == {"phrasings": 3}                                 # refusals stay counted
    assert G.Options().private_check_min_chars == 1                                 # bd fix-0iuo.24 G4
    assert "public text" in R.PRIVATE_PUBLIC_RULE
