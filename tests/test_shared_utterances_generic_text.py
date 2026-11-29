"""Stream B of bd fix-0iuo.23: everything the shared utterance generator tells a model and everything that reads language
(``phrasings``, ``blind_check``, ``command_check``, ``register``, ``workflow_vocabulary``) holds no domain, application,
vendor or English word list. Two non-identity domains (retail orders, a library) and unusual shapes. No model call: the
writers and readers are scripted functions; the framework components are the real ones."""
from __future__ import annotations

import datetime
import json
import re
import shutil
from pathlib import Path
from typing import List, Literal, Optional

import pytest
from pydantic import BaseModel, Field

from fastworkflow.train.shared_utterances import blind_check as B
from fastworkflow.train.shared_utterances import command_check as CC
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import phrasings as PH
from fastworkflow.train.shared_utterances import register as R
from fastworkflow.train.shared_utterances import workflow_vocabulary as WV

#: Words and phrases (up to three words) of the one application the package was first tuned on, which no prompt or
#: default may carry. Kept ONLY as salted digests (bd fix-0iuo.24 G27): the public repository never writes them, the
#: guard needs nothing outside it and never skips. ``_private_phrases(text)`` digests every 1- to 3-word run of a text.
VOCABULARY_SALT = "fastworkflow.shared_utterances/vocabulary-guard/v1:"
PRIVATE_PHRASE_DIGESTS = frozenset({
    "2d4ef047ba70a3db", "55a475d8312a05bb", "61074a43ffaa76bd", "61aa2e6232faef6c", "6a2c62ec7e200e20",
    "6f9d90dddfcdc59a", "6fc48709bfa7cb4d", "73946055852e2583", "9628977c41056796", "bc86027ec90e89b4",
    "bd392ccb44e6e8b6", "bedc16022be16df3", "e7fece7867591fa0", "eb585d5f244169a3", "fc1be34289dc9093"})


def _phrase_digest(words) -> str:
    import hashlib   # noqa: PLC0415
    return hashlib.sha256((VOCABULARY_SALT + " ".join(words)).encode()).hexdigest()[:16]


def _private_phrases(text, digests=PRIVATE_PHRASE_DIGESTS) -> int:
    """How many 1- to 3-word runs of *text* (NFKC, case folded, ``\\w`` words with an inner apostrophe) have a digest in
    *digests*: a count, never the words."""
    import unicodedata   # noqa: PLC0415
    words = re.findall(r"\w+(?:'\w+)?", unicodedata.normalize("NFKC", str(text)).casefold())
    return sum(_phrase_digest(words[i:i + n]) in digests for n in (1, 2, 3) for i in range(len(words) - n + 1))
#: The writing-model vendors and settings a package file may not name.
VENDOR_WORDS = ("haiku", "claude", "anthropic", "bedrock", "mistral", "openai", "temperature", "thinking", "haiku55",
                "fastworkflow.env")

BRANCHES = tuple(f"Branch {i:02d}" for i in range(40))


class LookUpOrder(BaseModel):
    """Show one order of the shop with its lines and its delivery state."""
    order_id: str = Field(description="the order number as the request writes it", examples=["#W2091", "W-77/3"])
    reason: Literal["no longer needed", "ordered by mistake"] = Field(default="ordered by mistake",
                                                                      description="why the order is cancelled")
    include_lines: bool = Field(default=True, description="list the lines of the order too")
    quantity: int = Field(default=1, ge=1, description="how many units")
    price: float = Field(default=0.0, description="the unit price")
    ship_date: Optional[datetime.date] = Field(default=None, description="the day it ships")


class BorrowBook(BaseModel):
    """Lend one book of the library to a card holder."""
    title: str = Field(description="the book's title", examples=['O\'Brien, "Tales/Notes" — Ölçer'])
    branch: Literal[BRANCHES] = Field(default="Branch 00", description="the branch that lends it")
    format: Literal["paperback", "hardcover", "audio"] = Field(default="paperback", description="the book's format")
    card: int = Field(description="the card number")
    renew: Optional[bool] = Field(default=None, description="renew an existing loan")


class ExchangeItems(BaseModel):
    """Exchange items of a delivered order."""
    order_id: str = Field(description="the order number")
    item_ids: List[str] = Field(description="the items to exchange")
    note: List[str] = Field(default_factory=list, description="notes for the courier")


class ListBranches(BaseModel):
    """List every branch of the library."""


def _fields(model):
    return F.read_fields(model)


def _pattern(fields, **levels):
    """A pattern written out: every field ABSENT unless *levels* says ``slot`` or a value."""
    out = []
    for f in fields:
        spec = levels.get(f.name, P.ABSENT)
        out.append((f.name, P.Level(P.SLOT) if spec == P.SLOT else P.Level(P.ABSENT) if spec == P.ABSENT
                    else P.Level(P.VALUE, spec)))
    return P.Pattern(tuple(out))


def _scripted(answer):
    calls = []

    def complete(prompt):
        calls.append(prompt)
        return answer(prompt) if callable(answer) else answer
    return complete, calls


def _has_word(text, word):
    return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text, re.I) is not None


# ---------------------------------------------------------------------------------------------- package sources

def test_no_package_file_names_a_vendor_a_model_setting_or_an_env_file():
    folder = Path(B.__file__).parent
    for name in ("phrasings.py", "blind_check.py", "command_check.py", "register.py", "workflow_vocabulary.py"):
        text = (folder / name).read_text(encoding="utf-8").lower()
        for word in VENDOR_WORDS:
            assert not _has_word(text, word), (name, word)


def test_no_module_level_word_list_decides_a_reference_or_an_address():
    for gone in ("REFERENCE_WORDS", "REFERENCE_EXAMPLE", "_DETERMINERS", "_EMPTY", "_LOCAL_NUMBER_WORDS", "_is_reference"):
        assert not hasattr(B, gone), gone
    for gone in ("ADDRESS_RULES", "SUBTASK_REGISTER", "SUBTASK_FORMS", "META_WORDS", "INSTRUCTION_FORMS"):
        assert not hasattr(PH, gone), gone
    assert not hasattr(CC, "_STOP") and not hasattr(WV, "number_forms")
    for gone in ("_PLEASE", "_SECOND", "_FIRST", "_GREETING", "_ASKS", "_CAP"):
        assert not hasattr(R, gone), gone
    assert not hasattr(PH, "DEFAULT_PERSONAS")             # round 11: personas are the framework's, for variations only


# ---------------------------------------------------------------------------------------------- workflow_vocabulary

def test_name_words_are_unicode_aware_and_add_no_morphology():
    # name_words, reference_words and normalise_pool were deleted as dead code: only normal and text_words remain
    for gone in ("name_words", "reference_words", "normalise_pool", "MIN_LETTERS"):
        assert not hasattr(WV, gone), gone
    assert WV.normal("ＭＩＸＥＤ ſtraße") == "mixed strasse"
    assert WV.text_words("Order #W-77/3 for Ölçer") == ["order", "w", "77", "3", "for", "ölçer"]


# ---------------------------------------------------------------------------------------------- blind_check

def _library_item(text, values=None, **levels):
    fields = _fields(BorrowBook)
    return fields, B.BlindItem("1", text, text, _pattern(fields, **levels))


def test_the_reader_is_asked_whether_its_words_state_a_value_and_no_example_reference_is_shown():
    fields = _fields(BorrowBook)
    item = B.BlindItem("1", "lend {title}", "lend Dune", _pattern(fields, title=P.SLOT))
    for confirm in (False, True):
        prompt = B.prompt_for("borrow_book", BorrowBook.__doc__, fields, [item], confirm=confirm)
        assert '"value"' in prompt and "the value a program should receive for this argument" in prompt and "null" in prompt
        assert "this one" not in prompt and "that record" not in prompt
        assert not _private_phrases(prompt)


def test_the_parser_is_strict_and_never_greedy():
    fields = _fields(LookUpOrder)
    good = {"order_id": {"words": "#W2091", "value": "#W2091"}, "reason": None, "include_lines": True,
            "quantity": {"words": "", "value": None}, "price": None, "ship_date": None}
    raw = "Here: " + json.dumps({"1": good}) + " and a note {not json} with } braces"
    got = B.parse_answers(raw, 1, fields)
    assert got == {0: {"order_id": "#W2091", "reason": B.NOT_STATED, "include_lines": "true", "quantity": B.NOT_STATED,
                       "price": B.NOT_STATED, "ship_date": B.NOT_STATED}}
    # round 7: a bare value in place of the asked object means that value (structurally safe); the asked object for a
    # choice or flag is read too (one shape for every argument and both readers)
    assert B.parse_answers(json.dumps({"1": {**good, "order_id": "#W2091"}}), 1, fields) == got
    wrapped = {**good, "include_lines": {"words": "with lines", "value": True}, "reason": {"words": "", "value": None}}
    assert B.parse_answers(json.dumps({"1": wrapped}), 1, fields) == got
    assert B.parse_answers(json.dumps({"1": wrapped}), 1, fields, reader="b") == got
    for bad in ({k: v for k, v in good.items() if k != "price"},          # an argument left out
                {**good, "include_lines": "yes"},                         # a flag in words
                {**good, "include_lines": {"words": "yes"}},              # an object without its value
                {**good, "order_id": {"words": "x", "value": ["#W2091"]}},  # a value of another shape
                {**good, "reason": ["no longer needed"]}):                # a choice of another shape
        assert B.parse_answers(json.dumps({"1": bad}), 1, fields) == {}
    assert B.parse_answers("no json at all", 1, fields) == {}


def test_unreadable_readings_are_counted_and_asked_again_up_to_the_parameter(tmp_path):
    fields, item = _library_item("lend Dune to card 7", {"title": "Dune", "card": 7}, title=P.SLOT, card=P.SLOT)
    answer = {"1": {"title": {"words": "Dune", "value": "Dune"}, "branch": None, "format": None,
                    "card": {"words": "7", "value": "7"}, "renew": None}}
    replies = iter(["garbage", json.dumps(answer)])
    complete, calls = _scripted(lambda p: next(replies))
    got, stats = B.check("borrow_book", "", fields, [item], complete=complete, model="m-id", max_attempts=2)
    assert got["1"]["ok"] and stats == {"calls": 2, "cached": 0, "parse_failures": 1, "unanswered": 0}
    complete, calls = _scripted("garbage")
    got, stats = B.check("borrow_book", "", fields, [item], complete=complete, model="m-id", max_attempts=3)
    assert len(calls) == 3 and stats["parse_failures"] == 3 and stats["unanswered"] == 1 and not got["1"]["ok"]
    with pytest.raises(ValueError):
        B.check("borrow_book", "", fields, [item], complete=complete, model="m-id", max_attempts=0)


def test_every_input_of_a_reading_is_in_its_cache_key():
    fields = _fields(BorrowBook)
    base = dict(model="m1", command="borrow_book", doc="Lend a book.", fields=fields, text="lend Dune", reader="a")

    def key(**kw):
        a = {**base, **kw}
        return B.reading_key(a["model"], a["command"], a["doc"], a["fields"], a["text"], a["reader"])
    k = key()
    described = [F.FieldSpec(**{**f.__dict__, "description": "another"}) if f.name == "title" else f for f in fields]
    fewer = [F.FieldSpec(**{**f.__dict__, "choices": f.choices[:2]}) if f.name == "format" else f for f in fields]
    for changed in (key(model="m2"), key(reader="b"), key(doc="Lend one book."), key(fields=described),
                    key(fields=fewer), key(text="lend Emma"), key(command="lend_book")):
        assert changed != k
    prompt = B.reading_prompt("borrow_book", "Lend a book.", fields, "lend Dune")
    assert B.item_key("m1", prompt) == k and B.item_key("m1", prompt + " ") != k     # the template's text is in it




def test_a_flag_whose_default_is_true_and_unchecked_arguments():
    fields = _fields(LookUpOrder)
    by = {f.name: f for f in fields}
    absent = _pattern(fields, order_id=P.SLOT)
    assert B.expected(by["include_lines"], absent) == {B.NOT_STATED, "true"}
    off = _pattern(fields, order_id=P.SLOT, include_lines=False)
    assert B.expected(by["include_lines"], off) == {"false"}
    exch = _fields(ExchangeItems)
    pat = _pattern(exch, order_id=P.SLOT)
    said = {"order_id": "#W1", "item_ids": "two mugs", "note": B.NOT_STATED}
    assert not B.verdict(exch, pat, said, {"order_id": "#W1"})["ok"]
    assert B.verdict(exch, pat, said, {"order_id": "#W1"}, unchecked=("item_ids",))["ok"]


# ---------------------------------------------------------------------------------------------- command_check

def _infos():
    return {
        "Shop/cancel_order": CC.CommandInfo("Shop/cancel_order", "Cancel a pending order.", ("order_id",)),
        "Shop/show_order": CC.CommandInfo("Shop/show_order", "Show one order.", ("order_id",)),
        "Library/show_order": CC.CommandInfo("Library/show_order", "Show a reservation order of the library.", ()),
        "Library/list_branches": CC.CommandInfo("Library/list_branches", "", ()),          # no docstring
    }


def test_names_are_read_by_the_framework_rule_and_an_ambiguous_leaf_is_no_reading():
    names = tuple(_infos())
    assert CC.resolve_name("cancel_order", names) == "Shop/cancel_order"             # a unique leaf
    assert CC.resolve_name("`SHOP/Show_Order`", names) == "Shop/show_order"           # qualified, any case
    assert CC.resolve_name("show_order", names) is None                              # two contexts share the leaf
    assert CC.resolve_name(7, names) is None and CC.resolve_name("", names) is None
    raw = json.dumps({"1": ["cancel_order"], "2": ["show_order"], "3": [], "4": "none", "5": ["Library/show_order", "cancel_order"]})
    got = CC.parse_answers(raw, 5, names)
    assert got == {0: {"answer": "Shop/cancel_order", "alternatives": []}, 2: {"answer": "none", "alternatives": []},
                   4: {"answer": "several", "alternatives": ["Library/show_order", "Shop/cancel_order"]}}
    assert CC.naming_rule_source() in ("framework", "local")


def test_an_undescribed_command_is_reported_and_its_none_is_flagged_not_dropped():
    infos = _infos()
    items = [CC.CommandItem("a", "Library/list_branches", "all branches please", {"phrasing_id": "p1"}),
             CC.CommandItem("b", "Shop/cancel_order", "cancel #W1", {"phrasing_id": "p2"})]
    complete, calls = _scripted(lambda p: json.dumps({str(i + 1): [] for i in range(2)}))
    verdicts, stats = CC.check(items, infos, complete=complete, model="m")
    assert "- Library/list_branches: list branches" in calls[0]        # the matcher's fallback: the leaf name in words
    assert stats["undescribed"] == ["Library/list_branches"] and stats["candidates"] == "all"
    assert verdicts["a"]["undescribed"] and "undescribed" not in verdicts["b"]
    acts = CC.actions(verdicts, items)
    assert acts["intent"]["Library/list_branches|p1"] == "flag" and acts["intent"]["Shop/cancel_order|p2"] == "drop"


def test_command_check_retries_and_every_input_is_in_the_key(tmp_path):
    infos = _infos()
    item = CC.CommandItem("a", "Shop/cancel_order", "cancel #W1")
    replies = iter(["not json", json.dumps({"1": ["Shop/cancel_order"]})])
    complete, calls = _scripted(lambda p: next(replies))
    verdicts, stats = CC.check([item], infos, complete=complete, model="m", max_attempts=2)
    assert verdicts["a"]["verdict"] == CC.AGREE and stats["calls"] == 2 and stats["parse_failures"] == 1
    names = tuple(sorted(infos))
    k = CC.item_key("m", CC.reading_prompt(names, infos, "cancel #W1"))
    moved = {**infos, "Shop/show_order": CC.CommandInfo("Shop/show_order", "Show one order and its lines.", ("order_id",))}
    for other in (CC.item_key("m2", CC.reading_prompt(names, infos, "cancel #W1")),
                  CC.item_key("m", CC.reading_prompt(names, infos, "cancel #W2")),
                  CC.item_key("m", CC.reading_prompt(names, moved, "cancel #W1")),
                  CC.item_key("m", CC.reading_prompt(names[:3], infos, "cancel #W1")),
                  CC.item_key("m", CC.reading_prompt(names, {**infos, "Shop/cancel_order": CC.CommandInfo(
                      "Shop/cancel_order", "Cancel a pending order.", ("order_id",), ("drop order 5",))}, "cancel #W1",
                      examples=1))):
        assert other != k
    assert CC.item_key("m", CC.reading_prompt(list(reversed(names)), infos, "cancel #W1")) == k   # order is not an input


def test_similarity_weights_come_from_the_commands_not_a_stop_list():
    infos = {"a": CC.CommandInfo("a", "Zeige die Bestellung des Kunden."),
             "b": CC.CommandInfo("b", "Zeige die Rechnung des Kunden."),
             "c": CC.CommandInfo("c", "Storniere die Bestellung.")}
    weights = CC.word_weights(infos)
    assert weights["die"] == 0.0 and weights["bestellung"] > 0 and weights["rechnung"] > weights["bestellung"]
    # a word every command writes ("die") counts for nothing: a and c share only "bestellung"
    assert CC.similarity(infos["a"], infos["c"], weights) == pytest.approx(
        weights["bestellung"] / sum(weights[w] for w in ("zeige", "die", "bestellung", "des", "kunden", "storniere")))
    assert CC.neighbours("a", infos, infos) == ["b", "c"]


def test_routing_candidates_come_from_the_framework_routing_definition(tmp_path):
    import fastworkflow                                   # the example as the framework that reads it ships it
    source = Path(fastworkflow.__file__).parent / "examples" / "messaging_app_4"
    assert source.is_dir(), source
    folder = tmp_path / "m4"
    shutil.copytree(source, folder, ignore=shutil.ignore_patterns("___*", "__pycache__"))
    from fastworkflow.core.command_routing import RoutingRegistry
    candidates, report = CC.routing_candidates(definition=RoutingRegistry.get_definition(str(folder)))
    assert report["contexts"] >= 2 and "core_excluded" in report and report["commands"] == len(candidates)
    room = candidates["ChatRoom/add_user"]
    assert "ChatRoom/list_users" in room and "User/send_message" not in room           # another context is not reachable
    assert "PremiumUser/send_priority_message" in candidates["User/send_message"]       # an inheriting context offers both
    infos = {c: CC.CommandInfo(c, c) for c in ("ChatRoom/add_user", "ChatRoom/list_users", "User/send_message")}
    assert CC.candidate_set("ChatRoom/add_user", infos, candidates) == ("ChatRoom/add_user", "ChatRoom/list_users")


# ---------------------------------------------------------------------------------------------- register

def test_the_quote_policy_needs_the_workflow_s_own_evidence():
    values = [f"{w} North Annex" for w in ("Alpha", "Beta", "Gamma", "Delta", "Omega")]     # the workflow's declared values
    texts = [f"Open '{v}'." for v in values]
    policy, rep = R.quote_policy_from_examples(R.SplitterExamples(tuple(texts), "framework"), values, bounds=(1, 3))
    assert policy is None and rep["source"] == "framework" and rep["reasons"]["4+"] == "source:framework"
    few, rep = R.quote_policy_from_examples(texts[:4], values, min_observations=5, bounds=(1, 3))
    assert few is None and rep["reasons"]["2-3"] == "observations:4<5"
    enough, rep = R.quote_policy_from_examples(R.SplitterExamples(tuple(texts), R.WORKFLOW), values, min_observations=5,
                                               bounds=(1, 3))
    assert enough.p_by_length["2-3"] == 1.0 and enough.p_by_length["1"] == 0.0 and rep["min_observations"] == 5
    assert rep["reasons"]["2-3"] == "quoted:5/5"
    # no declared value written: no evidence, no quoting; letter case plays no part in finding a value
    nothing, rep = R.quote_policy_from_examples(R.SplitterExamples(tuple(texts), R.WORKFLOW), bounds=(1, 3))
    assert nothing is None and rep["quoted"] == {} and rep["unquoted"] == {}
    assert R.quote_evidence(["Öffne 'ALPHA NORTH ANNEX'.", "alpha north annex"], values[:1], bounds=(1, 3))["quoted"] == \
        {"2-3": 1}


def test_names_are_seen_by_unicode_case_and_an_apostrophe_ends_a_token():
    assert not hasattr(R, "name_spans")          # deleted: quoting evidence is the workflow's declared values, not names
    assert R.quoted_spans("Öffne «Grüne Allee» und 「本店」") == [("«", "Grüne Allee"), ("「", "本店")]


def test_the_register_profile_is_structural():
    texts = ["Storniere die Bestellung 7: sofort.", "Welche Filialen gibt es?", "Zeige 'Grüne Allee', bitte, jetzt."]
    profile = R.register_profile(texts)
    assert profile == {"n": 3, "words_min": 4, "words_median": 5, "words_max": 5, "multi_sentence": 0, "colon": 1,
                       "question": 1, "quoted": 1, "comma": 1}
    text = R.register_description(profile)
    assert "4 to 5 words" in text and "1 of 3 end as a question" in text and R.register_description({"n": 0}) == ""


# ---------------------------------------------------------------------------------------------- phrasings: prompts

def _all_prompts():
    order, book, exch, branches = _fields(LookUpOrder), _fields(BorrowBook), _fields(ExchangeItems), _fields(ListBranches)
    pats = [("look_up_order", LookUpOrder.__doc__, order, _pattern(order, order_id=P.SLOT, include_lines=False)),
            ("look_up_order", LookUpOrder.__doc__, order, _pattern(order)),
            ("borrow_book", BorrowBook.__doc__, book, _pattern(book, title=P.SLOT, card=P.SLOT, format="audio")),
            ("exchange_items", ExchangeItems.__doc__, exch, _pattern(exch, order_id=P.SLOT)),
            ("list_branches", ListBranches.__doc__, branches, P.Pattern(()))]
    out = []
    for name, doc, fields, pat in pats:
        for kw in ({}, {"variant": PH.SUBTASK}):
            out.append(PH.prompt_for(name, doc, fields, pat, PH.Example("a seed"), **kw))
        out.append(PH.distractor_prompt(name, doc, fields, ["a seed"]))
    return out


def test_no_prompt_carries_a_domain_word_or_an_example_sentence_of_its_own():
    for prompt in _all_prompts():
        assert not _private_phrases(prompt), prompt[:120]
        assert "(the values are: )" not in prompt and "for example" not in prompt.lower()


def test_a_flag_is_worded_by_its_default_and_never_lists_empty_values():
    fields = _fields(LookUpOrder)
    off = PH.prompt_for("look_up_order", "", fields, _pattern(fields, order_id=P.SLOT, include_lines=False), None)
    assert "the opposite of what the description above says" in off                     # default True: False is the ask
    same = PH.prompt_for("look_up_order", "", fields, _pattern(fields, order_id=P.SLOT, include_lines=True), None)
    assert "which is the command's default" in same and "`include_lines: true`" not in same   # no typed form unless typed=True
    absent = PH.prompt_for("look_up_order", "", fields, _pattern(fields, order_id=P.SLOT), None)
    # round 6: a flag the pattern holds absent is not shown at all (no rule about leaving it out, no default line)
    assert "`include_lines`" not in absent and "uses `true`" not in absent
    book = _fields(BorrowBook)
    renew = PH.prompt_for("borrow_book", "", book, _pattern(book, title=P.SLOT, card=P.SLOT, renew=True), None)
    assert "true: the request must ask, in words, for what the description above says" in renew


def test_a_forty_member_choice_is_listed_within_the_bound_and_says_so():
    book = _fields(BorrowBook)
    bound = PH.WriterSettings(max_listed_choices=12)
    prompt = PH.prompt_for("borrow_book", "", book, _pattern(book, title=P.SLOT, card=P.SLOT), None, settings=bound)
    assert "`branch`" not in prompt and "Branch 39" not in prompt       # round 6: an absent choice is not shown
    picked = PH.prompt_for("borrow_book", "", book, _pattern(book, title=P.SLOT, card=P.SLOT, branch="Branch 39"), None,
                           settings=bound)
    assert "the value 'Branch 39'" in picked                                            # the pattern's own value always
    assert "and 28 more not listed" in picked and "Branch 38" not in picked
    full = PH.prompt_for("borrow_book", "", book, _pattern(book, title=P.SLOT, card=P.SLOT, branch="Branch 03"), None)
    assert "Branch 39" in full and "not listed" not in full                              # default: list all


def test_several_choice_fields_each_get_their_own_line_and_values():
    book = _fields(BorrowBook)
    pat = _pattern(book, title=P.SLOT, card=P.SLOT, format="audio", branch="Branch 03")
    prompt = PH.prompt_for("borrow_book", "", book, pat, None)
    assert "the value 'audio'" in prompt and "the value 'Branch 03'" in prompt
    assert prompt.count("IN THIS REQUEST:") == sum(pat[f.name].state != P.ABSENT for f in book)   # round 6: stated only


def test_a_command_with_no_arguments_gets_requests_written():
    fields = _fields(ListBranches)
    pat = P.Pattern(())
    prompt = PH.prompt_for("list_branches", ListBranches.__doc__, fields, pat, PH.Example("which branches are there"))
    assert PH.ENGLISH.no_arguments in prompt and "No request contains braces" in prompt
    complete, calls = _scripted(json.dumps(["list every branch", "which branches exist?", "{x}"]))
    phs, rec = PH.phrase("list_branches", ListBranches.__doc__, fields, pat, [], complete=complete, model="m", count=3)
    assert [p.text for p in phs] == ["list every branch", "which branches exist?"]
    assert rec["refused"][0]["reason"] == "unknown_slot" and not any(p.intent_only for p in phs)


def test_an_argument_the_extractor_cannot_label_is_written_freely_and_marks_the_phrasing_intent_only():
    fields = _fields(ExchangeItems)
    by = {f.name: f for f in fields}
    assert by["item_ids"].unsupported_reason and by["note"].unsupported_reason
    pat = _pattern(fields, order_id=P.SLOT)
    assert PH.free_arguments(fields, pat) == ("item_ids",)                       # required: always free
    prompt = PH.prompt_for("exchange_items", "", fields, pat, None)
    assert prompt.count("IN THIS REQUEST: free:") == 1
    complete, _ = _scripted(json.dumps(["swap the two mugs of {order_id}"]))
    cache = PH.JsonCache(None)
    phs, rec = PH.phrase("exchange_items", "", fields, pat, [], complete=complete, model="m", count=1, cache=cache)
    assert phs[0].intent_only and phs[0].free == ("item_ids",) and rec["free"] == ["item_ids"]
    again, rec2 = PH.phrase("exchange_items", "", fields, pat, [], complete=None, model="m", count=1, cache=cache)
    assert not rec2["asked"] and again == phs                                   # the flag survives the cache


def test_declared_examples_with_quotes_commas_slashes_and_non_ascii_reach_the_prompt_as_json():
    book = _fields(BorrowBook)
    prompt = PH.prompt_for("borrow_book", "", book, _pattern(book, title=P.SLOT, card=P.SLOT), None)
    assert json.dumps('O\'Brien, "Tales/Notes" — Ölçer', ensure_ascii=False) in prompt


# ---------------------------------------------------------------------------------------------- phrasings: register

FRAMEWORK_STYLE = ("The case 'Queue stalls at night' is still open: work it.", "Pat Doe needs a new account.",
                   "Go through the whole Group North list, every member's record.", "Max Ong is moving teams.",
                   "Find item Alpha and tell me who uses it.", "List the cases item Alpha has.")


def test_framework_style_examples_are_shape_only_and_their_words_never_reach_a_request():
    fields = _fields(LookUpOrder)
    pat = _pattern(fields, order_id=P.SLOT)
    style = R.SplitterExamples(FRAMEWORK_STYLE, "framework")     # the register module no longer reads them: a caller's label
    leak = PH.WriterSettings(style_leak="example_content")         # an option since bd fix-0iuo.24 G5 (default off)
    prompt = PH.prompt_for("look_up_order", LookUpOrder.__doc__, fields, pat, PH.Example("show order 5"), variant=PH.SUBTASK,
                           style_examples=style, settings=leak)
    assert "Sub-task example texts of this workflow's splitter" in prompt
    assert "The register of a sub-task text, measured on the 6 sub-task example texts" in prompt
    assert "Use no word that only one sub-task example writes" in prompt
    answers = ["Show order {order_id} with its lines.", "Order {order_id} needs a new account: show it.",
               "Go through order {order_id}, every member's line.", "Show {order_id}."]
    complete, _ = _scripted(json.dumps(answers))
    phs, rec = PH.phrase("look_up_order", LookUpOrder.__doc__, fields, pat, ["show order 5"], complete=complete,
                         model="m", count=4, variant=PH.SUBTASK, style_examples=style, settings=leak)
    assert [p.text for p in phs] == ["Show order {order_id} with its lines.", "Show {order_id}."]
    assert rec["style_leaks"] == 2 and rec["register"] == {"variant": "subtask", "style_source": "framework",
                                                           "style_examples": 6}
    bare = PH.prompt_for("look_up_order", LookUpOrder.__doc__, fields, pat, PH.Example("show order 5"), variant=PH.SUBTASK)
    only = PH.style_only_words(FRAMEWORK_STYLE, [bare])
    assert {"account", "member", "record", "alpha"} <= only and "order" not in only and "the" not in only
    assert PH.style_leaks("Show {order_id} for the account", only) == ("account",)


def test_without_style_evidence_the_subtask_writer_is_told_no_register():
    fields = _fields(LookUpOrder)
    prompt = PH.prompt_for("look_up_order", "", fields, _pattern(fields, order_id=P.SLOT), None, variant=PH.SUBTASK)
    assert "The register of a sub-task text" not in prompt and "Sub-task example texts" not in prompt
    complete, _ = _scripted(json.dumps(["show {order_id}"]))
    _, rec = PH.phrase("look_up_order", "", fields, _pattern(fields, order_id=P.SLOT), [], complete=complete, model="m",
                       count=1, variant=PH.SUBTASK)
    assert rec["register"]["style_source"] == "none" and rec["register"]["style_examples"] == 0


def test_every_input_of_a_phrasing_prompt_is_in_its_cache_key():
    fields = _fields(LookUpOrder)
    pat = _pattern(fields, order_id=P.SLOT)

    def key(model="m", style=(), variant=None, doc="d", seeds=("s",), flds=fields):
        prompt = PH.prompt_for("c", doc, flds, pat, PH.Example(list(seeds)[0]), variant=variant, style_examples=style)
        return PH.cache_keys(model, "c", doc, flds, list(seeds), pat.key(), prompt)[-1]
    k = key()
    described = [F.FieldSpec(**{**f.__dict__, "description": "x"}) if f.name == "order_id" else f for f in fields]
    for changed in (key(model="m2"), key(variant=PH.SUBTASK),
                    key(variant=PH.SUBTASK, style=("Show it now.",) * 3), key(doc="e"), key(seeds=("t",)),
                    key(flds=described)):
        assert changed != k
    assert key(variant=PH.SUBTASK, style=("Show it now.",)) != key(variant=PH.SUBTASK, style=("Show it now?",))


def test_a_writer_answer_that_does_not_parse_is_counted():
    fields = _fields(LookUpOrder)
    complete, calls = _scripted("I cannot help with that {")
    phs, rec = PH.phrase("look_up_order", "", fields, _pattern(fields, order_id=P.SLOT), [], complete=complete, model="m",
                         max_attempts=3)
    assert phs == [] and len(calls) == 3 and rec["parse_failures"] == 3
    complete, _ = _scripted('["show {order_id}"] and then {"a note": [1, 2}')
    phs, rec = PH.phrase("look_up_order", "", fields, _pattern(fields, order_id=P.SLOT), [], complete=complete,
                         model="m2", count=1)
    assert [p.text for p in phs] == ["show {order_id}"] and rec["parse_failures"] == 0


def test_omitted_words_are_the_declared_forms_compared_unicode_aware():
    class Shelf(BaseModel):
        """Show a shelf."""
        size: Literal["Größe", "klein"] = Field(description="the size", json_schema_extra={
            "classifier_confirms": {"words": {"Größe": ["Übergröße"]}}})
        code: str = Field(description="the shelf code")

    field = next(f for f in _fields(Shelf) if f.name == "size")
    words = PH.omitted_words(field, "Größe")
    assert set(words) == {"grösse", "übergrösse"}
    assert PH.writes_any("zeige das GRÖSSE regal {code}", words) and not PH.writes_any("zeige Größeres {code}", words)




# ---------------------------------------------------------------------------------------------- distractors

def test_distractors_are_written_per_workflow_and_state_no_value_of_the_command(tmp_path):
    fields = _fields(LookUpOrder)
    answers = ["That is apart from {value}, which is another matter.", "Not {value}.", "Also order #W2091 for {value}.",
               "Nothing about {value} or {other}.", "{value} came up too", "Not {value}."]
    complete, calls = _scripted(json.dumps(answers))
    cache = PH.JsonCache(tmp_path / "d.json")
    found, rec = PH.write_distractors("look_up_order", LookUpOrder.__doc__, fields, ["show order 5"], complete=complete,
                                      model="m", cache=cache, count=6, forbidden=["Lisbon"])
    assert [d.text for d in found] == ["That is apart from {value}, which is another matter.", "Not {value}.",
                                       "{value} came up too"]
    assert sorted(r["reason"] for r in rec["refused"]) == ["duplicate", "states_a_value_of_the_command", "unknown_slot"]
    assert all(isinstance(d, PH.Distractor) and d.command == "look_up_order" and d.text.count("{value}") == 1 for d in found)
    assert "#W2091" in PH.forbidden_values(fields) and "Lisbon" in PH.forbidden_values(fields, ["Lisbon"])
    again, rec2 = PH.write_distractors("look_up_order", LookUpOrder.__doc__, fields, ["show order 5"], complete=None,
                                       model="m", cache=cache, count=6, forbidden=["Lisbon", "apart"])
    assert not rec2["asked"] and [d.text for d in again] == ["Not {value}.", "{value} came up too"]   # checked again
    assert PH.distractor_problem("no slot here") == "not_exactly_one_value_slot"
    assert PH.distractor_problem("{value} and {value}") == "not_exactly_one_value_slot"
    assert PH.distractor_problem("{value} }") == "braces_left_over"
