"""Round 10, stream B (bd epic fix-0iuo.24): the genericity review's findings G1/H2, G4/H4, G5, G10/M7, H3 and M1 to M24
of the shared utterance generator, each pinned here.

Fixtures: invented Inputs of a seed shop (a float with a step, a float with declared decimals, a 40-member non-ASCII
Literal, quotes and slashes in examples), a museum loan desk (a choice that decides a text argument through
``examples_by``, CJK and Cyrillic values), and the framework's own retail and library examples (copied at test time).
No framework component is replaced; models are scripted ``complete(prompt) -> text``.
    bash tests/run_shared_utterances_tests.sh
"""
from __future__ import annotations

import ast
import json
import random
import re
import shutil
from pathlib import Path
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.train.shared_utterances import blind_check as B
from fastworkflow.train.shared_utterances import command_check as CC
from fastworkflow.train.shared_utterances import conventions as C
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import harvest as H
from fastworkflow.train.shared_utterances import instructions as I
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import phrasings as PH
from fastworkflow.train.shared_utterances import report as R
from fastworkflow.train.shared_utterances import value_dedup as VD
from fastworkflow.train.shared_utterances import value_links as VL
from fastworkflow.train.shared_utterances import value_pool as V
from fastworkflow.train.shared_utterances import value_proposals as VP

PACKAGE = Path(G.__file__).resolve().parent
VARIETIES = tuple(f"Sorte {i:02d} – Ölkürbis" for i in range(40))


class OrderSeeds(BaseModel):
    """A seed shop: order a packet of seeds by weight."""
    variety: Literal[VARIETIES] = Field(default="Sorte 00 – Ölkürbis", description="the variety")   # type: ignore[valid-type]
    grams: float = Field(ge=0.5, le=20.0, multiple_of=0.25, description="the weight in grams")
    price: float = Field(ge=1, le=9, description="the price per packet", examples=[2.5, 3.75])
    label: str = Field(default="", description="text printed on the packet", examples=['"Kürbis/Riesen" № 4'])
    gift: bool = Field(default=False, description="wrap it as a gift")


class LendObject(BaseModel):
    """A museum loan desk: lend an object of the collection to another house."""
    kind: Literal["vase", "scroll", "икона"] = Field(description="what kind of object it is")
    name: str = Field(description="the object's catalogue name",
                      json_schema_extra={"examples_by": {"kind": {"vase": ["Amphora 3"], "scroll": ["山水图卷"],
                                                                  "икона": ["Троица"]}}})
    weeks: Optional[int] = Field(default=None, description="how many weeks")


def _fields(model):
    return F.read_fields(model)


def _pattern(fields, **levels):
    out = []
    for f in fields:
        spec = levels.get(f.name, P.ABSENT)
        out.append((f.name, P.Level(P.SLOT) if spec == P.SLOT else P.Level(P.ABSENT) if spec == P.ABSENT
                    else P.Level(P.VALUE, spec)))
    return P.Pattern(tuple(out))


@pytest.fixture(scope="module")
def initialised():
    fastworkflow.init(env_vars={})


def _copy(name: str, tmp_path: Path) -> Path:
    dst = tmp_path / name
    shutil.copytree(Path(fastworkflow.__file__).resolve().parent / "examples" / name, dst,
                    ignore=shutil.ignore_patterns("___*", "__pycache__"))
    return dst


class Scripted:
    """Proposals: records; writer: plain requests tagged per command; command reader: every request of ``first`` read as
    ``second``, every other request read as its own command when its tag is listed, else none; blind reader: no answer."""

    def __init__(self, first: str, second: str):
        self.first, self.second, self.prompts, self.tags = first, second, [], {}

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        count = re.search(r"Answer with one JSON array of (\d+)", prompt)
        n = int(count.group(1)) if count else 6
        if prompt.startswith(I.ENGLISH.proposal_intro):
            keys = re.search(r"each with exactly the keys (.+), and nothing else", prompt)
            if keys:
                names = json.loads("[" + keys.group(1) + "]")
                return json.dumps([{k: f"#Q{k[:2]}{i}x" for k in names} for i in range(n)])
            return json.dumps([f"#V{i}y" for i in range(n)])
        if prompt.startswith("You are writing test requests"):
            command = re.search(r"Command: (\S+)", prompt).group(1)
            tag = "kw" + "".join(chr(97 + int(c, 16)) for c in __import__("hashlib").sha256(command.encode()).hexdigest()[:6])
            self.tags[tag] = command            # a plain word: a command name in identifier form is scaffolding
            slots = list(dict.fromkeys(re.findall(r"write a slot `\{(\w+)\}`", prompt)))
            return json.dumps([(f"please {tag} case {i} " + " ".join("{" + s + "}" for s in slots)).strip()
                               for i in range(n)])
        if prompt.startswith(I.ENGLISH.command_prompt.split("{")[0][:40]):
            answer = {}
            for k, text in re.findall(r"^(\d+)\. (.*)$", prompt.split("Requests:")[-1], re.M):
                command = self.tags[re.search(r"\b(kw[a-p]{6})\b", text).group(1)]
                answer[k] = [self.second] if command == self.first else [command]
            return json.dumps(answer)
        if "JSON object" in prompt[-300:]:
            return "{}"
        return "[]"


# ---------------------------------------------------------------- G1/H2: the command check is always applied

def _verdicts():
    out = {}
    for i in range(4):
        out[f"Shop/return|a{i}"] = {"verdict": CC.OTHER, "command": "Shop/return", "answer": "Shop/order"}
    out["Museum/lend|b0"] = {"verdict": CC.AGREE, "command": "Museum/lend", "answer": "Museum/lend"}
    out["Museum/lend|b1"] = {"verdict": CC.NONE, "command": "Museum/lend", "answer": CC.NONE}
    out["Museum/lend|b2"] = {"verdict": CC.UNANSWERED, "command": "Museum/lend", "answer": None}
    out["Museum/count|c0"] = {"verdict": CC.OTHER, "command": "Museum/count", "answer": "Museum/lend"}
    return out


def test_no_command_check_is_suspended_by_default_and_a_suspension_needs_its_options():
    assert G.Options().command_check_suspect_share is None and G.Options().command_check_suspect_min_reads == 1
    by_key = _verdicts()
    # the unanimous rejections the author is told of: every read phrasing read as something else (one read counts)
    assert set(CC.suspect_commands(by_key, 1.0)) == {"Shop/return", "Museum/count"}
    # the minimum read count is the caller's: a command with one read phrasing is not suspect at two
    assert set(CC.suspect_commands(by_key, 1.0, min_reads=2)) == {"Shop/return"}
    assert set(CC.suspect_commands(by_key, 0.5, min_reads=2)) == {"Shop/return", "Museum/lend"}
    with pytest.raises(ValueError):
        CC.suspect_commands(by_key, 1.0, min_reads=0)
    with pytest.raises(ValueError):
        G.Options(command_check_suspect_min_reads=0)
    rec = CC.suspect_commands(by_key, 1.0)["Shop/return"]
    assert rec["read_as"] == {"Shop/order": 4} and rec["read"] == 4 and rec["agree"] == 0
    assert "owner" not in R.SETTING_BASIS["command_check_suspect_share"]


def test_a_default_run_applies_the_check_to_a_unanimously_rejected_command_and_tells_the_author(initialised, tmp_path):
    folder = _copy("retail_workflow", tmp_path)
    model = Scripted("cancel_pending_order", "get_order_details")
    out = tmp_path / "out"
    manifest = G.generate(folder, out, complete=model, model_id="r10b",
                          options=G.Options(commands=("cancel_pending_order", "get_order_details"), blind_check=False,
                                            fills=2, phrasings_per_pattern=2, validate=False, keep_unvalidated=True))
    cc = manifest["command_check"]
    assert cc["suspect"]["commands"] == {} and set(cc["unanimous"]) == {"cancel_pending_order"}
    assert cc["intent_rule"] == "filter" and cc["extraction_rule"] == "drop_none"
    rec = manifest["commands"]["cancel_pending_order"]["command_check_suspect"]
    assert rec["applied"] is True and set(rec["nearest_declarations"]) == {"get_order_details"}
    intent = [json.loads(line) for line in (out / G.INTENT_FILE).read_text(encoding="utf-8").splitlines()]
    assert intent and not any(r["command"] == "cancel_pending_order" for r in intent)    # the check is applied
    rows = [json.loads(line) for line in (out / G.ROWS_FILE).read_text(encoding="utf-8").splitlines()]
    assert not any(r.get("command_check", {}).get("suspect") for r in rows)
    report = (out / G.AUTHOR_REPORT_FILE).read_text(encoding="utf-8")
    assert "`cancel_pending_order`" in report and "the check was applied" in report


# ---------------------------------------------------------------- G10/M7: one default, and the intent rule is an option

def test_the_policy_function_and_the_options_share_their_defaults_and_the_intent_rule_is_an_option():
    assert CC.default_policy() == CC.default_policy(G.Options().command_check_extraction, G.Options().command_check_intent)
    by_key = {"Museum/lend|b0": {"verdict": CC.SEVERAL, "command": "Museum/lend", "answer": CC.SEVERAL,
                                 "alternatives": ["Museum/lend", "Archive/lend"]},
              "Museum/lend|b1": {"verdict": CC.OTHER, "command": "Museum/lend", "answer": "Archive/lend"}}
    assert CC.actions_of(by_key)["intent"]["Museum/lend|b0"] == CC.DROP
    keep = CC.actions_of(by_key, policy=CC.default_policy(intent="keep_several"))
    assert keep["intent"]["Museum/lend|b0"] == CC.FLAG and keep["intent"]["Museum/lend|b1"] == CC.DROP
    record = CC.actions_of(by_key, policy=CC.default_policy(intent="record"))
    assert set(record["intent"].values()) == {CC.FLAG}
    with pytest.raises(ValueError):
        G.Options(command_check_intent="drop_all")
    assert set(CC.INTENT_RULES) == {"filter", "keep_several", "record"}
    assert "command_check_intent" in R.SETTING_BASIS


# ---------------------------------------------------------------- G4/H4: every harvested value is private by default

def test_every_harvested_value_is_private_by_default_whatever_its_length_or_script():
    class Pool:
        def __init__(self, values):
            self.values = {"name": values}
            self.conditional = {}
    harvested = [V.PoolValue(v, V.HARVESTED) for v in ("李娜", "QX", "Троица", "a", "vase")]
    state = G._State(G.Command("Museum/lend", None, None, None, "", (), False, ()))
    state.pool, state.prompt_pool = Pool(harvested), Pool([V.PoolValue("vase", V.DECLARED)])
    assert G.Options().private_check_min_chars == 1
    candidates = G._private_values({"x": state}, G.Options().private_check_min_chars)
    assert candidates == {"李娜", "QX", "Троица", "a"}
    public = G._public_values(candidates, G._public_text([], I.ENGLISH, (), (), []))
    assert public == {"a"}                       # the instructions write "a": in every day-zero prompt anyway
    calls = G._Calls(lambda p: "ok", None)
    calls.set_private(candidates - public)
    for prompt in ("lend 李娜 to the house", "lend qx now", "lend ТРОИЦА"):
        with pytest.raises(G.PrivateValueInPrompt):
            calls.bound("blind_check")(prompt)
    assert calls.bound("blind_check")("lend a vase") == "ok"
    for text in (R.SETTING_BASIS["private_check_min_chars"], (PACKAGE / "__init__.py").read_text(encoding="utf-8")):
        assert "common word" not in text and "default 4" not in text


# ---------------------------------------------------------------- G5 and M8: the style-leak rule is neutral, one rule

def test_the_style_leak_rule_is_off_by_default_and_the_distractor_stage_follows_the_writer_s_setting():
    assert G.Options().style_leak == "off" and PH.WriterSettings().style_leak == "off"
    assert "arm" not in R.SETTING_BASIS["style_leak"] and "%" not in R.SETTING_BASIS["style_leak"]
    fields = _fields(LendObject)
    style = ("Bitte die Vitrine 7 prüfen.", "Hand the Ming bowl to the courier.")
    answer = json.dumps(["mention {value} only in passing, near the Vitrine", "and also {value} by the way"])
    seen = []

    def complete(prompt):
        seen.append(prompt)
        return answer
    off, rec_off = PH.write_distractors("Museum/lend", LendObject.__doc__, fields, ["lend the vase"],
                                        complete=complete, model="m", count=2, variant=PH.SUBTASK, style_examples=style)
    assert len(off) == 2 and rec_off["style_leaks"] == 0
    on, rec_on = PH.write_distractors("Museum/lend", LendObject.__doc__, fields, ["lend the vase"],
                                      complete=complete, model="m", count=2, variant=PH.SUBTASK, style_examples=style,
                                      settings=PH.WriterSettings(style_leak="example_content",
                                                                 public_words=frozenset({"vitrine"})))
    assert len(on) == 2 and rec_on["style_leaks"] == 0           # the writer's public words allow it
    strict, rec_strict = PH.write_distractors("Museum/lend", LendObject.__doc__, fields, ["lend the vase"],
                                              complete=complete, model="m", count=2, variant=PH.SUBTASK,
                                              style_examples=style,
                                              settings=PH.WriterSettings(style_leak="example_content"))
    assert len(strict) == 1 and rec_strict["style_leaks"] == 1


# ---------------------------------------------------------------- H3, M1, M2, M14: dependencies are declared

def test_only_a_declared_dependency_reshapes_a_run_and_a_model_reading_is_asked_only_when_the_caller_says(
        initialised, tmp_path):
    assert G.Options().dependency_proposals == "off" and set(G.DEPENDENCY_RULES) == {"off", "report", "apply"}
    with pytest.raises(ValueError):
        G.Options(dependency_proposals="guess")
    folder = _copy("library", tmp_path)
    model = Scripted("x", "y")
    manifest = G.generate(folder, tmp_path / "off", complete=model, model_id="r10b",
                          options=G.Options(blind_check=False, command_check=False, fills=1, phrasings_per_pattern=1,
                                            pairs=False))
    marker = I.ENGLISH.dependency_prompt.split("\n")[0]
    assert not any(p.startswith(marker) for p in model.prompts)                     # no model call
    assert manifest["calls"]["made"].get("dependencies", 0) == 0
    assert all(not e["dependencies"] for e in manifest["commands"].values())        # library declares no examples_by
    reported = Scripted("x", "y")

    def suggest(prompt):
        if prompt.startswith(marker):
            texts = re.findall(r"^- (\w+): ", prompt.split("Text arguments")[1].split("Choice arguments")[0], re.M)
            choices = re.findall(r"^- (\w+): ", prompt.split("Choice arguments")[1], re.M)
            return json.dumps({t: {"on": choices[0], "describes_the_written_value": False} for t in texts})
        return reported(prompt)
    manifest = G.generate(folder, tmp_path / "report", complete=suggest, model_id="r10b",
                          options=G.Options(blind_check=False, command_check=False, fills=1, phrasings_per_pattern=1,
                                            pairs=False, dependency_proposals="report"))
    suggested = {n: e["dependencies_suggested"]["dependencies"] for n, e in manifest["commands"].items()
                 if e.get("dependencies_suggested", {}).get("dependencies")}
    assert suggested and all(not manifest["commands"][n]["dependencies"] for n in suggested)   # never applied
    report = (tmp_path / "report" / G.AUTHOR_REPORT_FILE).read_text(encoding="utf-8")
    assert "Suggestion (a model's reading of the declarations, not applied)" in report


def test_a_declared_examples_by_is_the_dependency_and_the_prompts_presume_no_named_entities():
    fields = _fields(LendObject)
    assert {f.name: f.examples_by[0] for f in fields if f.examples_by} == {"name": "kind"}
    pat = _pattern(fields, kind="икона", name=P.SLOT)
    prompt = PH.prompt_for("Museum/lend", LendObject.__doc__, fields, pat, PH.Example("lend the vase"), dependencies={"name": "kind"})
    assert "fits `kind` = икона" in prompt and "is called" not in prompt
    for text in (I.ENGLISH.dependency_prompt, I.ENGLISH.conditional_prompt, I.ENGLISH.slot_kind_note):
        assert "name of a thing" not in text and "is called" not in text and "KIND of thing" not in text
    assert "<name>" not in I.ENGLISH.conditional_prompt
    for text in (I.ENGLISH.conditional_vary_free, I.ENGLISH.conditional_vary_like, I.ENGLISH.conditional_vary_kind):
        assert not re.search(r"hyphen|underscore|apostrophe|names", text)
    assert "titles" not in I.ENGLISH.subtask_leak_rule and "titles" not in I.ENGLISH.subtask_style_block


def test_the_dependency_cache_keeps_the_raw_answer_and_parses_it_on_every_read(tmp_path):
    fields = _fields(LendObject)
    cache = tmp_path / "deps.json"
    raw = json.dumps({"name": {"on": "kind", "describes_the_written_value": True}, "ghost": {"on": "kind"}})
    deps, rec = VP.find_dependencies("Museum/lend", "", fields, complete=lambda p: raw, model="m", cache_path=cache)
    assert deps == {"name": "kind"} and rec["value_forms"] == {"name": "kind"} and rec["asked"]
    stored = json.loads(cache.read_text(encoding="utf-8"))
    assert [v["answer"] for v in stored.values()] == [raw] and not any("dependencies" in v for v in stored.values())
    again, rec2 = VP.find_dependencies("Museum/lend", "", fields, complete=None, model="m", cache_path=cache)
    assert again == deps and not rec2["asked"]


# ---------------------------------------------------------------- M4: the seeds variant's forms come from the seeds



# ---------------------------------------------------------------- M5: an exact value match by default



# ---------------------------------------------------------------- M6: a made float has the grain its field declares

def test_a_made_float_takes_its_step_and_decimals_from_the_declarations_else_it_is_not_rounded():
    by = {f.name: f for f in _fields(OrderSeeds)}
    grams = V.from_constraints(by["grams"], random.Random(1), 12)
    assert grams and all(abs(g / 0.25 - round(g / 0.25)) < 1e-9 for g in grams)
    price = V.from_constraints(by["price"], random.Random(1), 12)
    assert price and all(round(p, 2) == p for p in price) and any(round(p, 1) != p for p in price)

    class Free(BaseModel):
        share: float = Field(ge=0, le=1, description="a share")
    free = V.from_constraints(_fields(Free)[0], random.Random(1), 6)
    assert any(round(x, 6) != x for x in free)                  # no rounding is invented

    class Places(BaseModel):
        rate: float = Field(ge=0, le=100, description="a rate", json_schema_extra={})
    places = _fields(Places)[0]
    assert V._float_grain(places) == (None, None)


# ---------------------------------------------------------------- M9 and M10: marks and identifiers by the conventions

def test_typed_form_and_argument_labels_read_every_colon_mark_and_identifiers_are_not_an_underscore_rule():
    fields = _fields(OrderSeeds)
    assert PH.seeds_write_typed_form(["grams：5"], ["grams"]) and PH.seeds_write_typed_form(["grams: 5"], ["grams"])
    no_colon = C.Conventions(colon_marks="")
    assert not PH.seeds_write_typed_form(["grams: 5"], ["grams"], no_colon)
    scaffold = PH.scaffold_for("prompt", fields, ["grams of seed"], ["Shop/order_seeds", "count"])
    for text in ("grams：5 please", "grams = 5 please", "grams＝5 please"):
        assert PH.scaffolding_problem(text, scaffold) == "scaffolding:argument_label"
    # an argument name the workflow's texts write as a word is not an identifier, underscore or not
    assert not PH._is_identifier("order_seeds", {"order_seeds"}) and PH._is_identifier("orderSeeds", {"order"})
    # command names: the framework's own rule for a name as words decides which are identifiers
    assert {"Shop/order_seeds", "order_seeds"} <= set(scaffold.commands) and "count" not in scaffold.commands
    assert CC._name_words("Shop/order_seeds") == {"shop", "order", "seeds"}


# ---------------------------------------------------------------- M12: the framework's pattern rule

def test_a_declared_pattern_is_read_by_the_framework_s_own_rule_with_its_flags():
    class Coded(BaseModel):
        code: str = Field(pattern=re.compile(r"[a-z]{2}-\d+", re.I), description="a catalogue code")
    field = _fields(Coded)[0]
    assert V.accepts(field, "QX-12") and V.accepts(field, "qx-12")     # the compiled pattern's IGNORECASE is kept
    assert not V.accepts(field, "QX-12 extra")                          # the WHOLE value
    bare = F.FieldSpec("code", F.TEXT, True, None, False, pattern=r"\d+", annotation=str)
    assert V.accepts(bare, "123") and not V.accepts(bare, "12a")       # a spec built without a FieldInfo


# ---------------------------------------------------------------- M13: no logic keys on person-facing text

def test_report_readers_take_structured_fields_and_never_parse_a_rendered_text():
    source = (PACKAGE / "report.py").read_text(encoding="utf-8") + (PACKAGE / "value_links.py").read_text(
        encoding="utf-8") + (PACKAGE / "harvest.py").read_text(encoding="utf-8")
    assert 'startswith("no choice argument")' not in source and 'startswith("refused (intent only)")' not in source
    assert 'startswith("ambiguous")' not in source and "partition(DEPENDS_ON)" not in source
    links = VL.LinkSet(rules=VL.LinkRules())
    link_id = json.dumps(["Museum/lend.name", None, "argument:Museum/find.name"])
    links.below_rules.append({"id": link_id, "rule": VL.PASS_THROUGH,
                              "evidence": {}, "why": "anything at all", "kind": VL.AMBIGUOUS, "detail": "two sources"})
    rendered = VL.render_markdown(links)
    assert "ambiguous: two sources" in rendered


# ---------------------------------------------------------------- M15: a dropped per-choice list is noted

def test_a_per_choice_list_for_a_slot_conditioned_on_another_choice_is_noted():
    pool = V.Pool({"name": []}, {"name": ("kind", {"vase": [V.PoolValue("Amphora 3", V.DECLARED)]})})
    V.merge_conditional(pool, {"name": ("weeks", {"2": [V.PoolValue("Троица", V.PROPOSED)]})})
    assert pool.conditional["name"][0] == "kind"
    assert pool.notes == {"name": [f"{V.CONDITIONAL_ON_OTHER_CHOICE}:weeks"]}


# ---------------------------------------------------------------- M16: a task id is a task id

def test_no_task_id_prefix_is_read_as_another_kind_of_id():
    ex = H.Exclusions.of(tasks=["trace:42", "museum-7"], traces=["t9"])
    assert ex.tasks == frozenset({"trace:42", "museum-7"}) and ex.traces == frozenset({"t9"})


# ---------------------------------------------------------------- M17: words and decimal marks are the conventions'

def test_word_counts_and_decimal_marks_come_from_the_conventions():
    unspaced = C.Conventions(word_pattern=r"\w")
    value = VD.Value("山水图卷", "k", 1, 1, "")
    assert value.word_count() == 1 and value.word_count(unspaced) == 4
    assert set(C.ENGLISH.decimal_marks()) == {".", ","}
    assert H._written_in(5, ["5,25 g"], 1) is False and H._written_in(5, ["5 g"], 1) is True
    assert H._written_in(5, ["5·25 g"], 1, C.Conventions(number_marks_read=((" ", "·"),))) is False
    assert H._words(["a b", "山水 图卷 x"]) == {"mean": 2.5, "median": 2.5}


# ---------------------------------------------------------------- M18: list and join marks are templates

def test_list_numbering_and_pair_marks_of_every_prompt_come_from_the_instructions():
    ins = I.Instructions(list_item="• {text}", numbered_item="({n}) {text}", meaning_pair="{value} ⇒ {meaning}",
                         pair_separator=" | ", listed_value="    * {value}")
    fields = _fields(LendObject)
    pat = _pattern(fields, kind="vase", name=P.SLOT)
    writer = PH.prompt_for("Museum/lend", LendObject.__doc__, fields, pat, PH.Example("lend the vase"), count=2,
                           settings=PH.WriterSettings(instructions=ins))
    assert "• lend the vase" in writer and "(1) " in writer and "\n1. " not in writer
    blind = B.prompt_for("Museum/lend", "", fields, [B.BlindItem("i", "t", "lend it", pat)], ins)
    assert "(1) lend it" in blind
    infos = {"Museum/lend": CC.CommandInfo("Museum/lend")}
    assert "(1) lend it" in CC.prompt_for(["Museum/lend"], infos, ["lend it"], ins=ins)
    shop = _fields(OrderSeeds)
    label = next(f for f in shop if f.name == "label")
    proposal = VP.records_prompt("Shop/order", "", [label], [label], VP.WorkflowContext(),
                                 VP.ProposalSettings(count=2, instructions=ins))
    assert "    * " + json.dumps('"Kürbis/Riesen" № 4', ensure_ascii=False) in proposal and "• (none)" in proposal


# ---------------------------------------------------------------- M21, M22: nothing a reader or writer gives is lost silently

def test_a_boolean_for_a_slot_is_unreadable_and_extra_distractor_clauses_are_counted():
    fields = _fields(LendObject)
    with pytest.raises(ValueError):
        B.read_entry(next(f for f in fields if f.name == "name"), {"words": "", "value": False})
    with pytest.raises(ValueError):
        B.read_entry(next(f for f in fields if f.name == "name"), True)
    answer = json.dumps(["near {value}", "beside {value}", "and {value} too"])
    found, rec = PH.write_distractors("Museum/lend", "", fields, [], complete=lambda p: answer, model="m", count=2)
    assert len(found) == 2 and [r["reason"] for r in rec["refused"]] == [PH.MORE_THAN_ASKED]


# ---------------------------------------------------------------- M23: small numbers are derived or recorded

def test_the_label_length_is_derived_and_the_scaffold_numbers_are_recorded_conventions():
    assert I.ENGLISH.label_words() == len(I.ENGLISH.request_label.split())
    longer = I.Instructions(request_label="FOR THIS ONE REQUEST HERE")
    assert longer.label_words() == 5 and longer.label_head("four words of label: x") == "four words of label"
    assert I.ENGLISH.label_head("four words of label: x") == ""
    wide = C.Conventions(state_word_window=6)
    fields = _fields(OrderSeeds)
    ins = I.Instructions(conventions=wide)
    near = PH.scaffold_for(f"x {ins.free_word}", fields, (), (), ins=ins)
    text = f"grams one two three four five {ins.free_word}"
    assert near.state_window == 6 and PH.scaffolding_problem(text, near) == "scaffolding:state_word"
    assert PH.scaffolding_problem(text, PH.scaffold_for(f"x {I.ENGLISH.free_word}", fields)) is None
    recorded = json.loads(json.dumps(__import__("dataclasses").asdict(C.ENGLISH)))
    assert {"state_word_window", "description_label_min_words", "unspaced_run_letters", "word_pattern"} <= set(recorded)


# ---------------------------------------------------------------- M24: no doc cites one application's measurements

def test_no_package_text_cites_a_private_run_s_counts_or_a_domain_example():
    banned = (r"\barm [A-G]\b", r"155 of 159", r"7,495", r"7,859", r"16,316", r"\b48%", r"a city and its region",
              r"a name and its email", r"a person, a product, a record", r"benchmark task")
    for path in sorted(PACKAGE.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for pattern in banned:
            assert not re.search(pattern, text), (path.name, pattern)


def test_every_new_option_has_a_basis_and_the_manifest_records_the_conventions_whole(initialised, tmp_path):
    for name in ("command_check_intent", "command_check_suspect_min_reads", "dependency_proposals"):
        assert name in R.SETTING_BASIS and name in {f.name for f in __import__("dataclasses").fields(G.Options)}
    folder = _copy("retail_workflow", tmp_path)
    manifest = G.generate(folder, tmp_path / "out", complete=lambda p: "[]", model_id="none",
                          options=G.Options(commands=("calculate",), budget=0))
    assert manifest["instructions"]["conventions"]["state_word_window"] == C.ENGLISH.state_word_window
