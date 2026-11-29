"""Round 7 generator fixes (bd fix-0iuo.23).

a. The blind reader is asked ONE answer shape for every argument (``{"words", "value"}``), the parser tolerates only a
   bare value or null in its place, and a reading that cannot be parsed is ``unanswered``: never a misreading, never a
   reason to regenerate, never blamed on the declarations.
b. A pattern the writer stage left empty is regenerated (told the writer checks' refusals), and the top-up plans a
   command with no reading at all from the no-loss prior instead of skipping it.
c. The style-leak rule refuses only one splitter example's content (a word exactly one example writes and no public
   text writes); the earlier rule is ``style_leak="prompt"``.
d. A private-value refusal degrades per request in the blind check and the command check; the stage goes on.
e. A slot whose only values are recorded ones gets proposals for its public twins.
f. A joint proposal record that leaves an optional field at its default keeps its other values.
g. ONE tolerance for the top-up and the report; each residual's reason is derived from the losses of the patterns that
   move the argument.

Fixtures: invented Inputs of a retail order desk and a library loan desk (a 40-member Literal, non-ASCII values, an int
with a default, an Optional date, quotes, commas and slashes), and the framework's own retail and library examples
(copied at test time). No framework component is replaced; models are scripted ``complete(prompt) -> text`` callables.

    bash tests/run_shared_utterances_tests.sh
"""
from __future__ import annotations

import datetime
import json
import re
import shutil
from pathlib import Path
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.observability import tracing          # moved by the framework (fix-bl97, e1d1657)
from fastworkflow.observability import store as obs
from fastworkflow.train.shared_utterances import blind_check as B
from fastworkflow.train.shared_utterances import command_check as CC
from fastworkflow.train.shared_utterances import dataset as D
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import instructions as I
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import phrasings as PH
from fastworkflow.train.shared_utterances import report as R
from fastworkflow.train.shared_utterances import value_proposals as VP

BRANCHES = tuple(f"Zweigstelle {i:02d}" for i in range(40))


class ReturnOrder(BaseModel):
    """A retail order desk: return some lines of an order."""
    order_id: str = Field(description="the order's number, such as the one on the receipt", examples=["#W-2041/7"])
    reason: Literal["damaged", "wrong size", "no longer needed"] = Field(description="why it goes back")
    refund_to_card: bool = Field(default=True, description="refund to the card that paid")
    quantity: Optional[int] = Field(default=None, description="how many units")


class LoanBook(BaseModel):
    """A library loan desk: lend a book to a member."""
    title: str = Field(description="the book's title", examples=["Über Bäume, Band 2"])
    member_card: str = Field(description="the member's card number", examples=["LC-00917"])
    branch: Literal[BRANCHES] = Field(default="Zweigstelle 00", description="the branch lending it")   # type: ignore[valid-type]
    copies: int = Field(default=0, description="how many copies; 0 when not said")
    due: Optional[datetime.date] = Field(default=None, description="the day it is due back")


@pytest.fixture(scope="module")
def initialised():
    fastworkflow.init(env_vars={})


def _examples_root() -> Path:
    return Path(fastworkflow.__file__).resolve().parent / "examples"


def _copy(name: str, tmp_path: Path) -> Path:
    dst = tmp_path / name
    shutil.copytree(_examples_root() / name, dst, ignore=shutil.ignore_patterns("___*", "__pycache__"))
    return dst


# ---------------------------------------------------------------- a. one answer shape; unanswered is not misread

@pytest.mark.parametrize("model", [ReturnOrder, LoanBook])
def test_every_argument_is_asked_the_same_object_shape_by_both_readers(model):
    fields = F.read_fields(model)
    item = B.BlindItem("1", "t", "t", P.enumerate_patterns(fields)[0])
    for confirm in (False, True):
        prompt = B.prompt_for("c", model.__doc__, fields, [item], confirm=confirm)
        questions = [line for line in prompt.splitlines() if line.startswith("- `")]
        assert len(questions) == len(fields)
        assert all('"words"' in q and '"value"' in q for q in questions)
        assert '"answer"' not in prompt
    assert not hasattr(I.ENGLISH, "blind_choice_shape_confirm") and not hasattr(I.ENGLISH, "blind_flag_shape_confirm")


def test_a_choice_and_a_flag_in_the_object_shape_are_read_and_agree():
    fields = F.read_fields(ReturnOrder)
    pattern = P.Pattern.from_key("order_id:slot|reason='wrong size'|refund_to_card=False|quantity:absent")
    item = B.BlindItem("1", "send {order_id} back, wrong size, cash please", "send #W-2041/7 back, wrong size, cash please",
                       pattern)
    answer = {"1": {"order_id": {"words": "#W-2041/7", "value": "#W-2041/7"},
                    "reason": {"words": "wrong size", "value": "wrong size"},
                    "refund_to_card": {"words": "cash please", "value": False},
                    "quantity": {"words": "", "value": None}}}
    got, stats = B.check("return_order", ReturnOrder.__doc__, fields, [item], complete=lambda p: json.dumps(answer),
                         model="m")
    assert got["1"]["ok"] and stats["parse_failures"] == 0 and stats["unanswered"] == 0


def test_a_reading_that_cannot_be_parsed_is_unanswered_never_misread():
    fields = F.read_fields(LoanBook)
    pattern = P.Pattern.from_key("title:slot|member_card:slot|branch:absent|copies:absent|due:absent")
    item = B.BlindItem("1", "lend {title} to {member_card}", "lend Über Bäume, Band 2 to LC-1", pattern)
    got, stats = B.check("loan", LoanBook.__doc__, fields, [item], complete=lambda p: '{"1": {"title": ["x"]}}', model="m",
                         max_attempts=2)
    assert got["1"] == {"ok": False, "answers": None, "unanswered": True, "mismatches": []}
    assert stats["unanswered"] == 1 and stats["parse_failures"] == 2 and stats["calls"] == 2


# ---------------------------------------------------------------- d. private refusals degrade per request

class _Refused(RuntimeError):
    pass


def test_a_refused_blind_batch_is_read_one_request_at_a_time_and_only_the_private_one_stays_unread(tmp_path):
    fields = F.read_fields(ReturnOrder)
    pattern = P.Pattern.from_key("order_id:slot|reason='damaged'|refund_to_card:absent|quantity:absent")
    texts = ["return #A-1, damaged", "return #SECRET9, damaged", "return #B/2 \"box\", damaged"]
    items = [B.BlindItem(str(i), "return {order_id}, damaged", t, pattern)
             for i, t in enumerate(texts)]
    asked = []

    def complete(prompt):
        if "#SECRET9" in prompt:
            raise _Refused()
        asked.append(prompt)
        n = len(re.findall(r"^\d+\. ", prompt.split("Requests:")[1], re.M))
        return json.dumps({str(k + 1): {"order_id": {"words": "x", "value": None}, "reason": "damaged",
                                        "refund_to_card": None, "quantity": None} for k in range(n)})
    cache = PH.JsonCache(tmp_path / "b.json")
    got, stats = B.check("return_order", "", fields, items, complete=complete, model="m", batch_size=3, cache=cache,
                         refusals=(_Refused,))
    assert got["1"]["refused"] and not got["1"]["ok"] and got["1"]["mismatches"] == []
    assert not got["0"].get("refused") and not got["2"].get("refused") and "unanswered" not in got["0"]
    assert stats["refused_batches"] == 1 and stats["refused_items"] == 1 and stats["calls"] == 2
    assert len(cache.data) == 2                       # every finished reading is cached
    with pytest.raises(ValueError):                    # an exception that is not a refusal propagates
        B.check("return_order", "", fields, items, complete=lambda p: (_ for _ in ()).throw(ValueError()), model="m2",
                refusals=(_Refused,))


def _infos():
    return {"Shop/return_order": CC.CommandInfo("Shop/return_order", "Return lines of an order."),
            "Shop/track_order": CC.CommandInfo("Shop/track_order", "Say where an order is."),
            "Library/lend_book": CC.CommandInfo("Library/lend_book", "Lend a book to a member.")}


def test_a_refused_command_batch_degrades_per_request_finished_batches_are_kept_and_the_stage_goes_on(tmp_path):
    infos = _infos()
    names = sorted(infos)
    items = [CC.CommandItem(f"p{i}", names[i % 3], ("lend Ωmega 7 to card LC-9" if i == 4 else f"request {i}, \"q\"/x"))
             for i in range(9)]

    def complete(prompt):
        if "Ωmega" in prompt:
            raise _Refused()
        n = len(re.findall(r"^\d+\. ", prompt.split("Requests:")[1], re.M))
        return json.dumps({str(k + 1): [] for k in range(n)})
    cache = G._Cache(tmp_path / "cc.json")
    verdicts, stats = CC.check(items, infos, complete=complete, model="m", cache=cache, batch_size=3, workers=3,
                               refusals=(_Refused,))
    assert verdicts["p4"]["verdict"] == CC.REFUSED
    assert sum(v["verdict"] == CC.NONE for v in verdicts.values()) == 8
    assert stats["refused_batches"] == 1 and stats["refused_items"] == 1
    assert len(cache.data) == 8
    acts = CC.actions(verdicts, items)
    assert acts["intent"][D.phrasing_key(names[4 % 3], "p4")] == D.FLAG
    # the budget (any other exception) is raised, but only after every finished batch was read and cached
    calls = []

    def budget(prompt):
        calls.append(prompt)
        if len(calls) == 2:
            raise G.BudgetExhausted("command_check")
        n = len(re.findall(r"^\d+\. ", prompt.split("Requests:")[1], re.M))
        return json.dumps({str(k + 1): [] for k in range(n)})
    cache2 = G._Cache(tmp_path / "cc2.json")
    with pytest.raises(G.BudgetExhausted):
        CC.check(items, infos, complete=budget, model="m2", cache=cache2, batch_size=3, refusals=(_Refused,))
    assert len(cache2.data) == 6


# ---------------------------------------------------------------- c. style leaks: one example's content only

STYLE = ("Return order #Q-11 because it is damaged.", "Please return the order of Ana Ruiz.",
         "Lend Über Bäume to card LC-7.", "Please lend the atlas to Mo.")


def test_a_word_is_a_leak_only_when_exactly_one_example_writes_it_and_no_public_text_does():
    only = PH.style_only_words(STYLE, ["bare prompt"], single_example=True, allowed_words=frozenset({"order", "card"}))
    assert "please" not in only and "return" not in only and "lend" not in only and "the" not in only   # shared register
    assert "order" not in only and "card" not in only                                               # public vocabulary
    assert {"ana", "ruiz", "atlas", "über", "bäume", "damaged"} <= only
    old = PH.style_only_words(STYLE, ["bare prompt"])
    assert {"please", "return", "order"} <= old                                                     # the earlier rule


def test_the_style_leak_rule_is_an_option_the_prompt_and_the_check_agree_on(tmp_path):
    fields = F.read_fields(ReturnOrder)
    pat = P.Pattern.from_key("order_id:slot|reason='damaged'|refund_to_card:absent|quantity:absent")
    answers = ["Please return order {order_id}, it is damaged.", "Return {order_id} of Ana Ruiz, damaged."]
    kept = {}
    for rule in PH.STYLE_LEAK_RULES:
        settings = PH.WriterSettings(style_leak=rule, public_words=frozenset({"order"}))
        prompt = PH.prompt_for("return_order", ReturnOrder.__doc__, fields, pat, None, variant=PH.SUBTASK,
                               style_examples=STYLE, settings=settings)
        assert ("only one sub-task example writes" in prompt) is (rule == "example_content")
        assert ("Use no word of the sub-task examples" in prompt) is (rule == "prompt")
        phs, rec = PH.phrase("return_order", ReturnOrder.__doc__, fields, pat, [],
                             complete=lambda p: json.dumps(answers), model=f"m-{rule}", count=2, variant=PH.SUBTASK,
                             style_examples=STYLE, settings=settings)
        kept[rule] = [p.text for p in phs]
    assert kept["off"] == answers and kept["example_content"] == answers[:1] and kept["prompt"] == []
    with pytest.raises(ValueError):
        G.Options(style_leak="words")
    with pytest.raises(ValueError):
        PH.WriterSettings(style_leak="words")


# ---------------------------------------------------------------- f. a default inside a joint record is "not given"

def test_a_joint_record_leaving_an_optional_field_at_its_default_keeps_its_other_values():
    fields = F.read_fields(LoanBook)
    asked = [f for f in fields if f.name in ("title", "copies")]
    answer = [{"title": "Cien años, \"tomo\" 1/2", "copies": 0}, {"title": "Atlas", "copies": 3},
              {"title": "Über Bäume, Band 2", "copies": 0}, {"title": "", "copies": 0}]
    got, rec = VP.suggest_records("lend_book", LoanBook.__doc__, asked, fields, complete=lambda p: json.dumps(answer),
                                  model="m", settings=VP.ProposalSettings(count=4))
    assert got == [{"title": "Cien años, \"tomo\" 1/2"}, {"title": "Atlas", "copies": 3}]
    assert rec["refused"]["values_left_at_default"] == 1          # counted on KEPT records only
    assert rec["refused"]["repeats_declared_example"] == 1        # only a declared example is left: nothing new
    assert rec["refused"]["refused_by_field"] == 1 and rec["refused"]["is_the_default"] == 0
    every_default = [{"title": "Atlas", "copies": 0}]
    got, rec = VP.suggest_records("lend_book", LoanBook.__doc__, [f for f in fields if f.name == "copies"], fields,
                                  complete=lambda p: json.dumps([{"copies": 0}, {"copies": 2}]), model="m",
                                  settings=VP.ProposalSettings(count=2))
    assert got == [{"copies": 2}] and rec["refused"]["is_the_default"] == 1 and every_default


# ---------------------------------------------------------------- b, g. yields with no reading; derived residuals



def test_row_losses_have_one_category_each_and_unanswered_is_not_misread():
    def row(marks, pid="p"):
        return {"command": "c", "phrasing_id": pid, "text": pid + str(marks), "kind": "plain",
                "extraction_unusable": marks}
    usable_row = row([], "u")
    cases = {R.LOSS_USABLE: usable_row,
             R.LOSS_MISREAD: row([f"{R.BLIND}: {R.MISREAD} reason"]),
             R.LOSS_UNANSWERED: row([f"{R.BLIND}: {R.UNANSWERED}"]),
             R.LOSS_REFUSED: row([f"{R.BLIND}: {R.REFUSED_READ}"]),
             R.LOSS_NO_TWIN: row([f"{R.BLIND}: {R.NOT_READ_NO_TWIN}"]),
             R.LOSS_NOT_READ: row([f"{R.BLIND}: {R.not_read(R.BUDGET)}"]),
             R.LOSS_LABEL: row(["no Input: the framework never extracts parameters for this command"]),
             R.LOSS_COMMAND_CHECK: row([], "dropped"),
             R.LOSS_FILTERED: row([], "other")}
    actions = {D.phrasing_key("c", "dropped"): D.DROP}
    usable = {D.row_id(usable_row)}
    assert {G._row_loss(r, usable, actions) for r in cases.values()} == set(cases)
    assert all(G._row_loss(r, usable, actions) == k for k, r in cases.items())
    funnel = G._funnel(list(cases.values()), usable, actions)
    assert funnel["rows"] == len(cases) and set(funnel["by_reason"]) == set(cases)


# ---------------------------------------------------------------- runs on the framework's own examples

class Scripted:
    """Proposals: one record per asked count; writer: as *writer* says; blind reader: *reader*; command reader: none."""

    def __init__(self, writer, reader=lambda p: "garbage"):
        self.writer, self.reader, self.prompts = writer, reader, []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        count = re.search(r"Answer with one JSON array of (\d+)", prompt)
        n = int(count.group(1)) if count else 6
        if prompt.startswith("You are preparing test data"):
            keys = re.search(r"each with exactly the keys (.+), and nothing else", prompt)
            if keys:
                names = json.loads("[" + keys.group(1) + "]")
                return json.dumps([{k: f"#Rec{k[:2]}{i}" for k in names} for i in range(n)])   # kept as written
            return json.dumps([f"Val{i}" for i in range(n)])
        if prompt.startswith("You are writing test requests"):
            slots = list(dict.fromkeys(re.findall(r"write a slot `\{(\w+)\}`", prompt)))
            return json.dumps(self.writer(prompt, slots, n))
        if prompt.startswith("You are checking what requests say") or prompt.startswith("Command `"):
            return self.reader(prompt)
        if "JSON object" in prompt[-300:]:
            return "{}"
        return "[]"


def _plain_writer(prompt, slots, n):
    return [("please handle case " + str(i) + " " + " ".join("{" + s + "}" for s in slots)).strip() for i in range(n)]


def test_a_pattern_the_writer_stage_left_empty_is_regenerated_told_the_checks_refusals(initialised, tmp_path):
    folder = _copy("retail_workflow", tmp_path)

    def writer(prompt, slots, n):
        if slots and "were rejected" not in prompt:
            return [f"please handle case {i} without its value" for i in range(n)]       # missing_slot: all refused
        return _plain_writer(prompt, slots, n)
    model = Scripted(writer)
    manifest = G.generate(folder, tmp_path / "out", complete=model, model_id="s",
                          options=G.Options(commands=("cancel_pending_order",), blind_check=False, command_check=False,
                                            pairs=False))
    entry = manifest["commands"]["cancel_pending_order"]
    slot_patterns = [p for p in entry["skips"] if p["reason"] == R.NO_PHRASING_KEPT and p["stage"] == "phrasings"]
    # round 11: the coverage loop writes each pattern below its minimum again (coverage_attempts, default 1)
    assert slot_patterns and len(entry["regenerated"]) == len(slot_patterns)
    assert manifest["calls"]["made"]["regenerate"] == len(slot_patterns)
    regen = [p for p in model.prompts if "were rejected" in p]
    assert regen and all(I.ENGLISH.rejected_check_reason.format(check=I.ENGLISH.check_missing_slot) in p for p in regen)
    # r11g: each regeneration asks for the pattern's shortfall of its planned rows (generate.writer_count), no more
    counts = sorted(int(re.search(r"Answer with one JSON array of (\d+) items", p).group(1)) for p in regen)
    assert counts == sorted(e["asked"] for e in entry["regenerated"].values())
    assert all(e["asked"] == G.writer_count(e["rows_missing"], entry["shapes"][k]["asked"] - e["asked"])
               for k, e in entry["regenerated"].items())
    rows = [json.loads(line) for line in (tmp_path / "out" / G.ROWS_FILE).read_text().splitlines()]
    assert any(":sg" in r["phrasing_id"] and "{" not in r["text"] for r in rows)


RECORDED = ["#ZQ9001", "#ZQ9002", "#ZQ9003", "#ZQ9004"]


def _seed_store(path: Path, command: str, params: list[dict]) -> None:
    sink = obs.SQLiteTraceSink(str(path))
    for i, p in enumerate(params):
        stamp = datetime.datetime(2026, 11, 1, tzinfo=datetime.timezone.utc) + datetime.timedelta(days=i)
        ns = int(stamp.timestamp() * 1e9)
        sink.emit_span(tracing.Span(span_id=f"s{i:04d}", trace_id=f"k{i}", name=tracing.SPAN_COMMAND,
                                    kind=tracing.KIND_TOOL, command_name=command, start_ns=ns, end_ns=ns + 1,
                                    status=tracing.STATUS_OK, task_id=f"t{i}",
                                    attributes={"raw_command": command, "parameters": p, "success": True,
                                                "response_text": "done"}))
        sink.emit_turn_record(fastworkflow.TurnResult(
            turn_output=fastworkflow.TurnOutput(turn_key=f"k{i}", status=fastworkflow.TurnStatus.COMPLETED, answer="ok",
                                                command_outputs=[fastworkflow.CommandOutput(
                                                    command_name=command, command_parameters=p,
                                                    command_response=fastworkflow.CommandResponse(response="r",
                                                                                                 success=True))]),
            channel_id="c", conversation_id=1, user_message=f"request {i}", started_at=stamp.isoformat(),
            task_id=f"t{i}"))
    assert sink.flush()
    sink.close()


def test_with_recordings_a_recorded_only_slot_gets_public_twins_and_refusals_degrade_per_request(initialised, tmp_path):
    folder = _copy("retail_workflow", tmp_path)
    store = tmp_path / "observability.sqlite3"
    _seed_store(store, "cancel_pending_order", [{"order_id": v, "reason": "no longer needed"} for v in RECORDED])

    def writer(prompt, slots, n):
        lines = _plain_writer(prompt, slots, n)
        if slots:
            lines[0] = lines[0] + ", as for #ZQ9003"          # a writer's text that holds a recorded value
        return lines
    model = Scripted(writer)
    out = tmp_path / "out"
    manifest = G.generate(folder, out, complete=model, model_id="s", recordings=store,
                          options=G.Options(commands=("cancel_pending_order",), pairs=False, fills=6,
                                            blind_batch_size=4, command_batch_size=4))
    entry = manifest["commands"]["cancel_pending_order"]
    # e: the slot the recordings fill still got proposals, for its public twins only
    assert entry["proposals"]["public_only_arguments"] == ["order_id"]
    assert entry["pool"]["by_tier"]["order_id"].get("proposed", 0) == 0          # the rows keep the recorded values
    rows = [json.loads(line) for line in (out / G.ROWS_FILE).read_text().splitlines()]
    assert not any(R.NOT_READ_NO_TWIN in u for r in rows for u in r["extraction_unusable"])
    assert not any(v in p for p in model.prompts for v in RECORDED)
    # a: the reader's garbage is unanswered, not misread, and spends no regeneration
    funnel = manifest["views"]["extraction"]["funnel"]["by_reason"]
    assert funnel.get(R.LOSS_UNANSWERED) and not funnel.get(R.LOSS_MISREAD) and not funnel.get(R.LOSS_NO_TWIN)
    assert "regenerate" not in manifest["calls"]["made"]
    report = (out / G.AUTHOR_REPORT_FILE).read_text(encoding="utf-8")
    assert "Not about the declarations" in report and "were read differently" not in report
    # d: the private-value refusal degraded per request in both checks; the command check ran
    assert entry["blind_check"].get(f"{R.BLIND}: {R.REFUSED_READ}")
    assert manifest["command_check"]["run"] is True
    assert manifest["command_check"]["stats"]["refused_items"] >= 1
    assert manifest["command_check"]["verdicts"].get(CC.REFUSED)
    degraded = manifest["private_check"]["degraded_per_request"]
    assert degraded["blind_check"]["refused_items"] >= 1 and degraded["command_check"]["refused_items"] >= 1
    assert "## Stated rates off target" in report
