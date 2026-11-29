"""Round 11, owner's decisions of 2026-11-25 (bd fix-0iuo.25): the reader batches per COMMAND, and the style
variations are an additional, UNCHECKED step for the intent view only.

1. Batching (owner's option B): the LLM reader reads the requests of a whole command in shared batches, requests of
   several patterns per call. It stays exactly as correct: the same verdict for every request, the same per-request
   cache keys (so a replay is deterministic and a cached reading made under another batching is reused), the same
   per-request privacy degradation, and a budget stop keeps every reading made before it.
2. Style variations: rows that passed every check are written again in the framework's personas' voices, asked in
   batches of one command's requests (several patterns per call). They get no code check, no reader and no command
   check, go to the intent view only (never to the extraction rows or pairs), and the manifest says so. A phrasing the
   command check drops from the intent view is not varied.

Fixtures are invented domains unlike the one the package was first run on (a tide-pool survey, a bicycle repair shop),
and the framework's library and retail examples at run level with scripted models. No framework component is replaced.

    bash tests/run_shared_utterances_tests.sh
"""
from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.train.shared_utterances import blind_check as B
from fastworkflow.train.shared_utterances import dataset as D
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import instructions as I
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances import phrasings as PH
from fastworkflow.train.shared_utterances import report as R
from fastworkflow.train.shared_utterances import variations as VA


class SurveyPool(BaseModel):
    """A tide-pool survey: count one kind of creature in a pool."""
    pool: str = Field(description="the pool's marker, painted on the rock", examples=["K-7 ø", "Nordklippe 3"])
    creature: Literal["anemone", "limpet", "sea star"] = Field(default="limpet", description="what is counted")
    at_low_tide: bool = Field(default=False, description="counted at the lowest tide of the day")
    observer: Optional[str] = Field(default=None, description="who counted")


class RepairBike(BaseModel):
    """A bicycle repair shop: book a repair."""
    frame_no: str = Field(description="the frame number stamped under the bottom bracket")
    job: Literal["tune-up", "brakes", "wheel true"] = Field(description="the repair")
    rush: bool = Field(default=False, description="done the same day")


class Stop(Exception):
    """A scripted stop of the reading (as the generator's budget stops it)."""
    reason = "scripted stop"


class Refused(Exception):
    """A scripted refusal of one prompt (as the generator's private-value check refuses one)."""


def _requests(prompt: str) -> list[str]:
    """The numbered requests of a reader prompt, in order."""
    return re.findall(r"^\d+\. (.*)$", prompt.split("Requests:")[1] if "Requests:" in prompt else prompt, re.M)


def _reader(fields, misread_marker: str = "odd"):
    """A deterministic reader: every argument not stated, except that a request writing *misread_marker* is read with
    a value for every argument (so it disagrees with any pattern that holds one absent). The same request is read the
    same way in any batch."""
    value = {f.name: (True if f.kind == F.FLAG else "x") for f in fields}

    def complete(prompt: str) -> str:
        out = {}
        for i, text in enumerate(_requests(prompt)):
            given = misread_marker in text
            out[str(i + 1)] = {n: {"words": "", "value": (v if given else None)} for n, v in value.items()}
        return json.dumps(out)
    return complete


def _items(fields) -> list[B.BlindItem]:
    """Requests of four patterns of the survey command, several per pattern; some write the misread marker."""
    keys = ["pool:slot|creature:absent|at_low_tide:absent|observer:absent",
            "pool:slot|creature='anemone'|at_low_tide:absent|observer:absent",
            "pool:slot|creature:absent|at_low_tide=True|observer:absent",
            "pool:slot|creature:absent|at_low_tide:absent|observer:slot"]
    out = []
    for p, key in enumerate(keys):
        for k in range(3):
            text = f"survey {p}-{k} K-7 ø" + (" odd" if (p + k) % 2 else "")
            out.append(B.BlindItem(f"s{p}#{k}", text, text, P.Pattern.from_key(key)))
    return out


# ---------------------------------------------------------------- 1. the reader batches per command

def test_reading_a_commands_requests_together_gives_each_request_the_verdict_it_gets_alone():
    fields = F.read_fields(SurveyPool)
    items = _items(fields)
    per_pattern = {}
    calls_per_pattern = 0
    for p in range(4):
        mine = [i for i in items if i.id.startswith(f"s{p}#")]
        counted = []
        reader = _reader(fields)
        found, st = B.check("Survey/count", SurveyPool.__doc__, fields, mine,
                            complete=lambda pr: (counted.append(1), reader(pr))[1], model="m", batch_size=12)
        per_pattern.update(found)
        calls_per_pattern += st["calls"]
    counted = []
    reader = _reader(fields)
    together, st = B.check("Survey/count", SurveyPool.__doc__, fields, items,
                           complete=lambda pr: (counted.append(pr), reader(pr))[1], model="m", batch_size=5)
    assert together == per_pattern                                     # every request: the same verdict
    assert calls_per_pattern == 4 and st["calls"] == len(counted) == math.ceil(len(items) / 5) == 3
    spans = [{re.match(r"survey (\d)", t).group(1) for t in _requests(pr)} for pr in counted]
    assert any(len(s) > 1 for s in spans)                              # one call holds several patterns' requests
    # the six marked requests disagree; of the others, those whose pattern gives a non-default choice or flag value
    # (read as not stated) disagree too: one of pattern 1, two of pattern 2
    assert sum(not v["ok"] for v in together.values()) == 6 + 1 + 2


def test_a_reading_cached_under_one_batching_is_used_under_another(tmp_path):
    fields = F.read_fields(SurveyPool)
    items = _items(fields)
    cache = PH.JsonCache(tmp_path / "blind.json")
    first, _ = B.check("Survey/count", "", fields, items, complete=_reader(fields), model="m", cache=cache,
                       batch_size=3)
    keys = {B.reading_key("m", "Survey/count", "", fields, i.text) for i in items}
    assert keys == set(cache.data)                                     # one key per request, whatever the batch

    def no_call(prompt):
        raise AssertionError("a cached reading was asked again")
    again, st = B.check("Survey/count", "", fields, items, complete=no_call, model="m", cache=cache, batch_size=12)
    assert again == first and st["calls"] == 0 and st["cached"] == len(items)


def test_a_refused_request_degrades_alone_and_a_stop_keeps_the_readings_made():
    fields = F.read_fields(RepairBike)
    key = "frame_no:slot|job='brakes'|rush:absent"
    items = [B.BlindItem(f"b#{k}", t, t, P.Pattern.from_key(key))
             for k, t in enumerate(["fix brakes on FR-1", "brakes for FR-2 SECRET", "brakes FR-3", "FR-4 brakes",
                                    "brakes please FR-5"])]
    names = [f.name for f in fields]

    def answer(prompt):
        if "SECRET" in prompt:
            raise Refused()
        return json.dumps({str(i + 1): {"frame_no": "FR", "job": "brakes", "rush": None}
                           for i, _ in enumerate(_requests(prompt))})
    found, st = B.check("Bike/repair", "", fields, items, complete=answer, model="m", batch_size=5,
                        refusals=(Refused,))
    assert found["b#1"]["refused"] and all(found[i.id]["ok"] for i in items if i.id != "b#1")
    assert st["refused_batches"] == 1 and st["refused_items"] == 1 and set(names) == {"frame_no", "job", "rush"}

    made = []

    def stops_on_second(prompt):
        made.append(prompt)
        if len(made) == 2:
            raise Stop()
        return answer(prompt)
    found, st = B.check("Bike/repair", "", fields, [i for i in items if i.id != "b#1"], complete=stops_on_second,
                        model="m", batch_size=2, stops=(Stop,))
    assert found["b#0"]["ok"] and found["b#2"]["ok"]                   # read before the stop: kept
    assert found["b#3"]["stopped"] == found["b#4"]["stopped"] == "scripted stop" and not found["b#3"]["ok"]
    assert st["stopped"] == 2 and st["calls"] == 1


# ---------------------------------------------------------------- run level

@pytest.fixture(scope="module")
def initialised():
    fastworkflow.init(env_vars={})


def _copy(name: str, tmp_path: Path) -> Path:
    dst = tmp_path / name
    shutil.copytree(Path(fastworkflow.__file__).resolve().parent / "examples" / name, dst,
                    ignore=shutil.ignore_patterns("___*", "__pycache__"))
    return dst


class Scripted:
    """A scripted model: proposals, a writer whose phrasings are numbered across the run (``case N``), a reader that
    reads a request writing an odd ``case N`` with a value for every argument, a command reader that names the run's
    command except for the phrasings in *drop*, and a variation writer that keeps the slots."""

    def __init__(self, command: str, drop=lambda n: False):
        self.prompts: list[str] = []
        self.command, self.drop, self.n = command, drop, 0

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        count = re.search(r"Answer with one JSON array of (\d+)", prompt)
        n = int(count.group(1)) if count else 6
        if prompt.startswith(I.ENGLISH.proposal_intro):
            keys = re.search(r"each with exactly the keys (.+), and nothing else", prompt)
            if keys:
                return json.dumps([{k: f"Qz{k[:2]}{i}x" for k in json.loads("[" + keys.group(1) + "]")}
                                   for i in range(n)])
            return json.dumps([f"Qz{i}y" for i in range(n)])
        if prompt.startswith("You are writing test requests"):
            slots = list(dict.fromkeys(re.findall(r"write a slot `\{(\w+)\}`", prompt)))
            out = []
            for _ in range(n):
                self.n += 1
                out.append(f"please handle case {self.n} " + " ".join("{" + s + "}" for s in slots))
            return json.dumps(out)
        if prompt.startswith("You are rewriting test requests"):
            return json.dumps(["kindly, " + t for t in re.findall(r"Request: (.*)", prompt)])
        if prompt.startswith("You are checking what requests say"):
            texts = _requests(prompt)
            names = re.findall(r"^- `(\w+)`", prompt.split("Requests:")[0], re.M)
            return json.dumps({str(i + 1): {nm: {"words": "", "value": ("v" if _odd(t) else None)} for nm in names}
                               for i, t in enumerate(texts)})
        if prompt.startswith("Users send requests"):
            texts = _requests(prompt)
            return json.dumps({str(i + 1): ([] if self.drop(_case(t)) else [self.command])
                               for i, t in enumerate(texts)})
        return "[]"


def _case(text: str) -> int:
    found = re.search(r"case (\d+)", text)
    return int(found.group(1)) if found else 0


def _odd(text: str) -> bool:
    return _case(text) % 2 == 1


def _lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.mark.parametrize("example,command", [("library", "Library/find_record"), ("retail_workflow", "cancel_pending_order")])
def test_a_run_reads_per_command_and_marks_every_row_as_reading_per_pattern_did(initialised, tmp_path, example, command):
    folder = _copy(example, tmp_path)
    runs = {}
    for batch in (1, 12):
        model = Scripted(command)
        out = tmp_path / f"out{batch}"
        G.generate(folder, out, complete=model, model_id="r11d",
                   options=G.Options(commands=(command,), fills=2, phrasings_per_pattern=2, command_check=False,
                                     blind_batch_size=batch, coverage_attempts=0))
        runs[batch] = (model, _lines(out / G.ROWS_FILE))
    rows1, rows12 = runs[1][1], runs[12][1]
    assert [(r["text"], r["blind_check"]) for r in rows1] == [(r["text"], r["blind_check"]) for r in rows12]
    assert any((r.get("blind_check") or {}).get("misread") for r in rows12)          # the reader did refuse rows
    readers = [p for p in runs[12][0].prompts if p.startswith("You are checking what requests say")]
    single = [p for p in runs[1][0].prompts if p.startswith("You are checking what requests say")]
    pattern_of = {r["text"]: r["pattern_key"] for r in rows12}
    sizes = [len(_requests(p)) for p in readers]
    assert sum(sizes) == len(single) and all(s == 12 for s in sizes[:-1])          # full batches, one command
    assert any(len({pattern_of[t] for t in _requests(p)}) > 1 for p in readers)    # several patterns in one call
    assert len(readers) == math.ceil(len(single) / 12)


def test_style_variations_are_unchecked_and_go_to_the_intent_view_only(initialised, tmp_path):
    folder = _copy("library", tmp_path)
    (folder / "personas.json").write_text(json.dumps({"schema_version": 1, "personas": ["a careful reader",
                                                                                        "a night owl"]}))
    command = "Library/find_record"
    model = Scripted(command, drop=lambda n: n % 4 == 0)          # the command check drops every fourth phrasing
    out = tmp_path / "out"
    manifest = G.generate(folder, out, complete=model, model_id="r11d",
                          options=G.Options(commands=(command,), fills=2, phrasings_per_pattern=2,
                                            persona_variations=2, variation_batch_size=5, blind_batch_size=12))
    rows = _lines(out / G.ROWS_FILE)
    varied = [r for r in rows if r["kind"] == "persona"]
    assert varied and all(r["text"].startswith("kindly, ") for r in varied)
    # no check of any kind: no reading, no code check, no command check, no validation mark
    assert all(r.get("blind_check") is None and "command_check" not in r and not r.get("extraction_unusable")
               for r in varied)
    checked = [p for p in model.prompts if p.startswith(("You are checking what requests say", "Users send requests"))]
    assert not any("kindly," in p for p in checked)
    # intent view only: never in the extraction rows or the pairs, and the manifest says so
    ids = {D.row_id(r) for r in varied}
    intent = _lines(out / G.INTENT_FILE)
    assert sum(r["source_row"] in ids for r in intent) == manifest["variations"]["in_intent_view"] > 0
    assert not any(r.get("kind") == "persona" for r in _lines(out / G.EXTRACTION_FILE))
    assert not any(p["kind"] == "persona" for p in _lines(out / G.PAIRS_FILE))
    assert "persona" not in manifest["views"]["pairs"]["by_kind"]
    v = manifest["variations"]
    assert v["checked"] is False and v["views"] == R.VARIATION_VIEWS and v["per_row"] == 2 and v["batch_size"] == 5
    assert manifest["views"]["extraction"]["funnel"]["by_reason"][R.LOSS_INTENT_ONLY] == len(varied)
    # only phrasings that passed every check are varied: usable rows whose phrasing the command check kept
    by_phrasing = {}
    for r in rows:
        if r["kind"] == "plain":
            by_phrasing.setdefault(r["phrasing_id"], []).append(r)
    parents = {r["phrasing_id"].rsplit(":v", 1)[0] for r in varied}
    assert parents and all(any((r.get("blind_check") or {}).get("ok") and not r.get("extraction_unusable")
                               for r in by_phrasing[p]) for p in parents)       # rows the reader passed
    assert all(by_phrasing[p][0]["command_check"]["verdict"] != "none" for p in parents)
    dropped = {p for p, rs in by_phrasing.items() if rs[0].get("command_check", {}).get("verdict") == "none"}
    assert dropped and not dropped & parents
    # a variation's row is its parent's label, filled with the parent's written values
    for r in varied:
        parent = next(p for p in by_phrasing[r["phrasing_id"].rsplit(":v", 1)[0]] if p["arguments"] == r["arguments"])
        assert parent["pattern_key"] == r["pattern_key"]
    # asked in batches of one command's requests, several patterns per call
    writers = [p for p in model.prompts if p.startswith("You are rewriting test requests")]
    assert v["asked"] == 2 * len(parents) and len(writers) == v["calls"] == math.ceil(v["asked"] / 5)
    case_pattern = {_case(r["text"]): r["pattern_key"] for r in rows if r["kind"] == "plain"}
    texts_in = [re.findall(r"Request: (.*)", p) for p in writers]
    assert all(len(t) == 5 for t in texts_in[:-1])
    assert any(len({case_pattern[_case(t)] for t in texts}) > 1 for texts in texts_in)
    assert manifest["commands"][command]["variations"]["source"]["source"] == "app_supplied"
    shapes = manifest["commands"][command]["shapes"]
    assert sum(e["intent_variations"] for e in shapes.values()) == len(varied)
    assert all(e["rows"] == sum(1 for r in rows if r["pattern_key"] == k and r["kind"] in ("plain", "distractor")
                                and not r.get("phrased_as")) for k, e in shapes.items())


def test_no_variation_is_asked_with_none_per_row_and_the_extraction_view_never_takes_an_intent_only_row():
    row = {"command": "Bike/repair", "text": "kindly fix FR-1", "pattern_key": "frame_no:slot|job='brakes'|rush:absent",
           "phrasing_id": "x:v0", "kind": "persona", "arguments": {}, "style": "seeds"}
    usable, counts = D.usable_for_extraction([row, {**row, "kind": "plain", "phrasing_id": "x"}])
    assert [r["kind"] for r in usable] == ["plain"] and counts["rows"] == 2 and counts["no_intent_only"] == 1
    intent, _ = D.usable_for_intent([row])
    assert intent == [row]
    assert D.INTENT_ONLY_KINDS == ("persona",) and not set(D.INTENT_ONLY_KINDS) & set(D.EXTRACTION_ONLY_KINDS)
    with pytest.raises(ValueError):
        G.Options(variation_batch_size=0)
    found, rec = VA.vary("Bike/repair", "", [], complete=lambda p: "[]", model="m")
    assert found == [] and rec["calls"] == 0


def test_a_variation_batch_mixes_patterns_and_checks_each_against_its_own_slots():
    a = P.Pattern.from_key("frame_no:slot|job='brakes'|rush:absent")
    b = P.Pattern.from_key("frame_no:absent|job='tune-up'|rush=True")
    pa = PH.Phrasing("Bike/repair:a:s0", "brakes on {frame_no}", "", "form")
    pb = PH.Phrasing("Bike/repair:b:s0", "a rush tune-up", "", "form")
    asked = [VA.Asked(pa, "a courier", a), VA.Asked(pb, "a courier", b), VA.Asked(pa, "a racer", a)]
    answers = ["courier here, brakes on {frame_no} asap", "rush tune-up for {frame_no}", "brakes on {frame_no}"]
    prompts = []
    found, rec = VA.vary("Bike/repair", RepairBike.__doc__, asked, complete=lambda p: (prompts.append(p),
                                                                                        json.dumps(answers))[1],
                         model="m", batch_size=3)
    assert len(prompts) == 1 and "{frame_no}" in prompts[0] and "a rush tune-up" in prompts[0]
    assert [(i.pattern, v.text) for i, v in found] == [(a, "courier here, brakes on {frame_no} asap")]
    assert rec["refused"] == {PH.SLOT_FOR_ABSENT: 1, VA.SAME_TEXT: 1} and rec["calls"] == 1
    assert found[0][1].id == "Bike/repair:a:s0:v0" and found[0][1].persona == "a courier"
    stopped, rec = VA.vary("Bike/repair", "", asked, complete=lambda p: (_ for _ in ()).throw(Stop()), model="m",
                           batch_size=2, stops=(Stop,))
    assert stopped == [] and rec["refused"] == {VA.STOPPED: 3}
