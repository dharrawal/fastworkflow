"""Round 11J (bd fix-0iuo.25, the owner's decision of 2026-11-26 on R11I triage T5, option b): the batched readers cache
their results per REQUEST, never per batch.

1. A request's result is cached under a key of its own content and of everything else that decides its answer (the
   reader's prompt template and its version, the model, the reader, the command's declarations, the candidate set of
   the command check); no batch neighbour, order or cache state enters it.
2. Every request is looked up first; only the requests with no result are batched, one per key, so a request added to
   a run is the only one asked.
3. A result is a reading or ``unanswered``: a rerun asks nothing it asked before and gives the same verdicts.
4. An entry written per request by the earlier (batch-planning) code is read as it is: a cache made before 11J needs
   no call for what it holds (the run caches' migration, ``S/r11J/migrate.py``, added only the unanswered results that
   were held inside batch answers).
5. The style-variation writer follows the same rule (``variations.vary``, ``item_key``, ``batch_results``): an added
   row is the only one varied, neighbours change no key, a batch entry of the earlier cache migrates by position.

Fixtures are invented domains unlike the one the package was first run on (a falconer's mews weighing log and an organ
tuner's visit book), the blind reader and the command reader each with a scripted model, and the framework's library
example at run level. No framework component is replaced.

    bash tests/run_shared_utterances_tests.sh
"""
from __future__ import annotations

import json
import re
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field

from fastworkflow.train.shared_utterances import blind_check as B
from fastworkflow.train.shared_utterances import command_check as CC
from fastworkflow.train.shared_utterances import fields as F
from fastworkflow.train.shared_utterances import generate as G
from fastworkflow.train.shared_utterances import patterns as P
from fastworkflow.train.shared_utterances.phrasings import JsonCache


class WeighBird(BaseModel):
    """A falconer's mews: log one weighing of a bird before flying."""
    bird: str = Field(description="the bird weighed", examples=["Freya the goshawk", "Kestrel 3"])
    grams: Optional[int] = Field(default=None, description="its weight in grams")
    flown: bool = Field(default=False, description="the bird was flown after weighing")


class TuneOrgan(BaseModel):
    """An organ tuner's visit book: record one visit to an instrument."""
    church: str = Field(description="the church the organ stands in", examples=["St Botolph", "Nidaros"])
    stop: Optional[str] = Field(default=None, description="the stop that was tuned")
    temperament: Literal["equal", "meantone"] = Field(default="equal", description="the temperament it was tuned to")


DOMAINS = [("Mews/weigh_bird", WeighBird, "{bird}", ["Freya the goshawk", "Kestrel 3", "Odin", "Saker 9", "Hob"]),
           ("Book/tune_organ", TuneOrgan, "{church}", ["St Botolph", "Nidaros", "Lund", "Ely", "Roskilde"])]


def _requests(prompt: str) -> list[str]:
    return re.findall(r"^\d+\. (.*)$", prompt.split("Requests:")[1] if "Requests:" in prompt else prompt, re.M)


class BlindReader:
    """A scripted blind reader: every argument of every numbered request read as not stated; *unreadable*: request texts
    it never answers (an unreadable entry: no reading)."""

    def __init__(self, fields, unreadable=()):
        self.names, self.unreadable, self.prompts = [f.name for f in fields], set(unreadable), []

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return json.dumps({str(i + 1): {n: {"words": "", "value": None} for n in self.names}
                           for i, text in enumerate(_requests(prompt)) if text not in self.unreadable})

    def asked(self) -> list[str]:
        return [t for p in self.prompts for t in _requests(p)]


def _blind_items(name, model, template, values):
    fields = F.read_fields(model)
    default = {f.name: f.default for f in fields if f.has_default}
    pattern = next(p for p in P.enumerate_patterns(fields)
                   if all(lv.state == P.SLOT if n == template[1:-1] else
                          lv.state == P.ABSENT or (lv.state == P.VALUE and n in default and lv.value == default[n])
                          for n, lv in p.levels))
    return fields, [B.BlindItem(f"{name}:{i}", template, f"please log {v}", pattern) for i, v in enumerate(values)]


# ---------------------------------------------------------------- the blind reader

@pytest.mark.parametrize("name,model,template,values", DOMAINS)
def test_an_added_request_is_the_only_one_asked(name, model, template, values, tmp_path):
    fields, items = _blind_items(name, model, template, values)
    cache = JsonCache(tmp_path / "b.json")
    first = BlindReader(fields)
    B.check(name, model.__doc__, fields, items[:4], complete=first, model="m", cache=cache, batch_size=3)
    assert len(first.prompts) == 2 and sorted(first.asked()) == sorted(i.text for i in items[:4])
    # the fifth request is inserted between the others: it alone is asked, alone in its batch
    again = BlindReader(fields)
    grown = [items[0], items[1], items[4], items[2], items[3]]
    verdicts, stats = B.check(name, model.__doc__, fields, grown, complete=again, model="m", cache=cache, batch_size=3)
    assert again.asked() == [items[4].text] and stats["calls"] == 1 and stats["cached"] == 4
    assert set(verdicts) == {i.id for i in grown}


@pytest.mark.parametrize("name,model,template,values", DOMAINS)
def test_batch_neighbours_and_order_do_not_change_a_blind_key_or_result(name, model, template, values, tmp_path):
    fields, items = _blind_items(name, model, template, values)
    key = B.reading_key("m", name, model.__doc__, fields, items[2].text)
    for size in (1, 2, 5):                         # asked alone, with one neighbour, with all: one key, one result
        cache = JsonCache(tmp_path / f"b{size}.json")
        B.check(name, model.__doc__, fields, items, complete=BlindReader(fields), model="m", cache=cache,
                batch_size=size)
        assert cache.get(key)["answers"] == {n: B.NOT_STATED for n in [f.name for f in fields]}
        cache.flush()
    # a request asked with other neighbours in a later run, in another order, is not asked again
    reread = BlindReader(fields)
    _, stats = B.check(name, model.__doc__, fields, list(reversed(items)), complete=reread, model="m",
                       cache=JsonCache(tmp_path / "b2.json"), batch_size=3)
    assert reread.prompts == [] and stats["cached"] == len(items)


@pytest.mark.parametrize("name,model,template,values", DOMAINS)
def test_an_unanswered_request_is_a_cached_result_and_a_rerun_asks_nothing(name, model, template, values, tmp_path):
    fields, items = _blind_items(name, model, template, values)
    cache = JsonCache(tmp_path / "b.json")
    first = BlindReader(fields, unreadable={items[1].text})
    v1, s1 = B.check(name, model.__doc__, fields, items, complete=first, model="m", cache=cache, batch_size=5,
                     max_attempts=2)
    assert s1["unanswered"] == 1 and v1[items[1].id]["unanswered"] and len(first.prompts) == 2
    assert first.asked()[-1:] == [items[1].text]                    # the retry shows only the request still unread
    again = BlindReader(fields)
    v2, s2 = B.check(name, model.__doc__, fields, items, complete=again, model="m", cache=cache, batch_size=5,
                     max_attempts=2)
    assert again.prompts == [] and v2 == v1 and s2["cached"] == len(items)


@pytest.mark.parametrize("name,model,template,values", DOMAINS)
def test_an_entry_the_earlier_code_wrote_per_request_is_read_with_no_call(name, model, template, values, tmp_path):
    fields, items = _blind_items(name, model, template, values)
    cache = JsonCache(tmp_path / "b.json")
    not_stated = {f.name: B.NOT_STATED for f in fields}
    for item in items:          # the record the batch-planning code wrote for each member it read (no "unanswered")
        cache.set(B.reading_key("m", name, model.__doc__, fields, item.text),
                  {"command": name, "template": item.template, "text": item.text, "reader": "a", "answers": not_stated})
    reader = BlindReader(fields)
    verdicts, stats = B.check(name, model.__doc__, fields, items, complete=reader, model="m", cache=cache, batch_size=3)
    assert reader.prompts == [] and stats["cached"] == len(items) and all(v["ok"] for v in verdicts.values())


@pytest.mark.parametrize("name,model,template,values", DOMAINS)
def test_two_requests_with_one_key_take_one_reading(name, model, template, values, tmp_path):
    fields, items = _blind_items(name, model, template, values)
    twin = B.BlindItem("twin", items[0].template, items[0].text, items[0].pattern)
    reader = BlindReader(fields)
    verdicts, _ = B.check(name, model.__doc__, fields, [items[0], twin, items[1]], complete=reader, model="m",
                          cache=JsonCache(tmp_path / "b.json"), batch_size=5)
    assert reader.asked() == [items[0].text, items[1].text] and verdicts["twin"] == verdicts[items[0].id]


# ---------------------------------------------------------------- the command reader

INFOS = {
    "weigh_bird": CC.CommandInfo("weigh_bird", "Log one weighing of a bird before flying.", ("bird",), ("weigh Freya",)),
    "fly_bird": CC.CommandInfo("fly_bird", "Log one flight of a bird.", ("bird",), ("fly Freya",)),
    "tune_organ": CC.CommandInfo("tune_organ", "Record one visit to tune an organ.", ("church",), ("tune at Ely",)),
    "voice_pipe": CC.CommandInfo("voice_pipe", "Record the voicing of one pipe.", ("pipe",), ("voice pipe 4",)),
}


class CommandReader:
    """Names the command written after "for " in each numbered request."""

    def __init__(self, unreadable=()):
        self.prompts, self.unreadable = [], set(unreadable)

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return json.dumps({str(i + 1): [t.rsplit("for ", 1)[1]] for i, t in enumerate(_requests(prompt))
                           if t not in self.unreadable})

    def asked(self) -> list[str]:
        return [t for p in self.prompts for t in _requests(p)]


def _cc_items(n):
    names = sorted(INFOS)
    return [CC.CommandItem(f"r{i}", names[i % 4], f"request {i} for {names[i % 4]}") for i in range(n)]


@pytest.mark.parametrize("seed", [0, 7])
def test_command_check_asks_only_an_added_request(seed, tmp_path):
    items = _cc_items(13)
    cache = JsonCache(tmp_path / "cc.json")
    first = CommandReader()
    CC.check(items[:12], INFOS, complete=first, model="m", cache=cache, batch_size=5, seed=seed)
    assert sorted(first.asked()) == sorted(i.text for i in items[:12]) and len(first.prompts) == 3
    again = CommandReader()
    verdicts, stats = CC.check(items, INFOS, complete=again, model="m", cache=cache, batch_size=5, seed=seed)
    assert again.asked() == [items[12].text] and stats["calls"] == 1 and stats["cached"] == 12
    assert all(v["verdict"] == CC.AGREE for v in verdicts.values())


def test_command_check_keys_and_batches_do_not_depend_on_neighbours_or_order(tmp_path):
    items = _cc_items(12)
    batches, _c, sets = CC.plan(items, INFOS, model="m", batch_size=5, seed=3)
    shuffled, _c2, sets2 = CC.plan(list(reversed(items)), INFOS, model="m", batch_size=5, seed=3)
    assert sets == sets2                                            # one key per request, whatever its neighbours
    assert [[i.id for i in b.items] for b in batches] == [[i.id for i in b.items] for b in shuffled]
    assert [b.names for b in batches] == [b.names for b in shuffled]
    alone, _c3, sets3 = CC.plan(items[:1], INFOS, model="m", batch_size=5, seed=3)
    assert sets3[items[0].id] == sets[items[0].id]
    # a cached request is in no batch, and the batches of the rest are built from the rest alone
    cache = JsonCache(tmp_path / "cc.json")
    CC.check(items[:6], INFOS, complete=CommandReader(), model="m", cache=cache, batch_size=5, seed=3)
    rest, cached, _s = CC.plan(items, INFOS, model="m", cache=cache, batch_size=5, seed=3)
    own, _none, _s2 = CC.plan(items[6:], INFOS, model="m", batch_size=5, seed=3)
    assert len(cached) == 6 and [[i.id for i in b.items] for b in rest] == [[i.id for i in b.items] for b in own]


def test_command_check_caches_unanswered_and_reads_an_earlier_entry(tmp_path):
    items = _cc_items(8)
    cache = JsonCache(tmp_path / "cc.json")
    first = CommandReader(unreadable={items[3].text})
    v1, s1 = CC.check(items, INFOS, complete=first, model="m", cache=cache, batch_size=8, max_attempts=2)
    assert s1["unanswered"] == 1 and v1["r3"]["verdict"] == CC.UNANSWERED and len(first.prompts) == 2
    again = CommandReader()
    v2, s2 = CC.check(items, INFOS, complete=again, model="m", cache=cache, batch_size=8, max_attempts=2)
    assert again.prompts == [] and v2 == v1 and s2["cached"] == 8
    # an entry as the batch-planning code wrote it per request (no "unanswered" key) is read with no call
    old = JsonCache(tmp_path / "old.json")
    for item in items:
        names, key = CC.plan([item], INFOS, model="m")[2][item.id]
        old.set(key, {"command": item.command, "text": item.text, "candidates": sorted(names),
                      "answer": {"answer": item.command, "alternatives": []}})
    reader = CommandReader()
    v3, _ = CC.check(items, INFOS, complete=reader, model="m", cache=old, batch_size=8)
    assert reader.prompts == [] and all(v["verdict"] == CC.AGREE for v in v3.values())


# ---------------------------------------------------------------- run level: the library example

def test_a_run_that_adds_rows_asks_the_readers_for_the_new_requests_only(tmp_path):
    import fastworkflow
    from tests.test_shared_utterances_r11g import _copy, _model
    fastworkflow.init(env_vars={})
    folder = _copy("library", tmp_path)
    out = tmp_path / "out"

    def run(phrasings, model):
        return G.generate(folder, out, complete=model, model_id="r11j",
                          options=G.Options(commands=("Library/find_book", "Library/find_member"), fills=2,
                                            phrasings_per_pattern=phrasings, command_check=True,
                                            persona_variations=0, blind_batch_size=12, command_batch_size=12,
                                            coverage_attempts=0, command_row_budget=G.NO_BUDGET))

    def reads(model):
        return [t for p in model.prompts if p.startswith("You are checking what requests say") for t in _requests(p)]
    first = _model()
    run(2, first)
    cache = out / "cache" / "blind_check"
    before = {f.name: set(json.loads(f.read_text())) for f in cache.iterdir()}
    rows = (out / G.ROWS_FILE).read_text()
    # a deterministic rerun: no call, the same rows
    same = _model()
    assert run(2, same)["calls"]["total"] == 0 and (out / G.ROWS_FILE).read_text() == rows
    # more phrasings: the blind reader is asked exactly the new requests, each once
    more = _model()
    manifest = run(3, more)
    after = {f.name: set(json.loads(f.read_text())) for f in cache.iterdir()}
    new_keys = sum(len(after[n] - before.get(n, set())) for n in after)
    assert new_keys > 0 and len(reads(more)) == new_keys
    # one command's new requests share calls of twelve: no call holds a request read before
    assert manifest["calls"]["made"]["blind_check"] == sum(-(-len(after[n] - before.get(n, set())) // 12) for n in after)


# ---------------------------------------------------------------- the style-variation writer (round 11J, variations)

from fastworkflow.train.shared_utterances import phrasings as PH          # noqa: E402
from fastworkflow.train.shared_utterances import variations as VA          # noqa: E402


class VariationWriter:
    """A scripted variation writer: each numbered request rewritten as "<persona> asks: <request>" (its slots kept);
    *short*: answer one entry fewer than asked."""

    def __init__(self, short=False):
        self.prompts, self.short = [], short

    def __call__(self, prompt: str) -> str:
        self.prompts.append(prompt)
        lines = re.findall(r"^\d+\. [^:\n]+: (.*)\n\s+[^:\n]+: (.*)$", prompt, re.M)
        out = [f"{persona} asks: {text}" for persona, text in lines]
        return json.dumps(out[:-1] if self.short else out)

    def asked(self) -> list[str]:
        return [t for p in self.prompts for _persona, t in re.findall(r"^\d+\. [^:\n]+: (.*)\n\s+[^:\n]+: (.*)$", p, re.M)]


VAR_DOMAINS = [
    ("Mews/weigh_bird", "bird:slot|grams:absent|flown=False",
     ["weigh {bird} now", "{bird} on the scale", "log a weighing of {bird}", "check {bird}'s weight"]),
    ("Book/tune_organ", "church:slot|stop:absent|temperament='equal'",
     ["tune the organ at {church}", "{church} needs tuning", "book a tuning at {church}", "organ visit, {church}"]),
]


def _asked(name, key, templates, personas=("a night porter", "a retired pilot")):
    pattern = P.Pattern.from_key(key)
    return [VA.Asked(PH.Phrasing(f"{name}:x:s{i}", t, "", "form"), personas[i % len(personas)], pattern)
            for i, t in enumerate(templates)]


@pytest.mark.parametrize("name,key,templates", VAR_DOMAINS)
def test_an_added_row_is_the_only_one_varied(name, key, templates, tmp_path):
    asked = _asked(name, key, templates)
    cache = JsonCache(tmp_path / "v.json")
    first = VariationWriter()
    found1, rec1 = VA.vary(name, "", asked[:3], complete=first, model="m", cache=cache, batch_size=2)
    assert len(first.prompts) == 2 and rec1["kept"] == 3
    again = VariationWriter()
    grown = [asked[0], asked[3], asked[1], asked[2]]                       # the new row between the others
    found2, rec2 = VA.vary(name, "", grown, complete=again, model="m", cache=cache, batch_size=2)
    assert again.asked() == [asked[3].phrasing.text] and rec2["calls"] == 1 and rec2["cached"] == 3
    by_phrasing = {i.phrasing.id: v.text for i, v in found1}
    assert all(by_phrasing[i.phrasing.id] == v.text for i, v in found2 if i.phrasing.id in by_phrasing)


@pytest.mark.parametrize("name,key,templates", VAR_DOMAINS)
def test_neighbours_do_not_change_a_variation_key_and_a_rerun_asks_nothing(name, key, templates, tmp_path):
    asked = _asked(name, key, templates)
    k = VA.item_key("m", name, "", asked[1])
    texts = set()
    for size in (1, 2, 4):
        cache = JsonCache(tmp_path / f"v{size}.json")
        found, _ = VA.vary(name, "", asked, complete=VariationWriter(), model="m", cache=cache, batch_size=size)
        texts.add(cache.get(k)["answer"])
        cache.flush()
    assert len(texts) == 1                                                  # one key, one result, any neighbours
    rerun = VariationWriter()
    found2, rec = VA.vary(name, "", list(reversed(asked)), complete=rerun, model="m",
                          cache=JsonCache(tmp_path / "v2.json"), batch_size=3)
    assert rerun.prompts == [] and rec["cached"] == len(asked)
    assert sorted(v.text for _i, v in found2) == sorted(v.text for _i, v in found)


@pytest.mark.parametrize("name,key,templates", VAR_DOMAINS)
def test_a_short_answer_is_read_by_position_and_its_missing_entry_is_a_cached_result(name, key, templates, tmp_path):
    asked = _asked(name, key, templates)
    cache = JsonCache(tmp_path / "v.json")
    found, rec = VA.vary(name, "", asked, complete=VariationWriter(short=True), model="m", cache=cache, batch_size=4)
    assert rec["refused"] == {VA.WRONG_COUNT: 1} and [i.phrasing.id for i, _v in found] == \
        [a.phrasing.id for a in asked[:3]]
    again = VariationWriter()
    found2, rec2 = VA.vary(name, "", asked, complete=again, model="m", cache=cache, batch_size=4)
    assert again.prompts == [] and rec2["refused"] == {VA.WRONG_COUNT: 1} and \
        [v.text for _i, v in found2] == [v.text for _i, v in found]


@pytest.mark.parametrize("name,key,templates", VAR_DOMAINS)
def test_a_batch_entry_of_the_earlier_cache_migrates_to_per_row_results(name, key, templates, tmp_path):
    # the earlier code cached one entry per BATCH: {"texts": [...]} under a digest of the batch prompt. The migration
    # (S/r11J/migrate_var.py) splits each by position with batch_results and writes each row's result under item_key.
    asked = _asked(name, key, templates)
    answer = VariationWriter()(VA.prompt_for(name, "", asked))
    old_entry = {"command": name, "texts": json.loads(answer)[:3]}                # a batch answer one entry short
    cache = JsonCache(tmp_path / "v.json")
    for item, result in zip(asked, VA.batch_results(name, asked, old_entry["texts"])):
        cache.set(VA.item_key("m", name, "", item), result)
    writer = VariationWriter()
    found, rec = VA.vary(name, "", asked, complete=writer, model="m", cache=cache, batch_size=2)
    assert writer.prompts == [] and rec["cached"] == len(asked)
    assert [v.text for _i, v in found] == old_entry["texts"] and rec["refused"] == {VA.WRONG_COUNT: 1}
    assert [v.id for _i, v in found] == [f"{a.phrasing.id}:v{i}" for i, a in enumerate(asked[:3])]


def test_a_refused_variation_batch_is_asked_again_one_row_per_call(tmp_path):
    name, key, templates = VAR_DOMAINS[0]
    asked = _asked(name, key, templates, personas=("a night porter", "a secret falconer"))

    class Refused(Exception):
        pass

    writer = VariationWriter()

    def guarded(prompt):
        if "secret" in prompt:
            raise Refused()
        return writer(prompt)
    found, rec = VA.vary(name, "", asked, complete=guarded, model="m", cache=JsonCache(tmp_path / "v.json"),
                         batch_size=4, refusals=(Refused,))
    assert rec["refused"] == {VA.REFUSED_PROMPT: 2} and len(found) == 2 and len(writer.prompts) == 2
