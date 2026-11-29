"""The command-level check and the intent view of the shared set (bd fix-0iuo.22): command_check.py and the intent
view / multi-set decontamination of dataset.py. A scripted reader stands in for the model; invented data only."""
from __future__ import annotations

import json
import re

import pytest

from fastworkflow.train.shared_utterances import command_check as CC, dataset as D
from fastworkflow.train.shared_utterances.phrasings import JsonCache


def _infos(n=6):
    base = {
        "open_ticket": "Open one support ticket by its number and show its status.",
        "close_ticket": "Close one support ticket by its number, with a reason. Not opening a ticket (open_ticket).",
        "list_thistle644": "List the support thistle644 of a customer.",
        "invoice_total": "Show the total of one invoice.",
        "invoice_lines": "List the lines of one invoice.",
        "weather_report": "Say the weather in a city today.",
    }
    names = list(base)[:n]
    return {k: CC.CommandInfo(k, base[k], ("number",), (f"example for {k}",)) for k in names}


def _items(infos, per=3):
    return [CC.CommandItem(f"{c}:{i}", c, f"request {i} about {c.replace('_', ' ')}", {"phrasing_id": f"p{i}", "style": "terse" if i % 2 else "typed"})
            for c in infos for i in range(per)]


class ScriptedReader:
    """Answers each numbered request by reading the command words written in it: 'about open ticket' -> open_ticket. A
    mapping can override the answer for a command (``{command: answer}``, answer a name, "several:a,b" or "none")."""

    def __init__(self, override=None, drop=()):
        self.prompts = []
        self.override = override or {}
        self.drop = set(drop)

    def __call__(self, prompt):
        self.prompts.append(prompt)
        names = re.findall(r"^- ([^:\s]+): ", prompt, re.M)          # the matcher's candidate line: `- name: ...`
        reqs = re.findall(r"^(\d+)\. (.*)$", prompt.split("Requests:")[1], re.M)
        out = {}
        for num, text in reqs:
            cmd = text.split(" about ", 1)[1].replace(" ", "_")
            if cmd in self.drop:
                continue
            ans = self.override.get(cmd, cmd)
            if ans.startswith("several:"):
                out[num] = ans.split(":", 1)[1].split(",")          # an array of names (fix-0iuo.23)
            elif ans == "none":
                out[num] = []
            else:
                assert ans in names
                out[num] = [ans]
        return "Here you go:\n" + json.dumps(out)


# ---------------------------------------------------------------- candidates

def test_candidate_set_default_is_every_command_and_keeps_own():
    infos = _infos()
    assert CC.candidate_set("open_ticket", infos) == tuple(sorted(infos))
    only = CC.candidate_set("open_ticket", infos, {"open_ticket": ["weather_report"]})
    assert only == ("open_ticket", "weather_report")       # the own command is always added


def test_candidate_cap_keeps_own_command_and_nearest_neighbours():
    infos = _infos()
    got = CC.candidate_set("open_ticket", infos, cap=3)
    assert len(got) == 3 and "open_ticket" in got
    assert "close_ticket" in got       # the nearest by name and docstring (its docstring names open_ticket)
    for cmd in infos:
        assert cmd in CC.candidate_set(cmd, infos, cap=2)
    # over the cap: the own command and its cap-1 nearest neighbours, no random sample
    assert got == tuple(sorted(["open_ticket"] + CC.neighbours("open_ticket", infos, infos)[:2]))


def test_neighbours_rank_lexically_similar_first():
    infos = _infos()
    ranked = CC.neighbours("invoice_total", infos, infos)
    assert ranked[0] == "invoice_lines" and ranked[-1] != "invoice_lines"


# ---------------------------------------------------------------- batching, cache, determinism

def test_batches_cache_and_no_second_call(tmp_path):
    infos = _infos()
    items = _items(infos, per=3)                       # 18 items, one candidate set
    reader = ScriptedReader()
    cache = JsonCache(tmp_path / "cc.json")
    verdicts, stats = CC.check(items, infos, complete=reader, model="m", cache=cache, batch_size=5)
    assert stats == {"items": 18, "calls": 4, "cached": 0, "parse_failures": 0, "unanswered": 0, "candidates": "all",
                     "refused_batches": 0, "refused_items": 0,
                     "naming_rule": CC.naming_rule_source(), "undescribed": []}
    assert all(v["verdict"] == CC.AGREE for v in verdicts.values())
    cache.flush()
    again = ScriptedReader()
    v2, s2 = CC.check(items, infos, complete=again, model="m", cache=JsonCache(tmp_path / "cc.json"), batch_size=5)
    assert s2["calls"] == 0 and s2["cached"] == 18 and not again.prompts and v2 == verdicts
    # another candidate set (another fingerprint) is another reading
    verdicts_c, stats_c = CC.check(items[:2], infos, complete=ScriptedReader(), model="m", cache=JsonCache(tmp_path / "cc.json"),
                      candidates={c: list(infos)[:4] for c in infos}, batch_size=5)
    assert stats_c["calls"] == 1 and stats_c["cached"] == 0


def test_unanswered_is_asked_up_to_max_attempts_and_then_cached(tmp_path):
    infos = _infos()
    items = _items(infos, per=1)
    cache = JsonCache(tmp_path / "cc.json")
    verdicts, stats = CC.check(items, infos, complete=ScriptedReader(drop={"weather_report"}), model="m", cache=cache)
    assert stats["unanswered"] == 1 and verdicts["weather_report:0"]["verdict"] == CC.UNANSWERED
    # batch_size=1 (default): one call per request; max_attempts=1 (default): asked once, then given up
    assert stats["calls"] == len(items) and stats["parse_failures"] == 1
    # round 11J: unanswered is a result cached per request, so a rerun asks nothing (with any max_attempts)
    _, s3 = CC.check(items, infos, complete=ScriptedReader(drop={"weather_report"}), model="m", cache=cache,
                     max_attempts=3)
    assert s3["calls"] == 0 and s3["cached"] == len(items) and s3["parse_failures"] == 0
    # a fresh cache: asked again up to max_attempts, then given up
    _, s2 = CC.check(items, infos, complete=ScriptedReader(drop={"weather_report"}), model="m",
                     cache=JsonCache(tmp_path / "fresh.json"), max_attempts=3)
    assert s2["calls"] == len(items) + 2 and s2["parse_failures"] == 3 and s2["unanswered"] == 1


def test_plan_is_deterministic_and_mixes_commands_and_shuffles_candidates():
    infos = _infos()
    items = _items(infos, per=4)
    a, _, _ = CC.plan(items, infos, model="m", batch_size=6, seed=3)
    b, _, _ = CC.plan(list(reversed(items)), infos, model="m", batch_size=6, seed=3)
    assert [[i.id for i in x.items] for x in a] == [[i.id for i in x.items] for x in b]
    assert [x.names for x in a] == [x.names for x in b]
    assert any(len({i.command for i in x.items}) > 1 for x in a)              # a batch mixes commands
    assert len({x.names for x in a}) > 1                                     # candidate order differs between batches
    assert all(sorted(x.names) == sorted(infos) for x in a)
    c, _, _ = CC.plan(items, infos, model="m", batch_size=6, seed=4)
    assert [[i.id for i in x.items] for x in a] != [[i.id for i in x.items] for x in c]


def test_prompt_shows_names_docs_arguments_examples_never_the_label():
    infos = _infos()
    item = CC.CommandItem("x", "open_ticket", "please open ticket 7")
    reader = ScriptedReader()
    batches, _, _ = CC.plan([item], infos, model="m")
    prompt = CC.prompt_for(batches[0].names, infos, [item.text], examples=1)
    for name, info in infos.items():
        assert f"- {name}: {info.description}" in prompt                  # the framework matcher's candidate line
    assert "Arguments: number." in prompt and '"example for open_ticket"' in prompt
    assert "(name, what it does, and example requests)" in prompt and "`open_ticket`" not in prompt
    assert "written for" not in prompt
    assert CC.prompt_for(batches[0].names, infos, [item.text], examples=0).count("Example requests:") == 0
    assert CC.doc_summary("One.  Two?\n Three.") == "One. Two? Three."     # the whole docstring, on one line
    del reader


def test_duplicate_ids_or_unknown_command_raise():
    infos = _infos()
    with pytest.raises(ValueError):
        CC.plan([CC.CommandItem("a", "open_ticket", "x"), CC.CommandItem("a", "open_ticket", "y")], infos, model="m")
    with pytest.raises(ValueError):
        CC.plan([CC.CommandItem("a", "nope", "x")], infos, model="m")


# ---------------------------------------------------------------- verdicts and parsing

def test_verdict_mapping():
    infos = _infos()
    items = _items(infos, per=1)
    reader = ScriptedReader({"open_ticket": "close_ticket", "invoice_total": "several:invoice_total,invoice_lines",
                             "weather_report": "none"})
    verdicts, _ = CC.check(items, infos, complete=reader, model="m")
    assert verdicts["open_ticket:0"] == {"verdict": CC.OTHER, "command": "open_ticket", "answer": "close_ticket",
                                         "alternatives": []}
    assert verdicts["invoice_total:0"]["verdict"] == CC.SEVERAL
    assert verdicts["invoice_total:0"]["alternatives"] == ["invoice_total", "invoice_lines"]
    assert verdicts["weather_report:0"]["verdict"] == CC.NONE
    assert verdicts["list_thistle644:0"]["verdict"] == CC.AGREE


def test_parse_answers_reads_names_loosely_and_skips_unknown():
    # fix-0iuo.23: each request's value is an array of names (none: empty); a name that names no candidate, or a value of
    # another shape, makes that request unreadable (counted by ``check`` as a parse failure)
    names = ("open_ticket", "close_ticket")
    raw = 'x {"1": ["`Open_Ticket`"], "2": [], "3": ["made_up"], ' \
          '"4": ["close_ticket", "close_ticket"], "5": "none", "6": ["open_ticket", "close_ticket"], "9": []}'
    got = CC.parse_answers(raw, 6, names)
    assert got == {0: {"answer": "open_ticket", "alternatives": []}, 1: {"answer": "none", "alternatives": []},
                   3: {"answer": "close_ticket", "alternatives": []},
                   5: {"answer": "several", "alternatives": ["open_ticket", "close_ticket"]}}
    assert CC.parse_answers("no json", 2, names) == {}


# ---------------------------------------------------------------- policy

def test_default_policy_actions_per_view():
    infos = _infos()
    items = _items(infos, per=1)
    reader = ScriptedReader({"open_ticket": "close_ticket", "invoice_total": "several:invoice_total,invoice_lines",
                             "weather_report": "none"})
    verdicts, _ = CC.check(items, infos, complete=reader, model="m")
    acts = CC.actions(verdicts, items, policy=CC.default_policy("filter"))   # round 8's extraction rule
    assert CC.default_policy() == CC.default_policy("drop_none", "filter")    # bd fix-0iuo.24 M7: Options' defaults
    key = D.phrasing_key
    assert acts["intent"][key("open_ticket", "p0")] == D.DROP and acts["extraction"][key("open_ticket", "p0")] == D.DROP
    assert acts["intent"][key("invoice_total", "p0")] == D.DROP and acts["extraction"][key("invoice_total", "p0")] == D.KEEP
    assert acts["intent"][key("weather_report", "p0")] == D.DROP and acts["extraction"][key("weather_report", "p0")] == D.DROP
    assert acts["intent"][key("list_thistle644", "p0")] == D.KEEP


def test_filter_rows_by_view_actions():
    rows = [{"command": "a", "phrasing_id": "1", "text": "x"}, {"command": "a", "phrasing_id": "2", "text": "y"},
            {"command": "b", "phrasing_id": "1", "text": "z"}]
    kept, counts = CC.filter_rows(rows, {"a|1": D.DROP, "a|2": D.FLAG})
    assert [r["text"] for r in kept] == ["y", "z"] and counts == {"drop": 1, "flag": 1, "keep": 1}
    kept, _ = CC.filter_rows(rows, {})
    assert kept == rows                    # a phrasing with no action is kept


# ---------------------------------------------------------------- decontamination against several held-out sets

def test_decontaminator_named_sets_and_counts():
    deco = D.Decontaminator({"extraction": ["Show the alpha report"], "intent": ["close ticket nine", "beta"]})
    assert len(deco) == 3 and deco.names == ("extraction", "intent")
    assert deco.contaminated("please show the alpha report now") and deco.contaminated("Close ticket nine!")
    assert deco.sets_of("beta, then show the alpha report") == ("extraction", "intent")
    assert deco.counts(["show the alpha report", "beta", "gamma", "beta show the alpha report"]) == \
        {"extraction": 2, "intent": 2, "any": 3}
    plain = D.Decontaminator(["a b c"])          # a plain list behaves as before, under the name "test"
    assert plain.names == ("test",) and plain.contaminated("b") and not D.Decontaminator([]).contaminated("x")


def test_usable_for_extraction_accepts_named_sets_and_is_unchanged_for_a_list():
    rows = [{"text": t, "command": "c", "arguments": {}, "pattern_key": "x:slot", "phrasing_id": t, "kind": "plain",
             "rewritten": False} for t in ("show alpha now", "beta here", "gamma")]
    one, c1 = D.usable_for_extraction(rows, test_inputs=["alpha"])
    assert [r["text"] for r in one] == ["beta here", "gamma"] and c1["decontaminated"] == 2
    both, c2 = D.usable_for_extraction(rows, test_inputs={"extraction": ["alpha"], "intent": ["beta here"]})
    assert [r["text"] for r in both] == ["gamma"] and set(c2) == set(c1)


# ---------------------------------------------------------------- the intent view

def _row(command, pattern, phrasing, n, *, kind="plain", rewritten=False, implied=None, phrased_as=None, text=None,
         arguments=None, value_sources=None):
    r = {"text": text or f"{command} {pattern} {phrasing} fill {n} {kind}", "command": command,
         "arguments": arguments or {}, "pattern_key": pattern, "phrasing_id": f"{command}:{phrasing}", "persona": "p",
         "value_sources": value_sources or {}, "kind": kind, "rewritten": rewritten, "rewrites": {}, "blind_check": None}
    if implied:
        r["implied"] = implied
    if phrased_as:
        r["phrased_as"] = phrased_as
    return r


def _corpus():
    rows = []
    for command in ("a", "b"):
        for p, pattern in enumerate(("x:absent|y:slot", "x:slot|y:absent", "x:slot|y:slot")):
            for phrasing in range(4):
                pid = f"{p}-{phrasing}"
                rows += [_row(command, pattern, pid, n) for n in range(5)]
                rows.append(_row(command, pattern, pid, 9, kind="distractor"))
    rows.append(_row("a", "x:slot|y:slot", "2-0", 7, rewritten=True))
    rows.append(_row("a", "kind:'app'|name:slot", "imp", 0, implied=["kind"], phrased_as="kind:absent|name:slot"))
    return rows


def test_usable_for_intent_keeps_extraction_only_drops_and_implied_and_drops_distractors():
    rows = _corpus()
    got, counts = D.usable_for_intent(rows)
    assert counts["rows"] == len(rows) and counts["no_distractor"] == len(rows) - 24
    assert any(r["rewritten"] for r in got)                 # a validator's rewrite is extraction-only
    assert any(r.get("phrased_as") for r in got)             # implied rows are ordinary requests
    assert not any(r["kind"] == "distractor" for r in got)
    with_d, c2 = D.usable_for_intent(rows, distractors=True)
    assert c2["no_distractor"] == len(rows)


def test_usable_for_intent_applies_command_check_and_every_held_out_set():
    rows = _corpus()
    check = {D.phrasing_key("a", "a:0-0"): D.DROP, D.phrasing_key("a", "a:0-1"): D.FLAG}
    got, counts = D.usable_for_intent(rows, command_check=check)
    assert not any(r["phrasing_id"] == "a:0-0" for r in got) and any(r["phrasing_id"] == "a:0-1" for r in got)
    assert counts["command_check_actions"]["drop"] == 5 and counts["command_check_actions"]["flag"] == 5
    assert len(got) == counts["no_distractor"] - 5            # a phrasing with no action keeps its rows
    held = {"extraction": ["b x:slot|y:slot 2-3 fill 4 plain"], "intent": ["a x:absent|y:slot 0-2 fill 1 plain"]}
    deco, c2 = D.usable_for_intent(rows, held_out=held)
    assert c2["held_out_removed"] == {"extraction": 1, "intent": 1, "any": 2} and len(deco) == c2["command_check"] - 2


def test_sample_for_intent_one_row_per_phrasing_cap_and_determinism():
    rows, _ = D.usable_for_intent(_corpus())
    out, counts = D.sample_for_intent(rows, cap=100, seed=1, fills_per_phrasing=1)
    per = {}
    for r in out:
        per.setdefault((r["command"], r["phrasing_id"]), 0)
        per[(r["command"], r["phrasing_id"])] += 1
    assert set(per.values()) == {1} and counts["phrasings"] == 25 and counts["capped"] == 25
    assert set(out[0]) == {"text", "command", "phrasing_id", "source_row"}
    ids = {D.row_id(r): r for r in rows}
    assert all(ids[r["source_row"]]["text"] == r["text"] for r in out)
    assert D.sample_for_intent(rows, cap=100, seed=1, fills_per_phrasing=1) == (out, counts)
    other, _ = D.sample_for_intent(rows, cap=100, seed=2, fills_per_phrasing=1)
    assert [r["text"] for r in other] != [r["text"] for r in out]
    two, c2 = D.sample_for_intent(rows, cap=100, seed=1, fills_per_phrasing=2)
    assert c2["one_per_phrasing"] == 2 * 24 + 1
    capped, c3 = D.sample_for_intent(rows, cap=5, seed=1)
    assert c3["per_command"] == {"a": 5, "b": 5}
    # spread: the 5 rows of one command cover all three patterns
    pk = {D.row_id(r): r["pattern_key"] for r in rows}
    assert len({pk[r["source_row"]] for r in capped if r["command"] == "b"}) == 3


def test_sample_for_intent_drops_duplicate_and_conflicting_texts():
    rows = [_row("a", "x:slot", "1", 0, text="same text"), _row("a", "x:slot", "2", 0, text="same text"),
            _row("a", "x:slot", "3", 0, text="shared"), _row("b", "x:slot", "1", 0, text="Shared!"),
            _row("b", "x:slot", "2", 0, text="only b")]
    out, counts = D.sample_for_intent(rows, cap=10)
    assert sorted(r["text"] for r in out) == ["only b", "same text"]
    assert counts["duplicate_text_dropped"] == 1 and counts["conflicting_text_dropped"] == 2


def test_extraction_view_is_unchanged_without_the_check():
    rows = _corpus()
    before = D.usable_for_extraction(rows)
    kept, _ = CC.filter_rows(rows, {})
    assert D.usable_for_extraction(kept) == before
