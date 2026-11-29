"""Automatic, deduplicated harvest (bd fix-0iuo.14; fixtures rewritten for fix-0iuo.23 round 2): value_dedup,
value_links and harvest.harvest_store, against real observability stores the framework's own sink writes in tmp_path.
Invented data from two domains (a retail desk and a lending library); the thresholds the tests exercise are given
explicitly (``RULES``, ``NEAR``): every package default is neutral."""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Literal

import pytest
from pydantic import BaseModel, Field

import fastworkflow
from fastworkflow.observability import store as obs
from fastworkflow.train.shared_utterances import fields as F, harvest as H, value_dedup as VD, value_links as VL
from fastworkflow.train.shared_utterances import value_pool as V
from tests.test_shared_utterances_generic_store import E, RULES, Seeder, values_of

lid = VL.link_id
FOLD = VD.DedupRules(fold_case=True)  # a slot whose declarations say case does not tell values apart
#: Near-duplicate thresholds of the tests: the caller's policy (the package merges no near-duplicate by default).
NEAR = VD.DedupRules(contained_min_tokens=3, contained_min_cover=0.5, typo_min_chars=12, typo_min_token_chars=5,
                     typo_max_token_edits=1, typo_long_token_chars=8, typo_long_token_extra_edits=1, typo_max_ratio=0.1)
#: What the framework says each planning command's steps call (``Declarations.callees``).
CALLEES = {"Desk/refund": {"Desk/find_customer"}, "Desk/check_item": {"Desk/find_product", "Desk/find_store"},
           "Desk/price_check": {"Desk/find_store", "Desk/find_product"}, "Library/recommend": {"Catalog/search_titles"},
           "Library/renew": {"Catalog/find_any", "Catalog/open_book"}}


def ob(value, units=("t1",), calls=1, source="argument:C/x.q", entities=(), in_output=False, last="2026-11-01"):
    return VD.Observation(value, frozenset(units), calls, last, frozenset({source}), frozenset(entities), in_output)


def kept(values):
    return [v.value for v in values]


# --- canonical key --------------------------------------------------------------------------

def test_canonical_key_folds_case_width_and_space_only():
    assert VD.canonical_key("Mira") != VD.canonical_key("mira")       # case is folded only when the slot allows it

    def key(value):
        return VD.canonical_key(value, fold_case=True)
    assert key("  Mira   OKAFOR ") == key("mira okafor")
    assert key('"Mira Okafor."') != key("mira okafor")      # no quote or punctuation list: another spelling
    assert key("ＭＩＲＡ") == key("mira")                    # NFKC: full-width letters
    assert key("Straße") == key("STRASSE")                   # case-folded, not lower-cased
    assert key(60) == "n:60" and key("60") == "s:60" and key(True) is None and key("  ") is None


def test_the_stored_spelling_is_the_most_frequent_then_the_systems_then_code_point_order():
    values, rep = VD.deduplicate([ob("mira okafor", units=("t1", "t2")), ob("Mira Okafor", units=("t3",)),
                                  ob("MIRA  OKAFOR", units=("t4",))], FOLD)
    assert kept(values) == ["mira okafor"] and values[0].weight == 4
    assert set(values[0].variants) == {"Mira Okafor", "MIRA  OKAFOR"}
    assert rep.raw_distinct == 3 and rep.after_key == 1 and rep.merged[VD.SPELLING] == 2
    tie = [ob("Mira Okafor", units=("t1",)), ob("mira okafor", units=("t2",))]
    assert kept(VD.deduplicate(tie, FOLD)[0]) == ["Mira Okafor"]                # code point order: "M" < "m"
    tie_out = [ob("mira okafor", units=("t1",)), ob("Mira Okafor", units=("t2",), in_output=True)]
    assert kept(VD.deduplicate(tie_out, FOLD)[0]) == ["Mira Okafor"]            # the system's spelling first


# --- one entity, one value ------------------------------------------------------------------

def test_spellings_and_the_id_of_one_record_are_one_value_with_variants():
    values, rep = VD.deduplicate([
        ob("Garden Hose", units=("t1",), in_output=True, entities=("uid:sku-1",), source="output:Desk/find_product.labels"),
        ob("G. Hose (old label)", units=("t2",), in_output=True, entities=("uid:sku-1",), source="output:Desk/show.label"),
        ob("sku-1", units=("t3",), source="argument:Desk/open_product.sku"),
        ob("Garden Hose XL", units=("t1",), in_output=True, entities=("uid:sku-2",), source="output:Desk/find_product.labels")])
    assert len(values) == 2 and rep.merged[VD.ENTITY] == 2 and rep.after_entity == 2
    one = next(v for v in values if "uid:sku-1" in v.entities)
    assert one.weight == 3 and set(one.variants) >= {"sku-1"} and len(one.sources) == 3
    assert {"Garden Hose XL"} <= set(kept(values))         # another id: another record, kept apart


def test_records_with_different_ids_are_never_merged_even_when_one_name_contains_the_other():
    values, rep = VD.deduplicate([
        ob("Northern mushroom field guide", entities=("uid:a",)),
        ob("Northern mushroom field guide second edition", entities=("uid:b",), in_output=True)], NEAR)
    assert len(values) == 2 and rep.kept_apart == {"contained: different records": 1}


# --- near-duplicates: off by default, the caller's thresholds otherwise ------------------------

def test_near_duplicates_are_never_merged_unless_the_caller_sets_the_rules():
    pair = [ob("field guide to northern mushrooms", units=("t1", "t2")),
            ob("A Field Guide to Northern Mushrooms 2026", units=("t3",), in_output=True)]
    values, rep = VD.deduplicate(pair, FOLD)
    assert len(values) == 2 and not rep.merged[VD.CONTAINED] and not rep.kept_apart
    assert not VD.DedupRules().contained_on and not VD.DedupRules().typo_on
    with pytest.raises(ValueError, match="contained_min_cover"):
        VD.deduplicate(pair, VD.DedupRules(contained_min_tokens=3))
    with pytest.raises(ValueError, match="typo_min_token_chars"):
        VD.deduplicate(pair, VD.DedupRules(typo_min_chars=12))


def test_a_truncated_typed_form_becomes_a_variant_of_the_systems_longer_spelling():
    values, rep = VD.deduplicate([
        ob("field guide to northern mushrooms", units=("t1", "t2")),
        ob("A Field Guide to Northern Mushrooms 2026", units=("t3",), in_output=True,
           source="output:Catalog/search_titles.titles")], dataclasses.replace(NEAR, fold_case=True))
    assert kept(values) == ["A Field Guide to Northern Mushrooms 2026"]
    assert values[0].variants == ("field guide to northern mushrooms",) and values[0].weight == 3
    assert rep.merged[VD.CONTAINED] == 1 and rep.after_near == 1


def test_a_typo_in_one_long_token_is_merged_and_counted_and_the_long_token_rule_is_a_parameter():
    pair = [ob("Jonathan Hollingsworth", in_output=True), ob("Jonathan Hollingswroth", units=("t2",))]
    values, rep = VD.deduplicate(pair, NEAR)
    assert kept(values) == ["Jonathan Hollingsworth"] and rep.merged[VD.TYPO] == 1
    strict = dataclasses.replace(NEAR, typo_long_token_extra_edits=0)    # a transposition is two edits
    assert len(VD.deduplicate(pair, strict)[0]) == 2


@pytest.mark.parametrize("a, b", [
    ("Anna Smith", "John Smith"),                       # two people sharing a surname
    ("Annabel Smithson", "Annabel Smithsen-Grey"),
    ("Team A", "Team B"),
    ("Team A", "Team A Leads"),                          # too short to be a truncation
    ("Regional Logistics Unit 204", "Regional Logistics Unit 205"),
    ("Smith", "John Smith"),
    ("Anne Marie Dubois", "Anna Marie Dubois"),          # a short token differs: not a typo
])
def test_different_things_with_similar_names_stay_apart(a, b):
    values, rep = VD.deduplicate([ob(a), ob(b, units=("t2",))], NEAR)
    assert sorted(kept(values)) == sorted([a, b])
    assert not rep.merged[VD.CONTAINED] and not rep.merged[VD.TYPO]


def test_two_forms_the_system_returns_are_two_records():
    values, rep = VD.deduplicate([ob("Ceramic Coffee Mug Blue", in_output=True),
                                  ob("Ceramic Coffee Mug Blue Large", in_output=True, units=("t2",))], NEAR)
    assert len(values) == 2 and rep.kept_apart == {"contained: both forms the system's": 1}


def test_weight_is_distinct_tasks_over_every_variant_never_the_call_count():
    values, _ = VD.deduplicate([ob("Mira Okafor", units=("t1",), calls=50), ob("mira okafor", units=("t1", "t2"), calls=2),
                                ob("Yuki Sato", units=("t3", "t4", "t5"), calls=3)], FOLD)
    assert kept(values) == ["Yuki Sato", "mira okafor"]     # the spelling seen in more tasks
    assert [v.weight for v in values] == [3, 2] and values[1].calls == 52


def test_one_value_from_several_sources_is_one_value_with_all_sources():
    values, _ = VD.deduplicate([ob("Mira Okafor", source="argument:P.customer"),
                                ob("Mira Okafor", source="output:Desk/find_customer.labels", in_output=True)])
    assert len(values) == 1 and values[0].sources == ("argument:P.customer", "output:Desk/find_customer.labels")


# --- the cap keeps variety ------------------------------------------------------------------

def test_the_cap_keeps_a_share_of_a_long_tail_of_rare_long_values():
    frequent = [ob(f"Name{i}", units=tuple(f"t{j}" for j in range(5))) for i in range(300)]
    rare_long = [ob(f"Volume {i} of the collected letters of a northern lighthouse keeper", units=("x",))
                 for i in range(60)]
    assert VD.DedupRules().cap is None                                  # no cap unless the caller sets one
    rules = VD.DedupRules(cap=100, top_share=0.5, buckets=(1, 2, 4, 8))
    values, rep = VD.deduplicate([*frequent, *rare_long], rules)
    by_support = VD.rank(VD.deduplicate([*frequent, *rare_long])[0])[:100]
    assert not any(v.words > 8 for v in by_support)                   # top-N by weight alone cuts them all
    assert len(values) == 100 and sum(v.words > 8 for v in values) == 25
    assert sum(v.words == 1 for v in values) == 75                    # 50 by support, then round-robin
    assert rep.dropped["over cap"] == 260 and rep.after_cap == 100
    assert kept(values) == kept(VD.deduplicate([*reversed(rare_long), *frequent], rules)[0])   # deterministic


# --- links ----------------------------------------------------------------------------------

def _run(cmd, task, args, choices=None, passes=(), earlier=()):
    return {"cmd": cmd, "unit": f"{task}:{len(args)}:{sorted(args.items())}", "task": task, "args": args,
            "choices": choices or {}, "passes": [list(p) for p in passes], "earlier": [list(e) for e in earlier]}


def _kind_runs():
    runs = []
    for i in range(4):
        runs.append(_run("Desk/check_item", f"p{i}", {"name": f"prod{i}"}, {"kind": "product"},
                         [("name", "Desk/find_product.query")]))
        runs.append(_run("Desk/check_item", f"s{i}", {"name": f"store{i}"}, {"kind": "store"},
                         [("name", "Desk/find_store.query")]))
    return runs


REFUND = lid("Desk/refund.customer", "argument:Desk/find_customer.query")


def test_a_pass_through_link_needs_framework_evidence_and_the_callers_thresholds():
    runs = [_run("Desk/refund", f"t{i % 2}", {"customer": f"c{i}"}, passes=[("customer", "Desk/find_customer.query")])
            for i in range(4)]
    links = VL.derive_links(runs, {}, {}, callees=CALLEES, rules=RULES)
    assert [l.id for l in links.links] == [REFUND]
    assert links.links[0].evidence["runs"] == 4 and links.links[0].evidence["share"] == 1.0
    neutral = VL.derive_links(runs, {}, {}, callees=CALLEES)             # no thresholds: proposed with its counts
    assert not neutral.links and [l.id for l in neutral.proposed] == [REFUND]
    assert "no apply thresholds" in neutral.proposed[0].evidence["needs_confirmation"]
    unknown = VL.derive_links(runs, {}, {}, rules=RULES)                 # no framework evidence: only proposed
    assert not unknown.links and [l.status for l in unknown.proposed] == ["proposed"]
    few = VL.derive_links(runs[:2], {}, {}, callees=CALLEES, rules=RULES)
    assert not few.links and few.below_rules[0]["why"].startswith("runs 2")
    assert "Desk/refund.customer" in few.unsupported
    confirmed = VL.derive_links(runs[:2], {}, {}, confirmed=[REFUND])
    assert [l.status for l in confirmed.links] == ["confirmed"]
    rejected = VL.derive_links(runs, {}, {}, callees=CALLEES, rules=RULES, rejected=[REFUND])
    assert not rejected.links


def test_one_value_replayed_in_many_runs_is_not_independent_support():
    runs = [_run("Desk/refund", f"t{i}", {"customer": "same"}, passes=[("customer", "Desk/find_customer.query")])
            for i in range(9)]
    links = VL.derive_links(runs, {}, {}, callees=CALLEES, rules=RULES)
    assert not links.links and links.below_rules[0]["why"] == "values 1 < 2"


def test_a_value_passed_to_two_commands_in_the_same_runs_is_ambiguous_unless_confirmed():
    runs = [_run("Desk/price_check", f"t{i % 2}", {"item": f"r{i}"},
                 passes=[("item", "Desk/find_store.query"), ("item", "Desk/find_product.query")]) for i in range(4)]
    links = VL.derive_links(runs, {}, {}, callees=CALLEES, rules=RULES)
    assert not links.links
    assert sorted(b["why"] for b in links.below_rules) == [
        "ambiguous: the same runs pass it to argument:Desk/find_product.query",
        "ambiguous: the same runs pass it to argument:Desk/find_store.query"]
    confirmed = VL.derive_links(runs, {}, {}, callees=CALLEES, rules=RULES,
                                confirmed=[lid("Desk/price_check.item", "argument:Desk/find_store.query")])
    assert [(l.source, l.status) for l in confirmed.links] == [("argument:Desk/find_store.query", "confirmed")]


def test_an_argument_explained_by_different_parameters_per_choice_is_linked_per_choice():
    links = VL.derive_links(_kind_runs(), {}, {}, choice_args={"Desk/check_item": ["kind"]}, callees=CALLEES, rules=RULES)
    assert sorted(l.id for l in links.links) == sorted([
        lid("Desk/check_item.name", "argument:Desk/find_product.query", ("kind", ("product",))),
        lid("Desk/check_item.name", "argument:Desk/find_store.query", ("kind", ("store",)))])
    unconditional = VL.derive_links(_kind_runs(), {}, {}, callees=CALLEES, rules=RULES)   # no choice: neither reaches it
    assert not unconditional.links and len(unconditional.below_rules) == 2


def test_an_output_link_of_a_linked_parameter_is_a_source_of_the_planning_argument():
    runs = [_run("Desk/refund", f"t{i % 2}", {"customer": f"c{i}"}, passes=[("customer", "Desk/find_customer.query")])
            for i in range(4)]
    echo = {"Desk/find_customer.query": {"Desk/find_customer.labels": {
        "values": {"a", "b", "c"}, "units": {"u1", "u2", "u3"}, "tasks": {"t1", "t2"}, "rules": {"same_call"}}}}
    links = VL.derive_links(runs, echo, {"Desk/find_customer.query": {"a", "b", "c", "d"}}, callees=CALLEES, rules=RULES)
    assert not any(l.source.startswith("output:") for l in links.links)   # recorded evidence only: proposed
    out = next(l for l in links.proposed if l.source.startswith("output:"))
    assert out.via == "argument:Desk/find_customer.query" and out.rule == VL.OUTPUT_SAME_CALL
    assert out.evidence["share"] == 0.75


# --- the store: a retail desk ---------------------------------------------------------------

PRODUCTS = ["Garden Hose", "Desk Lamp", "Rain Jacket", "Coffee Grinder"]
STORES = ["North Mall Outlet", "Harbor Street Shop", "Airport Kiosk", "Lakeside Depot"]
CUSTOMERS = ["Mira Okafor", "Tomas Lind", "Yuki Sato", "Priya Nair"]
LONG_PRODUCT = "Heavy Duty Expandable Garden Hose With Brass Fittings And Reel"


class _CheckItem(BaseModel):
    name: str = Field(description="the thing's name", max_length=40)
    kind: Literal["product", "store"] = Field(description="what it is")


class _Refund(BaseModel):
    customer: str = Field(description="who is refunded")
    note: str = Field(default="", description="free text")


class _FindProduct(BaseModel):
    query: str = Field(description="a product's name")


class _FindStore(BaseModel):
    query: str = Field(description="a store's name", pattern=r"^[A-Z][A-Za-z ]+$")


class _FindCustomer(BaseModel):
    query: str = Field(description="a customer's name")
    tags: list[str] = Field(default_factory=list)


FIELDS = {"Desk/check_item": F.read_fields(_CheckItem), "Desk/refund": F.read_fields(_Refund),
          "Desk/find_product": F.read_fields(_FindProduct), "Desk/find_store": F.read_fields(_FindStore),
          "Desk/find_customer": F.read_fields(_FindCustomer)}


def _seed_first_half(s):
    for i, name in enumerate(PRODUCTS[:3]):            # plan runs, kind=product, three tasks (single-part turns)
        s.turn(f"tp{i}", [E("Desk/find_product", {"query": name}, {"product_skus": [f"sku-{i}"], "labels": [name]}),
                          E("Desk/check_item", {"name": name, "kind": "product"})], task=f"task_p{i}", day=1 + i)
    for i, name in enumerate(STORES[:3]):              # kind=store, split turns (the part number is stamped)
        s.turn(f"ts{i}", [E("Desk/find_store", {"query": name}, {"store_codes": [f"st-{i}"], "labels": [name]}, sub_task=1),
                          E("Desk/check_item", {"name": name, "kind": "store"}, sub_task=1),
                          E("Desk/find_product", {"query": "unrelated part"}, sub_task=2)], task=f"task_s{i}", day=1 + i)
    for i, person in enumerate(CUSTOMERS[:3]):
        s.turn(f"tc{i}", [E("Desk/find_customer", {"query": person},
                            {"customer_ids": [f"cu-{i}", f"cu-{i}-shop"], "labels": [person, f"{person} SHOP"]}),
                          E("Desk/refund", {"customer": person, "note": ""})], task=f"task_c{i}", day=1 + i)
        s.call(f"tg{i}", "Desk/find_customer", {"query": person, "tags": ["returning", person]}, task=f"task_c{i}",
               day=1 + i)
    for i, name in enumerate(PRODUCTS):                  # direct calls
        s.call(f"d{i}", "Desk/find_product", {"query": name}, task=f"task_d{i}", day=5)
    s.call("d9", "Desk/find_store", {"query": "lowercase store"}, task="task_d9", day=5)   # its own field refuses it
    s.call("d8", "Desk/find_product", {"query": LONG_PRODUCT}, task="task_d8", day=5)     # the planning field refuses it


def _seed_second_half(s):
    s.turn("tp9", [E("Desk/find_product", {"query": PRODUCTS[3]}, {"product_skus": ["sku-3"], "labels": [PRODUCTS[3]]}),
                   E("Desk/check_item", {"name": PRODUCTS[3], "kind": "product"})], task="task_p9", day=9)
    s.turn("ts9", [E("Desk/find_store", {"query": STORES[3]}, {"store_codes": ["st-3"], "labels": [STORES[3]]}),
                   E("Desk/check_item", {"name": STORES[3], "kind": "store"})], task="task_s9", day=9)
    s.call("tc9a", "Desk/find_customer", {"query": CUSTOMERS[3]}, task="task_c9", day=9)
    s.call("tc9b", "Desk/find_customer", {"query": "None"}, task="task_c9", day=9)           # the framework: not given
    s.call("tc9c", "Desk/find_customer", {"query": "&lt;UNKNOWN&gt;"}, task="task_c9", day=9)  # the marker
    s.call("tt", "Desk/find_customer", {"query": "Held Out Person"}, task="task_test", day=9)


@pytest.fixture
def full_store(tmp_path):
    path = tmp_path / "observability.sqlite3"
    s = Seeder(path)
    _seed_first_half(s)
    _seed_second_half(s)
    s.done()
    return str(path)


def _decl(fields=None, planning=("Desk/check_item", "Desk/refund"), outputs=None, confirmations=None):
    return H.Declarations.of(FIELDS if fields is None else fields, planning, callees=CALLEES, outputs=outputs,
                             confirmations=confirmations)


def _harvest(store, out, *, declarations=None, **kw):
    kw.setdefault("exclude", H.Exclusions.of(tasks=["task_test"]))
    kw.setdefault("link_rules", RULES)
    return H.harvest_store(store, out, declarations or _decl(), **kw)


def _values(run, command, arg):
    return values_of(run, command, arg)


def test_planning_arguments_are_linked_per_choice_and_their_pools_do_not_mix_kinds(full_store, tmp_path):
    run = _harvest(full_store, tmp_path / "out")
    ids = {l.id for l in run.links.links}
    assert lid("Desk/check_item.name", "argument:Desk/find_product.query", ("kind", ("product",))) in ids
    assert lid("Desk/check_item.name", "argument:Desk/find_store.query", ("kind", ("store",))) in ids
    assert REFUND in ids
    [cond] = run.harvest.conditional["Desk/check_item"]["name"]
    assert cond["on"] == "kind"
    assert {s.value for s in cond["values"]["product"]} == set(PRODUCTS) | {"unrelated part"}
    assert {s.value for s in cond["values"]["store"]} == set(STORES) | {"lowercase store"}
    assert LONG_PRODUCT in _values(run, "Desk/find_product", "query")
    # the plain list holds only what the argument itself was given: no other kind leaks in
    assert set(_values(run, "Desk/check_item", "name")) == set(PRODUCTS) | set(STORES)
    report = run.report["slots"]
    product, store = VL.slot_key("Desk/check_item.name", "kind", "product"), VL.slot_key("Desk/check_item.name", "kind", "store")
    assert report[product]["distinct"] == 5 and report[store]["distinct"] == 5
    assert report["Desk/find_store.query"]["dedup"]["dropped"]["refused by the field"] == 1
    assert report[product]["dedup"]["dropped"]["refused by the field"] == 1
    assert run.report["reads"]["planning_runs_of_a_part"] == 3 and run.report["reads"]["planning_runs_single_part"] == 8


def test_a_linked_value_enters_only_through_the_planning_arguments_own_field_and_sources_are_kept(full_store, tmp_path):
    labels = lid("Desk/refund.customer", "output:Desk/find_customer.labels")
    plain = _harvest(full_store, tmp_path / "plain")
    # the search's own result labels hold the same kind of thing (a same-call output link of the linked parameter):
    # recorded evidence only, so it is PROPOSED until the confirmations file confirms it
    assert labels in {l.id for l in plain.links.proposed} and labels not in {l.id for l in plain.links.links}
    assert not any(v.endswith(" SHOP") for v in _values(plain, "Desk/refund", "customer"))
    run = _harvest(full_store, tmp_path / "out", confirmations=H.Confirmations(confirmed=(labels,)))
    person = {s.value: s for s in run.harvest.arguments["Desk/refund"]["customer"]}
    assert labels in {l.id for l in run.links.links}
    assert set(person) == set(CUSTOMERS) | {f"{p} SHOP" for p in CUSTOMERS[:3]}   # "None" and the marker are not given
    assert "Held Out Person" not in person
    assert person["Mira Okafor"].sources == ("argument:Desk/find_customer.query", "argument:Desk/refund.customer",
                                             "output:Desk/find_customer.labels")
    assert person["Mira Okafor"].tasks == 1                        # one task, however many calls and sources
    assert run.harvest.only_in_excluded == {"Desk/find_customer.query": 1}
    assert "Mira Okafor" in _values(run, "Desk/find_customer", "query")   # one value in two arguments: both pools


def test_list_valued_arguments_give_one_value_per_element_with_the_source_noted(full_store, tmp_path):
    run = _harvest(full_store, tmp_path / "out")
    state = H.HarvestState.from_json((tmp_path / "out" / H.STATE_FILE).read_text())
    tags = state.arguments["Desk/find_customer"]["tags"]
    assert {r["value"] for r in tags.values()} == {"returning", *CUSTOMERS[:3]}
    assert all(r["element"] for r in tags.values())
    assert "tags" not in run.harvest.arguments.get("Desk/find_customer", {})       # not a slot the generator fills


class _FoundCustomers(BaseModel):
    """An Output whose two lists are the columns of one declared table (``ui.table``)."""
    customer_ids: list[str] = Field(default_factory=list, json_schema_extra={"ui": {"table": "found"}})
    labels: list[str] = Field(default_factory=list, json_schema_extra={"ui": {"table": "found"}})


def test_output_links_and_entity_grouping_when_execution_arguments_are_linked(full_store, tmp_path):
    link = lid("Desk/find_customer.query", "output:Desk/find_customer.labels")
    proposed = _harvest(full_store, tmp_path / "proposed", link_execution_arguments=True)
    assert link in {l.id for l in proposed.links.proposed}
    conf = H.Confirmations(confirmed=(link,), id_fields=frozenset({"Desk/find_customer.customer_ids"}))
    run = _harvest(full_store, tmp_path / "out", link_execution_arguments=True, confirmations=conf,
                   declarations=_decl(outputs={"Desk/find_customer": _FoundCustomers}))
    assert link in {l.id for l in run.links.links}
    query = {s.value: s for s in run.harvest.arguments["Desk/find_customer"]["query"]}
    assert "Mira Okafor SHOP" in query                               # its own id: its own record
    assert len([v for v in query if v.startswith("Mira Okafor")]) == 2


def test_harvesting_in_two_halves_gives_the_same_files_as_harvesting_once(tmp_path):
    path = tmp_path / "observability.sqlite3"
    s = Seeder(path)
    _seed_first_half(s)
    s.done()
    halves = tmp_path / "halves"
    first = _harvest(path, halves)
    assert not first.report["incremental"]
    s = Seeder(path, prefix="b")
    _seed_second_half(s)
    s.done()
    second = _harvest(path, halves)
    assert second.report["incremental"] and second.report["read"]["turns_tallied"] == 6
    _harvest(path, tmp_path / "once")
    for name in (H.HARVESTED_FILE, H.LINKS_FILE, H.STATE_FILE):
        assert (halves / name).read_text() == (tmp_path / "once" / name).read_text(), name
    assert second.report["slots"]["Desk/refund.customer"]["new"] == 1        # Priya Nair, through the applied link
    assert second.report["slots"]["Desk/find_customer.query"]["new"] == 1    # Priya Nair
    again = _harvest(path, halves)
    assert again.report["warnings"] == ["no new turn since the last harvest"] or \
        "no new turn since the last harvest" in again.report["warnings"]
    changed = _harvest(path, halves, exclude=H.Exclusions.of(tasks=["task_test", "task_c9"]))
    assert not changed.report["incremental"] and any("settings changed" in w for w in changed.report["warnings"])


def test_the_store_is_read_only_and_every_written_file_has_no_value_in_its_report(full_store, tmp_path):
    before = hashlib.sha256(Path(full_store).read_bytes()).hexdigest()
    run = _harvest(full_store, tmp_path / "out")
    assert hashlib.sha256(Path(full_store).read_bytes()).hexdigest() == before
    for name in (H.REPORT_FILE, H.LINKS_FILE, H.LINKS_MD_FILE, H.STATISTICS_FILE):
        text = (tmp_path / "out" / name).read_text()
        assert not any(v in text for v in [*PRODUCTS, *STORES, *CUSTOMERS]), name
    assert set(run.paths) == {H.HARVESTED_FILE, H.STATE_FILE, H.LINKS_FILE, H.REPORT_FILE, H.LINKS_MD_FILE,
                              H.STATISTICS_FILE}


def test_the_harvested_file_feeds_build_pool(full_store, tmp_path):
    _harvest(full_store, tmp_path / "out")
    loaded = H.Harvest.from_json((tmp_path / "out" / H.HARVESTED_FILE).read_text())
    assert loaded.version == H.HARVEST_VERSION
    fields = FIELDS["Desk/check_item"]
    pool = V.build_pool(fields, constraint_values=12, harvested=loaded.values_for("Desk/check_item"))
    V.merge_conditional(pool, H.harvested_conditional(fields, loaded.conditional_for("Desk/check_item")))
    assert {v.tier for v in pool.values["name"]} == {V.HARVESTED}
    on, lists = pool.conditional["name"]
    assert on == "kind" and {v.value for v in lists["store"]} == set(STORES) | {"lowercase store"}


class _OpenCustomer(BaseModel):
    customer_id: str = Field(description="id", pattern=r"^cu-\d(-shop)?$",
                             json_schema_extra={"from_command_output": "Desk/find_customer.customer_ids"})


def test_a_declared_source_feeds_an_execution_argument_without_derived_links(full_store, tmp_path):
    run = _harvest(full_store, tmp_path / "out",
                   declarations=_decl({**FIELDS, "Desk/open_customer": F.read_fields(_OpenCustomer)}))
    assert lid("Desk/open_customer.customer_id", "output:Desk/find_customer.customer_ids") in {l.id for l in run.links.links}
    assert set(_values(run, "Desk/open_customer", "customer_id")) == {"cu-0", "cu-0-shop", "cu-1", "cu-1-shop", "cu-2",
                                                                      "cu-2-shop"}


# --- containment: a search fragment and the full titles its call returned (proposed) -----------

TITLES = ["A field guide to northern mushrooms in late autumn",
          "Lighthouse keepers of the western islands",
          "Bread baking with ancient grains at home",
          "Small gardens for shaded city balconies"]
FRAGMENTS = ["northern mushrooms", "western islands", "ancient grains", "shaded city balconies"]
UNMATCHED = "Maps of the river delta before the flood"


class _Recommend(BaseModel):
    topic: str = Field(description="the topic exactly as the request writes it")


class _SearchTitles(BaseModel):
    filter: str = Field(description="words that narrow the catalogue by title")


def _seed_catalogue(s):
    """Plan runs pass the typed fragment to the catalogue filter, whose call returns the full titles
    (two per call: the matched one and another)."""
    for i, (fragment, title) in enumerate(zip(FRAGMENTS, TITLES)):
        other = TITLES[(i + 1) % len(TITLES)] if i < 3 else UNMATCHED
        s.turn(f"tc{i}", [E("Catalog/search_titles", {"filter": fragment},
                            {"book_codes": [f"b-{i}", f"b-x{i}"], "labels": [title, other]}),
                          E("Library/recommend", {"topic": fragment})], task=f"task_c{i}", day=1 + i)
    s.turn("tc9", [E("Catalog/search_titles", {"filter": "ab"}, {"book_codes": ["b-0"], "labels": [TITLES[0]]})],
           task="task_c9", day=6)   # too short to be a fragment under the rules below


CATALOGUE_FIELDS = {"Library/recommend": F.read_fields(_Recommend), "Catalog/search_titles": F.read_fields(_SearchTitles)}
TOPIC_LINK = lid("Library/recommend.topic", "output:Catalog/search_titles.labels")


@pytest.fixture
def catalogue_store(tmp_path):
    path = tmp_path / "observability.sqlite3"
    s = Seeder(path)
    _seed_catalogue(s)
    s.done()
    return str(path)


def _catalogue(store, out, *, confirmed_links=(), rejected_links=(), link_options=None, **kw):
    conf = H.Confirmations(confirmed=tuple(confirmed_links), rejected=tuple(rejected_links),
                           link_options=link_options or {})
    kw.setdefault("link_rules", RULES)
    return H.harvest_store(store, out, _decl(CATALOGUE_FIELDS, {"Library/recommend"}), confirmations=conf, **kw)


def test_a_fragment_inside_a_returned_title_proposes_a_contained_link_that_is_not_applied(catalogue_store, tmp_path):
    run = _catalogue(catalogue_store, tmp_path / "out")
    assert lid("Library/recommend.topic", "argument:Catalog/search_titles.filter") in {l.id for l in run.links.links}
    proposed = {l.id: l for l in run.links.proposed}
    assert TOPIC_LINK in proposed and TOPIC_LINK not in {l.id for l in run.links.links}
    link = proposed[TOPIC_LINK]
    assert link.rule == VL.CONTAINED and link.status == "proposed" and link.via == "argument:Catalog/search_titles.filter"
    assert link.evidence["values_explained"] == 4 and link.evidence["values_observed"] == 5   # "ab" is no fragment
    assert set(_values(run, "Library/recommend", "topic")) == set(FRAGMENTS) | {"ab"}   # the filter's values, no title
    assert run.report["links"]["proposed"] >= 1 and "contained proposed" in run.report["links"]["by_kind"]
    links_file = json.loads((tmp_path / "out" / H.LINKS_FILE).read_text())
    assert TOPIC_LINK in {l["id"] for l in links_file["proposed"]}
    every = _catalogue(catalogue_store, tmp_path / "neutral", link_rules=VL.LinkRules())    # every fragment counts
    assert next(l for l in every.links.proposed if l.id == TOPIC_LINK).evidence["values_observed"] == 5


def test_a_confirmed_contained_link_pools_every_title_of_the_field_or_only_the_matched_ones(catalogue_store, tmp_path):
    run = _catalogue(catalogue_store, tmp_path / "all", confirmed_links=[TOPIC_LINK])
    link = next(l for l in run.links.links if l.id == TOPIC_LINK)
    assert link.status == "confirmed" and link.rule == VL.CONTAINED
    topic = {s.value: s for s in run.harvest.arguments["Library/recommend"]["topic"]}
    assert set(topic) == set(TITLES) | {UNMATCHED} | set(FRAGMENTS) | {"ab"}
    assert topic[TITLES[0]].sources == ("output:Catalog/search_titles.labels",)
    matched = _catalogue(catalogue_store, tmp_path / "matched", confirmed_links=[TOPIC_LINK],
                         link_options={TOPIC_LINK: {"values": "matched"}})
    values = set(_values(matched, "Library/recommend", "topic"))
    assert set(TITLES) <= values and UNMATCHED not in values
    assert matched.report["slots"]["Library/recommend.topic"]["dedup"]["dropped"]["link option: not matched by a fragment"] == 1
    with pytest.raises(ValueError, match="values must be"):
        _catalogue(catalogue_store, tmp_path / "bad", link_options={TOPIC_LINK: {"values": "some"}})


def test_the_fragment_rules_are_link_rules(catalogue_store, tmp_path):
    strict = _catalogue(catalogue_store, tmp_path / "strict",
                        link_rules=dataclasses.replace(RULES, contained_min_tokens=3, contained_min_chars=99))
    assert TOPIC_LINK not in {l.id for l in strict.links.proposed}     # only 1 fragment has 3 tokens
    assert any(b["id"] == TOPIC_LINK and b["why"].startswith("runs 1 < 3") for b in strict.links.below_rules)
    rejected = _catalogue(catalogue_store, tmp_path / "rejected", rejected_links=[TOPIC_LINK])
    assert TOPIC_LINK not in {l.id for l in rejected.links.proposed}


# --- union of an ambiguous pair ---------------------------------------------------------------

def _twin_runs():
    return [_run("Desk/price_check", f"t{i % 2}", {"item": f"r{i}"},
                 passes=[("item", "Desk/find_store.query"), ("item", "Desk/find_product.query")]) for i in range(4)]


@pytest.mark.parametrize("accepted, kept, mark", [
    ({"argument:Desk/find_store.query", "argument:Desk/find_product.query"},
     ["argument:Desk/find_product.query", "argument:Desk/find_store.query"], VL.UNION),
    ({"argument:Desk/find_store.query"}, ["argument:Desk/find_store.query"], None),
    (set(), [], None),
])
def test_an_ambiguous_pair_is_settled_by_the_arguments_own_field(accepted, kept, mark):
    links = VL.derive_links(_twin_runs(), {}, {}, callees=CALLEES, rules=RULES,
                            accepts=lambda target, source: source in accepted)
    assert sorted(l.source for l in links.links) == kept
    assert all(l.mark == mark for l in links.links)
    if mark:
        assert links.links[0].evidence["field_accepts"] == kept
    if not kept:
        assert all(b["why"] == "ambiguous: the argument's field accepts neither source" for b in links.below_rules)
    off = VL.derive_links(_twin_runs(), {}, {}, callees=CALLEES, accepts=lambda t, s: True,
                          rules=dataclasses.replace(RULES, union=False))
    assert not off.links and all(b["why"].startswith("ambiguous: the same runs") for b in off.below_rules)


class _PriceCheck(BaseModel):
    item: str = Field(description="what to price", max_length=30)


def test_a_union_pools_both_sources_with_each_values_source_recorded(tmp_path):
    path = tmp_path / "observability.sqlite3"
    s = Seeder(path)
    names = ["Garden Hose", "Desk Lamp", "Airport Kiosk", "Rain Jacket"]
    for i, name in enumerate(names):
        s.turn(f"tu{i}", [E("Desk/find_store", {"query": name}, {"store_codes": [], "labels": []}),
                          E("Desk/find_product", {"query": name}, {"product_skus": [], "labels": []}),
                          E("Desk/price_check", {"item": name})], task=f"task_u{i}", day=1 + i)
    s.call("x1", "Desk/find_product", {"query": "Coffee Grinder"}, task="task_x1", day=7)
    s.call("x2", "Desk/find_store", {"query": "Lakeside Depot"}, task="task_x2", day=7)
    s.call("x3", "Desk/find_product", {"query": LONG_PRODUCT}, task="task_x3", day=7)     # the field refuses it
    s.done()
    fields = {"Desk/price_check": F.read_fields(_PriceCheck), "Desk/find_product": F.read_fields(_FindProduct),
              "Desk/find_store": F.read_fields(_FindStore)}
    run = H.harvest_store(path, tmp_path / "out", _decl(fields, {"Desk/price_check"}), link_rules=RULES)
    union = {l.source: l for l in run.links.links if l.target == "Desk/price_check.item"}
    assert set(union) == {"argument:Desk/find_product.query", "argument:Desk/find_store.query"}
    assert {l.mark for l in union.values()} == {VL.UNION} and run.report["links"]["union"] == 2
    item = {s.value: s for s in run.harvest.arguments["Desk/price_check"]["item"]}
    assert set(item) == set(names) | {"Coffee Grinder", "Lakeside Depot"}
    assert item["Coffee Grinder"].sources == ("argument:Desk/find_product.query",)
    assert item["Lakeside Depot"].sources == ("argument:Desk/find_store.query",)
    md = (tmp_path / "out" / H.LINKS_MD_FILE).read_text()
    assert md.count("| union |") == 2


# --- same kind of record: the id field a later step used ---------------------------------------

READERS = ["Mira Okafor", "Tomas Lind", "Yuki Sato", "Priya Nair"]


def _seed_mixed_search(s):
    """A search lists two kinds of record in parallel id/label pairs (books, and the members who borrowed them); the
    plan then opens an id of the FIRST kind; a marker field says each member row's membership."""
    for i, title in enumerate(READERS):
        s.turn(f"tm{i}", [
            E("Catalog/find_any", {"query": title},
              {"book_uids": [f"b-{i}", f"b-{i}b"], "labels": [title, f"{title} Abridged"],
               "member_uids": [f"m-{i}", f"m-{i}s"], "member_labels": [f"adult {title}", f"junior {title}"],
               "member_kinds": ["adult", "junior"]}),
            E("Catalog/open_book", {"book_uid": f"b-{i}"}, {"book_uid": f"b-{i}", "label": title}),
            E("Library/renew", {"title": title})], task=f"task_m{i}", day=1 + i)


class _Renew(BaseModel):
    title: str = Field(description="what is renewed")


class _Query(BaseModel):
    query: str = Field(description="a name")


MIXED_FIELDS = {"Library/renew": F.read_fields(_Renew), "Catalog/find_any": F.read_fields(_Query)}


class _FoundAny(BaseModel):
    """Two declared tables: books (id and label) and members (id, label and kind)."""
    book_uids: list[str] = Field(default_factory=list, json_schema_extra={"ui": {"table": "books"}})
    labels: list[str] = Field(default_factory=list, json_schema_extra={"ui": {"table": "books"}})
    member_uids: list[str] = Field(default_factory=list, json_schema_extra={"ui": {"table": "members"}})
    member_labels: list[str] = Field(default_factory=list, json_schema_extra={"ui": {"table": "members"}})
    member_kinds: list[str] = Field(default_factory=list, json_schema_extra={"ui": {"table": "members"}})


MIXED_IDS = frozenset({"Catalog/find_any.book_uids", "Catalog/find_any.member_uids"})   # confirmed id fields


def _mixed(store, out, *, confirmed=(), link_options=None, marker_fields=()):
    conf = H.Confirmations(confirmed=tuple(confirmed), link_options=link_options or {}, id_fields=MIXED_IDS,
                           marker_fields=frozenset(marker_fields))
    return H.harvest_store(store, out, _decl(MIXED_FIELDS, {"Library/renew"}, outputs={"Catalog/find_any": _FoundAny}),
                           confirmations=conf, link_rules=RULES)


@pytest.fixture
def mixed_store(tmp_path):
    path = tmp_path / "observability.sqlite3"
    s = Seeder(path)
    _seed_mixed_search(s)
    s.done()
    return str(path)


def test_an_output_link_takes_only_the_label_field_paired_with_the_id_field_later_steps_used(mixed_store, tmp_path):
    labels = lid("Library/renew.title", "output:Catalog/find_any.labels")
    proposed = {l.id: l for l in _mixed(mixed_store, tmp_path / "proposed").links.proposed}
    assert proposed[labels].evidence["kind"]["verdict"] == "same kind"       # proposed, with its same-kind evidence
    run = _mixed(mixed_store, tmp_path / "out", confirmed=[labels])
    ids = {l.id: l for l in run.links.links}
    assert labels in ids
    assert lid("Library/renew.title", "output:Catalog/find_any.member_labels") not in ids
    assert set(_values(run, "Library/renew", "title")) == set(READERS) | {f"{p} Abridged" for p in READERS}
    why, kind = VL.kind_check("Catalog/find_any.query", "Catalog/find_any.member_labels", {
        "Catalog/find_any.member_labels": "Catalog/find_any.member_uids"},
        {"Catalog/find_any.query": {"Catalog/find_any.book_uids": 4}}, VL.LinkRules())
    assert why.startswith("another kind") and kind["verdict"] == "another kind"
    no_evidence = VL.kind_check("Catalog/find_any.query", "Catalog/find_any.labels", {}, {}, VL.LinkRules())
    assert no_evidence == (None, {"verdict": "no evidence", "uid_field": None})


def test_exclude_options_drop_unused_rows_marked_rows_and_whole_fields(mixed_store, tmp_path):
    target = "Library/renew.title"
    labels = lid(target, "output:Catalog/find_any.labels")
    unused = _mixed(mixed_store, tmp_path / "unused", confirmed=[labels],
                    link_options={target: {"exclude": {"unused_rows": True}}})
    assert set(_values(unused, "Library/renew", "title")) == set(READERS)       # the "Abridged" rows were never opened
    assert unused.report["slots"][target]["dedup"]["dropped"]["link option: row no later step used"] == 4
    fields = _mixed(mixed_store, tmp_path / "fields", confirmed=[labels],
                    link_options={target: {"exclude": {"fields": ["Catalog/find_any.labels"]}}})
    assert set(_values(fields, "Library/renew", "title")) == set(READERS)       # the argument's own values only
    link = lid(target, "output:Catalog/find_any.member_labels")
    marked = _mixed(mixed_store, tmp_path / "marked", confirmed=[link], marker_fields=["Catalog/find_any.member_kinds"],
                    link_options={link: {"exclude": {"marker": {"field": "member_kinds", "values": ["junior"]}}}})
    values = set(_values(marked, "Library/renew", "title"))
    assert {f"adult {p}" for p in READERS} <= values and not any(v.startswith("junior ") for v in values)
    with pytest.raises(ValueError, match="unknown exclude keys"):
        _mixed(mixed_store, tmp_path / "bad", link_options={target: {"exclude": {"rows": 1}}})


# --- the reviewable rendering ------------------------------------------------------------------

def test_the_markdown_rendering_names_kinds_statuses_evidence_and_contributions_never_a_value(catalogue_store, tmp_path):
    run = _catalogue(catalogue_store, tmp_path / "out")
    md = (tmp_path / "out" / H.LINKS_MD_FILE).read_text()
    assert md == VL.render_markdown(run.links, slots=run.report["slots"], commands=["Library/recommend"])
    assert md.startswith("## `Library/recommend`")
    assert "| `topic` | pass-through |  | `Catalog/search_titles.filter` | 4 | 4 | 4 of 4 | 1.0 | applied | 5 |" in md
    assert "| `topic` | contained |  | `Catalog/search_titles` Output `labels` (via `Catalog/search_titles.filter`) |" in md
    assert "| proposed |" in md and TOPIC_LINK in md
    assert not any(v.lower() in md.lower() for v in [*TITLES, *FRAGMENTS, UNMATCHED])
    links = VL.derive_links(
        _kind_runs() + _twin_runs() + [_run("Desk/refund", "t0", {"customer": "p"}, passes=[])],
        {}, {}, choice_args={"Desk/check_item": ["kind"]}, declared={"Desk/refund.customer": ["Desk/find_customer.labels"]},
        callees=CALLEES, rules=RULES,
        rejected=[lid("Desk/check_item.name", "argument:Desk/find_customer.query", ("kind", ("product",)))])
    text = VL.render_markdown(links)
    assert [line for line in text.splitlines() if line.startswith("## ")] == [
        "## `Desk/check_item`", "## `Desk/price_check`", "## `Desk/refund`"]
    assert "| `name` | pass-through | kind = product | `Desk/find_product.query` | 4 | 4 | 4 of 4 | 1.0 | applied |" in text
    assert "ambiguous: the same runs pass it to argument:Desk/find_product.query" in text
    assert "| rejected |" in text and "| declared |" in text
    assert ("No applied link:\n\n- `item`: no source reached the rules (2 pass-through candidates, 4 distinct values in "
            "4 runs)") in text
    assert text == VL.render_markdown(VL.LinkSet(list(reversed(links.links)), list(reversed(links.below_rules)),
                                                 links.rejected, links.unsupported, links.rules))


# --- a turn that was open at one harvest and ended before the next ------------------------------

def test_a_suspended_turn_completed_later_is_counted_once_and_parts_equal_once(tmp_path):
    path = tmp_path / "observability.sqlite3"
    s = Seeder(path)
    _seed_first_half(s)
    s.turn("ts", [E("Desk/find_customer", {"query": "Mira Okafor"},
                    {"customer_ids": ["cu-0"], "labels": ["Mira Okafor"]})],
           task="task_s", day=4, status=fastworkflow.TurnStatus.AWAITING_USER)
    s.done()
    parts = tmp_path / "parts"
    first = _harvest(path, parts)
    assert first.report["read"]["turns_open"] == 1
    state = H.HarvestState.from_json((parts / H.STATE_FILE).read_text())
    assert H._hid("turn", "ts") not in state.done
    assert "Mira Okafor" in _values(first, "Desk/find_customer", "query")     # the open turn is in this harvest's files
    s = Seeder(path, prefix="b")      # the same turn row completes, with one more step and the plan's entry
    s.turn("ts", [E("Desk/find_customer", {"query": "Mira Okafor"}, {"customer_ids": ["cu-0"], "labels": ["Mira Okafor"]}),
                  E("Desk/find_customer", {"query": "Yuki Sato"}, {"customer_ids": ["cu-2"], "labels": ["Yuki Sato"]}),
                  E("Desk/refund", {"customer": "Yuki Sato", "note": ""})], task="task_s", day=4)
    s.done()
    second = _harvest(path, parts)
    assert second.report["read"]["turns_tallied"] == 1 and "turns_open" not in second.report["read"]
    assert "no new turn since the last harvest" not in second.report["warnings"]
    _harvest(path, tmp_path / "once")
    for name in (H.HARVESTED_FILE, H.LINKS_FILE, H.STATE_FILE):
        assert (parts / name).read_text() == (tmp_path / "once" / name).read_text(), name
    rec = H.HarvestState.from_json((parts / H.STATE_FILE).read_text()).outputs["Desk/find_customer.labels"]
    assert rec[H._vkey("Mira Okafor")]["calls"] == 2       # the first half's turn and this one: not three
    assert obs.SCHEMA_VERSION == H.StoreReader(path).schema_version
