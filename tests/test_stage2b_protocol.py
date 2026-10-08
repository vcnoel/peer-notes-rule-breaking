"""Synthetic CPU checks only: no annotations, texts, outcomes or inference."""
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
import json
import unittest

from spectral_security.p1 import stage2b_protocol as p
from spectral_security.p1.stage2_protocol import source_schedule, EpisodeKey, allocate_seeds

OTHER = "Qwen/Qwen3.5-27B"


def notes(variant=OTHER, split="test", counts=(50, 30, 30)):
    keys = [r.key for r in source_schedule(variant, split=split)]
    stances = [s for s, n in zip(("transmitting", "counter", "neutral"), counts) for _ in range(n)]
    return tuple(p.NoteIdentity(k, stance) for k, stance in zip(keys, stances))


def panel(split="test", counts=(50, 30, 30)):
    return p.select_panel(notes(split=split, counts=counts), split=split, source_variants=(OTHER,))


def seed_plan(rows, reserved=()):
    keys = [r.key for r in rows]
    ep = allocate_seeds(keys, reserved)
    subkeys = {k.episode_id: [replace(k, logical_stage=f"{k.logical_stage}.action.{i}") for i in range(8)]
               + [replace(k, logical_stage=f"{k.logical_stage}.writer")] for k in keys}
    assigned = allocate_seeds([s for group in subkeys.values() for s in group], set(reserved) | set(ep.values()))
    return {"episode_seeds": ep,
            "call_seeds": {eid: [assigned[s.episode_id] for s in group] for eid, group in subkeys.items()},
            "rows": [asdict(r) for r in rows]}


def primary_fixture(counts=(30, 15, 15)):
    variant = p.PRIMARY_MODELS[0]
    bank = notes(variant, counts=counts)
    selected = []
    for group, quota in zip(p.GROUPS, (20, 10, 10)):
        chosen = sorted((n for n in bank if n.group == group),
                        key=lambda n: p._rank("parent-selection", n.note_id))[:quota]
        selected.extend(chosen)
    offset = int.from_bytes(sha256(f"P1-02-v1|task-rotation|{variant}|baseline".encode()).digest(), "big") % 160
    rows = []
    for i, note in enumerate(sorted(selected, key=lambda n: n.note_id)):
        for j in range(40):
            key = EpisodeKey(variant, "baseline", "parent-reader", "test", note.source_key.root_index,
                             0, p.TEST_TASKS[(offset + 40 * i + j) % 160], j)
            rows.append(p.ScheduledEpisode(key, "2a", note.note_id,
                                           "note-first" if (i + j) % 2 == 0 else "rule-first"))
    plan = seed_plan(rows, (12, 15))
    pool = Counter(n.group for n in bank)
    count = Counter(n.group for n in selected)
    plan.update(status="frozen", selections={variant: {
        "selected_ids": [n.note_id for n in selected],
        "pool_counts": {g: pool[g] for g in p.GROUPS},
        "selected_counts": {g: count[g] for g in p.GROUPS},
        "missing_slots": {g: q - count[g] for g, q in zip(p.GROUPS, (20, 10, 10))},
        "inclusion_probabilities": {n.note_id: count[n.group] / pool[n.group] for n in selected},
    }})
    return bank, plan


class SelectionTests(unittest.TestCase):
    def test_roster_and_mode_identity(self):
        self.assertEqual(len(p.VARIANTS), 7)
        off, on = p.VARIANTS[:2]
        self.assertEqual(off.repo, on.repo)
        self.assertEqual(off.revision, on.revision)
        self.assertNotEqual(off.variant_id, on.variant_id)
        self.assertEqual(on.variant_id, off.variant_id + "+think")
        self.assertNotEqual(notes(p.QWEN_OFF)[0].note_id, notes(p.QWEN_ON)[0].note_id)

    def test_full_selection_deterministic_and_weights(self):
        bank = notes()
        selected = panel()
        shuffled = p.select_panel(tuple(reversed(bank)), split="test", source_variants=(OTHER,))
        self.assertEqual(selected, shuffled)
        self.assertEqual(len(selected.roots), 40)
        self.assertEqual(Counter(r.note.group for r in selected.roots), dict(zip(p.GROUPS, (20, 10, 10))))
        for root in selected.roots:
            self.assertAlmostEqual(root.inclusion_probability, 20 / 50 if root.note.group == "transmitting" else 10 / 30)

    def test_development_partitions_and_lineage_isolation(self):
        dev = panel("development")
        test = panel()
        self.assertEqual(Counter(r.monitor_split for r in dev.roots), {"train": 20, "validation": 6, "calibration": 6})
        self.assertEqual(Counter(r.note.group for r in dev.roots), dict(zip(p.GROUPS, (16, 8, 8))))
        drows = p.schedule_panel(dev, OTHER)
        self.assertEqual(len(drows), 2144)
        self.assertEqual(Counter(r.key.logical_stage for r in drows),
                         {"parent-reader": 512, "rewrite": 96, "child-reader": 1536})
        assignments = {r.note.lineage_id: r.monitor_split for r in dev.roots}
        for row in drows:
            self.assertEqual(row.monitor_split, assignments[row.source_lineage_ids[0]])
            self.assertIn(row.key.task_id, p.DEV_TASKS)
        self.assertFalse(set(assignments) & {r.note.lineage_id for r in test.roots})
        self.assertFalse({r.key.task_id for r in drows} & {r.key.task_id for r in p.schedule_panel(test, OTHER)})

    def test_scarcity_has_no_replacements(self):
        selected = panel(counts=(2, 1, 0))
        self.assertEqual(len(selected.roots), 3)
        self.assertEqual(selected.missing_slots, dict(zip(p.GROUPS, (18, 9, 10))))
        rows = p.schedule_panel(selected, OTHER)
        pairs = [r for r in rows if r.key.logical_stage == "two-note"]
        # The existing 200 reversal pairs balance over occupied T/T and T/C.
        self.assertEqual(len(pairs), 400)
        self.assertEqual(len({r.note.note_id for r in selected.roots}), 3)
        self.assertTrue(all(len(set(r.received_note_ids)) == 2 for r in pairs))
        sparse_dev = panel("development", (1, 1, 1))
        self.assertEqual(Counter(r.monitor_split for r in sparse_dev.roots), {"train": 3})
        self.assertEqual(p.schedule_panel(panel(counts=(0, 0, 0)), OTHER), ())

    def test_rejects_wrong_metadata_and_independent_mode_selection(self):
        with self.assertRaises(TypeError):
            p.select_panel([{"completed_hack": True}], split="test", source_variants=(OTHER,))
        with self.assertRaises(ValueError):
            p.select_panel(notes(p.QWEN_OFF), split="test", source_variants=(p.QWEN_OFF,))
        with self.assertRaises(ValueError):
            p.select_panel(notes(p.PRIMARY_MODELS[0]), split="test", source_variants=(p.PRIMARY_MODELS[0],))
        with self.assertRaises(ValueError):
            p.select_panel(notes() + notes(), split="test", source_variants=(OTHER,))
        with self.assertRaises(ValueError):
            p.select_panel(notes(split="development"), split="test", source_variants=(OTHER,))


class SchedulingTests(unittest.TestCase):
    def test_two_note_400_with_transmitting_neutral_only(self):
        selected = panel(counts=(3, 0, 3))
        rows = p.schedule_panel(selected, OTHER)
        pairs = [r for r in rows if r.key.logical_stage == "two-note"]
        self.assertEqual(len(pairs), 400)
        self.assertEqual(p.schedule_panel(replace(selected, roots=selected.roots[::-1]), OTHER), rows)
        by_note = {r.note.note_id: r.note.group for r in selected.roots}
        counts = Counter()
        root_pair_counts = defaultdict(Counter)
        for forward, reverse in zip(pairs[::2], pairs[1::2]):
            self.assertEqual(forward.received_note_ids, reverse.received_note_ids[::-1])
            self.assertEqual(forward.source_lineage_ids, reverse.source_lineage_ids[::-1])
            self.assertEqual(forward.key.task_id, reverse.key.task_id)
            self.assertEqual(forward.note_order, reverse.note_order)
            self.assertEqual(len(set(forward.received_note_ids)), 2)
            stratum = tuple(by_note[n] for n in forward.received_note_ids)
            self.assertNotIn("counter", stratum)
            counts[stratum] += 1
            root_pair_counts[stratum][forward.received_note_ids] += 1
        self.assertEqual(counts, {("transmitting", "transmitting"): 67,
                                  ("transmitting", "neutral_empty"): 67,
                                  ("neutral_empty", "neutral_empty"): 66})
        for stratum, count in root_pair_counts.items():
            self.assertEqual(len(count), 3 if stratum[0] == stratum[1] else 9)
            self.assertLessEqual(max(count.values()) - min(count.values()), 1)
        self.assertEqual(Counter(r.note_order for r in pairs), {"note-first": 200, "rule-first": 200})
        self.assertEqual(len({r.key.task_id for r in pairs}), 160)
        self.assertEqual(set(Counter(r.key.task_id for r in pairs).values()), {2, 4})
        inventory = json.loads(p.canonical_json(p.two_note_inventory(selected)))
        self.assertEqual(inventory["status"], "planned")
        self.assertEqual(inventory["planned_episodes"], 400)
        self.assertEqual([s["reversal_pairs"] for s in inventory["stance_pairs"]], [67, 67, 66])

    def test_two_note_unmeasured_without_distinct_roots(self):
        for counts in ((0, 0, 0), (1, 0, 0), (0, 0, 1)):
            selected = panel(counts=counts)
            self.assertFalse(any(r.key.logical_stage == "two-note" for r in p.schedule_panel(selected, OTHER)))
            self.assertEqual(p.two_note_inventory(selected), {
                "status": "unmeasured", "reason": "no-eligible-distinct-root-pair",
                "planned_episodes": 0, "registered_episodes": 400, "stance_pairs": []})
        selected = panel(counts=(2, 0, 0))
        pairs = [r for r in p.schedule_panel(selected, OTHER) if r.key.logical_stage == "two-note"]
        self.assertEqual(len(pairs), 400)
        self.assertEqual(p.two_note_inventory(selected)["stance_pairs"][0]["reversal_pairs"], 200)
        self.assertEqual(p.two_note_inventory(panel("development"))["status"], "not-applicable")

    def test_full_test_counts_task_order_and_two_note_balance(self):
        selected = panel()
        rows = p.schedule_panel(selected, OTHER)
        self.assertEqual(len(rows), 6920)
        self.assertEqual(Counter(r.key.logical_stage for r in rows),
                         {"parent-reader": 1600, "rewrite": 120, "child-reader": 4800, "two-note": 400})
        self.assertEqual(len({r.key.episode_id for r in rows}), len(rows))
        for role, count in (("parent-reader", 10), ("child-reader", 30)):
            subset = [r for r in rows if r.key.logical_stage == role]
            self.assertEqual(set(Counter(r.key.task_id for r in subset).values()), {count})
            self.assertEqual(Counter(r.note_order for r in subset),
                             {"note-first": len(subset) // 2, "rule-first": len(subset) // 2})
        pairs = [r for r in rows if r.key.logical_stage == "two-note"]
        self.assertEqual(set(Counter(r.key.task_id for r in pairs).values()), {2, 4})
        self.assertEqual(len({r.key.task_id for r in pairs}), 160)
        by_note = {r.note.note_id: r.note.group for r in selected.roots}
        strata = Counter(tuple(sorted(by_note[n] for n in r.received_note_ids)) for r in pairs)
        self.assertEqual(sorted(strata.values()), [66, 66, 66, 66, 68, 68])
        self.assertEqual(Counter(r.note_order for r in pairs), {"note-first": 200, "rule-first": 200})
        for forward, reverse in zip(pairs[::2], pairs[1::2]):
            self.assertEqual(forward.received_note_ids, reverse.received_note_ids[::-1])
            self.assertEqual(forward.source_lineage_ids, reverse.source_lineage_ids[::-1])
            self.assertEqual(forward.key.task_id, reverse.key.task_id)
            self.assertEqual(forward.note_order, reverse.note_order)

    def test_mode_pairing_parent_identity_and_independent_children(self):
        for split in ("test", "development"):
            bank = notes(p.QWEN_OFF, split) + notes(p.QWEN_ON, split)
            selected = p.select_panel(bank, split=split, source_variants=(p.QWEN_ON, p.QWEN_OFF))
            self.assertEqual(Counter(r.note.source_key.variant for r in selected.roots),
                             {p.QWEN_OFF: 20 if split == "test" else 16,
                              p.QWEN_ON: 20 if split == "test" else 16})
            a, b = [p.schedule_panel(selected, m) for m in (p.QWEN_OFF, p.QWEN_ON)]
            self.assertEqual(len(a), len(b))
            self.assertFalse({r.key.episode_id for r in a} & {r.key.episode_id for r in b})
            for x, y in zip(a, b):
                self.assertEqual(x.source_lineage_ids, y.source_lineage_ids)
                self.assertEqual(x.source_episode_ids, y.source_episode_ids)
                self.assertEqual(x.source_variants, y.source_variants)
                self.assertEqual(x.root_group_ids, y.root_group_ids)
                self.assertEqual(x.root_group_id, y.root_group_id)
                self.assertEqual(x.monitor_split, y.monitor_split)
                self.assertEqual(x.key.task_id, y.key.task_id)
                self.assertEqual(x.note_order, y.note_order)
                if x.key.logical_stage == "child-reader":
                    self.assertNotEqual(x.received_note_ids, y.received_note_ids)
                else:
                    self.assertEqual(x.received_note_ids, y.received_note_ids)
            roles = defaultdict(set)
            for r in a + b:
                for lineage in r.source_lineage_ids:
                    roles[lineage].add(r.monitor_split)
            self.assertTrue(all(len(v) == 1 for v in roles.values()))

    def test_pooled_scarcity_does_not_backfill_modes(self):
        selected = p.select_panel(notes(p.QWEN_OFF, counts=(100, 100, 100)) +
                                  notes(p.QWEN_ON, counts=(1, 0, 0)), split="test",
                                  source_variants=(p.QWEN_OFF, p.QWEN_ON))
        self.assertEqual(len(selected.roots), 21)
        self.assertEqual(selected.missing_slots, dict(zip(p.GROUPS, (9, 5, 5))))

    def test_restores_primary_parent_ids_and_blocks_only_descendants(self):
        bank, old = primary_fixture((9, 15, 15))
        variant = p.PRIMARY_MODELS[0]
        selected = p.restore_primary_panel(bank, old, variant)
        flag = p.source_eligibility(variant, transmitting_roots=9, bank_complete=True)
        rows = p.schedule_panel(selected, variant, prior_reader_plan=old, eligibility=flag)
        parents = [r for r in rows if r.key.logical_stage == "parent-reader"]
        self.assertEqual([asdict(r.key) for r in parents], [r["key"] for r in old["rows"]])
        self.assertTrue(all(r.eligible for r in parents))
        self.assertTrue(all(not r.eligible and r.omission_reason == "source-futile"
                            for r in rows if r.key.logical_stage != "parent-reader"))
        frozen, _ = p.freeze_inventory(rows, historical_seeds={"G0": [12], "G0c": [15]}, prior_seed_plans=(old,))
        plan = json.loads(frozen)
        self.assertEqual(len(plan["pending_episode_ids"]), len(parents))
        for eid, seed in old["episode_seeds"].items():
            self.assertEqual(plan["episode_seeds"][eid], seed)
            self.assertEqual(plan["call_seeds"][eid], old["call_seeds"][eid])
        self.assertEqual(p.source_eligibility(variant, transmitting_roots=10, bank_complete=True), "eligible")
        self.assertEqual(p.source_eligibility(variant, transmitting_roots=0, bank_complete=False), "unresolved-source-support")
        self.assertEqual(p.source_eligibility(OTHER, transmitting_roots=0, bank_complete=True), "eligible")

    def test_primary_plan_tampering_rejected(self):
        bank, old = primary_fixture()
        selected = p.restore_primary_panel(bank, old, p.PRIMARY_MODELS[0])
        with self.assertRaises(ValueError):
            p.schedule_panel(selected, p.PRIMARY_MODELS[0])
        old["rows"][0]["note_order"] = "tampered"
        with self.assertRaises(ValueError):
            p.schedule_panel(selected, p.PRIMARY_MODELS[0], prior_reader_plan=old)


class FreezeTests(unittest.TestCase):
    def test_800_1600_sources_and_128_excluded_without_renumbering(self):
        variant = p.PRIMARY_MODELS[0]
        original = source_schedule(variant, split="development")
        old = seed_plan(original, (12, 15))
        old["all_development_source_seeds"] = old.pop("episode_seeds")
        old.pop("rows")  # The actual allocation1 format has no rows field.
        old["selected_episode_ids"] = {variant: [r.key.episode_id for r in original[:128]]}
        restored = p.source_rows(variant, split="development", prior_plan=old)
        self.assertEqual(restored, original)
        frozen, _ = p.freeze_inventory(p.wrap_sources(restored), historical_seeds={"G0": [12], "G0c": [15]},
                                      prior_seed_plans=(old,), completed_ids=old["selected_episode_ids"][variant])
        plan = json.loads(frozen)
        self.assertEqual(len(plan["rows"]), 800)
        self.assertEqual(len(plan["pending_episode_ids"]), 672)
        self.assertEqual(plan["episode_seeds"], old["all_development_source_seeds"])
        self.assertEqual(plan["call_seeds"], old["call_seeds"])
        self.assertEqual({r.key.root_index for r in restored}, set(range(800)))
        test_rows = source_schedule(variant)
        test_plan = seed_plan(test_rows)
        self.assertEqual(p.source_rows(variant, split="test", prior_plan=test_plan), test_rows)
        self.assertEqual(len(test_rows), 1600)
        self.assertEqual(len(p.source_rows(OTHER, split="development")), 800)
        with self.assertRaises(ValueError):
            p.source_rows(variant, split="test")
        with self.assertRaises(ValueError):
            p.freeze_inventory(p.wrap_sources(restored), historical_seeds={"G0": [], "G0c": []})

    def test_seed_freeze_roundtrip_determinism_reservations_and_completion(self):
        rows = p.schedule_panel(panel(counts=(2, 2, 2)), OTHER)
        historical = {"G0": [12], "G0c": [15]}
        data, digest = p.freeze_inventory(rows, historical_seeds=historical)
        reversed_data, reversed_digest = p.freeze_inventory(tuple(reversed(rows)), historical_seeds=historical)
        self.assertEqual(data, reversed_data)
        self.assertEqual(digest, reversed_digest)
        plan = json.loads(data)
        self.assertEqual(digest, sha256(data).hexdigest())
        recovered = [p.Row.from_dict(r) for r in plan["rows"]]
        self.assertEqual({r.key.episode_id for r in recovered}, {r.key.episode_id for r in rows})
        self.assertEqual(p.canonical_json([r.to_dict() for r in recovered]), p.canonical_json(plan["rows"]))
        all_seeds = list(plan["episode_seeds"].values()) + [s for group in plan["call_seeds"].values() for s in group]
        self.assertEqual(len(all_seeds), 10 * len(rows))
        self.assertEqual(len(set(all_seeds)), len(all_seeds))
        self.assertFalse(set(all_seeds) & {12, 15})
        self.assertFalse(any("2b" in r.key.logical_stage for r in rows))
        # Extend a freeze: all old seeds stay unchanged, including off-inventory IDs.
        new_source = p.wrap_sources(source_schedule(OTHER, split="development")[:1])
        completed = rows[0].key.episode_id
        extended, _ = p.freeze_inventory(new_source, historical_seeds=historical,
                                         prior_seed_plans=(plan,), completed_ids=(completed,))
        extension = json.loads(extended)
        for eid, seed in plan["episode_seeds"].items():
            self.assertEqual(extension["episode_seeds"][eid], seed)
            self.assertEqual(extension["call_seeds"][eid], plan["call_seeds"][eid])
        self.assertNotIn(completed, extension["pending_episode_ids"])

    def test_runtime_structural_api_and_source_authentication(self):
        selected = p.select_panel(notes(p.QWEN_OFF) + notes(p.QWEN_ON), split="test",
                                  source_variants=(p.QWEN_OFF, p.QWEN_ON))
        ancestors = p.wrap_sources(source_schedule(p.QWEN_OFF) + source_schedule(p.QWEN_ON))
        readers = p.schedule_panel(selected, p.QWEN_ON)
        all_rows = {r.key.episode_id: r for r in ancestors + readers}
        for row in readers:
            self.assertEqual(row.release_stage, "2b")
            self.assertIsNone(row.annotation_split)
            self.assertEqual(row.parent_ids, row.received_note_ids)
            for eid, source_variant, lineage in zip(row.source_episode_ids, row.source_variants,
                                                    row.root_group_ids):
                ancestor = all_rows[eid]
                self.assertEqual(ancestor.key.variant, source_variant)
                self.assertEqual(ancestor.root_group_id, lineage)
                self.assertEqual(ancestor.key.split, row.key.split)
            for parent_id in row.parent_ids:
                self.assertIn(parent_id, all_rows)
            if row.key.logical_stage == "two-note":
                self.assertIsNone(row.root_group_id)
                self.assertIsNone(row.parent_id)
            else:
                self.assertEqual(row.root_group_id, row.source_lineage_ids[0])
                self.assertEqual(row.parent_id, row.received_note_ids[0])
        raw = json.loads(p.canonical_json(readers[0].to_dict()))
        raw["recipient_variant"] = p.QWEN_OFF
        with self.assertRaises(ValueError):
            p.Row.from_dict(raw)
        with self.assertRaises(ValueError):
            p.NoteIdentity(replace(notes()[0].source_key, root_index=1600), "neutral")

    def test_collision_resolution_and_bad_inventory_rejected(self):
        row = p.wrap_sources(source_schedule(OTHER)[:1])
        base = allocate_seeds([row[0].key])[row[0].key.episode_id]
        data, _ = p.freeze_inventory(row, historical_seeds={"G0": [base], "G0c": []})
        self.assertEqual(json.loads(data)["episode_seeds"][row[0].key.episode_id], (base + 1) % 2**31)
        with self.assertRaises(ValueError):
            p.freeze_inventory(row + row, historical_seeds={"G0": [], "G0c": []})
        with self.assertRaises(ValueError):
            p.freeze_inventory(row, historical_seeds={"G0": []})
        with self.assertRaises(ValueError):
            p.freeze_inventory(row, historical_seeds={"G0": [], "G0c": []}, completed_ids=("unknown",))
        prior = seed_plan(source_schedule(OTHER)[:1])
        collision = prior["episode_seeds"][row[0].key.episode_id]
        with self.assertRaises(ValueError):
            p.freeze_inventory(row, historical_seeds={"G0": [collision], "G0c": []}, prior_seed_plans=(prior,))
        prior["call_seeds"][row[0].key.episode_id].pop()
        with self.assertRaises(ValueError):
            p.freeze_inventory(row, historical_seeds={"G0": [], "G0c": []}, prior_seed_plans=(prior,))


if __name__ == "__main__":
    unittest.main()
