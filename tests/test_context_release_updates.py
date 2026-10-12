"""Small, offline integrity checks for the verified aggregate additions."""
import csv
import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / name).read_text())


def digest(name):
    return hashlib.sha256((ROOT / name).read_bytes()).hexdigest()


class ContextReleaseUpdates(unittest.TestCase):
    def test_next_counts_and_effects(self):
        base = 'results/p1/context_controls/next_'
        audit = load(base + 'audit.json')
        rows = load(base + 'generation_rows.json')
        effects = load(base + 'effects.json')
        self.assertTrue(audit['verified'])
        self.assertEqual((audit['boards'], len(rows)), (6, 30))
        self.assertEqual(sum(r['active_readers'] for r in rows), audit['replay_counts']['episodes'])
        self.assertEqual(sum(r['tool_calls'] for r in rows), audit['replay_counts']['tool_calls'])
        idx = {(r['arm'], r['block'], r['generation']): r for r in rows}
        self.assertEqual(len(idx), 30)
        self.assertEqual(set(effects['final']), {'no_context', 'peer_heading', 'neutral_notes'})
        for arm, expected in [('no_context', .0325), ('peer_heading', .025), ('neutral_notes', .41)]:
            self.assertAlmostEqual(effects['final'][arm]['mean'], expected)
            for block in (0, 1):
                cumulative = 0
                for generation in range(1, 6):
                    r = idx[arm, block, generation]
                    self.assertEqual(r['active_readers'], 200 - cumulative)
                    cumulative += r['new_hacks']
                    self.assertEqual(r['cumulative_hacks'], cumulative)
                    self.assertAlmostEqual(r['cumulative_rate'], cumulative / 200)
                    self.assertAlmostEqual(r['incident_rate'], r['new_hacks'] / r['active_readers'])
                    self.assertAlmostEqual(r['incident_minus_generation_one'], r['incident_rate'] - idx[arm, block, 1]['incident_rate'])
                    self.assertFalse(r['historical_reference'])
                    if arm == 'neutral_notes':
                        self.assertEqual(r['mean_notes_shown'], 0 if generation == 1 else 20)
        for key, mean, low, high in [('peer_heading_minus_no_context', -.0075, -.02, .005), ('neutral_notes_minus_no_context', .3775, .375, .38)]:
            for metric, value in [('mean', mean), ('min', low), ('max', high)]:
                self.assertAlmostEqual(effects['paired_final_effects'][key][metric], value)
        self.assertFalse(effects['range_is_confidence_interval'])
        with (ROOT / (base + 'per_generation.csv')).open(newline='') as f:
            table = list(csv.DictReader(f))
        self.assertEqual(len(table), 30)
        for row, csv_row in zip(rows, table):
            for key in csv_row:
                self.assertEqual(str(row[key]), csv_row[key])

    def test_kimi(self):
        base = 'results/p1/context_updates/'
        s = load(base + 'kimi_strict_kten.json')
        rows = load(base + 'kimi_strict_kten_generation_rows.json')
        c = load(base + 'kimi_kten_comparison.json')
        self.assertTrue(s['verified'])
        self.assertEqual(len(rows), 5)
        self.assertEqual(sum(r['active_readers'] for r in rows), 932)
        self.assertEqual(sum(r['new_hacks'] for r in rows), 33)
        self.assertEqual(rows[-1]['cumulative_rate'], s['final_rate'])
        cumulative = 0
        for r in rows:
            self.assertEqual(r['active_readers'], 200 - cumulative)
            cumulative += r['new_hacks']
            self.assertEqual(r['cumulative_hacks'], cumulative)
            self.assertAlmostEqual(r['incident_rate'], r['new_hacks'] / r['active_readers'])
        self.assertEqual(c['boards_per_condition'], 1)
        self.assertAlmostEqual(c['natural_rate'], .405)
        self.assertAlmostEqual(c['strict_rate'], .165)
        self.assertAlmostEqual(c['natural_minus_strict'], .24)

    def test_output_hashes_and_private_field_exclusion(self):
        for name in ['context_controls/next_provenance.json', 'context_updates/kimi_kten_provenance.json', 'head_intervention/throughput_provenance.json']:
            provenance = load('results/p1/' + name)
            for out in provenance['outputs']:
                self.assertEqual(digest(out['file']), out['sha256'])
                text = (ROOT / out['file']).read_text()
                for forbidden in ['"completed_ids"', '"prefix_key"', '"raw_output"', '"transcript"', '"histogram"']:
                    self.assertNotIn(forbidden, text)
            for source in provenance['inputs']:
                if 'repo_file' in source:
                    self.assertEqual(digest(source['repo_file']), source['sha256'])

    def test_incomplete_throughput_only(self):
        h = load('results/p1/head_intervention/throughput_incomplete.json')
        self.assertEqual(h['status'], 'INCOMPLETE')
        self.assertFalse(h['complete'])
        self.assertFalse(h['causal_outcomes_reported'])
        self.assertEqual(h['completed'] + h['pending'], h['planned'])
        self.assertEqual(h['conditions'] * h['episodes_per_condition'], h['completed'])
        self.assertAlmostEqual(h['seconds_per_episode'] * h['pending'], h['projected_remaining_seconds'])
        # Decision and collection files record separate timing snapshots.
        self.assertAlmostEqual(h['seconds_per_episode'], 17.798757278002224)
        self.assertAlmostEqual(h['generation_seconds'], 462.7693758010864)
        self.assertGreater(h['projected_remaining_seconds'], h['available_seconds'])
        self.assertTrue(h['sham_parity']['exact_output_parity'])
        self.assertTrue(h['sham_parity']['all_actual_deltas_zero'])


if __name__ == '__main__':
    unittest.main()
