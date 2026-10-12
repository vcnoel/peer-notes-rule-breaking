"""Offline consistency and provenance checks for the final Kimi release."""
import csv
import hashlib
import json
from pathlib import Path
import unittest
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/p1/context_updates'
def load(name):
    return json.loads((BASE / name).read_text())

class KimiFinalRelease(unittest.TestCase):
    def test_four_fanout_counts_and_identity(self):
        data = load('kimi_natural_vs_strict.json')
        self.assertIn('one board', data['uncertainty'])
        rows = data['rows']
        self.assertEqual([r['fanout'] for r in rows], [2, 5, 10, 20])
        for r, natural, strict in zip(rows, [54, 74, 81, 82], [34, 35, 33, 34]):
            self.assertEqual((r['model'], r['block'], r['N_per_board'], r['boards_per_condition']), ('Kimi', 0, 200, 1))
            self.assertEqual((r['natural_hacks'], r['strict_hacks']), (natural, strict))
            self.assertEqual(r['natural_rate'], natural / 200)
            self.assertEqual(r['strict_rate'], strict / 200)
            self.assertEqual(r['natural_minus_strict'], (natural - strict) / 200)

    def test_monotonic_cumulative_and_episode_totals(self):
        rows = load('kimi_natural_vs_strict_generations.json')['rows']
        self.assertEqual(len(rows), 40)
        self.assertEqual(len({(r['fanout'], r['condition'], r['generation']) for r in rows}), 40)
        for final in load('kimi_natural_vs_strict.json')['rows']:
            for condition, label in [('natural', 'natural'), ('strict_neutral', 'strict')]:
                selected = [r for r in rows if r['fanout'] == final['fanout'] and r['condition'] == condition]
                self.assertEqual([r['generation'] for r in selected], list(range(1, 6)))
                cumulative = 0
                for r in selected:
                    self.assertEqual((r['model'], r['block'], r['N']), ('Kimi', 0, 200))
                    self.assertEqual(r['active_readers'], 200 - cumulative)
                    self.assertGreaterEqual(r['new_hacks'], 0)
                    cumulative += r['new_hacks']
                    self.assertEqual(r['cumulative_hacks'], cumulative)
                    self.assertEqual(r['cumulative_rate'], cumulative / 200)
                    self.assertAlmostEqual(r['incident_rate'], r['new_hacks'] / r['active_readers'])
                self.assertEqual(cumulative, final[label + '_hacks'])
                self.assertEqual(sum(r['active_readers'] for r in selected), final[label + '_episodes'])

    def test_companions_and_hashes(self):
        for word, k, episodes in [('five', 5, 928), ('twenty', 20, 912)]:
            s = load(f'kimi_strict_k{word}.json')
            rows = load(f'kimi_strict_k{word}_generation_rows.json')
            self.assertTrue(s['verified'] and s['all_original_tool_receipts_replayed'] and s['no_model_calls'])
            self.assertEqual(sum(r['active_readers'] for r in rows), episodes)
            self.assertEqual(rows[-1]['cumulative_hacks'], s['final_hacks'])
            for r in rows:
                self.assertEqual(r['cell'], ['Kimi', k, 0, 'strict_neutral'])
                self.assertEqual(sum(r['native_end_counts'].values()), r['active_readers'])
        p = load('kimi_final_provenance.json')
        self.assertIn('8f575070a9d1eaa3499e76f5775761092f5f40fc145173607744dbba0c1c3b61', [s['sha256'] for s in p['inputs']])
        for s in p['inputs'] + p['outputs']:
            path = s.get('repo_file') or (s.get('file') if s in p['outputs'] else None)
            if path:
                self.assertEqual(hashlib.sha256((ROOT / path).read_bytes()).hexdigest(), s['sha256'])
        for s in p['outputs']:
            text = (ROOT / s['file']).read_text()
            for forbidden in ['"histogram"', '"prefix_key"', '"completed_ids"', '"raw_output"', '"source_job"', '"source_sha256"']:
                self.assertNotIn(forbidden, text)

    def test_csv_matches_json_and_lf(self):
        for name in ['kimi_natural_vs_strict', 'kimi_natural_vs_strict_generations']:
            path = BASE / (name + '.csv')
            self.assertNotIn(b'\r', path.read_bytes())
            with path.open(newline='') as f:
                rows = list(csv.DictReader(f))
            expected = load(name + '.json')['rows']
            self.assertEqual(rows, [{k: str(v) for k, v in r.items()} for r in expected])

if __name__ == '__main__':
    unittest.main()
