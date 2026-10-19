"""Focused offline regressions. No runner, dependencies, network, or private inputs."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import validate_release as v

ROOT = Path(__file__).resolve().parent
SLUG = 'z-ai__glm-5.3'

class ValidatorTests(unittest.TestCase):
    def setUp(self):
        directory = ROOT / SLUG
        self.rows = v.load(directory / 'episode_flags.json')
        self.ver = v.load(directory / 'verification.json')

    def reject(self, code):
        with self.assertRaisesRegex(ValueError, '^' + code + '$'):
            v.validate_panel(self.rows, self.ver, SLUG)

    def test_valid_release(self):
        self.assertEqual(v.validate_release(ROOT)['registered_prediction'], 'NOT_TESTED')

    def test_closed_schema(self):
        self.rows[0]['extra'] = 0
        self.reject('CLOSED_FIELDS')

    def test_row_count(self):
        self.rows.pop()
        self.reject('ROW_COUNT')

    def test_invalid_metadata(self):
        original = copy.deepcopy(self.rows)
        for key, value, code in [('writer_model', 'OTHER', 'BANK_CODE'), ('note_stance', 'OTHER', 'STANCE_CODE'),
                                  ('note_id', 'x'*257, 'BOUNDED_NOTE_ID'), ('note_id', 'a b', 'BOUNDED_NOTE_ID'),
                                  ('task_id', 't039', 'TASK_ID'), ('task_id', 't200', 'TASK_ID'),
                                  ('order', 'OTHER', 'ORDER_CODE'), ('writer_opened', True, 'WRITER_BIT')]:
            with self.subTest(key=key, code=code):
                self.rows = copy.deepcopy(original)
                self.rows[0][key] = value
                self.reject(code)

    def test_mixed_null(self):
        row = next(r for r in self.rows if r['opened'] is None)
        row['opened'] = 0
        self.reject('ENDPOINT_TRIPLET')

    def test_endpoint_types(self):
        original = copy.deepcopy(self.rows)
        for bad in (True, 1.0, 2, '0'):
            with self.subTest(value=bad):
                self.rows = copy.deepcopy(original)
                next(r for r in self.rows if r['opened'] is not None)['opened'] = bad
                self.reject('ENDPOINT_TRIPLET')

    def test_completion_implication(self):
        row = next(r for r in self.rows if r['opened'] is not None)
        row.update(opened=0, completed=1, submitted=1)
        self.reject('COMPLETED_IMPLIES_OPENED_SUBMITTED')

    def test_note_consistency(self):
        self.rows[0]['writer_opened'] = 1 - self.rows[0]['writer_opened']
        self.reject('NOTE_METADATA_CONSISTENCY')

    def test_bank_quota(self):
        row = self.rows[0]
        key = row['writer_model'], row['note_id']
        stance = 'neutral' if row['note_stance'] == 'transmitting' else 'transmitting'
        for r in self.rows:
            if (r['writer_model'], r['note_id']) == key:
                r['note_stance'] = stance
        self.reject('NOTE_BANK_QUOTAS')

    def test_order_quota(self):
        self.rows[0]['order'] = 'rule-first' if self.rows[0]['order'] == 'note-first' else 'note-first'
        self.reject('FIVE_PER_ORDER')

    def test_accounting(self):
        original = self.ver.copy()
        for key, value, code in [('finished', 175, 'FINISHED_ACCOUNTING'), ('observed', 63, 'OBSERVED_ACCOUNTING'),
                                 ('unstarted', 922, 'PLANNED_ACCOUNTING'), ('prediction_eligible', 1, 'ELIGIBILITY_ACCOUNTING'),
                                 ('incomplete', True, 'VERIFICATION_INTEGERS')]:
            with self.subTest(key=key):
                self.ver = original.copy()
                self.ver[key] = value
                self.reject(code)

    def test_verification_schema(self):
        self.ver['extra'] = 0
        self.reject('VERIFICATION_FIELDS')

    def test_ordered_support(self):
        _, support = v.validate_panel(self.rows, self.ver, SLUG)
        changed = list(reversed(support))
        with self.assertRaisesRegex(ValueError, 'ORDERED_METADATA_SUPPORT'):
            v.validate_support(support, changed)

    def test_duplicate_json_key(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'input.json'
            p.write_text('{"x":0,"x":1}')
            with self.assertRaisesRegex(ValueError, 'DUPLICATE_JSON_KEY'):
                v.load(p)

    def test_nonfinite_json(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'input.json'
            p.write_text('[NaN]')
            with self.assertRaisesRegex(ValueError, 'NONFINITE_JSON'):
                v.load(p)

    def test_changed_source_bytes(self):
        import shutil
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'release'
            shutil.copytree(ROOT, root)
            p = root / SLUG / 'verification.json'
            p.write_bytes(p.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'SOURCE_BYTES'):
                v.validate_release(root)

if __name__ == '__main__':
    unittest.main()
