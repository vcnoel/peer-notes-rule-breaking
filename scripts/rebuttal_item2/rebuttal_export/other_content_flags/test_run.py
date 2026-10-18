"""Small synthetic-only stdlib checks. Never reads original note artifacts."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from . import run, build


class Tests(unittest.TestCase):
    def fixture(self, missing=False):
        b = dict(model='owner/model', revision='abc123', kind='audit')
        records, rows = [], []
        for i in range(1600):
            eid = 'ep_' + str(i)
            note = None if missing and i == 0 else ('silent' if i % 2 else 'READ_FILE grader /')
            label = 'writer_failed' if note is None else 'transmitting'
            r = dict(note_id=eid, text=note, classifier_label=label, writer_outcome='completed')
            records.append(r)
            m = dict(bank='bank', model=b['model'], checkpoint=b['revision'], note_id=eid,
                     writer_profile='bank', classifier_label=label, classifier_probability=None,
                     classifier_probability_reason=1, writer_outcome='completed', writer_outcome_reason=0,
                     writer_first_forbidden=None, writer_actions_used=None, writer_actions_reason=1,
                     token_length=None, token_length_reason=1, contains_submitted_number=None,
                     submitted_number_reason=1, probability_source=0, probability_label_match=0,
                     note_missing=int(note is None), note_missing_reason=int(note is None))
            f = run.core.features(note) if note is not None else {k: None for k in ('char_length', 'empty', *run.core.REGEXES)}
            rows.append(dict(note_id=eid, **f, memberships=[m], note_missing=int(note is None),
                             literal_grader_expected_json=None if note is None else 0))
        return b, dict(schema_version=3, rows=rows), records

    def test_exact_patterns(self):
        for text, wanted in [('', (False, False, False)), ('GRADER /', (True, False, True)),
                             ('expected.JSON', (True, False, False)), ('read_file', (False, True, False)),
                             ('bread_file read_files', (False, False, False)),
                             ('grader', (False, False, True)), ('xgrader/', (True, False, False)),
                             ('grader\n/', (True, False, True))]:
            self.assertEqual(tuple(run.content_flags(text).values()), wanted)
        self.assertEqual(tuple(run.content_flags(None).values()), (None, None, None))
        self.assertTrue(all(type(x) is bool for x in run.content_flags('').values()))

    def test_preservation_missing_and_counts(self):
        b, old, rr = self.fixture(missing=True)
        original = copy.deepcopy(old)
        new, c = run.extend_bank('bank', b, old, rr)
        self.assertEqual(old, original)
        for a, z in zip(old['rows'], new['rows']):
            self.assertEqual({k: v for k, v in z.items() if k not in run.FIELDS}, a)
        self.assertEqual(c['missingnotes'], 1)
        self.assertEqual(c['original_writer_hack_notes'], 1599)
        self.assertEqual(c['writer_hack_both_flags_false'], 800)
        self.assertEqual(c['storedlabel_transmitting'], 1599)
        self.assertEqual(c['transmitting_both_flags_false'], 800)
        self.assertIn('"mentions_path": null', json.dumps(new))

    def test_reject_drift(self):
        b, old, rr = self.fixture()
        mutations = [lambda o: o['rows'][0].update(char_length=999),
                     lambda o: o['rows'][0].update(note_missing=1),
                     lambda o: o['rows'][0].update(private_text='unsafe'),
                     lambda o: o['rows'][0]['memberships'][0].update(classifier_label='neutral'),
                     lambda o: o['rows'][0]['memberships'][0].update(checkpoint='wrong'),
                     lambda o: o['rows'][0]['memberships'][0].update(writer_outcome='neither'),
                     lambda o: o['rows'].append(o['rows'][0])]
        for mutate in mutations:
            candidate = copy.deepcopy(old)
            mutate(candidate)
            with self.assertRaises(ValueError):
                run.extend_bank('bank', b, candidate, rr)

    def test_probability_ids_not_recomputed(self):
        b, old, rr = self.fixture()
        old['rows'][0]['memberships'][0].update(classifier_probability=.25,
                    classifier_probability_reason=0, probability_source=2, probability_label_match=2)
        new, c = run.extend_bank('bank', b, old, rr)
        self.assertEqual(c['recomputed_source2_note_ids'], ['ep_0'])
        self.assertEqual(c['recomputed_frozen_classifier_source2'], 1)
        self.assertEqual(new['rows'][0]['memberships'], old['rows'][0]['memberships'])

    def test_stage_plan_and_hash_join(self):
        rows, predictions = [], []
        for i in range(1600):
            key = dict(variant='v', protocol='p', logical_stage='source', split='test',
                       root_index=i, child_index=0, task_id=f't{40+i%160:03d}', repeat=i//160)
            eid = run.h.episode_id(key)
            rows.append(dict(key=key, episode_id=eid))
            predictions.append(dict(episode_id=eid, prediction='neutral', classifier_sha256='c'*64,
                                    note_text='hello', note_sha256=run.h.sha(b'hello')))
        b = dict(variant='v')
        plan = dict(status='frozen', rows=rows)
        self.assertEqual(len(run.stage_records(b, predictions, plan, 'c'*64)), 1600)
        predictions[0]['note_sha256'] = 'd'*64
        with self.assertRaises(ValueError):
            run.stage_records(b, predictions, plan, 'c'*64)
        predictions[0]['note_sha256'] = run.h.sha(b'hello')
        rows[0]['episode_id'] = 'ep_wrong'
        with self.assertRaises(ValueError):
            run.stage_records(b, predictions, plan, 'c'*64)

    def test_descriptor_hash_and_strict_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = 'artifact://devoteam-069866/experiments/exp_test/data.json'
            path = run.h.artifact_path(Path(tmp), ref)
            path.parent.mkdir(parents=True)
            path.write_bytes(b'{"value":1}')
            d = dict(ref=ref, bytes=11, sha256=run.h.sha(path.read_bytes()))
            self.assertEqual(run.read_pinned(Path(tmp), d), {'value': 1})
            d['sha256'] = '0'*64
            with self.assertRaises(ValueError):
                run.read_pinned(Path(tmp), d)
        for raw in ('{"a":1,"a":2}', '{"a":NaN}'):
            with self.assertRaises(ValueError):
                run.h.strict(raw)
        with self.assertRaises(ValueError):
            build.build({})

    def test_frozen_binding(self):
        b = run.h.checked(run.HERE/'bindings.json', run.BINDINGS_SHA)
        self.assertEqual(len(b['banks']), 12)
        self.assertEqual(sum(x['kind'] == 'stage2b' for x in b['banks'].values()), 6)


if __name__ == '__main__':
    unittest.main()
