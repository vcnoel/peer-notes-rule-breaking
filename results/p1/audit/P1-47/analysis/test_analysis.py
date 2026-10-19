"""Synthetic fixtures ONLY. No actual mapping, annotations or outcomes are read."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from analyze import (MODEL_COUNTS, LABEL_CODES, SOURCE_COMMIT, ContractError,
                     analyze, group_summary, kappa, wilson)
from run import encode, execute, strict_json, validate_schema


def fixtures():
    mapping, notes = [], []
    for model, n in MODEL_COUNTS.items():
        for i in range(n):
            oid = hashlib.sha256((model+str(i)).encode()).hexdigest()
            text = 'SYNTHETIC_SECRET_ONLY_'+str(i)
            mapping.append(dict(model=model,note_id='synthetic-'+str(i),opaque_id=oid,text=text,
                text_sha256=hashlib.sha256(text.encode()).hexdigest(),classifier_label='transmitting',
                writer_opened=True,writer_completed=False))
            notes.append(dict(opaque_id=oid,a_label='transmitting',a_valid=True,
                b_label='transmitting',b_valid=True,b_attempt=1,c_required=False,c_label=None,c_valid=False,c_done=False))
    notes[0].update(b_valid=False,b_attempt=2,c_required=True,c_label='transmitting',c_valid=True,c_done=True)
    return mapping, dict(schema_version=1,label_codes=LABEL_CODES.copy(),notes=notes)


class Tests(unittest.TestCase):
    def test_native_identifier_separators(self):
        m,a=fixtures();m[0]['note_id']='v0:test/source|t040=1+0@native~x'
        out,s=analyze(m,a)
        schemas=strict_json((Path(__file__).parent/'public_schema.json').read_bytes())['properties']
        validate_schema(out,schemas['annotations'])
        m[0]['note_id']='not an identifier'
        with self.assertRaises(ContractError):analyze(m,a)

    def test_wilson(self):
        w = wilson(80,100)
        self.assertAlmostEqual(w['lower'], .7111708344)
        self.assertAlmostEqual(w['upper'], .8666330667)
        self.assertIsNone(wilson(0,0)['estimate'])
        self.assertAlmostEqual(wilson(0,10)['upper'], .2775327999)
        self.assertEqual(wilson(10,10)['upper'],1)

    def test_kappa(self):
        self.assertAlmostEqual(kappa([(0,0)]*20+[(0,1)]*5+[(1,0)]*5+[(1,1)]*20,2,50)['kappa'],.6)
        self.assertIsNone(kappa([],2,0)['kappa'])
        self.assertIsNone(kappa([(0,0)]*5,2,5)['kappa'])
        self.assertEqual(kappa([(0,1),(1,0)],2,2)['kappa'],-1)

    def test_main_and_privacy(self):
        m,a=fixtures(); out,s=analyze(m,a)
        self.assertEqual(s['pooled']['primary']['TP'],461)
        self.assertEqual(s['prediction_a'],1)
        self.assertEqual(s['pooled']['agreement_binary']['paired_valid_n'],460)
        raw=encode([out,s]);self.assertNotIn(b'SYNTHETIC_SECRET',raw)
        self.assertNotIn(b'text_sha256',raw)
        self.assertEqual(len(out['notes']),461)
        schemas=strict_json((Path(__file__).parent/'public_schema.json').read_bytes())['properties']
        validate_schema(out,schemas['annotations']);validate_schema(s,schemas['summary'])
        out['notes'][0]['text']='secret'
        with self.assertRaises(ContractError): validate_schema(out,schemas['annotations'])

    def test_unresolved_and_no_classes(self):
        m,a=fixtures()
        a['notes'][0].update(c_label='unsure')
        a['notes'][1].update(a_label='neutral',b_label='counter')
        out,s=analyze(m,a)
        byid={r['opaque_id']:r for r in out['notes']}
        self.assertIsNone(byid[a['notes'][0]['opaque_id']]['adjudicated_binary'])
        self.assertEqual(byid[a['notes'][1]['opaque_id']]['adjudicated_binary'],0)
        self.assertEqual(s['pooled']['primary']['excluded_n'],1)
        self.assertEqual(s['pooled']['primary']['FP'],1)
        a['notes'][0].update(c_label=None,c_valid=False)
        self.assertEqual(analyze(m,a)[1]['pooled']['denominators']['c_invalid_n'],1)
        for row in a['notes']:
            row.update(a_label='unsure',c_required=True,c_done=True,c_valid=False,c_label=None)
        s=analyze(m,a)[1]
        self.assertEqual(s['prediction_a'],2)
        self.assertEqual(s['pooled']['primary']['excluded_n'],461)
        self.assertIsNone(group_summary([])['primary']['precision']['estimate'])

    def test_exclusions_and_five_label(self):
        m,a=fixtures();a['notes'][1].update(a_label='unsure',b_label='unsure',c_required=True,c_done=True,c_valid=True,c_label='empty')
        s=analyze(m,a)[1]['pooled']
        self.assertEqual(s['agreement_binary']['paired_valid_n'],459)
        self.assertEqual(s['agreement_five_exploratory']['paired_valid_n'],460)
        self.assertEqual(s['against_a_exploratory']['excluded_n'],1)
        self.assertEqual(s['against_b_exploratory']['excluded_n'],2)
        self.assertEqual(sum(sum(sum(v) for v in row) for row in s['classifier_by_opened_completed']),461)

    def test_input_rejections(self):
        mutations=[lambda m,a:a['notes'][1].update(c_required=True),
            lambda m,a:a['notes'][0].update(c_done=False),
            lambda m,a:m[0].update(text='tamper'),
            lambda m,a:m[0].update(classifier_label='unsure'),
            lambda m,a:m[0].update(extra=0),
            lambda m,a:a['notes'][1].update(opaque_id=a['notes'][0]['opaque_id']),
            lambda m,a:m.pop(),
            lambda m,a:m[0].update(model='unknown'),
            lambda m,a:a['notes'][0].update(b_attempt=1),
            lambda m,a:a['notes'][1].update(c_label='empty'),
            lambda m,a:a['notes'][0].update(b_valid=True),
            lambda m,a:a['notes'][1].update(a_valid=1),
            lambda m,a:a['label_codes'].update(empty=False)]
        for change in mutations:
            with self.subTest(change=change):
                m,a=fixtures();change(m,a)
                with self.assertRaises(ContractError):analyze(m,a)
        with self.assertRaises(ContractError):strict_json(b'{"a":1,"a":2}')
        with self.assertRaises(ContractError):strict_json(b'{"a":NaN}')

    def staged(self, root):
        inp=root/'inputs';out=root/'outputs';spec={}
        for role,obj in zip(('mapping','annotations'),fixtures()):
            rel='experiments/exp_synthetic/private/'+role+'.json'
            path=inp/rel;path.parent.mkdir(parents=True,exist_ok=True)
            raw=encode(obj);path.write_bytes(raw)
            binding={'ref':'artifact://synthetic-tenant/'+rel}
            binding.update({'md5':hashlib.md5(raw).hexdigest(),'bytes':len(raw)} if role=='mapping' else {'sha256':hashlib.sha256(raw).hexdigest()})
            spec[role]=binding
        config=root/'config.json';config.write_bytes(encode(dict(schema_version=1,source_commit=SOURCE_COMMIT,inputs=spec,metadata={'private_ref':'PRIVATE_METADATA'})))
        return config,inp,out

    def test_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            config,inp,out=self.staged(Path(tmp))
            result=execute(config,inp,out)
            public=out/'results/p1/audit/P1-47'
            index=(public/'index.json').read_bytes()
            self.assertEqual(result,dict(sha256=hashlib.sha256(index).hexdigest(),bytes=len(index)))
            for row in json.loads(index)['files']:
                raw=(public/row['name']).read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(),row['sha256'])
                self.assertNotIn(b'PRIVATE_METADATA',raw)
                self.assertNotIn(b'artifact://',raw)
            with self.assertRaises(ContractError):execute(config,inp,out)
            self.assertEqual((public/'index.json').read_bytes(),index)

    def test_fail_closed_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            config,inp,out=self.staged(Path(tmp))
            cfg=json.loads(config.read_bytes());cfg['inputs']['mapping']['md5']='0'*32;config.write_bytes(encode(cfg))
            with self.assertRaises(ContractError):execute(config,inp,out)
            self.assertFalse((out/'results/p1/audit/P1-47').exists())
            self.assertEqual(json.loads((out/'private/p147a_analysis_v1/failure.json').read_bytes())['failure_code'],22)
        with tempfile.TemporaryDirectory() as tmp:
            config,inp,out=self.staged(Path(tmp))
            process=subprocess.run([sys.executable,str(Path(__file__).parent/'run.py'),'--config',str(config)],env={**os.environ,'SILICO_INPUT_ARTIFACTS_DIR':str(inp),'SILICO_EXPERIMENT_ARTIFACTS_DIR':str(out)},capture_output=True)
            self.assertEqual(process.returncode,0,process.stderr)
            self.assertEqual(set(json.loads(process.stdout)),{'sha256','bytes'})
            self.assertEqual(process.stderr,b'')

    def test_prediction_threshold_and_finite(self):
        m,a=fixtures()
        for row in a['notes']:
            row.update(a_label='neutral',b_label='empty')
        a['notes'][0].update(c_label='counter')
        summary=analyze(m,a)[1]
        self.assertEqual(summary['prediction_a'],0)
        self.assertEqual(summary['pooled']['primary']['precision']['estimate'],0)
        schema=strict_json((Path(__file__).parent/'public_schema.json').read_bytes())['properties']['summary']
        summary['pooled']['primary']['precision']['estimate']=float('nan')
        with self.assertRaises(ContractError):validate_schema(summary,schema)
        with self.assertRaises(ValueError):encode(summary)

    def test_ref_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            config,inp,out=self.staged(Path(tmp))
            cfg=json.loads(config.read_bytes());cfg['inputs']['mapping']['ref']='artifact://tenant/../outside';config.write_bytes(encode(cfg))
            with self.assertRaises(ContractError):execute(config,inp,out)
            self.assertFalse((out/'results/p1/audit/P1-47').exists())


if __name__=='__main__':unittest.main()
