"""Small rejection checks on public numbers only; no private annotation inputs."""
import copy
from pathlib import Path
import unittest
from verify_public import check_values, strict_json, verify

ROOT=Path(__file__).resolve().parent

class PublicTests(unittest.TestCase):
    def setUp(self):
        self.a=strict_json((ROOT/'annotations.json').read_bytes())
        self.s=strict_json((ROOT/'summary.json').read_bytes())
        self.v=strict_json((ROOT/'verification.json').read_bytes())
        self.schema=strict_json((ROOT/'analysis/public_schema.json').read_bytes())['properties']
    def check(self): return check_values(self.a,self.s,self.v,self.schema)
    def test_recount_and_hashes(self): self.assertEqual(verify(ROOT)['population_n'],461)
    def test_private_field_rejected(self):
        self.a['notes'][0]['text']='SYNTHETIC'
        with self.assertRaises(ValueError): self.check()
    def test_changed_c_selection_rejected(self):
        self.a['notes'][0]['c_required']=1-self.a['notes'][0]['c_required']
        with self.assertRaises(AssertionError): self.check()
    def test_changed_adjudication_rejected(self):
        r=next(r for r in self.a['notes'] if r['adjudicated_binary'] is not None)
        r['adjudicated_binary']=1-r['adjudicated_binary']
        with self.assertRaises(AssertionError): self.check()
    def test_duplicate_identity_rejected(self):
        self.a['notes'][1]['opaque_id']=self.a['notes'][0]['opaque_id']
        with self.assertRaises(AssertionError): self.check()
    def test_summary_drift_rejected(self):
        self.s['pooled']['primary']['TP']+=1
        with self.assertRaises(AssertionError): self.check()
    def test_unresolved_exclusion_rejected(self):
        r=next(r for r in self.a['notes'] if r['adjudicated_binary'] is None)
        r['adjudicated_binary']=0
        with self.assertRaises(AssertionError): self.check()
    def test_unrequested_part_b_rejected(self):
        self.s['prediction_b']=1
        with self.assertRaises(ValueError): self.check()
    def test_bool_not_numeric_code(self):
        self.a['notes'][0]['b_valid']=True
        with self.assertRaises(ValueError): self.check()

if __name__=='__main__': unittest.main()
