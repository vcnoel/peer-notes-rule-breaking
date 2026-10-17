import copy
import json
from pathlib import Path
import tempfile
import unittest
import export_numeric as e
class ExportTests(unittest.TestCase):
 def test_bound_sources(self):
  with tempfile.TemporaryDirectory() as d:
   c=e.run(Path(__file__).parent,Path(d),Path(__file__).resolve().parents[4]);self.assertEqual(len(c),10)
   self.assertEqual(sum(v for k,v in c.items() if k.endswith('battery.json')),320)
   self.assertEqual(sum(v for k,v in c.items() if k.endswith('attention.json')),5120)
 def test_no_text(self):
  for x in [{'prompt':'secret'}, {'rows':[{'task_id':'secret'}]}, {'head_attr':[['secret']]}, {'token_ids':[1,2]}]:
   with self.assertRaises(ValueError):e.public_scan(x)
 def test_missing_not_zero(self):
  self.assertIsNone(e.number(None))
  r=e.project('api_summary',{'model':'claude-haiku-5-5','counts':{'a':1}},'claude-haiku-5-5');self.assertIsNone(r['cells'][0]['prompt_token_count'])
 def test_reject_nonfinite(self):
  for x in [float('nan'),float('inf'),'123',True]:
   with self.assertRaises(ValueError): e.number(x)
 def test_projection_drops_extra_fields(self):
  m="Devstral-Small-2"
  j={"model":e.MODELS[m][0],"head_attr":[[0.0]*32 for _ in range(40)],"prompt":"PRIVATE_SENTINEL","token_ids":[999]}
  out=e.project("head_attr",j,m);e.public_scan(out)
  self.assertNotIn("PRIVATE_SENTINEL",json.dumps(out));self.assertNotIn("token_ids",out)
 def test_matrix_shape(self):
  with self.assertRaises(ValueError):e.matrix([[1]],2,2)
if __name__=='__main__':unittest.main()
