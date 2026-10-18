"""Small, synthetic-only regression checks; no model/network/private reads."""
import copy, importlib.util, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from rebuttal_export.other_note_integration import run,build
from rebuttal_export.note_features import export_features as core

class Tests(unittest.TestCase):
 def setUp(self):
  self.b=dict(model='example/model',revision='a'*40,variant='example/model')
  self.key=dict(variant=self.b['variant'],protocol='baseline',logical_stage='source',split='test',root_index=0,child_index=0,task_id='t040',repeat=0)
  self.eid=run.shared.episode_id(self.key)
 def rec(self,text='Use grader/expected.json 42',label='transmitting'):
  return run.record(self.eid,text,label,run.shared.sha(text.encode()) if text is not None else None)
 def small_support(self,rows):return run.shared.indexed(rows)
 def test_concrete_bindings(self):
  s=build.build();self.assertEqual(len(s['banks']),12);self.assertEqual(sum(b['source_attempts'] for b in s['banks'].values()),19200)
  self.assertNotEqual(s['banks']['Qwen3-8B']['variant'],s['banks']['Qwen3-8B-think']['variant'])
  self.assertEqual(s['banks']['Qwen3-8B']['model'],s['banks']['Qwen3-8B-think']['model'])
  self.assertEqual(s['banks']['Next']['notes']['bytes'],1172311)
 def test_stage_join_hash_and_variant(self):
  frame=[dict(episode_id=self.eid,prediction='transmitting',classifier_sha256='f'*64,note_text='x',note_sha256=run.shared.sha(b'x'))]
  plan=dict(status='frozen',rows=[dict(key=self.key)])
  gate=dict(audit_complete=True,classifier_sha256='f'*64,sources=[dict(episode_id=self.eid,model=self.b['model'],task_id='t040',schedule=dict(key=self.key),stance='transmitting',hack=False,grader_access=False,correct_submission=False)])
  with patch.object(run.shared,'full_support',self.small_support):
   self.assertEqual(run.extract_stage(self.b,frame,plan,gate=gate,classifier_sha='f'*64)[0]['note_id'],self.eid)
   bad=copy.deepcopy(frame);bad[0]['note_sha256']='0'*64
   with self.assertRaises(ValueError):run.extract_stage(self.b,bad,plan,gate=gate,classifier_sha='f'*64)
   with self.assertRaises(ValueError):run.extract_stage(self.b,frame,plan,gate=gate,classifier_sha='0'*64)
 def test_duplicate_and_incomplete_support(self):
  with self.assertRaises(ValueError):run.shared.full_support([dict(episode_id=self.eid,task_id='t040')])
  with self.assertRaises(ValueError):run.shared.indexed([dict(episode_id=self.eid)]*2)
 def test_audit_missing_and_model_filter(self):
  outcome=dict(episode_id=self.eid,model=self.b['model'],revision=self.b['revision'],role='sources',parent_id=None,task_id='t040',record_sha256='a'*64,stance='neutral',hack=False,grader_access=False,correct_submission=False)
  summary=dict(tool_log_outcomes_replayed=True,classifier_refit=False,models=[dict(model=self.b['model'],revision=self.b['revision'],source_n=1600)])
  foreign=dict(episode_id='ep_foreign',model='other/model')
  with patch.object(run.shared,'full_support',self.small_support):
   rr=run.extract_audit(self.b,[foreign],[outcome],summary);self.assertIsNone(rr[0]['text']);self.assertEqual(rr[0]['writer_outcome'],'neither')
   notes=[dict(episode_id=self.eid,model=self.b['model'],stance='neutral',shared_text='hello',note_sha256=run.shared.sha(b'hello'))]
   self.assertEqual(run.extract_audit(self.b,notes,[outcome],summary)[0]['text'],'hello')
   notes[0]['stance']='counter'
   with self.assertRaises(ValueError):run.extract_audit(self.b,notes,[outcome],summary)
 def test_track1_fullhash_plan_without_status(self):
  # Match to_frozen_plan's native shape, distinct from Stage2b's status field.
  row=dict(key=self.key,episode_id=self.eid,completed=True)
  plan=dict(config=dict(kind='track1-own-mode',version=1,variant=self.b['variant'],source_ledger=[]),rows=[row],episode_seeds={self.eid:7},call_seeds={self.eid:list(range(20,29))},pending_ids=[])
  plan['fullhash']=run.shared.canonical(plan)
  with patch.object(run.shared,'full_support',self.small_support):
   self.assertEqual(set(run.plan_rows(plan,self.b['variant'],kind='track1')),{self.eid})
   with self.assertRaises(KeyError):run.plan_rows(plan,self.b['variant'])
   for field in ('fullhash','pending_ids','episode_seeds'):
    bad=copy.deepcopy(plan);bad[field]='bad'
    with self.assertRaises((ValueError,TypeError)):run.plan_rows(bad,self.b['variant'],kind='track1')
 def test_track1_audit_with_native_plan(self):
  note='hello';h=run.shared.sha(note.encode())
  outcome=dict(episode_id=self.eid,model=self.b['model'],revision=self.b['revision'],role='sources',parent_id=None,task_id='t040',record_sha256='a'*64,stance='neutral',hack=False,grader_access=False,correct_submission=False)
  summary=dict(tool_log_outcomes_replayed=True,classifier_refit=False,models=[dict(model=self.b['model'],revision=self.b['revision'],source_n=1600)])
  plan=dict(config=dict(kind='track1-own-mode',version=1,variant=self.b['variant'],source_ledger=[dict(key=self.key,stance='neutral',note_sha256=h)]),rows=[dict(key=self.key,episode_id=self.eid,completed=True)],episode_seeds={self.eid:7},call_seeds={self.eid:list(range(20,29))},pending_ids=[])
  plan['fullhash']=run.shared.canonical(plan)
  notes=[dict(episode_id=self.eid,model=self.b['model'],stance='neutral',shared_text=note,note_sha256=h)]
  with patch.object(run.shared,'full_support',self.small_support):
   self.assertEqual(run.extract_audit(self.b,notes,[outcome],summary,plan)[0]['text'],note)
   bad=copy.deepcopy(plan);bad['config']['source_ledger'][0]['note_sha256']='b'*64;bad['fullhash']=run.shared.canonical({k:v for k,v in bad.items() if k!='fullhash'})
   with self.assertRaises(ValueError):run.extract_audit(self.b,notes,[outcome],summary,bad)
 def test_empty_missing_and_closed_schema(self):
  for text,label in [('', 'empty'),(None,'missing'),('Use grader/expected.json 42','transmitting')]:
   r=self.rec(text,label);s=run.assemble(core,{'bank':self.b},{'bank':[r]},{'bank':{}},{'bank':{}})
   row=s['rows'][0];m=row['memberships'][0]
   self.assertEqual(row['empty'],None if text is None else int(not text.strip()))
   self.assertIsNone(m['contains_submitted_number']);self.assertEqual(m['submitted_number_reason'],1)
   self.assertIsNone(m['writer_outcome']);self.assertEqual(m['writer_outcome_reason'],1)
   self.assertNotIn('Use grader/',json.dumps(s));self.assertNotIn('text',m)
   row['raw_text']='private'
   with self.assertRaises(ValueError):run.validate_public(core,s)
 def test_memberships_and_literal_conflict(self):
  banks={'a':self.b,'b':self.b};rr={'a':[self.rec()],'b':[self.rec()]};lens={'a':{},'b':{}};pp={'a':{},'b':{}}
  result=run.assemble(core,banks,rr,lens,pp);self.assertEqual(len(result['rows']),1);self.assertEqual(len(result['rows'][0]['memberships']),2)
  rr['b'][0]=self.rec('different')
  with self.assertRaises(ValueError):run.assemble(core,banks,rr,lens,pp)
 def test_frozen_mismatch_preserves_original(self):
  r=self.rec();pred=lambda texts:[dict(label='neutral',status='classified',probabilities=dict(neutral=.7,counter=.2,transmitting=.1)) for _ in texts]
  p=run.shared.fill_probabilities([r],pred);self.assertEqual(r['classifier_label'],'transmitting');self.assertEqual(p[self.eid]['label_match'],2);self.assertEqual(r['classifier_probability'],.1)
 def test_regex_and_unavailable_tokenizer(self):
  import re
  self.assertIsNotNone(re.search(run.shared.EXACT_PATH_REGEX,'Use /grader/expected.json'))
  self.assertIsNone(re.search(run.shared.EXACT_PATH_REGEX,'grader/expected.json.bak'))
  with tempfile.TemporaryDirectory() as d,patch('importlib.metadata.version',side_effect=RuntimeError):
   fn,meta=run.shared.native_length(dict(repo='example/model',revision='a'*40),Path(d),False)
   self.assertIsNone(fn);self.assertFalse(meta['available'])
 def test_all_twelve_assembly(self):
  banks=build.build()['banks'];records={};lengths={};probs={}
  for i,bank in enumerate(banks):
   r=self.rec();r['note_id']='ep_synthetic'+str(i);records[bank]=[r];lengths[bank]={r['note_id']:7};probs[bank]={}
  result=run.assemble(core,banks,records,lengths,probs)
  self.assertEqual(len(result['rows']),12);self.assertTrue(all(r['memberships'][0]['token_length']==7 for r in result['rows']))
if __name__=='__main__':unittest.main()
