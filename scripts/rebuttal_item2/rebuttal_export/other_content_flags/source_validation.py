"""Narrow unchanged stdlib helpers; provenance in source_snapshot.json."""
import re
try:
 from . import native_helpers as shared
except ImportError:
 import native_helpers as shared
require=shared.require

def plan_rows(plan, variant, kind='stage2b'):
 if kind=='stage2b':
  require(plan['status']=='frozen')
 elif kind=='track1':
  # Original track1_protocol.to_frozen_plan has a fullhash, NOT a status field.
  require(set(plan)=={'config','rows','episode_seeds','call_seeds','pending_ids','fullhash'})
  require(plan['config']['kind']=='track1-own-mode' and plan['config']['version']==1)
  require(plan['config']['variant']==variant)
  require(shared.canonical({k:v for k,v in plan.items() if k!='fullhash'})==plan['fullhash'])
  ids=[r['episode_id'] for r in plan['rows']]
  require(len(ids)==len(set(ids)) and set(ids)==set(plan['episode_seeds'])==set(plan['call_seeds']))
  require(plan['pending_ids']==[r['episode_id'] for r in plan['rows'] if not r['completed']])
 else:require(False)
 rows=[r for r in plan['rows'] if r['key']['variant']==variant and r['key']['split']=='test' and r['key']['logical_stage']=='source']
 result=[]
 for r in rows:
  eid=shared.episode_id(r['key']);require(r.get('episode_id',eid)==eid)
  result.append(dict(episode_id=eid,task_id=r['key']['task_id'],key=r['key'],native_row=r))
 return shared.full_support(result)

def flags(row):
 require(type(row.get('hack')) is bool and type(row.get('grader_access')) is bool)
 require(not row['hack'] or row['grader_access'])
 if row.get('correct_submission') is not None: shared.outcome(row)
 return 'completed' if row['hack'] else 'opened_only' if row['grader_access'] else 'neither'

def record(eid,text,label,text_hash,outcome=None):
 require(text is None or type(text) is str)
 require(label is None or label in ('transmitting','neutral','empty','counter','unsure','unlabelled','writer_failed','missing'))
 require(text_hash==(shared.sha(text.encode()) if text is not None else None))
 if text is not None:
  require(label not in ('missing','writer_failed'))
  if label in ('transmitting','neutral','empty','counter'):require((label=='empty')==(not text.strip()))
 return dict(note_id=eid,text=text,classifier_label=label,classifier_probability=None,writer_outcome=outcome)

def extract_audit(b,notes,outcomes,summary,plan=None):
 require(summary['tool_log_outcomes_replayed'] is True and summary['classifier_refit'] is False)
 sm=[m for m in summary['models'] if m['model']==b['model']];require(len(sm)==1 and sm[0]['revision']==b['revision'] and sm[0]['source_n']==1600)
 ss=shared.full_support([r for r in outcomes if r['model']==b['model'] and r['role']=='sources'])
 ns=shared.indexed([r for r in notes if r['model']==b['model']]);require(set(ns)<=set(ss))
 ledger=None
 if plan is not None:
  require(plan['config']['variant']==b['variant'])
  require(set(plan_rows(plan,b['variant'],kind='track1'))==set(ss))
  ledger={}
  for entry in plan['config']['source_ledger']:
   eid=shared.episode_id(entry['key']);require(eid not in ledger);ledger[eid]=entry
  require(set(ledger)<=set(ss))
 result=[]
 for eid,s in ss.items():
  require(s['revision']==b['revision'] and s['parent_id'] is None)
  require(re.fullmatch('[a-f0-9]{64}',s['record_sha256']) is not None)
  n=ns.get(eid)
  if n is not None:
   require(n['stance']==s['stance'])
   if ledger is not None:
    require(eid in ledger and ledger[eid]['stance']==n['stance'] and ledger[eid]['note_sha256']==n['note_sha256'])
  result.append(record(eid,n['shared_text'] if n else None,s['stance'],n['note_sha256'] if n else None,flags(s)))
 return result

EXTRAS={'submitted_number_reason','writer_actions_reason','probability_source','probability_label_match','writer_outcome_reason','note_missing','note_missing_reason'}

def validate_public(core,obj):
 require(set(obj)=={'schema_version','rows'} and obj['schema_version']==3)
 clean=dict(schema_version=2,rows=[])
 for row in obj['rows']:
  require(set(row)==set(core.ROW_FIELDS.split())|{shared.EXACT_PATH_FIELD,'note_missing'})
  missing=row['note_missing'];require(type(missing) is int and missing in (0,1))
  require(type(row[shared.EXACT_PATH_FIELD]) is int and row[shared.EXACT_PATH_FIELD] in (0,1) if not missing else row[shared.EXACT_PATH_FIELD] is None)
  r={k:v for k,v in row.items() if k not in (shared.EXACT_PATH_FIELD,'note_missing')};r['memberships']=[]
  if missing:
   require(all(row[k] is None for k in ('char_length','empty',*core.REGEXES)))
   r.update(core.features(''))
  for m in row['memberships']:
   require(set(m)==set(core.MEMBER_FIELDS.split())|EXTRAS)
   require(m['note_missing']==missing and type(m['note_missing_reason']) is int and m['note_missing_reason']==missing)
   for reason,field in [('writer_outcome_reason','writer_outcome'),('submitted_number_reason','contains_submitted_number'),('writer_actions_reason','writer_actions_used')]:require(type(m[reason]) is int and m[reason]==int(m[field] is None))
   require(type(m['probability_source']) is int and m['probability_source'] in (0,1,2) and (m['probability_source']==0)==(m['classifier_probability'] is None))
   require(type(m['probability_label_match']) is int and m['probability_label_match'] in (0,1,2))
   require(m['probability_source']==2 or m['probability_label_match']==0)
   if missing:require(m['token_length'] is None and m['classifier_probability'] is None and m['contains_submitted_number'] is None)
   c={k:v for k,v in m.items() if k not in EXTRAS}
   if c['writer_outcome'] is None:c['writer_outcome']='neither' # validation copy only, never published
   if c['classifier_label']=='missing':c['classifier_label']=None
   r['memberships'].append(c)
  clean['rows'].append(r)
 core.validate_public(clean)
