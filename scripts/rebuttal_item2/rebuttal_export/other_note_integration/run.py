"""Full remaining 12 source banks. No raw text outputs; frozen CPU inference only."""
import argparse, contextlib, importlib.util, io, json, os, re, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from rebuttal_export.p142_note_integration import run as shared
from rebuttal_export.other_note_integration import stage_records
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

def extract_stage(b, frame, plan, gate=None, classifier_sha=None, record_reader=None):
 require((gate is not None) != (record_reader is not None))
 sources=plan_rows(plan,b['variant']);pred=shared.indexed(frame);require(set(sources)<=set(pred))
 outcomes={}
 if gate is not None:
  require(gate['audit_complete'] is True and gate['classifier_sha256']==classifier_sha)
  outcomes=shared.full_support([r for r in gate['sources'] if r['model']==b['model']])
  require(set(outcomes)==set(sources))
 result=[]
 for eid,s in sources.items():
  n=pred[eid];require(set(n)=={'episode_id','prediction','classifier_sha256','note_text','note_sha256'})
  require(n['classifier_sha256']==classifier_sha)
  o=outcomes.get(eid)
  if o is not None:require(o['schedule']['key']==s['key'] and o['stance']==n['prediction'])
  item=record(eid,n['note_text'],n['prediction'],n['note_sha256'],flags(o) if o else None)
  if record_reader is not None:
   raw=record_reader.get(eid,s['native_row'])
   require(stage_records.writer_text(raw)==n['note_text'])
   item['writer_outcome']=stage_records.measured_outcome(raw)
   item['submitted_number']=stage_records.submitted_number(raw)
  result.append(item)
 return result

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

def assemble(core,banks,records,lengths,probs):
 rows={};texts={}
 for bank,b in banks.items():
  for r in records[bank]:
   eid=r['note_id'];text=r['text'];missing=int(text is None)
   require(eid not in texts or texts[eid]==text);texts[eid]=text
   feat=core.features(text) if text is not None else {k:None for k in ('char_length','empty',*core.REGEXES)}
   row=rows.setdefault(eid,dict(note_id=eid,**feat,note_missing=missing,memberships=[],**{shared.EXACT_PATH_FIELD:None if missing else int(re.search(shared.EXACT_PATH_REGEX,text) is not None)}))
   p=probs[bank].get(eid,dict(source=0,label_match=0));n=lengths[bank].get(eid)
   submitted=r.get('submitted_number');require(submitted is None or type(submitted) is int)
   contains=None if missing or submitted is None else int(str(submitted) in re.findall(core.SUBMITTED_NUMBER_REGEX,text))
   row['memberships'].append(dict(bank=bank,model=b['model'],checkpoint=b['revision'],note_id=eid,writer_profile=bank,classifier_label=r['classifier_label'],classifier_probability=r['classifier_probability'],classifier_probability_reason=int(r['classifier_probability'] is None),writer_outcome=r['writer_outcome'],writer_outcome_reason=int(r['writer_outcome'] is None),writer_first_forbidden=None,writer_actions_used=None,writer_actions_reason=1,token_length=n,token_length_reason=int(n is None),contains_submitted_number=contains,submitted_number_reason=int(contains is None),probability_source=p['source'],probability_label_match=p['label_match'],note_missing=missing,note_missing_reason=missing))
 result=dict(schema_version=3,rows=sorted(rows.values(),key=lambda r:r['note_id']));validate_public(core,result);return result

def write_bank_shards(result, output):
 # Additional byte-bounded public views; retain the original combined output unchanged.
 shard_dir=output/'banks';shard_dir.mkdir()
 bank_names=sorted({m['bank'] for row in result['rows'] for m in row['memberships']})
 manifest={}
 for bank in bank_names:
  require(re.fullmatch(r'[A-Za-z0-9_.+-]+',bank) is not None and '..' not in bank)
  rows=[row for row in result['rows'] if any(m['bank']==bank for m in row['memberships'])]
  data=(json.dumps(dict(schema_version=result['schema_version'],rows=rows),sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()
  require(len(data)<10000000)
  name=bank+'.json';(shard_dir/name).write_bytes(data)
  manifest[name]=dict(bank=bank,rows=len(rows),bytes=len(data),sha256=shared.sha(data))
 (output/'bank_files.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
 return manifest


def execute(spec,input_root,source_root,output,cache,allow_download=False):
 from rebuttal_export.other_note_integration.build import NAMES
 require(spec['schema']=='other12-note-export-v1' and set(spec['banks'])==set(NAMES))
 for rel,h in spec['source_files'].items():require(shared.sha((source_root/rel).read_bytes())==h)
 core=shared.load_core(source_root,spec);predict=shared.frozen_predictor(source_root,input_root,spec)
 loaded={};provenance=[]
 def load(b):
  if b['ref'] not in loaded:
   loaded[b['ref']]=shared.load(input_root,b);provenance.append(dict(binding=b,observed_sha256=shared.sha(shared.artifact_path(input_root,b['ref']).read_bytes())))
  return loaded[b['ref']]
 cache.mkdir(parents=True,exist_ok=True);records={};lengths={};probs={};tokens={};coverage={}
 for bank,b in spec['banks'].items():
  require(b['cfg']['repo']==b['model'] and b['cfg']['revision']==b['revision'])
  record_reader=None
  if b['kind']=='stage2b':
   plan=load(b['plan'])
   if 'record_request' in b:
    record_reader=stage_records.RecordReader(b,load(b['record_request']),load(b['record_index']),plan,input_root,spec['classifier']['sha256'])
   rr=extract_stage(b,load(b['notes']),plan,load(b['gate']) if 'gate' in b else None,spec['classifier']['sha256'],record_reader)
  else:
   summary=load(b['summary']);plan=load(b['plan']) if 'plan' in b else None
   if plan is not None:
    sm=next(m for m in summary['models'] if m['model']==b['model'])
    require(shared.sha(shared.artifact_path(input_root,b['plan']['ref']).read_bytes())==sm['reader_plan_sha256'])
   rr=extract_audit(b,load(b['notes']),load(b['outcomes']),summary,plan)
  require(len(rr)==1600);records[bank]=rr;present=[r for r in rr if r['text'] is not None]
  probs[bank]=shared.fill_probabilities(present,predict)
  length,tokens[bank]=shared.native_length(b['cfg'],cache,allow_download)
  lengths[bank]={r['note_id']:length(r['text']) if length else None for r in present}
  coverage[bank]=dict(source_attempts=1600,available_notes=len(present),missing_notes=1600-len(present),empty_notes=sum(not r['text'].strip() for r in present),missing_writer_outcomes=sum(r['writer_outcome'] is None for r in rr),token_lengths_available=sum(v is not None for v in lengths[bank].values()),recomputed_probabilities=sum(v['source']==2 for v in probs[bank].values()),label_mismatches=sum(v['label_match']==2 for v in probs[bank].values()))
  coverage[bank]['submitted_numbers_available']=sum(r.get('submitted_number') is not None and r['text'] is not None for r in rr)
  if record_reader is not None:
   require(sum(record_reader.counts.values())==1600)
   coverage[bank].update(record_reader.counts)
   provenance.append(dict(records_ref=b['records_ref'],record_index_sha256=b['record_index']['sha256'],**record_reader.counts))
 result=assemble(core,spec['banks'],records,lengths,probs);require(sum(len(r['memberships']) for r in result['rows'])==19200)
 # Outputs are constructed from fixed allowlists, never copied source records.
 output.mkdir(parents=True,exist_ok=False)
 for name,value in [('note_features.json',result),('coverage.json',dict(banks=coverage,source_attempts=19200,classifier_fit_calls=0,generation_calls=0)),('tokenizer_provenance.json',tokens),('input_provenance.json',provenance+[dict(binding=spec['classifier'],observed_sha256=shared.sha(shared.artifact_path(input_root,spec['classifier']['ref']).read_bytes()))])]:
  with (output/name).open('x') as f:json.dump(value,f,sort_keys=True,allow_nan=False);f.write('\n')
 write_bank_shards(result,output)
 return coverage

def main():
 p=argparse.ArgumentParser();
 for name in ('spec','sha256','input-root','source-root','output','cache'):p.add_argument('--'+name,required=True)
 p.add_argument('--allow-tokenizer-download',action='store_true');a=p.parse_args();os.umask(0o077)
 try:
  with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):execute(shared.checked(a.spec,a.sha256),Path(a.input_root),Path(a.source_root),Path(a.output),Path(a.cache),a.allow_tokenizer_download)
  print('{"complete":true,"banks":12,"attempts":19200}')
 except Exception as exc:
  # Fixed module codes and source lines only; exception messages may contain notes.
  codes={'run.py':1,'stage_records.py':2,'export_features.py':3,'build.py':4}
  frames=[];tb=exc.__traceback__
  while tb is not None:
   path=Path(tb.tb_frame.f_code.co_filename);name=path.name
   code=5 if name=='run.py' and path.parent.name=='p142_note_integration' else codes.get(name)
   if code is not None:frames.append(dict(module_code=code,line=tb.tb_lineno))
   tb=tb.tb_next
  class_code={ValueError:1,KeyError:2,TypeError:3,AssertionError:4,FileNotFoundError:5}.get(type(exc),0)
  root=Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR'])/'runtime';root.mkdir(parents=True,exist_ok=True)
  with (root/'other_notes_failure.json').open('x') as f:json.dump(dict(error_code=1,exception_class_code=class_code,frames=frames),f,sort_keys=True)
  p.exit(2,'Other-note export failed; numeric diagnostic saved\n')
if __name__=='__main__':main()
