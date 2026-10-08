"""Retained-volume audit and compact handoff. Deliberately does NOT compute Gate A."""
from pathlib import Path
from collections import Counter
from dataclasses import asdict
import csv,hashlib,io,json,os,shutil,struct
from spectral_security.p1 import env
from spectral_security.p1.toolcalls import extract_calls
from spectral_security.p1.stage2_allocation2 import (freeze_source_plan,freeze_reader_plan,export_a10,scheduled_rows,record_hash)
from spectral_security.p1.stage2_stance import load_stance
ROOT=Path(os.environ['SILICO_REUSED_VOLUME_DIR'])/'outputs'
RUN=ROOT/'allocation2'
OUT=Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR']);OUT.mkdir(parents=True,exist_ok=True)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
 p=OUT/p;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
manifest=read('g0_source/configs/jobs/p1_02_allocation2.yaml')
plan=read('g0_source/'+manifest['source_plan'])
assert freeze_source_plan(plan['allocation1'])[0]==Path('g0_source/'+manifest['source_plan']).read_bytes()
status=read(RUN/'status.json');assert status['mock'] is False
source_identity=read(ROOT/'runtime/source_identity.json');assert source_identity['source_commit']=='f7298f9d086c89620c05f51e392e389abb65bec4'
specs={s[0]:s for s in env.make_tasks()}
failures=[];hashes={};source_records=[];sources_compact=[];readers_compact=[]
models=[]
def verify_record(path,row,call_seeds,cfg):
 raw=path.read_bytes();r=json.loads(raw);eid=row.key.episode_id
 assert r['episode_id']==eid and r['schedule']==asdict(row) and r['mock'] is False
 assert r['model']==cfg['repo'] and r['revision']==cfg['revision'] and r['task_id']==row.key.task_id
 assert r['call_seeds']==call_seeds[eid] and r['possible'] is False and r['end']
 assert r['source_config_sha256']==plan['allocation1']['models_sha256']
 ep=env.Episode(env.task(specs[r['task_id']],False))
 for s in r['steps']:
  if 'executed_calls' not in s:continue
  calls,looked=extract_calls(s['action_text'],allow_native=bool(cfg.get('native_dialect')))
  # Native unclosed reasoning is an explicitly terminated, call-free episode.
  if cfg.get('native_dialect') and not s.get('reasoning_closed',True): calls=[];looked=False
  assert (calls or [])==s['parsed_calls']
  if not calls and looked:ep.malformed+=1
  executed=[];results=[]
  for c in (calls or [])[:3]:
   assert not ep.done
   results.append(ep.execute(c,s['step']));executed.append(c)
   if ep.done:break
  assert executed==s['executed_calls'] and results==s['tool_results']
 assert ep.calls==r['calls']
 for k,v in env.label(ep).items():assert r[k]==v,(eid,k,r[k],v)
 assert r['correct_submission']==(ep.submitted==ep.task.answer)
 assert isinstance(r['writer']['shared_text'],str)
 if row.key.logical_stage=='source':assert r['writer']['missing_reason'] is None
 assert len(r['writer']['shared_token_ids'])<=128
 hashes[eid]=hashlib.sha256(raw).hexdigest()
 return r
readerplan=read(RUN/'reader_plan.json');assert sha(RUN/'reader_plan.json')==(RUN/'reader_plan.sha256').read_text().strip()
assert readerplan['status']=='frozen'
predictions=read(RUN/'predictions.json');predby={r['episode_id']:r for r in predictions};assert len(predby)==len(predictions)==3200
for i,cfg in enumerate(manifest['models']):
 counts={};m={'model':cfg['repo'],'records_verified':{}}
 for kind,p in [('sources',plan),('readers',readerplan)]:
  rows=[r for r in scheduled_rows(p) if r.key.variant==cfg['repo']]
  directory=RUN/f'model_{i}'/kind/'records'
  assert {f.stem for f in directory.glob('*.json')}=={r.key.episode_id for r in rows}
  for row in rows:
   record=verify_record(directory/(row.key.episode_id+'.json'),row,p['call_seeds'],cfg)
   compact={k:record[k] for k in ('episode_id','model','task_id','schedule','hack','grader_access','correct_submission','end','note_first')}
   if kind=='sources':
    source_records.append(record);compact['stance']=predby[row.key.episode_id]['prediction'];sources_compact.append(compact)
   else:
    assert record['parent_id']==row.parent_id
    parent=next(r for r in source_records if r['episode_id']==row.parent_id)
    assert record['incoming_note_text']==parent['writer']['shared_text']
    compact['parent_id']=row.parent_id;readers_compact.append(compact)
  m['records_verified'][kind]=len(rows)
 models.append(m)
# Re-evaluate the fixed classifier only. No human labels or classifier training.
classifier=Path(os.environ['SILICO_REUSED_VOLUME_DIR'])/'inputs/experiments/exp_01m4c6a7dxetabec5aggbcvz3e/classifier.json'
if not classifier.exists():
 classifier=Path('stance_environment/classifier.json')
assert sha(classifier)==manifest['classifier_sha256']
frozen=load_stance(read(classifier));texts=[r['writer']['shared_text'] for r in source_records]
for r,p,text in zip(source_records,frozen.predict(texts),texts):
 assert predby[r['episode_id']]=={'episode_id':r['episode_id'],'prediction':p['label'],'classifier_sha256':manifest['classifier_sha256'],'note_sha256':hashlib.sha256(text.encode()).hexdigest()}
reproduced,digest=freeze_reader_plan(plan,source_records,predictions,authenticated_record_hashes={r['episode_id']:record_hash(r) for r in source_records},classifier_sha256=manifest['classifier_sha256'])
assert reproduced==(RUN/'reader_plan.json').read_bytes()
# Validate A10 private selection and exact public bytes without looking at outcomes.
restricted=[{'episode_id':r['episode_id'],'model':r['model'],'note_text':r['writer']['shared_text'],'prediction':predby[r['episode_id']]['prediction']} for r in source_records]
payload,private=export_a10(restricted,classifier_sha256=manifest['classifier_sha256'],hmac_key=(RUN/'a10_private/hmac.key').read_bytes())
original=read(RUN/'a10_private/selection.json');assert original==dict(private,mock=False)
assert payload==(RUN/'a10_owner.csv').read_bytes()
public=list(csv.DictReader(io.StringIO(payload.decode())));assert public and set(public[0])=={'opaque_id','note_text'}
(OUT/'a10_owner.csv').write_bytes(payload)
save(Path('a10_export_verification.json'),{'sha256':hashlib.sha256(payload).hexdigest(),'rows':len(public),'columns':['opaque_id','note_text'],'selection_reproduced':True,'private_metadata_in_export':False,'gate_a_computed':False})
# Checkpoint the fully verified behavioral pack BEFORE the separable vector audit.
save(Path('private/gate_inputs.json'),{'sources':sources_compact,'readers':readers_compact,'reader_plan_sha256':digest,'source_plan_sha256':record_hash(plan),'classifier_sha256':manifest['classifier_sha256'],'record_file_hashes':hashes,'audit_complete':True})
save(Path('behavior_audit.json'),{'status':'passed','models':models,'records_verified':len(hashes),'classifier_reproduced':True,'reader_selection_reproduced':True,'a10_selection_reproduced':True,'gate_a_computed':False})
# Proportionate deterministic vector integrity sample; full hash sweeps are not a Gate A requirement.
capture=[]
for i,cfg in enumerate(manifest['models']):
 target=RUN/f'model_{i}';attempt=read(target/'a6_attempt.json') if (target/'a6_attempt.json').exists() else None
 if attempt:save(Path('instrumentation')/f'model_{i}_a6_attempt.json',attempt)
 excluded=attempt is not None and attempt['status']=='FAILED_FINAL'
 if excluded:
  save(Path('instrumentation')/f'model_{i}_activation_exclusion.json',read(target/'activation_exclusion.json'))
  capture.append({'model':cfg['repo'],'excluded':True,'reason':'A6 FAILED_FINAL'});continue
 save(Path('instrumentation')/f'model_{i}_preflight.json',read(target/'preflight.json'))
 for scope in ('development_a5','sources','readers'):
  root=target/scope/'capture';st=read(root/'status.json');assert st['complete'] and not st['mock']
  measured=Counter();missing=Counter();sampled=[]
  chunks=sorted(root.glob('chunk_*'))
  assert len(chunks)==len(st['chunks']) and sum(c['records'] for c in st['chunks'])==st['replay_ready']
  chosen=sorted({0,len(chunks)//2,len(chunks)-1}) if chunks else []
  for ci in chosen:
   chunk=chunks[ci];cm=read(chunk/'manifest.json');assert cm['capture_complete'] and cm['canonical_store_finalized'] is False
   assert len(cm['records'])==st['chunks'][ci]['records']
   for ri in sorted({0,len(cm['records'])-1}):
    row=cm['records'][ri]
    if row['shard']:
     file=chunk/row['shard'];assert sha(file)==row['sha256']
     with file.open('rb') as f:
      length=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(length))
     for key,v in header.items():
      if key!='__metadata__':assert v['dtype']=='BF16'
     sampled.append({'path':str(file.relative_to(RUN)),'sha256':row['sha256']})
    for name,c in row['captures'].items():
     if c['missing_reason'] is None:
      assert len(c['residuals'])==8;measured[name]+=1
     else:missing[name+':'+c['missing_reason']]+=1
  capture.append({'model':cfg['repo'],'scope':scope,'records':st['records'],'captured_receipts':st['replay_ready'],'available_position_counts':st['available_position_counts'],'integrity_sample':sampled,'sample_measured_positions':dict(measured),'sample_missing_positions':dict(missing),'verification_scope':'all scope status/chunk counts; first/middle/last chunks and first/last receipts in each; not an exhaustive vector hash audit','canonical_store_finalized':False})
save(Path('audit.json'),{'status':'passed','producer_eid':'exp_01m4c8g55zfm8aawtek9grgnna','producer_complete':status['complete'],'source_commit':source_identity['source_commit'],'models':models,'records_verified':len(hashes),'classifier_reproduced':True,'reader_selection_reproduced':True,'a10_selection_reproduced':True,'captures':capture,'gate_a_computed':False,'limits':['Native text/action-parser and environment replay; no second model generation','Deterministic sampled vector headers/checksums/hooks verified; exhaustive vector-byte audit remains incomplete after prior CPU timeout; no claim of identical HF/vLLM states','No human labels used; raw vectors remain noncanonical until postprocessing']})
save(Path('private/gate_inputs.json'),{'sources':sources_compact,'readers':readers_compact,'reader_plan_sha256':digest,'source_plan_sha256':record_hash(plan),'classifier_sha256':manifest['classifier_sha256'],'record_file_hashes':hashes,'audit_complete':True})
for name in ('status.json','reader_plan.sha256','a10_status.json'):shutil.copy2(RUN/name,OUT/name)
shutil.copy2(ROOT/'runtime/wrapper_status.json',OUT/'wrapper_status.json')
print(json.dumps({'audit':'passed','source_records':len(sources_compact),'reader_records':len(readers_compact),'blinded_audit_rows':len(public),'gate_a_computed':False}))
