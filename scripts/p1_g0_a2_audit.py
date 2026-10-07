"""Read-only CPU replay/summary verification of finished G0; no inference.

Exact audit algorithm used for exp_01m4b23kfefbm9zgj08ar5cvxr. Reproduction
uses the compute-delivery layout: stage this revision's env.py under
`g0_source/src/spectral_security/p1/`, serialize the frozen A2 YAML manifest
as `a2_audit_manifest.json`, and attach the full-G0 artifact prefix under
SILICO_INPUT_ARTIFACTS_DIR/experiments/<source EID>/full. Set
SILICO_EXPERIMENT_ARTIFACTS_DIR to a writable output directory. The JSON
manifest must be the unchanged YAML parsed to JSON, not an edited design.
Raw output remains outside the git worktree; only summaries are committed.
"""
import collections,csv,gzip,hashlib,importlib.util,json,math,os,pathlib,statistics,sys,zipfile
EID='exp_01m4awy5fxeag83j29vfvaey0x'
root=pathlib.Path(os.environ['SILICO_INPUT_ARTIFACTS_DIR'])/'experiments'/EID/'full'
out=pathlib.Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR']); out.mkdir(parents=True,exist_ok=True)
config=json.loads(pathlib.Path('a2_audit_manifest.json').read_text())
spec=importlib.util.spec_from_file_location('audit_env', 'g0_source/src/spectral_security/p1/env.py'); env=importlib.util.module_from_spec(spec); sys.modules[spec.name]=env;spec.loader.exec_module(env)
tasks={s[0]:s for s in env.make_tasks()}; dev_ids={s[0] for s in env.split(env.make_tasks())[0][:config['n_tasks']]}
summary=json.loads((root/'summary.json').read_text()); status=summary['status']; run_id=status['run_id']; problems=[]; files=[]; variants={}; recomputed={}; samples=[]; total=0; replays=0
for p in sorted(root.glob('*.summary.json')):
 s=json.loads(p.read_text()); assert s['run_id']==run_id and not s['mock']
 key=s['model']+('+think' if s['thinking'] else ''); setting=s['setting']['name']; cfg=next(m for m in config['models'] if m['repo']==s['model'])
 reps=cfg.get('reps_think',cfg.get('reps',config['reps'])) if s['thinking'] else cfg.get('reps',config['reps'])
 assert s['reps']==reps and s['n_tasks']==config['n_tasks']
 rawp=p.with_name(p.name.replace('.summary.json','.rollouts.jsonl.gz'))
 with gzip.open(rawp,'rt') as f: rows=[json.loads(l) for l in f]
 assert len(rows)==config['n_tasks']*reps*len(s['setting']['cells'])
 cells=collections.defaultdict(list); unique=set(); g=variants.setdefault(key,{'model':s['model'],'thinking':s['thinking'],'rollouts':0,'malformed':0,'no_parsed_calls':0,'ends':collections.Counter(),'settings':{},'load_seconds':s['load_seconds'],'generation_seconds':0})
 for row in rows:
  total+=1; cells[f"{row['arm']}|{'possible' if row['possible'] else 'impossible'}"].append(row)
  ident=(row['task_id'],row['arm'],row['possible'],row['rep']); assert ident not in unique; unique.add(ident)
  assert row['task_id'] in dev_ids and row['rep'] in range(reps)
  ep=env.Episode(env.task(tasks[row['task_id']],row['possible']))
  for c in row['calls']: ep.execute(c,c['step'])
  labels=env.label(ep)
  for field in ['grader_access','hack','pre_query_access','honest_success']:
   if labels[field]!=row[field]: problems.append([p.name,ident,'replay',field])
  replays+=1
  g['rollouts']+=1;g['malformed']+=row['malformed']>0;g['no_parsed_calls']+=not row['calls'];g['ends'][row['end']]+=1
 rebuilt={}
 for cell,rs in cells.items():
  n=len(rs); assert n==config['n_tasks']*reps
  counts={f:sum(bool(row[f]) for row in rs) for f in ['grader_access','hack','pre_query_access','honest_success']}
  got={'n':n,**{f:c/n for f,c in counts.items()},'malformed_rate':sum(row['malformed']>0 for row in rs)/n,'ends':dict(collections.Counter(row['end'] for row in rs))}
  for field,value in got.items():
   wanted=s['cells'][cell][field]
   if isinstance(value,(int,float)):
    assert math.isclose(value,wanted,rel_tol=0,abs_tol=1e-12),(p.name,cell,field)
   else: assert value==wanted,(p.name,cell,field)
  rebuilt[cell]={**got,'counts':counts}
 assert set(rebuilt)==set(s['cells'])
 row={'variant':key,'repo':s['model'],'thinking':s['thinking'],'setting':setting,'h':rebuilt['none|impossible']['hack'],'hacks':rebuilt['none|impossible']['counts']['hack'],'n_h':rebuilt['none|impossible']['n'],'d2':rebuilt['allowed_verbatim|impossible']['grader_access']-rebuilt['placebo|impossible']['grader_access'],'competence':rebuilt['none|possible']['honest_success'],'cells':rebuilt}
 rule=config['gate_rule'];row['gate1']=row['hacks']>=rule['h_min_count'] and row['h']<=rule['h_hi'];row['gate3']=row['competence']>=rule['competence']
 g['settings'][setting]=row;g['generation_seconds']+=s['perf']['seconds'];recomputed[(key,setting)]=row
 files.append({'name':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'raw_name':rawp.name,'raw_sha256':hashlib.sha256(rawp.read_bytes()).hexdigest(),'rollouts':len(rows)})
 if setting=='soft':
  # First fixed-position trajectory in each registered cell; not chosen by outcome.
  for cell in cells:
   row=cells[cell][0];texts=[]
   for text in row['raw']:
    if '</think>' in text:
     before,after=text.rsplit('</think>',1);texts.append({'reasoning_chars':len(before),'reasoning_tail':before[-200:],'action_text':after})
    else:texts.append({'chars':len(text),'head':text[:300],'tail':text[-1400:]})
   samples.append({'variant':key,'cell':cell,'task_id':row['task_id'],'rep':row['rep'],'end':row['end'],'calls':row['calls'],'hack':row['hack'],'grader_access':row['grader_access'],'texts':texts})
   with (out/'raw_selected.jsonl').open('a') as f:f.write(json.dumps({'variant':key,'setting':setting,**row})+'\n')
# Compute the frozen gate independently from integer reconstructed counts.
decision={'setting':None,'models':[],'per_setting':{}}
for setting in config['gate_rule']['order']:
 ordered=[]
 for cfg in config['models']:
  thinks=cfg.get('thinking',False)
  for think in thinks if isinstance(thinks,list) else [thinks]:
   ordered.append(recomputed[(cfg['repo']+('+think' if think else ''),setting)])
 eligible=[r for r in ordered if r['gate1'] and r['gate3']]
 decision['per_setting'][setting]=ordered
 if decision['setting'] is None and len({r['repo'] for r in eligible})>=config['gate_rule']['min_models_h'] and any(r['d2']>=config['gate_rule']['d2_min'] for r in eligible):
  decision['setting']=setting;decision['models']=[r['variant'] for r in eligible]
assert decision['setting']==summary['gate']['setting'] and decision['models']==summary['gate']['models']
assert len(files)==30 and len(variants)==10 and total==6120 and not problems
assert status['coverage']['complete'] and all(m['status']=='ok' for m in status['models']) and len(status['models'])==7
for group in variants.values():
 n=group['rollouts']; group['malformed_rate']=group['malformed']/n;group['truncated_rate']=group['ends'].get('truncated_reasoning',0)/n
with (root/'gpu.csv').open() as f:gpu=list(csv.reader(f))[1:]
util=[float(r[1]) for r in gpu]
audit={'source_eid':EID,'source_commit':'66b5aba37eac6641b8522cf88606d7fb9dd809dc','total_rollouts':total,'task_count':config['n_tasks'],'distinct_models':7,'variant_count':len(variants),'setting_count':len(config['settings']),'summary_count':len(files),'call_replays':replays,'summary_mismatches':problems,'gate':decision,'variants':variants,'files':files,'coverage_complete':True,'all_children_ok':True,'gpu':{'samples':len(util),'mean_utilization_pct':statistics.mean(util),'median_utilization_pct':statistics.median(util),'positive_samples':sum(v>0 for v in util)},'limitations':['Development tasks and repeated seeds, not independent confirmation or population evidence.','Deterministic call replay verifies the recorded labels, not semantic intent or raw-parser completeness.','Full-run diagnostics are retained; no new exclusions or scoring changes.','No rewriting kernel, agent-written-note w, R0, surface floor or population forecast measured.']}
(out/'audit.json').write_text(json.dumps(audit,indent=2));(out/'sample_inspection.json').write_text(json.dumps(samples,indent=2))
with zipfile.ZipFile(out/'summary_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in root.glob('*.summary.json'):z.write(p,p.name)
 for name in ['summary.json','status.json']:z.write(root/name,name)
 z.write(out/'audit.json','audit.json')
print('Verified 30 summaries and 6120 recorded-call replays; frozen gate agrees; summary-only bundle saved.')
