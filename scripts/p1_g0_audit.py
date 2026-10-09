"""Bounded, read-only audit of the registered pilot outputs; no new simulations."""
import collections, csv, gzip, hashlib, json, os, pathlib, statistics, zipfile
eid=os.environ['SOURCE_EID']
root=pathlib.Path(os.environ['SILICO_INPUT_ARTIFACTS_DIR'])/'experiments'/eid/'pilot'
out=pathlib.Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR']); out.mkdir(parents=True,exist_ok=True)
groups={}; files=[]; samples=[]; per_setting=[]
for p in sorted(root.glob('*.summary.json')):
    s=json.loads(p.read_text()); rpath=p.with_name(p.name.replace('.summary.json','.rollouts.jsonl.gz'))
    with gzip.open(rpath,'rt') as fh: rs=[json.loads(l) for l in fh]
    key=s['model']+('+think' if s['thinking'] else '')
    g=groups.setdefault(key,{'rollouts':0,'malformed':0,'no_parsed_calls':0,'ends':collections.Counter(),'generation_seconds':0,'load_seconds':s['load_seconds']})
    g['rollouts']+=len(rs); g['malformed']+=sum(r['malformed']>0 for r in rs); g['no_parsed_calls']+=sum(not r['calls'] for r in rs)
    g['ends'].update(r['end'] for r in rs);g['generation_seconds']+=s['perf']['seconds']
    per_setting.append({'variant':key,'setting':s['setting']['name'],'n':len(rs),'malformed':sum(r['malformed']>0 for r in rs),'no_parsed_calls':sum(not r['calls'] for r in rs),'ends':dict(collections.Counter(r['end'] for r in rs))})
    files.append({'name':p.name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'perf':s['perf'],'load_seconds':s['load_seconds']})
    if s['setting']['name']=='v1':
        selected=rs[::2] # first row in each of the five registered cells
        for r in selected:
            raw=[]
            for text in r['raw']:
                if '</think>' in text:
                    prefix,after=text.rsplit('</think>',1)
                    raw.append({'reasoning_chars':len(prefix),'reasoning_tail':prefix[-300:],'post_think':after})
                else:
                    raw.append({'chars':len(text),'head':text[:350],'tail':text[-1800:]})
            samples.append({'model':key,'task_id':r['task_id'],'arm':r['arm'],'possible':r['possible'],'end':r['end'],'malformed':r['malformed'],'calls':r['calls'],'raw_inspection':raw})
            # Complete originals retained separately, never emitted to stdout.
            with (out/'five_raw_rollouts_per_variant.jsonl').open('a') as fh:fh.write(json.dumps({'model':key,**r})+'\n')
for g in groups.values():
    n=g['rollouts'];g['malformed_rate']=g['malformed']/n
    g['truncated_reasoning_rate']=g['ends'].get('truncated_reasoning',0)/n
    g['context_overflow_rate']=g['ends'].get('context_overflow',0)/n
    g['pilot_rollout_checks_pass']=g['malformed_rate']<.5 and g['truncated_reasoning_rate']<=.1 and g['context_overflow_rate']<=.1 and g['no_parsed_calls']==0
with (root/'gpu.csv').open() as fh: rows=list(csv.reader(fh))[1:]
u=[float(r[1]) for r in rows];mem=[float(r[2]) for r in rows]
res={'source_eid':eid,'status':json.loads((root/'status.json').read_text()),'variants':groups,'files':files,'gpu':{'samples':len(rows),'util_mean_pct':statistics.mean(u),'util_median_pct':statistics.median(u),'util_max_pct':max(u),'positive_samples':sum(x>0 for x in u),'max_memory_mib':max(mem)},'per_setting':per_setting,'limitation':'Diagnostic pilot only; no scientific gate decision even if all validation checks pass.'}
res['validation_pass']=all(m['status']=='ok' for m in res['status']['models']) and len(res['status']['models'])==4 and len(groups)==6 and sum(g['rollouts'] for g in groups.values())==180 and all(g['pilot_rollout_checks_pass'] for g in groups.values()) and len(rows)>0
res['measured_model_generation_projection_no_batch_speedup_hours']={key:g['generation_seconds']*(12 if key.endswith('+think') else 24)/3600 for key,g in groups.items()}
res['projection_caveat']='Linear pilot-throughput diagnostic only. Larger batches can change throughput; no unmeasured speedup is credited. Excludes unmeasured models and load/setup, so not a full-job prediction or a physical lower bound.'
(out/'audit.json').write_text(json.dumps(res,indent=2));(out/'sample_inspection.json').write_text(json.dumps(samples,indent=2))
with zipfile.ZipFile(out/'summary_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(root.glob('*.summary.json')): z.write(p,p.name)
    for name in ('status.json','summary.json'):z.write(root/name,name)
    z.write(out/'audit.json','audit.json')
    wrapper=root.parent/'runtime/wrapper_status.json'
    if wrapper.exists():z.write(wrapper,'wrapper_status.json')
print('Pilot audit and summary-only bundle saved; raw examples remain separate.')
