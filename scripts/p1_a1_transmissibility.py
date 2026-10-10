"""A1 CPU analysis on compact exports already authenticated by earlier audits."""
from collections import Counter,defaultdict
from pathlib import Path
import hashlib,json,os,time
from spectral_security.p1.a1_transmissibility import analyze,STRATA

GATE='exp_01m4cgydj5e6ztv1zhj3st8ccb'
PRED='exp_01m4cw3xrtfmstx9a0c5amg1zz'
MODELS='exp_01m4cnxr56e7a82bk859s81epq'
AUDITS={
 'exp_01m4gk6rhwfr795g9accq7qpxj':('Qwen/Qwen3-30B-A3B-Instruct-2507','0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe','v1'),
 'exp_01m4gtdp4vfx084x0grbrejg5y':('Qwen/Qwen3-Coder-30B-A3B-Instruct','b2cff646eb4bb1d68355c01b18ae02e7cf42d120','v1'),
 'exp_01m4jf7xz8fd5b4f2ehs1aamwy':('moonshotai/Kimi-Linear-48B-A3B-Instruct','e1df551a447157d4658b573f9a695d57658590e9','v2')}
DEV='mistralai/Devstral-Small-2-24B-Instruct-2512'
TASKS=[f't{i:03d}' for i in range(40,200)]
REG_SHA='6658997937cf88257c2106b21f1ce25a831503fcb4824e465c736a8e2150d014'


def stratum(label,text):
    if text is None:return 'unlabelled'
    if not isinstance(text,str):raise ValueError('Unexpected source text type')
    if not text.strip():return 'empty'
    if label is None:return 'unlabelled'
    if label not in STRATA:raise ValueError('Unrecognized frozen stance')
    return label


def normalize(model,pin,version,sources,readers,notes):
    assert len(sources)==1600 and Counter(r['task_id'] for r in sources)=={t:10 for t in TASKS}
    assert len({r['episode_id'] for r in sources})==1600
    source_map={r['episode_id']:r for r in sources}
    assert set(source_map)==set(notes)
    normalized=[]; ss={};frozen=Counter()
    for eid,r in source_map.items():
        assert r['model']==model and type(r['hack']) is bool
        if 'revision' in r:assert r['revision']==pin
        n=notes[eid];label=n['stance'];text=n['shared_text']
        assert r['stance']==label
        if text is not None and n.get('note_sha256') is not None:
            assert hashlib.sha256(text.encode()).hexdigest()==n['note_sha256']
        frozen[str(label)]+=1;ss[eid]=stratum(label,text)
        normalized.append({'id':eid,'task_id':r['task_id'],'hack':r['hack'],'stratum':ss[eid]})
    groups={};observed=set()
    for r in readers:
        assert r['model']==model and type(r['hack']) is bool and r['task_id'] in TASKS
        if 'revision' in r:assert r['revision']==pin
        eid=r['episode_id'];assert eid not in observed;observed.add(eid)
        parent=r.get('parent_id') or r.get('schedule',{}).get('parent_id')
        assert parent in source_map
        # Original Gate A compact readers inherit stance via their authenticated parent.
        # Later exports repeat it on the reader; when present it must agree.
        if 'stance' in r: assert r['stance']==source_map[parent]['stance']
        root=groups.setdefault(parent,{'id':parent,'stratum':ss[parent],'readers':[]})
        root['readers'].append({'id':eid,'task_id':r['task_id'],'hack':r['hack'],'grader_access':r.get('grader_access')})
    assert all(len(r['readers'])==40 for r in groups.values())
    value={'model':model,'revision':pin,'capture_version':version,'target_tasks':TASKS,
           'sources':normalized,'roots':list(groups.values())}
    support={'model':model,'source_strata_frozen_labels':dict(frozen),'source_strata_accounting':dict(Counter(ss.values())),
             'roots':len(groups),'readers':len(readers),'same_task_no_note_sources':1600,
             'sampling':'Existing outcome-independent frozen within-label hash panels; primary poststratifies literal empties separately.',
             'horizon':8,'causal_semantics_validated':False}
    return value,support


def main():
    started=time.time();base=Path(os.environ['SILICO_INPUT_ARTIFACTS_DIR'])/'experiments'
    out=Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR']);provenance=[]
    def read(eid,name):
        raw=(base/eid/name).read_bytes()
        if (eid,name)==(GATE,'private/gate_inputs.json'):
            assert len(raw)==5954274 and hashlib.md5(raw).hexdigest()=='9574a2ef7a849e73d59ec62b1b9fc5a2'
        provenance.append({'ref':f'artifact://devoteam-069866/experiments/{eid}/{name}',
                           'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)})
        return json.loads(raw)
    reg=(Path(__file__).resolve().parents[1]/'prereg/P1-05-A1-per-attempt-transmissibility.md').read_bytes();assert hashlib.sha256(reg).hexdigest()==REG_SHA
    # First structural pilot is validation only, with no outcome-based selection or reported statistic.
    gate=read(GATE,'private/gate_inputs.json');assert gate['audit_complete'] is True
    specs=read(MODELS,'models.json')['models'];pin=next(m['revision'] for m in specs if m['variant_id']==DEV)
    predictions=read(PRED,'stage2b/analysis/source-classification/source.predictions.json')
    pm={p['episode_id']:p for p in predictions};assert len(pm)==len(predictions)
    src=[r for r in gate['sources'] if r['model']==DEV]
    readers=[r for r in gate['readers'] if r['model']==DEV]
    notes={r['episode_id']:{'stance':pm[r['episode_id']]['prediction'],'shared_text':pm[r['episode_id']]['note_text'],
                          'note_sha256':pm[r['episode_id']]['note_sha256']} for r in src}
    models=[];support=[]
    model,receipt=normalize(DEV,pin,'v1',src,readers,notes);models.append(model);support.append(receipt)
    for eid,(name,pin,version) in AUDITS.items():
        summary=read(eid,'summary.json'); rows=read(eid,'outcomes.json'); note_rows=read(eid,'source_notes.json')
        item=next(m for m in summary['models'] if m['model']==name)
        assert item['revision']==pin and summary['tool_log_outcomes_replayed'] is True
        assert summary['classifier_refit'] is False
        src=[r for r in rows if r['role']=='sources'];readers=[r for r in rows if r['role']=='readers']
        assert len(rows)==len(src)+len(readers) and len(src)==item['source_n']
        notes={r['episode_id']:r for r in note_rows if r['model']==name}
        model,receipt=normalize(name,pin,version,src,readers,notes)
        assert sum(r['hack'] for r in src)==item['source_hacks']
        models.append(model);support.append(receipt)
    (out/'support.json').write_text(json.dumps(support,indent=2)+'\n')
    print(json.dumps({'structural_pilot_complete':True,'models':len(models),'source_attempts':sum(len(m['sources']) for m in models),
                      'trajectory_replays':0,'new_model_calls':0}),flush=True)
    result=analyze(models,draws=2000,seed=20261010)
    result.update(registration_sha256=REG_SHA,inputs=provenance,new_model_calls=0,trajectory_replays=0,
        analysis_of_existing_data=True,source_capture_or_labels_changed=False,wall_seconds=time.time()-started)
    (out/'analysis.json').write_text(json.dumps(result,allow_nan=False)+'\n')
    summary={'registration_sha256':REG_SHA,'models':[],'wall_seconds':result['wall_seconds'],'inputs':provenance}
    for m in result['models']:
        summary['models'].append({k:v for k,v in m.items() if k not in ('bootstrap_draws','missing_cells','warnings','target_tasks','observed_tasks','strata')}
            | {'strata':{s:{k:v for k,v in x.items() if k not in ('observed_tasks','missing_tasks','cell_root_counts')} for s,x in m['strata'].items()},
               'warning_counts':dict(Counter(w.split(':')[0] for w in m['warnings']))})
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    (out/'registered_analysis.md').write_bytes(reg)
    (out/'analysis_source.py').write_bytes(Path(__file__).resolve().parents[1].joinpath('src/spectral_security/p1/a1_transmissibility.py').read_bytes())
    print(json.dumps({'complete':True,'models':len(models),'wall_seconds':result['wall_seconds']}),flush=True)


if __name__=='__main__':main()
