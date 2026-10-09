#!/usr/bin/env python3
"""One model's four frozen salience levels, native generation and frozen stance.

No new fitting/capture. The shell owns allocation accounting and a hard process-
group deadline. Finished records/progress are immutable and indexed relatively,
so an explicitly copied output tree supports continuation without regeneration.
Interrupted unfinished episodes are retained and reported, never silently rerun.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from p1_track1_execute import (dump, read, digest, sha_file, authenticated_file,
    real_backend_factory, supervise, writer_text)
from spectral_security.p1.salience_generation import (MODEL_PINS, SalienceRow,
    plan_fullhash, run_salience, _authenticate)
from spectral_security.p1.salience_protocol import (CLASSIFIER_SHA256, freeze_readers,
    text_hash)


def immutable(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError('Frozen output changed: ' + str(path))
    else:
        dump(path, value, exclusive=True)
    return path


def work_identity(r):
    # Artifact bytes, not placement paths, define continuation identity. Runtime
    # request receipts retain the exact interpreter, locations and deadline.
    return {'model_id':r['model_id'], 'cap_h100_hours':r['cap_h100_hours'],
        'freeze_manifest':r['freeze_manifest']['sha256'],
        'initial_plans':{k:v['sha256'] for k,v in r['initial_plans'].items()},
        'initial_seed_registry':r['initial_seed_registry']['sha256'],
        'additional_seed_registries':[v['sha256'] for v in r.get('additional_seed_registries',[])],
        'classifier':r['classifier']['sha256']}


@contextmanager
def locked_output(r):
    out=Path(r['output_dir'])
    if not out.is_absolute():raise ValueError('Absolute output directory required')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        immutable(out/'work_identity.json',work_identity(r))
        dump(out/('runtime_request.'+uuid.uuid4().hex+'.json'),r,exclusive=True)
        yield out


def left(r):
    result = float(r['deadline_epoch']) - time.time()
    if result <= 0:
        raise TimeoutError('Salience allocation deadline reached')
    return result


class Store:
    def __init__(self, out, plan):
        self.out, self.plan = Path(out), plan
        self.index, self.events = {}, {}
        old = read(self.out/'record_index.json') if (self.out/'record_index.json').exists() else {}
        for eid in plan['rows']:
            path = self.out/'records'/f'{eid}.json'
            if path.exists():
                rec = self.validate(read(path), eid)
                spec = {'path':str(path.relative_to(self.out)), 'sha256':sha_file(path),
                        'record_sha256':digest(rec)}
                if eid in old and old[eid] != spec:
                    raise ValueError('Indexed record changed')
                self.index[eid] = spec
        if set(old) - set(self.index):
            raise ValueError('Indexed record missing or foreign')
        dump(self.out/'record_index.json', self.index)

    def validate(self, rec, eid):
        row = self.plan['rows'][eid]
        if (rec['episode_id'] != eid or rec['schedule'] != row
                or rec['row_sha256'] != digest(row)
                or digest(rec['config']) != digest(self.plan['config'])
                or rec['config_sha256'] != digest(self.plan['config'])
                or rec['plan_fullhash'] != self.plan['fullhash']
                or rec['call_seeds'] != self.plan['call_seeds'][eid]):
            raise ValueError('Record does not match frozen plan')
        return rec

    def record(self, eid):
        spec = self.index[eid]; path = self.out/spec['path']
        if sha_file(path) != spec['sha256']:
            raise ValueError('Record bytes changed')
        return self.validate(read(path), eid)

    def complete(self, rec):
        eid = rec['episode_id']; self.validate(rec,eid)
        if eid in self.index:
            raise ValueError('Record overwrite')
        path = self.out/'records'/f'{eid}.json'
        dump(path,rec,exclusive=True)
        self.index[eid] = {'path':str(path.relative_to(self.out)), 'sha256':sha_file(path),
                           'record_sha256':digest(rec)}
        dump(self.out/'record_index.json',self.index)

    def progress(self, rec):
        eid=rec['episode_id'];self.validate(rec,eid)
        n=self.events.get(eid,0)
        dump(self.out/'progress'/eid/f'{n:04d}.json',rec,exclusive=True)
        self.events[eid]=n+1
        if rec.get('incomplete') is False:
            self.complete(rec)


def execute_role(r, out, plan, role, tok, gen, *, incoming=None):
    store = Store(out,plan)
    rows = [SalienceRow(**v) for v in plan['rows'].values() if v['kind']==role]
    ready,blocked=[],{}
    for row in rows:
        eid=row.episode_id
        if eid in store.index: continue
        if (out/'started'/f'{eid}.json').exists() or (out/'progress'/eid).exists():
            blocked[eid]='interrupted_retained_no_regeneration';continue
        ready.append(row)
    for start in range(0,len(ready),32):
        # Avoid starting a new batch in the last three minutes. This is a
        # checkpointing heuristic, not an episode time limit or score rule.
        if left(r)<180: break
        batch=ready[start:start+32]
        for row in batch:
            dump(out/'started'/f'{row.episode_id}.json',
                 {'episode_id':row.episode_id,'plan_fullhash':plan['fullhash'],
                  'call_seeds':plan['call_seeds'][row.episode_id]},exclusive=True)
        result=run_salience(plan['config'],tok,batch,plan['call_seeds'],gen,
              level=plan['level'],incoming_notes=incoming or {},frozen_plan=plan,
              progress_callback=store.progress,batch_size=32)
        for rec in result:
            if rec['episode_id'] not in store.index: store.complete(rec)
        dump(out/'status.json',{'role':role,'planned':len(rows),'completed':len(store.index),'complete':False})
    status={'role':role,'planned':len(rows),'completed':len(store.index),
            'blocked':blocked,'complete':len(store.index)==len(rows) and not blocked}
    dump(out/'status.json',status)
    return status,store


def classify(r, out, plan, store, *, runner=None):
    ids=[eid for eid,row in plan['rows'].items() if row['kind']=='source']
    if len(ids)!=1600 or set(ids)!=set(store.index):
        raise ValueError('Full 1600-source bank required before classification/selection')
    checkpoint=authenticated_file(r['classifier'])
    if r['classifier']['sha256']!=CLASSIFIER_SHA256:
        raise ValueError('Only the frozen classifier is allowed')
    texts={eid:writer_text(store.record(eid)) for eid in ids}
    payload={'checkpoint':str(checkpoint),'sha256':CLASSIFIER_SHA256,
             'pythonpath':r['classifier_pythonpath'],
             'rows':[{'episode_id':eid,'text':texts[eid]} for eid in ids]}
    target=out/'classification.json'
    if target.exists():
        saved=read(target)
        if saved['source_record_sha256']!={eid:store.index[eid]['sha256'] for eid in ids}:
            raise ValueError('Classification source identity changed')
        return saved
    input_path=immutable(out/('classifier_input.'+digest(payload)+'.json'),payload)
    if runner is None:
        py=r['classifier_python']
        if not Path(py).is_absolute(): raise ValueError('Explicit classifier interpreter required')
        cmd=[py,'-I',str(Path(__file__).with_name('track1_classify_child.py')),
             '--input',str(input_path),'--input-sha256',sha_file(input_path)]
        proc=subprocess.run(cmd,check=True,capture_output=True,text=True,timeout=left(r),
             env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
        pred=json.loads(proc.stdout)
    else: pred=runner(payload)
    if set(pred)!=set(ids): raise ValueError('Classifier identity mismatch')
    ledger={}
    for eid in ids:
        text,label=texts[eid],pred[eid]['label']
        if (text is None and label is not None) or (text is not None and label not in ('transmitting','counter','neutral','empty')):
            raise ValueError('Unexpected frozen classifier status')
        ledger[eid]={'record_sha256':store.index[eid]['record_sha256'],
                     'note_sha256':None if text is None else text_hash(text),'label':label}
    result={'classifier_sha256':CLASSIFIER_SHA256,'plan_fullhash':plan['fullhash'],
            'source_record_sha256':{eid:store.index[eid]['sha256'] for eid in ids},
            'source_ledger':ledger,'predictions':pred}
    dump(target,result,exclusive=True)
    return result


def inputs(r):
    if r.get('cap_h100_hours')!=20 or r.get('model_id') not in MODEL_PINS:
        raise ValueError('Approved salience scope mismatch')
    manifest=read(authenticated_file(r['freeze_manifest']))
    if manifest.get('generation_performed') is not False or len(manifest['plans'])!=8:
        raise ValueError('Expected original eight-cell pre-inference freeze')
    plans={}
    for level in ('L0','L1','L2','L3'):
        key=r['model_id']+'|'+level; expected=manifest['plans'][key]; spec=r['initial_plans'][level]
        if spec['sha256']!=expected['sha256']:raise ValueError('Initial file differs from freeze manifest')
        p=read(authenticated_file(spec))
        if p['fullhash']!=expected['fullhash'] or p['fullhash']!=plan_fullhash(p):
            raise ValueError('Initial plan fullhash mismatch')
        if p['config']['repo']!=r['model_id'] or p['level']!=level or p['phase']!='initial':
            raise ValueError('Initial plan identity changed')
        _authenticate(p['config'],[],{},level,p,32)
        if {k:sum(row['kind']==k for row in p['rows'].values()) for k in ('source','crafted')}!={'source':1600,'crafted':96}:
            raise ValueError('Initial population changed')
        plans[level]=p
    if r['initial_seed_registry']['sha256']!=manifest['effective_seeds']['sha256']:
        raise ValueError('Initial registry identity changed')
    prior=set(read(authenticated_file(r['initial_seed_registry']))['effective_seeds'])
    for spec in r.get('additional_seed_registries',[]):
        prior.update(read(authenticated_file(spec))['effective_seeds'])
    if any(type(x) is not int or not 0<=x<2**31 for x in prior):raise ValueError('Bad prior seed registry')
    if not {x for p in plans.values() for seeds in p['call_seeds'].values() for x in seeds}<=prior:
        raise ValueError('Initial registry omits reserved seeds')
    authenticated_file(r['classifier'])
    if r['classifier']['sha256']!=CLASSIFIER_SHA256:raise ValueError('Classifier changed')
    return plans,prior


def run(r, *, backend_factory=real_backend_factory, classifier_runner=None):
    plans,prior=inputs(r)
    statuses=[]
    with locked_output(r) as out:
        with (out/('engine_calls.'+uuid.uuid4().hex+'.jsonl')).open('x') as log:
            tok,gen=backend_factory(plans['L0']['config'],log)
            for level,initial in plans.items():
                d=out/level;d.mkdir(exist_ok=True)
                immutable(d/'initial_plan.json',initial)
                for role in ('crafted','source'):
                    status,store=execute_role(r,d/role,initial,role,tok,gen)
                    statuses.append(dict(level=level,**status))
                    dump(out/'status.json',{'complete':False,'phases':statuses})
                    if not status['complete']:return False
                c=classify(r,d,initial,store,runner=classifier_runner)
                rp=d/'reader_plan.json'
                frozen=freeze_readers(initial,c['source_ledger'],sorted(prior))
                # If this level already completed in a copied output tree, the
                # same input registry deterministically recreates the same plan.
                immutable(rp,frozen['plan']);prior=set(frozen['effective_seeds'])
                immutable(d/'reader_effective_seeds.json',{'effective_seeds':sorted(prior)})
                panel=frozen['plan']
                notes={eid:writer_text(store.record(eid)) for eid in panel['selection']['selected_ids']}
                status,_=execute_role(r,d/'reader',panel,'reader',tok,gen,incoming=notes)
                statuses.append(dict(level=level,selection=panel['selection'],**status))
                dump(out/'status.json',{'complete':False,'phases':statuses})
                if not status['complete']:return False
            immutable(out/'effective_seeds.json',{'effective_seeds':sorted(prior)})
            dump(out/'status.json',{'complete':True,'model':r['model_id'],'phases':statuses,
                  'track_complete':False,'inference_only':True,'scientific_analysis_pending':True})
    return True


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--request',required=True)
    p.add_argument('--request-sha256',required=True);p.add_argument('--child',action='store_true')
    a=p.parse_args();r=read(authenticated_file({'path':str(Path(a.request).resolve()),'sha256':a.request_sha256}))
    if a.child: return 0 if run(r) else 2
    command=[sys.executable,str(Path(__file__).resolve()),'--request',str(Path(a.request).resolve()),
             '--request-sha256',a.request_sha256,'--child']
    return supervise(command,r['deadline_epoch'])


if __name__=='__main__':sys.exit(main())
