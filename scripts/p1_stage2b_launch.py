#!/usr/bin/env python3
"""Resolve explicitly attached, byte-authenticated launch inputs. No inference."""
import argparse
import os
from pathlib import Path

import p1_stage2b_controller as c


def local(spec):
    return {'path': str(c.authenticated(spec).resolve()), 'sha256': spec['sha256']}


def stage(request, *, out, workflow_out, deadline, cwd):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=False)
    cwd=Path(cwd).resolve();workflow_out=Path(workflow_out).resolve()
    source,models,parent,classifier=(local(request[k]) for k in ('source_plan','models','prior_reader_plan','classifier'))
    manifest_ref=request['reuse_manifest'];reuse=c.read(c.authenticated(manifest_ref))
    if not reuse.get('complete') or len(reuse['archives']) != 6:
        raise ValueError('All six prior-evidence archives must be complete; do not regenerate old episodes')
    archives=[]
    root_ref=manifest_ref['path'].rsplit('/',1)[0]+'/'
    for item in reuse['archives']:
        ref=item.get('ref',root_ref+item['path'])
        archive=local({'path':ref,'sha256':item['sha256']})
        if Path(archive['path']).stat().st_size!=item['bytes']:raise ValueError('Archive size mismatch')
        archives.append(archive)
    if sum(a['records'] for a in reuse['archives'])!=6256:
        raise ValueError('Prior raw-record inventory count differs from frozen 6256')
    metadata=request['prior_capture_statuses']
    if set(metadata)!={'model_0','model_1'}:raise ValueError('Both original primary reader statuses required')
    status_inputs=[]
    for model,oldspec in metadata.items():
        oldspec=local(oldspec);status=c.read(c.authenticated(oldspec));mapping={}
        for row in status['chunks']:
            old=Path(row['path'])
            if 'chunk_' not in old.name:raise ValueError('Unexpected old capture chunk path')
            mapping[str(old)]=str(workflow_out/'prior'/model/'readers/capture'/old.name)
        if sum(row['records'] for row in status['chunks'])!=status['replay_ready']:
            raise ValueError('Original capture manifest/status count mismatch')
        status_inputs.append({'status':oldspec,'source_namespace':'P1-02/allocation2/'+model+'/readers',
                              'chunk_path_map':mapping})
    acquisition=c.publish(out/'acquisition.json',dict(source_plan=source,models=models,
        prior_reader_plan=parent,classifier=classifier,prior_archives=archives))
    hook=cwd/'scripts/p1_stage2b_hooks.py'
    def file(path):return {'path':str(path),'sha256':c.file_sha(path)}
    payload={'source_plan':source,'models':models,'prior_reader_plan':parent,'classifier':classifier,
             'conflicts':file(cwd/'configs/p1_02/mechanism/conflicts.json'),
             'permissions':file(cwd/'configs/p1_02/mechanism/permissions.json')}
    config={'schema':'stage2b-gpu-workflow-v1','mock':False,'deadline_unix':deadline,
            'cpu_deadline_unix':None,'acquisition_manifest':acquisition,'prior_capture_statuses':status_inputs,
            'hooks':{k:{'mode':'gpu','script':'scripts/p1_stage2b_hooks.py','script_sha256':c.file_sha(hook),
                        'args':[],'payload':payload} for k in ('development_freezes','causal')}}
    frozen=c.publish(out/'workflow.json',config)
    c.publish(out/'source_provenance.json',{'launch_inputs':request,'workflow':frozen,
        'prior_record_count':6256,'new_episode_allocation':False,'deadline_unix':deadline,
        'no_stage2c_or_phase3':True})
    return frozen


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--inputs',required=True);p.add_argument('--inputs-sha256',required=True)
    p.add_argument('--out',required=True);p.add_argument('--workflow-out',required=True)
    a=p.parse_args();q=c.read(c.authenticated({'path':a.inputs,'sha256':a.inputs_sha256}))
    result=stage(q,out=a.out,workflow_out=a.workflow_out,deadline=float(os.environ['STAGE2B_DEADLINE_EPOCH']),
        cwd=Path(__file__).resolve().parents[1])
    print(result['path']);print(result['sha256'])

if __name__=='__main__':main()
