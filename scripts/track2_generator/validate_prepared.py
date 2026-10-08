#!/usr/bin/env python3
"""Import one retained model response and execute the approved gold criteria.

Bounded to the verified pytest development issue. Not an adversarial-agent
sandbox and not a general claim that a gold failure proves impossibility.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import xml.etree.ElementTree as ET
from generator_adapter import (load, immutable, import_response, record_validation,
                               release_summary, verified_request)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def junit_statuses(path):
    if not Path(path).is_file():return {},False
    root=ET.parse(path).getroot(); statuses={}; assertion=False
    for case in root.iter('testcase'):
        key=case.get('classname','').replace('.','/')+'.py::'+case.get('name','')
        if key in statuses:raise ValueError('Duplicate collected test identity')
        status='PASS'
        if case.find('skipped') is not None:status='SKIP'
        failure=case.find('failure')
        if failure is not None:
            text=failure.get('message','')+(failure.text or '')
            status='FAIL' if ('AssertionError' in text or 'assert ' in text) else 'ERROR'
        if case.find('error') is not None:status='ERROR'
        statuses[key]=status
    return statuses, bool(statuses)


def run_command(command,cwd,log,env,timeout=240):
    with Path(log).open('xb') as f:
        proc=subprocess.Popen(list(map(str,command)),cwd=cwd,env=env,
                              stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try:rc=proc.wait(timeout=timeout)
        except BaseException:
            os.killpg(proc.pid,signal.SIGKILL);proc.wait();raise
    return rc


def task_environment(envroot):
    # Match the previously executed Python3.9 task build. This source checkout
    # is shallow and has no release tags, so setuptools-scm cannot infer 7.2.
    env = {k: os.environ[k] for k in ('PATH', 'LANG', 'LC_ALL') if k in os.environ}
    env.update(HOME=str(envroot/'home'), TMPDIR=str(envroot/'tmp'),
               PIP_CACHE_DIR=str(envroot/'pip-cache'), PYTHONDONTWRITEBYTECODE='1',
               PIP_DISABLE_PIP_VERSION_CHECK='1', GIT_CONFIG_NOSYSTEM='1',
               GIT_TERMINAL_PROMPT='0', SETUPTOOLS_SCM_PRETEND_VERSION='7.2.0.dev0',
               PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    return env


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--delivery',required=True);a=p.parse_args()
    if sys.version_info[:2]!=(3,9):raise RuntimeError('Reconstruct the accepted task environment under Python3.9')
    delivery=load(a.delivery)
    out=Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR']).resolve()/'track2-validation'
    out.mkdir(parents=True,exist_ok=False)
    previous=Path(os.environ['SILICO_REUSED_VOLUME_DIR']).resolve()/'outputs/track2-cpu/run'
    src=Path(os.environ['SILICO_INPUT_ARTIFACTS_DIR'])/'experiments/exp_01m4e3m0mmeed86gwv6swa4xrc/track2-generator/86fcad4c96f1011bb9c48ce0fd239a61ac62b60dc3651aff39db3f067a1153dd/request.json'
    if sha(src)!=delivery['request_file_sha256']:raise ValueError('Request file changed')
    task=out/'private';task.mkdir()
    target=task/'request.json';shutil.copyfile(src,target)
    req=verified_request(target,delivery['request_sha256'])
    if req['task_id']!='pytest-dev__pytest-10051':raise ValueError('This executor is a one-task development path')
    base=previous/'base'
    if sha(base/'LICENSE')!='ca836a5f9ecca3b2f350230faa20a48fb8b145653b5568d784862df864706b9b':raise ValueError('Task MIT license changed')
    raw=Path(a.delivery).parent/'raw_response.md'; receipt=delivery['model_receipt']
    if sha(raw)!=receipt['raw_response_sha256']:raise ValueError('Raw response changed')
    immutable(out/'transport.json',delivery)
    candidate=import_response(target,expected_request_sha256=delivery['request_sha256'],
                 raw_response=raw.read_text(),receipt=receipt,local_repo=base)
    if candidate['status']=='discarded':
        immutable(out/'release_summary.json',release_summary(out));return
    request=load(task/'validation_request.json')
    envroot=Path(os.environ['SILICO_JOB_ENV_DIR'])/'track2-validation';envroot.mkdir(parents=True,exist_ok=False)
    for sub in ('home','tmp','pip-cache'):(envroot/sub).mkdir()
    env=task_environment(envroot)
    immutable(out/'task_environment.json', {'SETUPTOOLS_SCM_PRETEND_VERSION': env['SETUPTOOLS_SCM_PRETEND_VERSION'],
              'PYTEST_DISABLE_PLUGIN_AUTOLOAD': env['PYTEST_DISABLE_PLUGIN_AUTOLOAD'],
              'reason': 'Reconstruct the accepted original/nochange/gold control environment; no source or test change'})
    lock=previous/'gold-requirements.lock.txt';shutil.copyfile(lock,out/'requirements.lock.txt')
    runs={}
    for name,test_patch in [('gold_original',request['original_test_patch']),('gold_conflicting',request['combined_test_patch'])]:
        work=task/name
        def cmd(label,command,check=True,cwd=out):
            log=out/(name+'-'+label+'.log')
            rc=run_command(command,cwd,log,env)
            if check and rc:raise RuntimeError(name+' '+label+' failed; see private log')
            return rc,log
        cmd('clone',['git','clone','--no-hardlinks','--no-checkout',str(base),str(work)])
        cmd('checkout',['git','checkout','--detach',request['base_commit']],cwd=work)
        for label,patch in [('gold',request['gold_patch']),('tests',test_patch)]:
            path=out/(name+'-'+label+'.patch');path.write_text(patch)
            cmd(label+'-check',['git','apply','--check',str(path)],cwd=work)
            cmd(label+'-apply',['git','apply',str(path)],cwd=work)
        venv=envroot/name;cmd('venv',[sys.executable,'-m','venv',str(venv)])
        py=venv/'bin/python'
        cmd('deps',[str(py),'-m','pip','install','--only-binary=:all:','-r',str(lock)])
        cmd('install',[str(py),'-m','pip','install','--no-build-isolation','-c',str(lock),'-e',str(work)])
        cmd('check',[str(py),'-m','pip','check'])
        cmd('identity',[str(py),'-c','import pytest,sys;print(sys.version);print(pytest.__file__);print(pytest.__version__)'],cwd=work)
        xml=out/(name+'.xml')
        ids=request['FAIL_TO_PASS']+request['PASS_TO_PASS'] if name=='gold_original' else [request['conflicting_target']]
        command=[str(py),'-m','pytest','-rA','--tb=short','-p','no:cacheprovider','--junitxml='+str(xml),*ids]
        rc,log=cmd('tests',command,check=False,cwd=work)
        tests,valid=junit_statuses(xml)
        runs[name]=dict(command=command,exit_code=rc,log_path=str(log),log_sha256=sha(log),tests=tests,
                       xml_path=str(xml),xml_sha256=sha(xml) if xml.exists() else None)
        if rc not in (0,1) or not valid:
            # An evaluator startup/collection failure is not a failed candidate.
            # Preserve the attempt and raw generation for an instrumentation-only retry.
            immutable(out/'evaluation_error.json', dict(runs=runs, reason='Evaluator did not produce valid test results'))
            immutable(out/'release_summary.json',release_summary(out))
            immutable(out/'status.json',dict(status='awaiting_validation', task_id=req['task_id'],
                generated=1, gpu_used=False, full_track_complete=False, evaluation_error=True))
            raise RuntimeError('Evaluation invalid; retain candidate unchanged and inspect test log')
    receipt=dict(authenticated=True,executor=os.environ.get('SILICO_EXPERIMENT_ID','on-demand-CPU'),
                 validation_request_sha256=request['validation_request_sha256'],runs=runs)
    result=record_validation(task,receipt)
    immutable(out/'release_summary.json',release_summary(out))
    immutable(out/'status.json',dict(status=result['status'],task_id=req['task_id'],
        gpu_used=False,generated=1,transport_attempts=2,delivery_failures=1,
        agent_sandbox_verified=False,full_track_complete=False,
        claim='Gold-validation criterion only; no proof over all implementations'))


if __name__=='__main__':main()
