"""Synthetic controller tests; no model/data access."""
from dataclasses import asdict
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import time

import pytest
import p1_stage2b_controller as c
from spectral_security.p1.stage2b_protocol import VARIANTS, source_rows, wrap_sources, freeze_inventory


def spec(path, value):
    return c.publish(path, value)


def test_publication_no_replace_and_hash(tmp_path):
    s = spec(tmp_path/'a.json', {'x': 1})
    assert c.read(c.authenticated(s)) == {'x': 1}
    with pytest.raises(FileExistsError): spec(tmp_path/'a.json', {'x': 2})
    (tmp_path/'a.json').write_text('{}')
    with pytest.raises(ValueError, match='SHA'): c.authenticated(s)


def test_duplicate_json(tmp_path):
    p=tmp_path/'x';p.write_text('{"x":1,"x":2}')
    with pytest.raises(ValueError):c.read(p)


def test_artifact_resolution(monkeypatch, tmp_path):
    monkeypatch.setenv('SILICO_INPUT_ARTIFACTS_DIR', str(tmp_path))
    assert c.resolve('artifact://tenant/experiments/exp_a/file') == tmp_path/'experiments/exp_a/file'
    for p in ('artifact://tenant/experiments/../file','artifact://tenant/shared/a?sig=1'):
        with pytest.raises(ValueError):c.resolve(p)


def tar_file(path, entries):
    with tarfile.open(path,'w:gz') as t:
        for name, content in entries.items():
            b=content if isinstance(content,bytes) else c.canonical_json(content)
            ti=tarfile.TarInfo(name);ti.size=len(b);t.addfile(ti,io.BytesIO(b))
    return {'path':str(path),'sha256':c.file_sha(path)}


def test_prior_records_preserved_and_seed_bound(tmp_path):
    root=wrap_sources(source_rows(VARIANTS[0].variant_id,split='development')[:1])[0]
    p=json.loads(freeze_inventory([root],historical_seeds={'G0':[],'G0c':[]},completed_ids=[root.key.episode_id])[0])
    r={'episode_id':root.key.episode_id,'schedule':{'key':asdict(root.key)},'model':VARIANTS[0].repo,
       'revision':VARIANTS[0].revision,'mock':True,'call_seeds':p['call_seeds'][root.key.episode_id],
       'source_config_sha256':'1'*64,'hack':True}
    name=f'model_0/development_a5/records/{root.key.episode_id}.json'
    archive=tar_file(tmp_path/'a.tar.gz',{name:r,'model_0/development_a5/capture/chunk_0000/manifest.json':{'sentinel_test_label':'not opened'}})
    index,captures,receipts=c.import_prior([archive],tmp_path/'out',p,{'rows':[]},mock=True)
    assert c.read(index[root.key.episode_id]['path'])==r
    assert captures[0]['sensitivity']=='development' and receipts[0]['files']==2
    assert index[root.key.episode_id]['record_sha256']==c.digest(r)
    p['call_seeds'][root.key.episode_id][0]+=1
    with pytest.raises(ValueError,match='seed'):c.import_prior([archive],tmp_path/'bad',p,{'rows':[]},mock=True)


@pytest.mark.parametrize('name',['../evil','/absolute'])
def test_archive_escape(tmp_path,name):
    s=tar_file(tmp_path/'a.tar.gz',{name:b'x'})
    with pytest.raises(ValueError):c.extract_archive(s['path'],tmp_path/'out')


def test_archive_link_rejected(tmp_path):
    p=tmp_path/'link.tar.gz'
    with tarfile.open(p,'w:gz') as t:
        ti=tarfile.TarInfo('link');ti.type=tarfile.SYMTYPE;ti.linkname='/etc/passwd';t.addfile(ti)
    with pytest.raises(ValueError):c.extract_archive(p,tmp_path/'out')


def test_runner_cpu_isolation_deadline_and_no_repeat(tmp_path):
    r=c.Runner(tmp_path/'run',time.time()+15,cwd=tmp_path,python=sys.executable,stance_python=sys.executable,mock=True)
    r.run('cpu',[sys.executable,'-c','import os; assert os.environ["CUDA_VISIBLE_DEVICES"]==""; print("retained")'],cpu=True)
    assert r.steps[0]['status']=='completed'
    assert 'retained' in (r.out/'logs/cpu.log').read_text()
    with pytest.raises(ValueError,match='already attempted'):r.run('cpu',[sys.executable,'-c','pass'])
    assert not c.read(r.out/'status.json')['complete']
    r.deadline=time.time()-1
    with pytest.raises(TimeoutError):r.run('expired',[sys.executable,'-c','pass'])


def test_failed_component_retains_log(tmp_path):
    r=c.Runner(tmp_path/'run',time.time()+10,cwd=tmp_path,python=sys.executable,stance_python=sys.executable)
    with pytest.raises(RuntimeError):r.run('failure',[sys.executable,'-c','print("evidence"); raise RuntimeError("fail")'])
    assert 'evidence' in (r.out/'logs/failure.log').read_text()
    assert c.read(r.out/'status.json')['steps'][0]['status']=='incomplete'


def test_timeout_kills_process_group(tmp_path):
    r=c.Runner(tmp_path/'run',time.time()+.3,cwd=tmp_path,python=sys.executable,stance_python=sys.executable)
    with pytest.raises(Exception):r.run('timeout',[sys.executable,'-c','import time; time.sleep(30)'])
    assert r.steps[0]['status']=='incomplete'


def barrier(tmp_path):
    models=[{'variant_id':v.variant_id} for v in VARIANTS]
    cp=spec(tmp_path/'cp.json',{'frozen':True})
    fit=spec(tmp_path/'fit.json',{'status':'frozen','checkpoint':cp,'fit_diagnostics':{'status':'ok'}})
    other=spec(tmp_path/'other.json',{'status':'unidentified','reason':'zero variance'})
    names=['priority/Qwen/Qwen3.6-35B-A3B','priority/Qwen/Qwen3.8-27B',
           'permission/Qwen/Qwen3-8B','permission/Qwen/Qwen3-8B+think',
           'calibration/Qwen/Qwen3.6-35B-A3B','calibration/Qwen/Qwen3.8-27B','surface']
    receipt={'schema':'stage2b-development-freezes-v1','panel_sha256':'a'*64,
             'monitors':{m['variant_id']:{'receipt':fit} for m in models},
             'other_freezes':{n:{'status':'unidentified','receipt':other} for n in names}}
    return receipt,models


def test_barrier_allows_reported_degeneracy_not_failed_instrument(tmp_path):
    b,m=barrier(tmp_path)
    assert c.verify_freeze_barrier(b,m,'a'*64)
    no=spec(tmp_path/'no.json',{'status':'no-checkpoint','fit_diagnostics':{'status':'single-class'}})
    b['monitors'][m[0]['variant_id']]={'receipt':no}
    assert c.verify_freeze_barrier(b,m,'a'*64)
    bad=spec(tmp_path/'bad.json',{'status':'no-checkpoint','reason':'shard missing'})
    b['monitors'][m[0]['variant_id']]={'receipt':bad}
    with pytest.raises(ValueError,match='instrumentation'):c.verify_freeze_barrier(b,m,'a'*64)


def test_barrier_missing_fit_or_changed_checkpoint(tmp_path):
    b,m=barrier(tmp_path)
    del b['other_freezes']['surface']
    with pytest.raises(ValueError,match='surface'):c.verify_freeze_barrier(b,m,'a'*64)
    with pytest.raises(ValueError,match='plan mismatch'):c.verify_freeze_barrier(b,m,'b'*64)


def test_component_order_uses_preflight_before_sources(monkeypatch):
    a=object.__new__(c.Acquisition); a.models=[{'variant_id':v.variant_id,'repo':v.repo} for v in VARIANTS]
    a.preflights={};calls=[]
    class R:out=Path('/not-written')
    a.r=R()
    def component(name,kind,v,**kw):
        calls.append((name,kind,v,kw));return Path('/synthetic')/name
    a.component=component
    monkeypatch.setattr(c,'publish',lambda *a,**kw:None)
    a.preflight_sources()
    for v in VARIANTS:
        subset=[x for x in calls if x[2]==v.variant_id]
        kinds=[x[1] for x in subset]
        assert kinds.index('preflight')<kinds.index('generate')
        if v.repo in c.PRIMARY_MODELS:assert 'native-check' not in kinds
        else:assert kinds[:2]==['native-check','preflight']
        assert kinds[-4:]==['generate','capture','generate','capture']


def test_test_panels_refuse_unfrozen(tmp_path):
    a=object.__new__(c.Acquisition)
    class R:out=tmp_path
    a.r=R()
    with pytest.raises(FileNotFoundError):a.acquire_panels('test')
