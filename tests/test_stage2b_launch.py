import copy
from pathlib import Path
import pytest
import p1_stage2b_launch as launch
import p1_stage2b_controller as c


def fixture(tmp_path):
    i=[0]
    def put(x):
        i[0]+=1;return c.publish(tmp_path/('input'+str(i[0])+'.json'),x)
    archives=[]
    for j,n in enumerate((128,1600,1600,128,1600,1200)):
        file=tmp_path/('archive'+str(j)+'.tar.gz');file.write_bytes(b'authenticated test bytes '+str(j).encode())
        archives.append({'path':file.name,'ref':str(file),'bytes':file.stat().st_size,'sha256':c.file_sha(file),'records':n})
    status={'chunks':[{'path':'/original/root/chunk_0000','records':32}], 'replay_ready':32}
    q={'source_plan':put({}),'models':put({}),'prior_reader_plan':put({}),'classifier':put({}),
       'reuse_manifest':put({'complete':True,'archives':archives}),
       'prior_capture_statuses':{'model_0':put(status),'model_1':put(status)}}
    cwd=tmp_path/'source';(cwd/'scripts').mkdir(parents=True);(cwd/'scripts/p1_stage2b_hooks.py').write_text('# frozen hook\n')
    (cwd/'configs/p1_02/mechanism').mkdir(parents=True)
    for name in ('conflicts','permissions'):(cwd/('configs/p1_02/mechanism/'+name+'.json')).write_text('{}')
    return q,cwd,put


def test_launch_binds_hashes_and_exact_prior_namespace_without_extracting(tmp_path):
    q,cwd,put=fixture(tmp_path)
    result=launch.stage(q,out=tmp_path/'launch',workflow_out=tmp_path/'workflow',deadline=12345,cwd=cwd)
    req=c.read(c.authenticated(result));assert req['deadline_unix']==12345 and req['cpu_deadline_unix'] is None
    assert len(req['prior_capture_statuses'])==2
    first=req['prior_capture_statuses'][0]
    assert first['source_namespace']=='P1-02/allocation2/model_0/readers'
    assert first['chunk_path_map']['/original/root/chunk_0000'].endswith('/prior/model_0/readers/capture/chunk_0000')
    assert not (tmp_path/'workflow').exists()
    acquisition=c.read(c.authenticated(req['acquisition_manifest']))
    assert len(acquisition['prior_archives'])==6
    assert set(req['hooks'])=={'development_freezes','causal'}


def test_unreceipted_archive_and_prior_count_rejected(tmp_path):
    q,cwd,put=fixture(tmp_path);reuse=c.read(c.authenticated(q['reuse_manifest']));reuse['complete']=False;q['reuse_manifest']=put(reuse)
    with pytest.raises(ValueError,match='six'):launch.stage(q,out=tmp_path/'launch',workflow_out=tmp_path/'workflow',deadline=123,cwd=cwd)


def test_bad_status_count_cannot_rebind_manifests(tmp_path):
    q,cwd,put=fixture(tmp_path);q['prior_capture_statuses']['model_0']=put({'chunks':[{'path':'/old/chunk_0000','records':32}],'replay_ready':64})
    with pytest.raises(ValueError,match='count'):launch.stage(q,out=tmp_path/'launch',workflow_out=tmp_path/'workflow',deadline=123,cwd=cwd)
