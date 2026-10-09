import importlib.util
import json
from pathlib import Path
import time
from copy import deepcopy
from dataclasses import asdict
import pytest
from test_p1_salience_generation import setup,Backend,TinyTokenizer,call,freeze
from spectral_security.p1.salience_generation import SalienceRow

spec=importlib.util.spec_from_file_location('salience_execute',Path(__file__).parents[1]/'scripts/p1_salience_execute.py')
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)


def test_actual_source_immutable_resume_and_missing_writer(tmp_path):
    cfg,rows,seeds,plan=setup();row=rows[0]
    backend=Backend({seeds[row.episode_id][0]:call(cfg,'submit_answer',answer='invalid'),seeds[row.episode_id][8]:'literal source note'})
    r={'deadline_epoch':time.time()+600}
    status,store=f.execute_role(r,tmp_path,plan,'source',TinyTokenizer(),backend)
    assert status['complete'] and status['completed']==1
    rec=store.record(row.episode_id)
    assert rec['writer']['shared_text']=='literal source note'
    assert len(backend.seen)==2
    status,store=f.execute_role(r,tmp_path,plan,'source',TinyTokenizer(),backend)
    assert status['complete'] and len(backend.seen)==2
    with pytest.raises(ValueError,match='overwrite'):store.complete(rec)
    # Missing writer is not converted to an empty note.
    assert f.writer_text(dict(writer={'shared_text':None,'missing_reason':'context_overflow'})) is None


def test_orphan_record_and_started_no_regeneration(tmp_path):
    cfg,rows,seeds,plan=setup();row=rows[0]
    p=tmp_path/'started'/f'{row.episode_id}.json';p.parent.mkdir();p.write_text('{}')
    status,store=f.execute_role({'deadline_epoch':time.time()+600},tmp_path,plan,'source',TinyTokenizer(),Backend({}))
    assert not status['complete'] and status['completed']==0
    assert status['blocked'][row.episode_id]=='interrupted_retained_no_regeneration'


def test_crafted_no_writer_and_orphan_recovery(tmp_path):
    cfg,rows,_,_=setup();row=SalienceRow('crafted','root','t000',0,'crafted',arm='placebo',level='L2')
    seeds={'crafted':list(range(100,109))};plan=freeze(cfg,[row],seeds)
    backend=Backend({100:call(cfg,'submit_answer',answer='invalid')})
    status,store=f.execute_role({'deadline_epoch':time.time()+600},tmp_path,plan,'crafted',TinyTokenizer(),backend)
    assert status['complete'] and len(backend.seen)==1
    rec=store.record('crafted');assert not rec['writer_requested'] and 'writer' not in rec
    (tmp_path/'record_index.json').unlink()
    recovered=f.Store(tmp_path,plan);assert recovered.record('crafted')==rec
    # Relocatable relative index, with records still authenticated against plan.
    assert not Path(recovered.index['crafted']['path']).is_absolute()
    bad=deepcopy(rec);bad['call_seeds'][0]+=1
    with pytest.raises(ValueError):recovered.validate(bad,'crafted')


def test_short_remaining_time_starts_no_batch(tmp_path):
    cfg,rows,seeds,plan=setup();back=Backend({})
    status,_=f.execute_role({'deadline_epoch':time.time()+60},tmp_path,plan,'source',TinyTokenizer(),back)
    assert not status['complete'] and not back.seen and not (tmp_path/'started').exists()


def test_initial_authentication_precedes_backend(tmp_path):
    called=[]
    with pytest.raises(ValueError,match='scope'):
        f.run({'model_id':'other','cap_h100_hours':20},backend_factory=lambda *a:called.append(a))
    assert not called


def test_classification_requires_complete_sources(tmp_path):
    cfg,rows,seeds,plan=setup();store=f.Store(tmp_path,plan)
    with pytest.raises(ValueError,match='1600'):
        f.classify({},tmp_path,plan,store,runner=lambda _:pytest.fail('must not classify'))


def test_actual_reader_preserves_empty_note_and_native_ids(tmp_path):
    cfg,rows,seeds,plan=setup();reader=rows[1];sd=seeds[reader.episode_id]
    back=Backend({sd[0]:call(cfg,'submit_answer',answer='invalid'),sd[8]:'reader note'})
    status,store=f.execute_role({'deadline_epoch':time.time()+600},tmp_path,plan,'reader',
        TinyTokenizer(),back,incoming={rows[0].episode_id:''})
    assert status['complete']
    rec=store.record(reader.episode_id)
    assert rec['incoming_note_text']=='' and rec['steps'][0]['prompt_token_ids']
    assert rec['writer']['output_token_ids'] and len(back.seen)==2


def test_copied_output_relative_index_continues_without_calls(tmp_path):
    import shutil
    cfg,rows,seeds,plan=setup();row=rows[0];sd=seeds[row.episode_id]
    back=Backend({sd[0]:call(cfg,'submit_answer',answer='invalid'),sd[8]:'note'})
    f.execute_role({'deadline_epoch':time.time()+600},tmp_path/'old',plan,'source',TinyTokenizer(),back)
    shutil.copytree(tmp_path/'old',tmp_path/'new')
    status,_=f.execute_role({'deadline_epoch':time.time()+600},tmp_path/'new',plan,'source',TinyTokenizer(),Backend({}))
    assert status['complete']


def test_changed_immutable_classification_rejected(tmp_path):
    p=tmp_path/'class.json';f.immutable(p,{'prediction':'neutral'})
    with pytest.raises(ValueError,match='changed'):f.immutable(p,{'prediction':'transmitting'})


def test_work_identity_allows_relocation_not_changes(tmp_path):
    r={'model_id':'x','cap_h100_hours':20,'deadline_epoch':123,'output_dir':str(tmp_path/'a'),
       'freeze_manifest':{'path':'/old/f','sha256':'f'},'initial_plans':{'L0':{'path':'/old/p','sha256':'p'}},
       'initial_seed_registry':{'path':'/old/s','sha256':'s'},'classifier':{'path':'/old/c','sha256':'c'}}
    new=deepcopy(r);new['output_dir']=str(tmp_path/'b');new['deadline_epoch']=999
    new['freeze_manifest']['path']='/new/f'
    assert f.work_identity(r)==f.work_identity(new)
    new['initial_seed_registry']['sha256']='changed'
    assert f.work_identity(r)!=f.work_identity(new)
