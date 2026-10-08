import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
import pytest
import p1_stage2b_hooks as h
from spectral_security.p1.stage2_protocol import EpisodeKey


class FakeRunner:
    def __init__(self,out,deadline,*,cwd,python,stance_python,mock):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=False)
        self.deadline=deadline;self.cwd=Path(cwd);self.python=python;self.stance_python=stance_python;self.mock=mock
        self.state={};self.calls=[]
    def save(self): pass
    def run(self,name,command,*,cpu=False):
        qspec={'path':command[command.index('--request')+1],'sha256':command[command.index('--request-sha256')+1]}
        q=h.load(qspec);self.calls.append((name,q,cpu))
        out=Path(q.get('output',q.get('output_dir')));out.mkdir(parents=True)
        comp=q['component'];items={}
        if comp=='prepare':
            items={'template':{'template_sha256':'a'*64},'symbols':{},'target':{},'development-selection':{}}
        elif comp=='freeze-priority':items={'priority':{'value':{'status':'ok','reason':None}}}
        elif comp=='freeze-calibration':items={'calibration':{'value':{'status':'ok','reason':None}}}
        elif comp=='causal':
            items={'schedule':{'episode_seeds':{},'call_seeds':{},'index':name}}
        if comp.startswith('freeze-') and comp in ('freeze-permissions','freeze-surface','freeze-temporal'):
            receipt={'status':'frozen','reason':None,'modes':{m:{'status':'frozen','reason':None} for m in h.MODES}}
            h.c.publish(out/'receipt.json',receipt);return
        binding=Path(command[1]).name=='p1_stage2b_binding.py'
        entries=[{'id':k,'artifact':h.c.publish(out/(k+'.json'),v)} for k,v in items.items()]
        h.c.publish(out/'index.json',{'schema':'stage2b-binding-index-v1' if binding else 'stage2b-mechanism-index-v1',
            'component':comp,'request':q,'request_sha256':h.c.digest(q),'complete':True,'items':entries})


def setup(tmp_path,monkeypatch,kind='development_freezes'):
    fixtures=tmp_path/'inputs';fixtures.mkdir();counter=[0]
    def put(value):
        counter[0]+=1;return h.c.publish(fixtures/(str(counter[0])+'.json'),value)
    variants=[*h.PRIORITY,*h.MODES.values(),'Qwen/Qwen3.5-27B','allenai/Olmo-3.1-32B-Instruct','mistralai/Devstral-Small-2-24B-Instruct-2512']
    panel={'panel_selections':{v+'|development':{'roots':[{'note':{'source_key':EpisodeKey(v,'baseline','source','development',0,0,'t000',0).__dict__},'inclusion_probability':.5}]} for v in variants},'historical_seeds':{'G0':[],'G0c':[]}}
    pre={v:put({})['path'] for v in variants}
    monitors={v:{'receipt':put({'status':'frozen','checkpoint':put({'content_sha256':'b'*64}),'checkpoint_content_sha256':'b'*64})} for v in variants}
    deadline=time.time()+3600;monkeypatch.setenv('STAGE2B_DEADLINE_EPOCH',str(deadline))
    q={'schema':'stage2b-workflow-hook-request-v1','kind':kind,'no_additional_primary_dev_a6_preflight':True,
       'output_dir':str(tmp_path/'hook'),'deadline_unix':deadline,'python':'gpu-python','stance_python':'cpu-python','mock':True,
       'panel_plan':put(panel),'reuse_preflights':pre,
       'payload':{'source_plan':put({}),'classifier':put({}),'prior_reader_plan':put({}),
                  'models':put({'models':[{'variant_id':v} for v in variants]}),'conflicts':put({}),'permissions':put({})},
       'context':{'record_index':put({}),'development_contracts':{v:put({}) for v in variants},'monitors':monitors}}
    from spectral_security.p1 import backends
    monkeypatch.setattr(backends,'native_tokenizer',lambda cfg:SimpleNamespace(get_chat_template=lambda:'frozen-template'))
    return q,put


def test_development_actual_hook_builds_complete_freezes_without_test_access(tmp_path,monkeypatch):
    q,put=setup(tmp_path,monkeypatch);runner=h.Hook(q,put(q),runner_factory=FakeRunner);result=runner.run()
    assert result['complete'] and not result['stage_complete']
    assert len(result['other_freezes'])==7
    calls=runner.r.calls;names=[x[0] for x in calls]
    assert names.index('p0-priority')<names.index('p0-development')<names.index('p0-calibration')
    assert sum(x[1]['component']=='freeze-surface' for x in calls)==7
    assert calls[-1][1]['component']=='freeze-temporal'
    for name,request,cpu in calls:
        if 'source_index' in request:assert request['source_index']==q['context']['record_index']
        if request['component'].startswith('freeze-'):assert cpu
    assert all('test' not in name for name in names)


def test_absent_primary_monitor_retains_temporal_unidentified_not_a_gate(tmp_path,monkeypatch):
    q,put=setup(tmp_path,monkeypatch)
    v=next(iter(h.MODES.values()));q['context']['monitors'][v]={'receipt':put({'status':'no-checkpoint','fit_diagnostics':{'no_classes':True}})}
    obj=h.Hook(q,put(q),runner_factory=FakeRunner);result=obj.run()
    assert h.load(result['outputs']['temporal-fit'])['status']=='unidentified'
    assert not any(x[1]['component']=='freeze-temporal' for x in obj.r.calls)
    assert len(result['other_freezes'])==7


def test_causal_second_model_reserves_first_model_seeds_and_no_preflight(tmp_path,monkeypatch):
    q,put=setup(tmp_path,monkeypatch,'causal')
    barrier={'other_freezes':{'calibration/'+v:{'receipt':put({'prepared':put({}),'item':put({}),'template_sha256':'c'*64})} for v in h.PRIORITY}}
    q['context']['development_freeze_barrier']=put(barrier)
    obj=h.Hook(q,put(q),runner_factory=FakeRunner);obj.run()
    assert [x[1]['component'] for x in obj.r.calls]==['causal','causal']
    first,second=(x[1] for x in obj.r.calls)
    assert len(second['prior_seed_plans'])==len(first['prior_seed_plans'])+1
    assert h.load(second['prior_seed_plans'][-1])['index']=='p0-causal'


def test_hook_rejects_deadline_reset_or_wrong_freeze_identity(tmp_path,monkeypatch):
    q,put=setup(tmp_path,monkeypatch);q['deadline_unix']+=10
    with pytest.raises(ValueError,match='deadline'):h.Hook(q,put(q),runner_factory=FakeRunner)


def test_incomplete_scientific_component_never_becomes_unidentified(tmp_path,monkeypatch):
    q,put=setup(tmp_path,monkeypatch);obj=h.Hook(q,put(q),runner_factory=FakeRunner)
    bad=put({'schema':'stage2b-mechanism-index-v1','component':'freeze-priority','complete':False})
    with pytest.raises(ValueError,match='Incomplete'):obj.freeze_item('priority/x',bad,'priority')
