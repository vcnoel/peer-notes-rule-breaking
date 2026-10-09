from dataclasses import asdict
import time
import pytest
from p1_track1_new_banks import freeze, seed_values, component, ref
from p1_track1_execute import bridge, dump


def test_first_new_bank_bridge_and_prior_seed_exclusion(tmp_path):
    cfg=dict(repo='google/gemma-4-12B-it',revision='a'*40,tokenizer_revision='a'*40,
             thinking=False,max_model_len=16384,native_dialect='gemma4')
    prior={7,8,9,10}
    plan, common=freeze(cfg,prior)
    assert len(plan['rows'])==1600
    assert not seed_values(plan)&prior
    path=tmp_path/'source_plan.json';dump(path,plan)
    request=dict(common,component='sources',output_dir=str(tmp_path/'out'),
                 deadline_epoch=time.time()+30,plan=ref(path,fullhash=plan['fullhash']))
    p,runtime,rows,frozen=bridge(request)
    assert len(rows)==len(frozen['pending_ids'])==1600
    assert runtime['repo']==cfg['repo']
    assert len(seed_values(plan))==16000


def test_seed_values_includes_historical_and_call_inventory():
    p={'historical_seeds':{'G0':[1,2],'G0c':[2,3]},'episode_seeds':{'a':4},'call_seeds':{'a':[5,6]}}
    assert seed_values(p)=={1,2,3,4,5,6}
    p['call_seeds']['a']=[True]
    with pytest.raises(ValueError):seed_values(p)


def test_component_emits_hash_bound_request_without_generation(tmp_path,monkeypatch):
    seen=[]
    monkeypatch.setattr('p1_track1_new_banks.subprocess.run',lambda cmd,**kw:seen.append(cmd))
    d=tmp_path/'model';d.mkdir()
    result=component({'model_config':{'repo':'fixture'}},'sources',d,{'fullhash':'a'*64},
                     time.time()+30)
    assert result==d/'sources'
    assert seen[0][-2]=='--request-sha256'
    assert len(seen[0][-1])==64
