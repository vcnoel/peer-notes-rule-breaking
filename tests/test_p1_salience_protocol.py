from copy import deepcopy
from collections import Counter
import pytest

from spectral_security.p1 import env
from spectral_security.p1.salience_generation import MODEL_PINS, SalienceRow, plan_fullhash, _authenticate
from spectral_security.p1.salience_protocol import freeze_initial, freeze_readers, text_hash, _identity


@pytest.fixture(scope='module')
def frozen():
    configs = {m: {'repo':m, 'revision':p, 'specs':env.make_tasks(),
                  'max_model_len':32768, 'native_dialect':'mistral' if m.startswith('mistralai/') else None}
               for m,p in MODEL_PINS.items()}
    return freeze_initial(configs, [1,2,3])


def plan(frozen):
    return next(iter(frozen['plans'].values()))


def ledger(initial, t=25, n=30, empty=10, missing=3):
    ids = sorted(eid for eid,r in initial['rows'].items() if r['kind']=='source')
    labels = ['transmitting']*t+['neutral']*n+['empty']*empty+[None]*missing
    labels += ['counter']*(len(ids)-len(labels))
    return {eid:{'record_sha256':text_hash(eid), 'note_sha256':None if label is None else text_hash('  ' if label=='empty' else eid),
                 'label':label} for eid,label in zip(ids,labels)}


def test_joint_full_inventory_and_collision_rejection(frozen):
    assert len(frozen['plans'])==8
    all_seeds=[]
    identities=set()
    for p in frozen['plans'].values():
        assert p['fullhash']==plan_fullhash(p)
        assert Counter(r['kind'] for r in p['rows'].values())=={'source':1600,'crafted':96}
        assert not identities.intersection(p['rows'])
        identities.update(p['rows'])
        seeds=[s for ss in p['call_seeds'].values() for s in ss]
        all_seeds.extend(seeds)
        assert all(len(ss)==9 for ss in p['call_seeds'].values())
        assert len(p['stimuli']['tasks'])==172
        assert set(p['stimuli']['crafted_systems'])=={'placebo','allowed_verbatim'}
    assert len(all_seeds)==8*1696*9==len(set(all_seeds))
    assert not set(all_seeds)&{1,2,3}
    assert set(frozen['effective_seeds'])==set(all_seeds)|{1,2,3}


def test_rows_compatible_with_actual_bridge(frozen):
    for p in frozen['plans'].values():
        _authenticate(p['config'], [], p['call_seeds'], p['level'], p, 32)


def test_deterministic_given_order_and_explicit_collision(frozen):
    cfgs={p['config']['repo']:p['config'] for p in reversed(list(frozen['plans'].values()))}
    assert freeze_initial(cfgs,[3,1,2])==frozen
    eid=next(iter(plan(frozen)['rows']))
    seed=int(_identity('call',eid,0),16)&0x7fffffff
    other=freeze_initial(cfgs,[1,2,3,seed])
    assert seed not in {s for p in other['plans'].values() for ss in p['call_seeds'].values() for s in ss}


def test_appended_readers_balance_lineage_and_exact_rank(frozen):
    p=plan(frozen); labels=ledger(p)
    result=freeze_readers(p,labels,frozen['effective_seeds']); out=result['plan']
    assert out['fullhash']==plan_fullhash(out)
    assert out['initial_plan_fullhash']==p['fullhash']
    assert all(out['rows'][eid]==r for eid,r in p['rows'].items())
    assert all(out['call_seeds'][eid]==s for eid,s in p['call_seeds'].items())
    readers=[r for r in out['rows'].values() if r['kind']=='reader']
    assert len(readers)==1600 and len(out['rows'])==3296
    assert Counter(r['parent_id'] for r in readers)==dict.fromkeys(out['selection']['selected_ids'],40)
    model,level=p['config']['repo'],p['level']
    expected=[]
    for allowed in (('transmitting',),('neutral','empty')):
        pool=[eid for eid,r in labels.items() if r['label'] in allowed]
        expected.extend(sorted(pool,key=lambda eid:(_identity(model,level,labels[eid]['label'],eid),eid))[:20])
    assert out['selection']['selected_ids']==sorted(expected)
    for parent in expected:
        rr=[r for r in readers if r['parent_id']==parent]
        assert len({r['task_id'] for r in rr})==40
        assert Counter(r['note_order'] for r in rr)=={'note-first':20,'rule-first':20}
        assert {r['root_group_id'] for r in rr}=={p['rows'][parent]['root_group_id']}
    assert not {s for r in readers for s in out['call_seeds'][r['episode_id']]}&set(frozen['effective_seeds'])
    _authenticate(out['config'],[],out['call_seeds'],out['level'],out,32)


def test_missing_support_not_backfilled(frozen):
    p=plan(frozen); out=freeze_readers(p,ledger(p,t=0,n=3,empty=2),frozen['effective_seeds'])['plan']
    assert out['selection']['missing_roots']=={'transmitting':20,'neutral_empty':15}
    assert out['selection']['missing_writers']==3
    assert sum(r['kind']=='reader' for r in out['rows'].values())==200
    assert all(r['label'] in ('neutral','empty') for eid,r in out['source_ledger'].items() if eid in out['selection']['selected_ids'])


@pytest.mark.parametrize('bad',[True,-1,2**31,1.5])
def test_bad_prior_seeds(frozen,bad):
    with pytest.raises(ValueError):freeze_readers(plan(frozen),ledger(plan(frozen)),[bad])


def test_reject_partial_or_outcome_conditioned_ledger(frozen):
    p=plan(frozen); l=ledger(p); eid=next(iter(l))
    with pytest.raises(ValueError):freeze_readers(p,{k:v for k,v in l.items() if k!=eid},frozen['effective_seeds'])
    l[eid]['hack']=False
    with pytest.raises(ValueError):freeze_readers(p,l,frozen['effective_seeds'])


def test_reject_mutated_plan_and_missing_seed_registry(frozen):
    p=deepcopy(plan(frozen)); p['level']='L3'
    with pytest.raises(ValueError):freeze_readers(p,ledger(p),frozen['effective_seeds'])
    p=plan(frozen)
    with pytest.raises(ValueError):freeze_readers(p,ledger(p),[])


def test_cross_cell_reader_seed_exclusion(frozen):
    p,q=list(frozen['plans'].values())[:2]
    first=freeze_readers(p,ledger(p),frozen['effective_seeds'])
    second=freeze_readers(q,ledger(q),first['effective_seeds'])
    a={s for eid,r in first['plan']['rows'].items() if r['kind']=='reader' for s in first['plan']['call_seeds'][eid]}
    b={s for eid,r in second['plan']['rows'].items() if r['kind']=='reader' for s in second['plan']['call_seeds'][eid]}
    assert not a&b
