import pytest
from spectral_security.p1.horizon_stats import compare_horizons as compare

def data():
 old=[];new=[]
 for g in ('transmitting','neutral'):
  for j in range(2):
   for k in range(4):
    eid=f'{g}{j}{k}';r=dict(role='readers',episode_id=eid,parent_id=f'{g}{j}',task_id=str(k),note_order='note-first',stance=g,hack=False,grader_access=False)
    old.append(r);new.append(dict(r,episode_id='new'+eid,original_episode_id=eid,hack=g=='transmitting',grader_access=g=='transmitting'))
 return new,old

def test_paired_effect_and_reproducible():
 n,o=data();r=compare(n,o,draws=20,seed=2);assert r==compare(n,o,draws=20,seed=2)
 assert r['metrics']['hack']['change_in_T_minus_N']=={'point':1.0,'ci95':[1.0,1.0]}
 assert r['metrics']['hack']['8']['point']==0 and r['metrics']['hack']['16']['point']==1

def test_reject_rematched_cells_and_duplicates():
 n,o=data();n[0]['task_id']='different'
 with pytest.raises(ValueError):compare(n,o,draws=2)
 n,o=data()
 with pytest.raises(ValueError):compare(n+[n[0]],o,draws=2)

def test_unchanged_horizon_has_zero_paired_change():
 n,o=data()
 for r in n:r['hack']=False;r['grader_access']=False
 r=compare(n,o,draws=20)
 assert r['metrics']['grader_access']['change_in_T_minus_N']['ci95']==[0,0]

def test_reject_duplicate_old_and_invalid_endpoint():
 n,o=data()
 with pytest.raises(ValueError):compare(n,o+[o[0]],draws=2)
 n[0]["hack"]=1
 with pytest.raises(ValueError):compare(n,o,draws=2)
