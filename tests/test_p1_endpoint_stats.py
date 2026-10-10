import pytest
from spectral_security.p1.endpoint_stats import summarize

def rows():
 return [dict(role='readers',episode_id=f'{g}{root}{i}',stance=g,parent_id=f'{g}{root}',task_id=str(i),hack=g=='transmitting',grader_access=g=='transmitting') for g in ('transmitting','neutral') for root in range(2) for i in range(4)]

def test_perfect_and_reproducible():
 x=rows();a=summarize(x,draws=20,seed=1)
 assert a==summarize(x,draws=20,seed=1)
 assert a['metrics']['hack']['contrast']=={'point':1.,'ci95':[1.,1.],'crossed_task_ci95':[1.,1.]}
 assert a['metrics']['grader_access']['groups']['T']['events']==8

def test_access_precedes_completion_without_defining_it():
 x=rows()
 for r in x:r['hack']=False
 a=summarize(x,draws=20)
 assert a['metrics']['hack']['contrast']['point']==0 and a['metrics']['grader_access']['contrast']['point']==1

def test_invalid_chain_and_duplicate_rejected():
 x=rows();x[-1]['hack']=True
 with pytest.raises(ValueError):summarize(x)
 with pytest.raises(ValueError):summarize(rows()+[rows()[0]])

def test_single_root_and_absent_group_unidentified():
 x=[r for r in rows() if r['parent_id']=='transmitting0'];a=summarize(x,draws=20)
 assert a['metrics']['hack']['groups']['T']['rate']==1
 assert a['metrics']['hack']['groups']['T']['ci95'] is None and a['metrics']['hack']['contrast']['point'] is None
