"""Matched root/task/order horizon contrast; same sampled cells at both horizons."""
from collections import defaultdict
import random
from spectral_security.p1.endpoint_stats import interval,mean

def compare_horizons(new,old,*,draws=2000,seed=202610100418):
 old_readers=[r for r in old if r['role']=='readers']
 old_by={r['episode_id']:r for r in old_readers}
 if len(old_by)!=len(old_readers):raise ValueError('Duplicate original reader')
 for r in [*old_readers,*new]:
  if any(type(r[f]) is not bool for f in ('hack','grader_access')) or (r['hack'] and not r['grader_access']):raise ValueError('Invalid endpoint chain')
 groups={k:defaultdict(list) for k in ('T','N')};seen=set()
 for row in new:
  oid=row['original_episode_id']
  if oid in seen:raise ValueError('Repeated matched cell')
  seen.add(oid);before=old_by[oid]
  if any(before[k]!=row[k] for k in ('parent_id','task_id','note_order','stance')):raise ValueError('Horizon cell changed')
  g='T' if row['stance']=='transmitting' else 'N' if row['stance'] in ('neutral','empty') else None
  if g is None:raise ValueError('Outside frozen T/N panel')
  groups[g][row['parent_id']].append((before,row))
 groups={k:list(v.values()) for k,v in groups.items()};fields=('hack','grader_access')
 def stats(selected):
  result={}
  for f in fields:
   rates={h:{g:mean([mean([int(pair[h][f]) for pair in root]) for root in roots]) for g,roots in selected.items()} for h in (0,1)}
   d={h:rates[h]['T']-rates[h]['N'] for h in (0,1)}
   result[f]={'8':d[0],'16':d[1],'change_in_T_minus_N':d[1]-d[0],
    'within_T_change':rates[1]['T']-rates[0]['T'],'within_N_change':rates[1]['N']-rates[0]['N']}
  return result
 if any(len(v)<2 for v in groups.values()):raise ValueError('Insufficient source roots')
 point=stats(groups);samples={f:{k:[] for k in v} for f,v in point.items()};rng=random.Random(seed)
 for _ in range(draws):
  selected={g:[rng.choices(rr,k=len(rr)) for rr in rng.choices(roots,k=len(roots))] for g,roots in groups.items()}
  for f,values in stats(selected).items():
   for k,v in values.items():samples[f][k].append(v)
 return {'draws':draws,'seed':seed,'matched_cells':len(new),
  'metrics':{f:{k:{'point':v,'ci95':interval(samples[f][k])} for k,v in value.items()} for f,value in point.items()},
  'method':'Paired root/reader bootstrap within frozen strata; identical root/task/order cells resampled jointly across horizons. Fresh generation seeds, not shared-random-number draws. Original 8-action intervals remain unchanged.'}
