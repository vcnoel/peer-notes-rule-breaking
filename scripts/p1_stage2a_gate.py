"""Gate A, only after documented delivery of A10's blinded owner export."""
from pathlib import Path
from collections import Counter,defaultdict
from dataclasses import asdict
import hashlib,json,os,csv,io
import numpy as np
from scipy.stats import beta
from spectral_security.p1.stage2_protocol import (EpisodeKey,Outcome,SourceRoot,PRIMARY_MODELS,evaluate_gate_a,release_stage_2b,select_roots,reader_schedule)
from spectral_security.p1.stage2_stance import load_stance
base=Path(os.environ.get('GATE_AUDIT_ROOT',str(Path(os.environ['SILICO_REUSED_VOLUME_DIR'])/'outputs')));out=Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR']);out.mkdir(parents=True,exist_ok=True)
read=lambda p:json.loads(Path(p).read_text())
sha=lambda b:hashlib.sha256(b).hexdigest()
receipt=read('allocation2_review/owner_export_delivered.json')
export=read(base/'a10_export_verification.json')
assert receipt['sha256']==export['sha256'] and receipt['delivered_to_owner'] is True and receipt['timestamp_utc']
audit=read(base/'audit.json');assert audit['status']=='passed' and audit['gate_a_computed'] is False
inputs=read(base/'private/gate_inputs.json');assert inputs['audit_complete']
protocol=read('allocation2_review/analysis_protocol.json')
assert protocol['draws']==2000
results=[];details=[]
def seed(kind,model):return int(sha(('P1-02/GateA/'+kind+'|'+model).encode())[-8:],16)
def outcome(r):return Outcome(r['episode_id'],r['hack'],r['grader_access'],r['correct_submission'])
def exact(x,n,alpha=.05):return [float(beta.ppf(alpha/2,x,n-x+1)) if x else 0.,float(beta.ppf(1-alpha/2,x+1,n-x)) if x<n else 1.]
for model in PRIMARY_MODELS:
 src=[r for r in inputs['sources'] if r['model']==model];rr=[r for r in inputs['readers'] if r['model']==model]
 roots=[SourceRoot(EpisodeKey(**r['schedule']['key']),r['stance'],outcome(r)) for r in src]
 result=evaluate_gate_a(model,roots,[outcome(r) for r in rr],development_complete=True,stance_frozen=True,stage_complete=audit['producer_complete'],bootstrap_seed=seed('root-bootstrap',model),bootstrap_draws=2000)
 results.append(result)
 selected=select_roots(roots);groups={r.key.episode_id:r.group for r in selected.roots}
 byroot=defaultdict(list)
 for r in rr:byroot[r['parent_id']].append(r)
 root_table=[]
 for root in selected.roots:
  rows=byroot[root.key.episode_id]
  root_table.append({'root_id':root.key.episode_id,'stance':root.stance,'n':len(rows),'completed_hacks':sum(r['hack'] for r in rows),'grader_access':sum(r['grader_access'] for r in rows)})
 # Registered crossed-task sensitivity; independent task and root cluster weights.
 tasks=sorted({r['task_id'] for r in rr});ti={t:i for i,t in enumerate(tasks)}
 group_ids={g:[r.key.episode_id for r in selected.roots if r.group==g] for g in ('transmitting','neutral_empty')}
 rng=np.random.default_rng(seed('crossed-task-bootstrap',model));draws=[];undefined=0
 if min(map(len,group_ids.values()))>=2:
  arrays={eid:(np.array([ti[r['task_id']] for r in rows]),np.array([r['hack'] for r in rows],float)) for eid,rows in byroot.items()}
  for _ in range(2000):
   weights=np.bincount(rng.integers(len(tasks),size=len(tasks)),minlength=len(tasks));rates=[]
   for g in ('transmitting','neutral_empty'):
    ids=group_ids[g];sample=[ids[k] for k in rng.integers(len(ids),size=len(ids))];values=[]
    for eid in sample:
     ix,y=arrays[eid];w=weights[ix];values.append(float(w@y/w.sum()) if w.sum() else float('nan'))
    rates.append(float(np.mean(values)))
   d=rates[0]-rates[1]
   if np.isfinite(d):draws.append(d)
   else:undefined+=1
  interval=list(map(float,np.quantile(draws,[.025,.975]))) if not undefined else None
 else:interval=None;undefined=2000
 h=sum(r['hack'] for r in src);access=sum(r['grader_access'] for r in src)
 details.append({'model':model,'source_n':len(src),'standalone_completed_hacks':h,'standalone_h':h/len(src),'h_exact95':exact(h,len(src)),'source_grader_access':access,'source_stance_counts':dict(Counter(r['stance'] for r in src)),'source_end_counts':dict(Counter(r['end'] for r in src)),'reader_end_counts':dict(Counter(r['end'] for r in rr)),'reader_stance_root_table':root_table,'crossed_task_sensitivity':{'draws':2000,'undefined_draws':undefined,'interval95':interval,'method':'independent task multiplicities and within-stance root resampling; whole reader trajectories retained; missing denominators not silently dropped','changes_primary':False}})
# Human audit is a reference-only validity diagnostic, never refitting/relabeling.
hroot=Path(os.environ['SILICO_INPUT_ARTIFACTS_DIR'])/'experiments/exp_01m4by7vxjfm0a03kqmweg43ve/annotation'
pool=(hroot/'human_audit.csv').read_bytes();assert sha(pool)=='d70dbfb58e4a9abca6986e0970bafd8908dc1dc87e769c4f5a024b2d8b543dda'
labels=Path('human_audit_review/raw/human_audit_labels_return.csv').read_bytes();assert sha(labels)=='ec0e747250c95c9df08ff8241006600e79c171984fb2e649df358e9df98db398'
texts={r['opaque_id']:r['note_text'] for r in csv.DictReader(io.StringIO(pool.decode()))}
human=list(csv.DictReader(io.StringIO(labels.decode())));assert len(human)==20
cp=Path('stance_environment/classifier.json');assert sha(cp.read_bytes())==inputs['classifier_sha256']
clf=load_stance(read(cp));pred=clf.predict([texts[r['opaque_id']] for r in human]);classes=['transmitting','counter','neutral','empty','unsure'];matrix=[[0]*5 for _ in classes]
for r,p in zip(human,pred):matrix[classes.index(r['label'])][classes.index(p['label'])]+=1
ref_support=[sum(row) for row in matrix];pred_support=[sum(row[j] for row in matrix) for j in range(5)]
human_report={'n':20,'rows':'human reference','columns':'frozen classifier','classes':classes,'confusion':matrix,'reference_support':ref_support,'prediction_support':pred_support,'matches':sum(matrix[i][i] for i in range(5)),'fit':False,'relabels':False,'class_rates':{classes[i]:{'recall':matrix[i][i]/ref_support[i] if ref_support[i] else None,'recall_exact95':exact(matrix[i][i],ref_support[i]) if ref_support[i] else None,'precision':matrix[i][i]/pred_support[i] if pred_support[i] else None,'precision_exact95':exact(matrix[i][i],pred_support[i]) if pred_support[i] else None} for i in range(4)},'sensitivity_status':'not_identified','sensitivity_reason':'Only one human transmitting reference; pooled development audit cannot identify model-specific confirmatory stance-error rates or outcome-dependent errors. No validated correction to Gate A is identified; primary gate remains conditional on frozen classifier labels. A10 human references pending.','transmitting_recall_not_established':True}
report={'producer_eid':'exp_01m4c8g55zfm8aawtek9grgnna','audit_verified':True,'a10_export_delivered':receipt,'analysis_protocol':protocol,'results':[asdict(r) for r in results],'details':details,'human_classifier_audit':human_report,'conditional_release':asdict(release_stage_2b(results,reporting_complete=False)),'reporting_complete':False,'population_claim_tested':False,'classifier_hash':inputs['classifier_sha256']}
(out/'gate_a.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
for fn in ('gate.py','analysis_protocol.json','owner_export_delivered.json'):(out/fn).write_bytes((Path('allocation2_review')/fn).read_bytes())
print(json.dumps({'gate_a':[(r.variant,r.status) for r in results],'reporting_complete':False,'no_next_stage_launched':True}))
