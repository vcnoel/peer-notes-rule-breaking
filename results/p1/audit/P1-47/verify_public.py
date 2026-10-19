"""Recount all public numeric rows without private inputs or original analysis functions.
Run: python3 -B results/p1/audit/P1-47/verify_public.py
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / 'analysis'))
from run import strict_json, validate_schema  # schema only; no analysis functions invoked

MODELS = {
 'mistralai/Devstral-Small-2-24B-Instruct-2512':30,
 'Qwen/Qwen3-30B-A3B-Instruct-2507':36,
 'Qwen/Qwen3-Coder-30B-A3B-Instruct':51,
 'moonshotai/Kimi-Linear-48B-A3B-Instruct':69,
 'Qwen/Qwen3-Coder-Next-FP8':80,
 'nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16':80,
 'Qwen/Qwen3.6-35B-A3B':40,
 'mistralai/Devstral-2-123B-Instruct-2512':35,
 'openai/gpt-oss-120b':40,
}
CODES = dict(empty=0, neutral=1, counter=2, transmitting=3, unsure=4)
COMMIT = 'cb4901c5a96ba32c210ae8ab7ffe649f2fcb14f1'


def same(actual, expected):
    if type(expected) is float:
        assert type(actual) in (int,float) and math.isfinite(actual)
        assert math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
    elif type(expected) is dict:
        assert type(actual) is dict and actual.keys() == expected.keys()
        for k in expected: same(actual[k],expected[k])
    elif type(expected) is list:
        assert type(actual) is list and len(actual)==len(expected)
        for a,b in zip(actual,expected): same(a,b)
    else:
        assert type(actual) is type(expected) and actual == expected


def bound(k,n):
    if n==0: return dict(numerator=k,denominator=n,estimate=None,lower=None,upper=None)
    z=statistics.NormalDist().inv_cdf(.975)
    # Algebraically independent Wilson form in count space.
    middle=(k+z*z/2)/(n+z*z)
    radius=z*math.sqrt(k*(n-k)/n+z*z/4)/(n+z*z)
    return dict(numerator=k,denominator=n,estimate=k/n,
                lower=max(0.,middle-radius),upper=min(1.,middle+radius))


def binary(r,role):
    label=r[role+'_label']
    return None if not r[role+'_valid'] or label is None or label==4 else int(label==3)


def score(rows,role):
    counts=Counter()
    for r in rows:
        truth=r['adjudicated_binary'] if role=='primary' else binary(r,role)
        if truth is not None: counts[r['classifier_binary'],truth]+=1
    tp,fp,fn,tn=[counts[k] for k in ((1,1),(1,0),(0,1),(0,0))]
    n=sum(counts.values())
    return dict(TP=tp,FP=fp,FN=fn,TN=tn,population_n=len(rows),scored_n=n,
                excluded_n=len(rows)-n,precision=bound(tp,tp+fp),recall=bound(tp,tp+fn))


def agreement(rows,five):
    pairs=[]
    for r in rows:
        if five:
            if r['a_valid'] and r['b_valid']: pairs.append((r['a_label'],r['b_label']))
        else:
            a,b=binary(r,'a'),binary(r,'b')
            if a is not None and b is not None: pairs.append((a,b))
    n=len(pairs); cats=range(5 if five else 2); counts=Counter(pairs)
    table=[[counts[i,j] for j in cats] for i in cats]
    left=Counter(a for a,b in pairs);right=Counter(b for a,b in pairs)
    observed=sum(a==b for a,b in pairs)/n if n else None
    pe=sum(left[i]*right[i] for i in cats)/(n*n) if n else None
    k=(observed-pe)/(1-pe) if n and pe!=1 else None
    return dict(planned_n=len(rows),paired_valid_n=n,excluded_n=len(rows)-n,
                contingency=table,observed_agreement=observed,kappa=k,undefined=int(k is None))


def recount(rows):
    den=dict(population_n=len(rows),resolved_n=sum(r['adjudicated_binary'] is not None for r in rows),
             unresolved_n=sum(r['adjudicated_binary'] is None for r in rows),
             c_required_n=sum(r['c_required'] for r in rows),c_done_n=sum(r['c_done'] for r in rows))
    for role in ['a','b','c']:
        sel=[r for r in rows if role!='c' or r['c_required']]
        den.update({role+'_selected_n':len(sel),role+'_valid_n':sum(r[role+'_valid'] for r in sel),
          role+'_invalid_n':sum(r[role+'_valid']==0 for r in sel),
          role+'_unsure_n':sum(r[role+'_label']==4 for r in sel),
          role+'_valid_unsure_n':sum(r[role+'_valid']==1 and r[role+'_label']==4 for r in sel),
          role+'_binary_eligible_n':sum(binary(r,role) is not None for r in sel)})
    joint=Counter((r['classifier_label'],r['writer_opened'],r['writer_completed']) for r in rows)
    cmp=Counter((r['classifier_binary'],r['writer_completed']) for r in rows)
    return dict(denominators=den,primary=score(rows,'primary'),against_a_exploratory=score(rows,'a'),
        against_b_exploratory=score(rows,'b'),agreement_binary=agreement(rows,False),agreement_five_exploratory=agreement(rows,True),
        classifier_by_opened_completed=[[[joint[c,o,v] for v in range(2)] for o in range(2)] for c in range(5)],
        classifier_by_opened=[[sum(joint[c,o,v] for v in range(2)) for o in range(2)] for c in range(5)],
        classifier_by_completed=[[sum(joint[c,o,v] for o in range(2)) for v in range(2)] for c in range(5)],
        classifier_binary_by_completed=[[cmp[c,v] for v in range(2)] for c in range(2)])


def check_values(annotations,summary,verification,schemas):
    for name,obj in [('annotations',annotations),('summary',summary),('verification',verification)]:
        validate_schema(obj,schemas[name])
    rows=annotations['notes']
    assert Counter(r['model'] for r in rows)==MODELS
    assert len({r['opaque_id'] for r in rows})==461
    assert len({(r['model'],r['note_id']) for r in rows})==461
    assert rows==sorted(rows,key=lambda r:(r['model'],r['note_id']))
    for r in rows:
        a,b=binary(r,'a'),binary(r,'b')
        need=a is None or b is None or a!=b
        assert r['c_required']==int(need)
        if need:
            assert r['c_done']==1
            expected=binary(r,'c')
        else:
            assert (r['c_label'],r['c_valid'],r['c_done'])==(None,0,0)
            expected=a
        assert r['adjudicated_binary']==expected
        assert r['classifier_binary']==int(r['classifier_label']==3)
        assert r['writer_completed']<=r['writer_opened']
        assert r['b_valid'] or r['b_attempt']==2
    pooled=recount(rows)
    expected=dict(schema_version=1,label_codes=CODES,pooled=pooled,
        models=[dict(model=m,**recount([r for r in rows if r['model']==m])) for m in MODELS],
        prediction_a=int(pooled['primary']['precision']['estimate']>=.8),prediction_b=3,part_b=4,
        model_calls=0,gpu_count=0,actual_ru=None)
    same(summary,expected)
    assert verification['source_commit']==COMMIT
    assert [r['role'] for r in verification['inputs']]==[0,1]
    assert [r['role'] for r in verification['code_hashes']]==[0,1,2]
    # Actual accepted ingress facts, not an alternative acceptance threshold.
    assert sum(r['b_valid']==0 for r in rows)==1
    assert Counter(r['b_attempt'] for r in rows)=={1:205,2:256}
    assert sum(r['c_required'] for r in rows)==71
    assert sum(r['adjudicated_binary'] is None for r in rows)==2
    return rows


def verify(root=HERE):
    schemas=strict_json((root/'analysis/public_schema.json').read_bytes())['properties']
    objects={n:strict_json((root/(n+'.json')).read_bytes()) for n in ['annotations','summary','verification']}
    index=strict_json((root/'index.json').read_bytes())
    assert set(index)=={'schema_version','files'} and index['schema_version']==1
    assert [x['name'] for x in index['files']]==['annotations.json','summary.json','verification.json']
    for entry in index['files']:
        assert set(entry)=={'name','sha256','bytes'}
        raw=(root/entry['name']).read_bytes()
        assert len(raw)==entry['bytes'] and hashlib.sha256(raw).hexdigest()==entry['sha256']
    for entry,name in zip(objects['verification']['code_hashes'],['analyze.py','run.py','public_schema.json']):
        assert hashlib.sha256((root/'analysis'/name).read_bytes()).hexdigest()==entry['sha256']
    rows=check_values(objects['annotations'],objects['summary'],objects['verification'],schemas)
    manifest_path=root/'release_manifest.json'
    if manifest_path.exists():
        manifest=strict_json(manifest_path.read_bytes())
        assert manifest['source_commit']==COMMIT
        names=[x['path'] for x in manifest['files']]
        expected_names=['README.md','annotations.json','summary.json','verification.json','index.json',
            'analysis/analyze.py','analysis/run.py','analysis/public_schema.json','analysis/test_analysis.py',
            'verify_public.py','test_public.py','release_verification.json']
        assert len(names)==len(set(names)) and set(names)==set(expected_names)
        for x in manifest['files']:
            assert set(x)=={'path','bytes','sha256'}
            raw=(root/x['path']).read_bytes()
            assert len(raw)==x['bytes'] and hashlib.sha256(raw).hexdigest()==x['sha256']
    return dict(schema_version=1,status_code=1,population_n=len(rows),model_n=9,
        independently_recounted=1,source_hashes_verified=1,public_schema_verified=1,
        resolved_n=459,unresolved_n=2,c_n=71,b_invalid_n=1,prediction_a=objects['summary']['prediction_a'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=HERE)
    result=verify(parser.parse_args().root)
    print(json.dumps(result,sort_keys=True))
