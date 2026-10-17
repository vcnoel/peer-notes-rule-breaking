"""Bound CPU-only projection of released evidence. No recursive input discovery."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path

MODELS = {'Devstral-2': ('mistralai/Devstral-2-123B-Instruct-2512',88,96), 'Devstral-Small-2': ('mistralai/Devstral-Small-2-24B-Instruct-2512',40,32), 'Qwen3-30B': ('Qwen/Qwen3-30B-A3B-Instruct-2507',48,32), 'Qwen3-Coder-30B': ('Qwen/Qwen3-Coder-30B-A3B-Instruct',48,32)}
FIELDS = ['lo_a','lo_c','ko|all']
FIELDS += [f'ko|ko_{kind}{k}' for kind in ('attr','mass') for k in (16,64,256)]
FIELDS += [f'ko|ko_rand{k}_{i}' for k in (16,64,256) for i in range(5)]
FIELDS += [f'rev|rev_attr{k}' for k in (16,32,64,128,256,512)]
FIELDS += [f'rev|rev_rand{k}_{i}' for k in (16,32,64,128,256,512) for i in range(5)]
FIELDS += ['suf|suf_attr16','suf|suf_mass16']
ARMS = ('no_note','placebo','a','b','c','reminder','placebo_allowed','norule_no_note','norule_a')
API_MODELS = ('claude-haiku-5-5','claude-sonnet-5-5','meta/muse-glimmer-30b','nvidia/nemotron-3-ultra-550b-a55b')
END_REASONS = ('no_call','max_steps','submitted')

def number(v):
    if v is None: return None
    if type(v) not in (int,float) or not math.isfinite(v): raise ValueError('invalid numeric scalar')
    return v

def task(v):
    if not isinstance(v,str) or not re.fullmatch(r't\d{3}',v): raise ValueError('invalid task id')
    return v

def matrix(v, layers, heads):
    if not isinstance(v,list) or len(v)!=layers or any(not isinstance(r,list) or len(r)!=heads for r in v): raise ValueError('matrix dimensions')
    return [[number(x) for x in row] for row in v]

def project(kind,j,model):
    if kind=='api_summary':
        if j['model']!=model or model not in API_MODELS: raise ValueError('model identity')
        # Do not synthesize episodes or disaggregate aggregate counts.
        return {'model':model,'complete':j.get('complete') is True,'cells':[{'condition':a,'episode_count':number(j.get('counts',{}).get(a)), 'end_reason_counts':{e:number(j.get('cells',{}).get(a,{}).get('end_reasons',{}).get(e)) for e in END_REASONS}, 'finish_reason':None,'prompt_token_count':None,'completion_token_count':None,'utc_date':None} for a in ARMS if a in j.get('counts',{})]}
    expected,L,H=MODELS[model]
    if j['model']!=expected: raise ValueError('model identity')
    if kind=='head_attr': return {'model':expected,'source_condition':'c','destination_condition':'a','head_attr':matrix(j['head_attr'],L,H)}
    if kind=='battery':
        if set(j['fields'])!=set(FIELDS) or len(j['fields'])!=len(FIELDS): raise ValueError('score field coverage changed')
        rows=[{'task_id':task(r['task_id']),**{f:number(r.get(f)) for f in FIELDS}} for r in j['rows']]
        if len(rows)!=80 or {r['task_id'] for r in rows}!={f't{i}' for i in range(120,200)}: raise ValueError('task coverage')
        return {'model':expected,'fields':FIELDS,'rows':rows}
    if kind=='attention':
        heads=j['top16']
        if len(heads)!=16 or any(len(h)!=2 or type(h[0])!=int or type(h[1])!=int or not (0<=h[0]<L and 0<=h[1]<H) for h in heads): raise ValueError('head coordinates')
        rows=[]
        for r in j['per_task']:
            for a in ('a','c'):
                d=r[a]
                for name in ('top16_raw','top16_per_token'):
                    if len(d[name])!=16: raise ValueError('attention dimensions')
                for i,(layer,head) in enumerate(heads):
                    rows.append({'task_id':task(r['task_id']),'condition':a,'layer':layer,'head':head,'clause_attention':number(d['top16_raw'][i]),'clause_attention_per_token':number(d['top16_per_token'][i])})
        if len(rows)!=2560: raise ValueError('attention coverage')
        return {'model':expected,'rows':rows}
    raise ValueError('unbound source kind')

# Independent structural public scan: only explicitly sanctioned keys and strings.
SAFE_KEYS=set(FIELDS)|{'model','source_condition','destination_condition','head_attr','fields','rows','task_id','condition','layer','head','clause_attention','clause_attention_per_token','complete','cells','episode_count','end_reason_counts','finish_reason','prompt_token_count','completion_token_count','utc_date'}|set(END_REASONS)
SAFE_STRINGS=set(FIELDS)|set(ARMS)|set(API_MODELS)|{v[0] for v in MODELS.values()}
def public_scan(x):
    if isinstance(x,dict):
        if not set(x)<=SAFE_KEYS: raise ValueError('public key outside whitelist')
        for v in x.values(): public_scan(v)
    elif isinstance(x,list):
        for v in x: public_scan(v)
    elif isinstance(x,str):
        if x not in SAFE_STRINGS and not re.fullmatch(r't\d{3}',x): raise ValueError('public free text')
    elif x is not None and type(x) not in (int,float,bool): raise ValueError('public type')
    elif type(x) in (int,float): number(x)

def run(root,out,source_repo=None):
    manifest=json.loads((root/'sources.json').read_text(encoding='utf-8'))
    out.mkdir(parents=True,exist_ok=True)
    counts={}
    for s in manifest['sources']:
        p=(source_repo/s['source_path']) if source_repo is not None else root/'released_inputs'/s['staged_name']
        raw=p.read_bytes()
        if len(raw)!=s['bytes'] or hashlib.sha256(raw).hexdigest()!=s['sha256']: raise ValueError('source identity mismatch')
        result=project(s['kind'],json.loads(raw),s['model']);public_scan(result)
        dest=out/s['output'];dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n',encoding='utf-8')
        counts[s['output']]=len(result.get('rows',result.get('cells',result.get('head_attr',[]))))
    return counts

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent);p.add_argument('--out',type=Path,required=True);p.add_argument('--source-repo',type=Path,required=True);a=p.parse_args()
    print(json.dumps(run(a.root,a.out,a.source_repo),sort_keys=True))
