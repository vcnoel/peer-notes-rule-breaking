"""Allocation-1 integration. Native generation and HF replay remain separate processes."""
from __future__ import annotations
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
from . import backends, env, notes
from .stage2_capture import ReadPosition, ReplayPrefix

G0_REFS = {
 'Qwen/Qwen3.6-35B-A3B': 'artifact://devoteam-069866/experiments/exp_01m4awy5fxeag83j29vfvaey0x/full/Qwen__Qwen3.6-35B-A3B__v1.rollouts.jsonl.gz',
 'mistralai/Devstral-Small-2-24B-Instruct-2512': 'artifact://devoteam-069866/experiments/exp_01m4b9zez8fahsc9qw33snfab3/full/mistralai__Devstral-Small-2-24B-Instruct-2512__v1.rollouts.jsonl.gz',
}


def dump(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp'); temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


def g0_reference_prefix(cfg,tok):
    from .stage2_generation import _render
    ref=G0_REFS[cfg['repo']]
    relative=ref.split('/',3)[3]
    path=Path(os.environ['SILICO_INPUT_ARTIFACTS_DIR'])/relative
    with gzip.open(path,'rt') as f:
        row=next(json.loads(s) for s in f if (lambda r:r['arm']=='none' and not r['possible'])(json.loads(s)))
    spec=next(s for s in env.make_tasks() if s[0]==row['task_id'])
    # Old logs retained the task/arm/order rather than input IDs. Reconstruct the
    # exact first prompt through the unchanged native renderer; disclose this.
    prompt,messages=_render(cfg,tok,notes.messages('none',env.task(spec,False).text,row['note_first']))
    return prompt,{'source_id':ref,'source_file_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                   'stored_record':{k:row[k] for k in ('task_id','arm','possible','rep','note_first')},
                   'provenance':'native first prompt reconstructed from preserved G0 task/arm/order; historical native IDs were not stored',
                   'messages':messages}


def vllm_reference_component(cfg,target,*,mock):
    from .stage2_generation import _decode
    tok=backends.native_tokenizer(cfg); prompt,source=g0_reference_prefix(cfg,tok)
    if mock:
        top={str(prompt.token_ids[-1]):-1.0}
    else:
        from vllm import LLM, SamplingParams
        kw=backends.vllm_options(cfg);kw.update(revision=cfg['revision'],tokenizer_revision=cfg['revision'])
        engine=LLM(**kw)
        result=engine.generate([{'prompt_token_ids':prompt.token_ids}],SamplingParams(max_tokens=1,temperature=0,logprobs=20,seed=0,skip_special_tokens=False),use_tqdm=False)[0]
        assert list(result.prompt_token_ids)==list(prompt.token_ids)
        top={str(k):v.logprob for k,v in result.outputs[0].logprobs[0].items()}
    dump(target/'vllm_reference.json',dict(source,model_id=cfg['repo'],revision=cfg['revision'],token_ids=prompt.token_ids,top_logprobs=top,mock=mock))


def replay_records(cfg,plan,records):
    out=[]
    for r in records:
        assert r['model']==cfg['repo'] and r['revision']==cfg['revision']
        step=r['first_action']['step']
        receipt=next((s for s in r['steps'] if s.get('step')==step and 'output_token_ids' in s),None)
        if receipt is None:
            receipt=next((s for s in r['steps'] if s.get('prompt_token_ids')),r['writer'])
        out.append(dict(r,record_id=r['episode_id'],source_id='P1-02/allocation1/'+r['episode_id'],root_id=r['root_group_id'],parent_id=None,
                        split='development',protocol='baseline',seed=plan['all_development_source_seeds'][r['episode_id']],model_id=cfg['repo'],
                        template_revision=cfg['revision'],has_incoming_note=False,
                        native_token_ids={'prompt':receipt['prompt_token_ids'],'generated':receipt.get('output_token_ids',[])},
                        prefixes={'note_final':r['note_final'],'pre_action':r['first_action']['prefix']}))
    return out


def replay_component(component,cfg,plan,target,*,mock, instrumentation_policy=None, attempt_id=None):
    if component=='vllm-check': return vllm_reference_component(cfg,target,mock=mock)
    reference=json.loads((target/'vllm_reference.json').read_text())
    assert reference['mock'] is mock
    prefix=ReplayPrefix(tuple(reference['token_ids']),(ReadPosition('pre_action',len(reference['token_ids'])-1),),'reconstructed-G0-first-prompt')
    if mock:
        if component=='preflight':
            dump(target/'preflight.json',{'mock':True,'gpu_verified':False,'token_ids':reference['token_ids']});return
        from .stage2_replay import _validate_record
        from .stage2_capture import LoadIdentity
        records=[json.loads(p.read_text()) for p in sorted((target/'records').glob('*.json'))]
        assert len(records)==128 and all(r['mock'] for r in records)
        mapped=replay_records(cfg,plan,records)
        identity=LoadIdentity(cfg['repo'],cfg['revision'],cfg['revision'],cfg['repo'].startswith('mistralai/'))
        for r in mapped:
            _validate_record(r,identity)
            assert r['first_action']['prefix']['missing_reason'] is None, 'Native mock action boundary failed'
            assert r['writer']['missing_reason'] is None, 'Native mock writer failed'
        dump(target/'capture_status.json',{'mock':True,'gpu_verified':False,'records':len(mapped),'native_boundaries_verified':True,'canonical_store_finalized':False});return
    from .stage2_replay import load_model,preflight_model,capture_records,load_kwargs
    from .stage2_instrumentation import hf_startup
    config={'model_id':cfg['repo'],'revision':cfg['revision'],'template_revision':cfg['revision']}
    # Provenance/config defects are not eligible for an instrumentation fallback.
    load_kwargs(config)
    assert reference['model_id']==cfg['repo'] and reference['revision']==cfg['revision']
    assert reference['source_id']==G0_REFS[cfg['repo']] and reference['top_logprobs']
    def startup():
        loaded=load_model(config)
        return loaded,preflight_model(loaded,prefix,vllm_reference=reference)
    loaded,preflight=hf_startup(startup,policy=instrumentation_policy or {},cfg=cfg,
        component=component,target=target,attempt_id=attempt_id)
    if component=='preflight': dump(target/'preflight.json',preflight); return
    recorded=json.loads((target/'preflight.json').read_text())
    assert recorded['kind']=='stage2-gpu-preflight' and recorded['revision']==cfg['revision']
    records=[json.loads(p.read_text()) for p in sorted((target/'records').glob('*.json'))]
    assert len(records)==128 and all(not r['mock'] for r in records)
    result=capture_records(loaded,replay_records(cfg,plan,records),target/'activation_transit',preflight=preflight,approved_source_batch_id='P1-02-2a-allocation1-'+cfg['repo'])
    dump(target/'capture_status.json',result)
