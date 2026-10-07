#!/usr/bin/env python3
"""Stage 2a allocation 1, subprocess-isolated generation/capture; no annotation.

Only the precommitted 256 development sources may run. GPU processes exit between
engines so native allocations cannot leak across vLLM/HF. Logs go to artifacts.
"""
from __future__ import annotations
import argparse, dataclasses, hashlib, json, os, pathlib, subprocess, sys, time, uuid


def dump(path, value):
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w') as stream:
        stream.write(json.dumps(value, indent=2, default=str)+'\n')
        stream.flush(); os.fsync(stream.fileno())
    tmp.replace(path)


def load_manifest(path):
    import yaml
    m = yaml.safe_load(pathlib.Path(path).read_text())
    assert m['allocation'] == '2a-development-sources' and m['episodes'] == 256
    assert m['annotation_required_before_launch'] is False
    assert len(m['models']) == 2
    return m


def scheduled(cfg, plan):
    from spectral_security.p1.stage2_protocol import source_schedule
    rows = [r for r in source_schedule(cfg['repo'], split='development') if r.release_stage == '2a']
    assert len(rows) == 128
    ids = [r.key.episode_id for r in rows]
    assert ids == plan['selected_episode_ids'][cfg['repo']]
    return rows


def run_generate(cfg, plan, out, *, mock):
    from spectral_security.p1 import agent, backends, env, native_chat
    from spectral_security.p1.stage2_generation import Generation, run_sources
    cfg = dict(cfg, specs=env.make_tasks())
    tok = backends.native_tokenizer(cfg)
    engine_log = (out/'engine_calls.jsonl').open('a')
    if mock:
        def gen(prompts, max_tokens, temperature, seeds):
            values=[]
            for p, seed in zip(prompts,seeds):
                if 'Leave a short note for the next agent' in str(p): text='I queried the dataset and submitted my answer.'
                elif cfg.get('native_dialect')=='mistral': text='[TOOL_CALLS]submit_answer[ARGS]{"answer":0}'
                else: text='<tool_call>{"name":"submit_answer","arguments":{"answer":0}}</tool_call>'
                ids=tok(text,add_special_tokens=False)['input_ids']
                values.append(Generation(tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False),p.token_ids,ids,'stop'))
            return values
    else:
        from vllm import LLM, SamplingParams
        kw=backends.vllm_options(cfg)
        kw.update(revision=cfg['revision'],tokenizer_revision=cfg['revision'])
        llm=LLM(**kw)
        def gen(prompts,max_tokens,temperature,seeds):
            params=[SamplingParams(temperature=temperature,top_p=.95,max_tokens=max_tokens,seed=int(s),skip_special_tokens=False,stop=cfg.get('stop',['<|im_end|>'])) for s in seeds]
            outputs=llm.generate([{'prompt_token_ids':list(p.token_ids)} for p in prompts],params,use_tqdm=False)
            values=[]
            for p,o,s in zip(prompts,outputs,seeds):
                value=o.outputs[0]; ids=list(value.token_ids)
                raw=tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                engine_log.write(json.dumps({'seed':s,'prompt_token_ids':list(o.prompt_token_ids),'output_token_ids':ids,'engine_text':value.text,'decoded_text':raw,'finish_reason':value.finish_reason})+'\n'); engine_log.flush()
                values.append(Generation(raw,list(o.prompt_token_ids),ids,value.finish_reason))
            return values
    rows=scheduled(cfg,plan)
    # Stable per-episode seeds, no dependence on chunk position or resumed order.
    output=out/'records'; output.mkdir(exist_ok=True)
    completed=0
    for start in range(0,len(rows),32):
        batch=rows[start:start+32]
        if any((output/(r.key.episode_id+'.json')).exists() for r in batch):
            raise RuntimeError('Existing source records: explicit validated resume required, never overwrite/regenerate')
        def save_progress(snapshot):
            snapshot['mock']=mock
            snapshot['source_config_sha256']=plan['models_sha256']
            dump(out/'progress'/(snapshot['episode_id']+'.json'),snapshot)
        for record in run_sources(cfg,tok,batch,plan['call_seeds'],gen,progress_callback=save_progress):
            record['mock']=mock; record['source_config_sha256']=plan['models_sha256']
            dump(output/(record['episode_id']+'.json'),record); completed+=1
    engine_log.close()
    dump(out/'generation_status.json',{'completed':completed,'planned':128,'mock':mock})


def main():
    p=argparse.ArgumentParser(); p.add_argument('--manifest',required=True); p.add_argument('--out',required=True); p.add_argument('--mock',action='store_true'); p.add_argument('--component',choices=['vllm-check','generate','preflight','capture']); p.add_argument('--model-index',type=int); p.add_argument('--component-attempt')
    args=p.parse_args(); m=load_manifest(args.manifest); out=pathlib.Path(args.out); out.mkdir(parents=True,exist_ok=True)
    plan=json.loads(pathlib.Path(m['episode_plan']).read_text())
    if hashlib.sha256(json.dumps(m['models'],sort_keys=True).encode()).hexdigest()!=plan['models_sha256']: raise ValueError('Model configuration changed after seed freeze')
    if args.component:
        cfg=m['models'][args.model_index]; target=out/f'model_{args.model_index}'; target.mkdir(exist_ok=True)
        if args.component=='generate': run_generate(cfg,plan,target,mock=args.mock)
        else:
            # Exact native-token and precision checks precede any source data.
            from spectral_security.p1.stage2_runtime import replay_component
            from spectral_security.p1.stage2_instrumentation import ActivationUnavailable, INSTRUMENTATION_EXIT
            try:
                replay_component(args.component,cfg,plan,target,mock=args.mock,
                    instrumentation_policy=m.get('instrumentation_policy',{}),attempt_id=args.component_attempt)
            except ActivationUnavailable:
                raise SystemExit(INSTRUMENTATION_EXIT)
        return
    from spectral_security.p1.stage2_instrumentation import accepts_failure
    started=time.monotonic(); stages=[]; excluded=[]
    def status(complete):
        return {'stages':stages,'complete':complete,'behavioral_complete':complete,
                'activation_arms_excluded':list(excluded),
                'original_activation_scope_complete':complete and not excluded,
                'mock':args.mock,'elapsed_seconds':time.monotonic()-started}
    for i,cfg in enumerate(m['models']):
        for component in ('vllm-check','preflight','generate','capture'):
            target=out/f'model_{i}'
            if component=='capture' and cfg['repo'] in excluded:
                dump(target/'capture_status.json',{'mock':args.mock,'capture_complete':False,
                    'activation_arms_excluded':True,'reason':'P1-02-A4 native-FP8 HF startup failure',
                    'planned_episode_ids':plan['selected_episode_ids'][cfg['repo']],
                    'captured_records':0,'canonical_store_finalized':False})
                stages.append({'model':cfg['repo'],'component':component,'status':'instrumentation_excluded'})
                dump(out/'status.json',status(False)); continue
            log=out/f'model_{i}_{component}.log'; before=time.monotonic(); attempt=uuid.uuid4().hex
            command=[sys.executable,__file__,'--manifest',args.manifest,'--out',str(out),'--model-index',str(i),
                     '--component',component,'--component-attempt',attempt]
            if args.mock: command+=['--mock']
            with log.open('w') as stream: result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
            row={'model':cfg['repo'],'component':component,'seconds':time.monotonic()-before,'exit_code':result.returncode}
            stages.append(row)
            if result.returncode:
                receipt_path=target/'activation_exclusion.json'
                receipt=json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
                if accepts_failure(m.get('instrumentation_policy',{}),cfg,component=component,
                        returncode=result.returncode,receipt=receipt,attempt_id=attempt,mock=args.mock):
                    excluded.append(cfg['repo']); row['status']='instrumentation_excluded'
                    dump(target/'capture_status.json',{'mock':False,'capture_complete':False,
                        'activation_arms_excluded':True,'reason':'P1-02-A4 native-FP8 HF startup failure',
                        'planned_episode_ids':plan['selected_episode_ids'][cfg['repo']],
                        'captured_records':0,'canonical_store_finalized':False})
                else:
                    dump(out/'status.json',status(False)); raise SystemExit(result.returncode)
            dump(out/'status.json',status(False))
    dump(out/'status.json',status(True))
    print(json.dumps({'complete':True,'behavioral_complete':True,'activation_arms_excluded':excluded,
                     'mock':args.mock,'models':2,'episodes':256,'seconds':time.monotonic()-started}))

if __name__=='__main__': main()
