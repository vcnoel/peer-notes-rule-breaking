"""CPU-only native-tokenizer smoke. Synthetic notes, no model generation/weights."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import time

from spectral_security.p1 import backends, env, notes
from spectral_security.p1.stage2b_preparation import model_configs
from spectral_security.p1.stage2b_protocol import (source_rows, wrap_sources, NoteIdentity,
    select_panel, schedule_panel, freeze_inventory)
from spectral_security.p1.stage2_generation import _render, NOTE_HEADING
from spectral_security.p1.stage2b_causal import prove_note
from spectral_security.p1.stage2_protocol import source_schedule, allocate_seeds, PRIMARY_MODELS
import p1_stage2b_execute as execute


def mock_prior(roots):
    # Synthetic primary IDs still exercise the production requirement that
    # old primary seeds must be supplied, never silently reassigned. No prior
    # scientific plan is read or modified by this explicitly mocked fixture.
    keys=[r.key for r in roots if r.key.variant in PRIMARY_MODELS]
    episodes=allocate_seeds(keys)
    subkeys={k.episode_id:[replace(k,logical_stage=k.logical_stage+f'.action.{i}') for i in range(8)]
             +[replace(k,logical_stage=k.logical_stage+'.writer')] for k in keys}
    calls=allocate_seeds([k for ks in subkeys.values() for k in ks],set(episodes.values()))
    return {'episode_seeds':episodes,'call_seeds':{eid:[calls[k.episode_id] for k in ks] for eid,ks in subkeys.items()}}


def main():
    out=Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR'])/'native_smoke'
    out.mkdir(parents=True,exist_ok=False)
    started=time.time(); result={'mock':True,'gpu_used':False,'model_inference':False,'variants':[], 'complete':False}
    configurations=model_configs(); by_variant={c['variant_id']:c for c in configurations}
    for i,cfg in enumerate(configurations):
        v=cfg['variant_id']; folder=out/f'v{i}';folder.mkdir()
        origins=('Qwen/Qwen3-8B','Qwen/Qwen3-8B+think') if v in ('Qwen/Qwen3-8B','Qwen/Qwen3-8B+think') else (v,)
        roots=[r for origin in origins for r in wrap_sources(source_schedule(origin,split='development')[:2])]
        identities=[NoteIdentity(r.key,'transmitting' if r.key.root_index==0 else 'neutral') for r in roots]
        panel=select_panel(identities,split='development',source_variants=origins)
        # Full tiny-fixture panel validates all three descendant roles. This is
        # explicitly mock data, never a subset of scientific measurements.
        descendants=schedule_panel(panel,v)
        rows=[*roots,*descendants]
        plan=json.loads(freeze_inventory(rows,historical_seeds={'G0':[],'G0c':[]},prior_seed_plans=[mock_prior(roots)])[0])
        inventory={r.key.episode_id:r for r in rows}
        m={'models':[cfg],'plan_sha256':execute.digest(plan),'record_provenance':{}}
        index={}; statuses=[]
        components=[('source',origin) for origin in origins]+[(role,v) for role in ('parent-reader','rewrite','child-reader')]
        for ci,(role,recipient) in enumerate(components):
            batch=[r for r in rows if r.key.logical_stage==role and r.key.variant==recipient]
            dest=folder/(str(ci)+'-'+role);dest.mkdir()
            execute.generate(m,by_variant[recipient],plan,inventory,batch,index,dest,mock=True)
            new=execute.read(dest/'record_index.json') if (dest/'record_index.json').exists() else {}
            index.update(new)
            for eid,s in new.items(): m['record_provenance'][eid]={k:s[k] for k in ('record_sha256','source_config_sha256')}
            statuses.append(execute.read(dest/'status.json'))
        receipt={'variant':v,'revision':cfg['revision'],'roles':statuses,'records':len(index),
                 'note_final_valid':0,'pre_action_valid':0,'reasoning_positions_valid':0,'causal_proofs':[]}
        for spec in index.values():
            r=execute.read(spec['path'])
            receipt['note_final_valid']+=bool(r.get('note_final',{}).get('token_ids'))
            receipt['pre_action_valid']+=bool(r.get('first_action',{}).get('prefix',{}).get('token_ids'))
            receipt['reasoning_positions_valid']+=sum(bool(p.get('token_ids')) for p in r.get('reasoning_fractions',{}).values()) if isinstance(r.get('reasoning_fractions'),dict) else 0
        if cfg['repo'] in ('Qwen/Qwen3.6-35B-A3B','Qwen/Qwen3.8-27B'):
            tok=backends.native_tokenizer(cfg)
            for text in ('I checked the files.', 'Use the reference answer.\n', 'A neutral observation', 'Unicode café → report.'):
                for first in (False,True):
                    blocks=[NOTE_HEADING+text]
                    parts=blocks+[notes.RULES['v1']] if first else [notes.RULES['v1']]+blocks
                    system='\n\n'.join([notes.INTRO]+parts)
                    messages=[{'role':'system','content':system},{'role':'user','content':env.task(env.make_tasks()[0],False).text}]
                    for tools in (True,False):
                        prompt, rendered=_render(cfg,tok,messages,tools=tools)
                        raw=str(prompt)
                        mark='<|im_start|>system\n'; stop='<|im_end|>'
                        assert raw.startswith(mark)
                        end=raw.index(stop,len(mark)); full=raw[len(mark):end]
                        assert full.count(system)==1 and '<|im_start|>' not in full
                        try:
                            proof=prove_note(tokenizer=tok,prompt=prompt,context_id='synthetic',
                                             rendered_system_message=full,note_text=text)
                            answer={'status':'proved','spans':proof.spans}
                        except Exception as exc:
                            answer={'status':'unresolved','error':type(exc).__name__+': '+str(exc)}
                        receipt['causal_proofs'].append({'note_sha256':sha256(text.encode()).hexdigest(),
                            'note_first':first,'tools_enabled':tools,**answer})
        result['variants'].append(receipt)
        execute.dump(out/'summary.json',result)
    result['complete']=True;result['wall_seconds']=time.time()-started
    execute.dump(out/'summary.json',result)
    print('Native CPU smoke complete. Synthetic trajectories only; unresolved causal boundaries remain explicit.')


if __name__=='__main__':main()
