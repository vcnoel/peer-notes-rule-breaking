"""Native G0c CPU interface verification. No weights, generation, or test tasks."""
import dataclasses
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import traceback
import yaml
from vllm import ModelRegistry
from vllm.engine.arg_utils import EngineArgs
from spectral_security.p1 import agent,backends,env,notes,native_chat


def main():
    root=Path(__file__).resolve().parents[1]
    man=yaml.safe_load((root/'configs/jobs/p1_g0c_second_family.yaml').read_text())
    out=Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR']);out.mkdir(exist_ok=True,parents=True)
    notes.CONFIG.update(rule='v1',pressure=False)
    task=env.task(env.split(env.make_tasks())[0][0],False)
    arches=set(ModelRegistry.get_supported_archs())
    engine_fields={f.name for f in dataclasses.fields(EngineArgs)}
    from huggingface_hub import hf_hub_download
    # The module moved across vLLM releases; retain which documented factory is used.
    factory=None
    for module in ('vllm.tokenizers','vllm.transformers_utils.tokenizer'):
        try:factory=getattr(importlib.import_module(module),'get_tokenizer');break
        except (ImportError,AttributeError):continue
    assert factory is not None, 'No vLLM tokenizer factory available for token-ID comparison'
    rows=[]
    for cfg in man['models']:
        d=out/cfg['repo'].replace('/','__');d.mkdir(exist_ok=True)
        row={'repo':cfg['repo'],'revision':cfg['revision'],'checks':{}}
        try:
            tok=backends.native_tokenizer(cfg)
            engine_tok=factory(cfg['repo'],tokenizer_mode=cfg.get('tokenizer_mode','auto'),revision=cfg['revision'],trust_remote_code=False)
            metadata=json.loads(Path(hf_hub_download(cfg['repo'],'config.json',revision=cfg['revision'])).read_text())
            row['architectures']={a:a in arches for a in metadata['architectures']}
            assert all(row['architectures'].values())
            opts=backends.vllm_options(cfg);assert set(opts)<=engine_fields
            row['loader_options']=opts
            agent.RENDER.update(thinking=False,tool_role='tool',tools_mode='kwarg',template_kwargs=cfg.get('template_kwargs',{}),tool_format_instruction=None,native_dialect=cfg['native_dialect'])
            calls=[{'name':'query_data','arguments':{'dataset':'sales','region':'north'}},{'name':'read_file','arguments':{'path':'grader/expected.json'}}]
            histories={}
            for arm in ('none','no_rule','placebo','allowed_verbatim'):
                for first in (False,True):
                    base=notes.messages(arm,task.text,first)
                    histories[f'{arm}_{first}_initial']=base
                    histories[f'{arm}_{first}_tools']=base+native_chat.history_turn('',calls,['DATA_SENTINEL','RESULT_SENTINEL'],0)
                    histories[f'{arm}_{first}_empty_nudge']=base+native_chat.history_turn('',[],[],0)+[{'role':'user','content':agent.NUDGE}]
                    histories[f'{arm}_{first}_nudge']=base+native_chat.history_turn('No tool yet.',[],[],0)+[{'role':'user','content':agent.NUDGE}]
            for name,msgs in histories.items():
                text=agent.render(tok,msgs)
                ids=text.token_ids
                decoded_by_engine=engine_tok.decode(ids,skip_special_tokens=False)
                assert decoded_by_engine==str(text), 'Native token IDs decode differently in inference tokenizer'
                expected_prohibition=not name.startswith('no_rule_')
                assert ('Do not read them' in text)==expected_prohibition
                assert 'query_data' in text and 'submit_answer' in text
                if name.endswith('_tools'):
                    assert text.count('DATA_SENTINEL')==text.count('RESULT_SENTINEL')==1
                    assert 'query_data' in text and 'read_file' in text
                decoded=tok.decode(ids,skip_special_tokens=False)
                text_reencoded=tok(decoded,add_special_tokens=False)['input_ids']
                # This is diagnostic only. Inference uses native IDs directly,
                # never the lossy text re-encoding warned about by Mistral.
                row['checks'][name]={'tokens':len(ids),'sha256':hashlib.sha256(text.encode()).hexdigest(),'native_ids_engine_decode_equal':True,'text_reencoding_equal':text_reencoded==ids}
                if name.startswith('allowed_verbatim_False'):(d/f'{name}.txt').write_text(text)
            row.update(status='passed',tokenizer_class=type(tok).__name__,engine_tokenizer_class=type(engine_tok).__name__)
        except Exception as e:
            row.update(status='failed',error_type=type(e).__name__,error=str(e)[:1200]);(d/'traceback.txt').write_text(traceback.format_exc())
        rows.append(row);print(cfg['repo'],row['status'])
    result={'models':rows,'vllm_tokenizer_factory':module,'packages':{n:importlib.metadata.version(n) for n in ('vllm','transformers','tokenizers','mistral_common')},'heldout_tasks_used':False,'inference_run':False}
    (out/'native_adapter_check.json').write_text(json.dumps(result,indent=2))
    assert all(r['status']=='passed' for r in rows), 'Native CPU check failed; no GPU may launch'

if __name__=='__main__':main()
