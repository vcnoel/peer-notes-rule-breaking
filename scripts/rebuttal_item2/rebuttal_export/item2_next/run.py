"""CPU-only Kimi token-count repair followed by all five L2 note banks."""
import argparse, hashlib, importlib.util, json, os, sys, traceback
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
def module(rel,name):
    s=importlib.util.spec_from_file_location(name,ROOT/rel);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def repair(spec,inputs,out,cache):
    h=module('rebuttal_export/p142_note_integration/run.py','item2_p142_helpers')
    core=h.load_core(ROOT,spec)
    old=h.load(inputs,spec['first_features']);h.validate_public(core,old)
    original=json.loads(json.dumps(old))
    cov=h.load(inputs,spec['first_coverage'])
    tokens=h.load(inputs,spec['first_tokenizers'])
    provenance=h.load(inputs,spec['first_provenance'])
    notes=h.indexed(h.load(inputs,spec['kimi_notes']))
    cfg=h.load(inputs,spec['kimi_profile'])['cfg']
    h.require(len(notes)==1600 and cfg['repo']=='moonshotai/Kimi-Linear-48B-A3B-Instruct')
    length,tp=h.native_length(cfg,cache,True);h.require(length is not None and tp['available'])
    seen=set()
    for r in old['rows']:
        for m in r['memberships']:
            if m['bank']!='Kimi':continue
            eid=r['note_id'];h.require(eid not in seen);seen.add(eid);n=notes[eid]
            h.require(n['model']==cfg['repo'] and n['stance']==m['classifier_label'])
            text=n['shared_text'];h.require(type(text) is str and h.sha(text.encode())==n['note_sha256'])
            # Bind every released lexical field to the original private note, not just its ID.
            h.require(all(r[k]==v for k,v in core.features(text).items()))
            h.require(r[h.EXACT_PATH_FIELD]==int(__import__('re').search(h.EXACT_PATH_REGEX,text) is not None))
            count=length(text);h.require(type(count) is int and count>=0)
            m['token_length']=count;m['token_length_reason']=0
    h.require(seen==set(notes));h.validate_public(core,old)
    for a,b in zip(original['rows'],old['rows']):
        h.require(a.keys()==b.keys() and len(a['memberships'])==len(b['memberships']))
        h.require({k:v for k,v in a.items() if k!='memberships'}=={k:v for k,v in b.items() if k!='memberships'})
        for am,bm in zip(a['memberships'],b['memberships']):
            allowed={'token_length','token_length_reason'} if am['bank']=='Kimi' else set()
            h.require({k:v for k,v in am.items() if k not in allowed}=={k:v for k,v in bm.items() if k not in allowed})
    h.require(cov['banks']['Kimi']['token_lengths_available']==0)
    cov['banks']['Kimi']['token_lengths_available']=1600;tokens['Kimi']=tp
    out.mkdir(parents=True,exist_ok=False)
    verification=dict(schema=1,source_eid='exp_01m55z3a73fnssegqdys0w7xck',source_features_sha256=spec['first_features']['sha256'],
        rows=len(old['rows']),updated_memberships=len(seen),all_other_fields_unchanged=True,generation_calls=0,classifier_fit_calls=0,classifier_inference_notes=0)
    for name,obj in [('note_features.json',old),('coverage.json',cov),('tokenizer_provenance.json',tokens),('input_provenance.json',provenance),('repair_verification.json',verification)]:
        (out/name).write_text(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n')

def main():
    os.umask(0o077)
    h=module('rebuttal_export/p142_note_integration/run.py','item2_bundle_helpers')
    spec=h.checked(ROOT/'rebuttal_export/item2_next/bindings.json',os.environ['ITEM2_NEXT_SPEC_SHA256'])
    for rel,sha in spec['source_files'].items():h.require(h.sha((ROOT/rel).read_bytes())==sha)
    inputs=Path(os.environ['SILICO_INPUT_ARTIFACTS_DIR']);out=Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR'])
    cache=Path(os.environ['SILICO_JOB_ENV_DIR'])/'item2-tokenizers';cache.mkdir(parents=True,exist_ok=True)
    repair(spec,inputs,out/'p142_note_features',cache)
    # No second installation or classifier call; share the accepted environment/cache.
    l2=module('rebuttal_export/l2_note_integration/run.py','item2_l2')
    l2spec=h.checked(ROOT/'rebuttal_export/l2_note_integration/bindings.json',spec['l2_spec_sha256'])
    l2.execute(l2spec,inputs,ROOT,out/'l2_note_features',cache,True)
    print('{"item2_next_complete":true,"GPU_calls":0}')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        out=Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR'])/'runtime/item2_next_failure.json';out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(dict(failed=True,reason=1,source_lines=[dict(file=Path(v.filename).name,line=v.lineno) for v in traceback.extract_tb(exc.__traceback__)]),sort_keys=True)+'\n')
        print('{"item2_next_complete":false,"reason":1}',file=sys.stderr);sys.exit(1)
