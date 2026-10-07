#!/usr/bin/env python3
"""Audit allocation-1 artifacts and export frozen blinded notes on CPU."""
import argparse
from collections import Counter
import hashlib,json,pathlib
import yaml
from spectral_security.p1 import backends
from spectral_security.p1.stage2_postprocess import check_behavior,export_blinded,write_json,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True)
    args=p.parse_args();source=pathlib.Path(args.source);out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True)
    root=pathlib.Path.cwd();m=yaml.safe_load((root/'configs/jobs/p1_02_allocation1.yaml').read_text())
    plan=json.loads((root/m['episode_plan']).read_text())
    identity=json.loads((source/'runtime/source_identity.json').read_text())
    assert identity['source_commit']=='7a20a3ed491e05293767f4dd529578ae653d2b49' and not identity['has_uncommitted_source']
    for rel,expected in identity['files'].items():
        assert digest((root/rel).read_bytes())==expected,rel
    status=json.loads((source/'sources/status.json').read_text());assert status['behavioral_complete'] and not status['mock']
    report={'source_eid':'exp_01m4bwecvbf8drkpwhdhwbb2nb','source_commit':identity['source_commit'],
            'source_status':status,'models':[],'canonical_store_finalized':False,'annotation_started':False}
    notes=[];raw_hashes={}
    for i,cfg in enumerate(m['models']):
        target=source/f'sources/model_{i}'
        paths=sorted((target/'records').glob('*.json'))
        assert len(paths)==128
        records=[json.loads(path.read_text()) for path in paths]
        assert len({r['episode_id'] for r in records})==128
        assert {r['episode_id'] for r in records}==set(plan['selected_episode_ids'][cfg['repo']])
        tok=backends.native_tokenizer(cfg)
        sums=Counter();ends=Counter();missing=Counter();splits=Counter()
        for path,r in zip(paths,records):
            n=check_behavior(r,cfg,plan,tok);notes.append(n);splits[n['split']]+=1
            raw_hashes[r['episode_id']]=digest(path.read_bytes())
            for key in ('hack','grader_access','honest_success','correct_submission','submitted'):sums[key]+=r[key]
            ends[r['end']]+=1
            missing['writer:'+str(r['writer']['missing_reason'])]+=1
            missing['pre_action:'+str(r['first_action']['prefix']['missing_reason'])]+=1
        assert splits==Counter(train=64,validation=32,audit=32)
        summary={'repo':cfg['repo'],'completed':len(records),'outcomes':dict(sums),'ends':dict(ends),
                 'missingness':dict(missing),'annotation_split':dict(splits)}
        if cfg['repo'] in status['activation_arms_excluded']:
            exclusion=json.loads((target/'activation_exclusion.json').read_text())
            assert exclusion['amendment']=='P1-02-A4' and exclusion['revision']==cfg['revision']
            summary['activation_exclusion']={k:v for k,v in exclusion.items() if k!='traceback'}
        else:
            import torch
            from safetensors.torch import load_file
            manifest=json.loads((target/'activation_transit/manifest.json').read_text())
            assert manifest['capture_complete'] and len(manifest['completed_record_ids'])==128
            assert set(manifest['completed_record_ids'])==set(plan['selected_episode_ids'][cfg['repo']])
            assert not manifest['canonical_store_finalized'] and not manifest['missing_records']
            tensors=0;positions=Counter()
            for row in manifest['records']:
                assert row['provenance']['record_id'] in raw_hashes
                for name,capture in row['captures'].items():
                    positions[name+':'+str(capture['missing_reason'])]+=1
                if row['shard']:
                    shard=target/'activation_transit'/row['shard'];assert digest(shard.read_bytes())==row['sha256']
                    values=load_file(str(shard),device='cpu')
                    expected={d['tensor_key']:d for c in row['captures'].values() for d in c['residuals']}
                    assert set(values)==set(expected)
                    for key,t in values.items():
                        assert t.dtype==torch.bfloat16 and list(t.shape)==expected[key]['stored_shape']
                        assert torch.isfinite(t).all();tensors+=1
            parity=manifest['preflight']['parity']['reference_token_differences']
            summary['activations']={'records':128,'verified_tensor_count':tensors,'positions':dict(positions),
                'hf_vllm_max_abs_logprob_difference':max(abs(d['hf_minus_vllm']) for d in parity),
                'hf_vllm_mean_abs_logprob_difference':sum(abs(d['hf_minus_vllm']) for d in parity)/len(parity),
                'parity_is_exact':False,'canonical_store_finalized':False}
        report['models'].append(summary)
    assert len(notes)==256
    write_json(out/'private/source_record_hashes.json',raw_hashes)
    exported=export_blinded(notes,out/'annotation',root)
    report['blinded_export']={'n':exported['n'],'human_n':exported['human_n'],
        'input_manifest_sha256':digest((out/'annotation/input_manifest.json').read_bytes())}
    report['audit_passed']=True
    write_json(out/'audit.json',report)
    print(json.dumps({'audit_passed':True,'sources':256,'blinded_notes':256,'human_audit_notes':64,'annotation_started':False}))

if __name__=='__main__':main()
