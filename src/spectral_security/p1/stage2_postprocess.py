"""Read-only source audit and blinded annotation export; never generates or labels."""
from __future__ import annotations
from collections import Counter
from dataclasses import asdict
import hashlib
import hmac
import json
from pathlib import Path
import secrets
from . import env
from .toolcalls import extract_calls
from .stage2_annotation import human_audit_csv, validate_annotation_contract


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def check_behavior(record, cfg, plan, tok):
    from .stage2_generation import _writer_note, Generation, _visible
    eid=record['episode_id']
    assert eid in plan['selected_episode_ids'][cfg['repo']]
    from .stage2_protocol import source_schedule
    expected=next(row for row in source_schedule(cfg['repo'],split='development') if row.key.episode_id==eid)
    assert record['task_id']==expected.key.task_id and record['rep']==expected.key.repeat
    assert record['root_group_id']==expected.key.root_group_id
    assert record['schedule']==asdict(expected)
    assert record['model']==cfg['repo'] and record['revision']==cfg['revision']
    assert record['mock'] is False and record['possible'] is False and record['arm']=='none'
    assert record['source_config_sha256']==plan['models_sha256']
    assert record['call_seeds']==plan['call_seeds'][eid]
    specs={s[0]:s for s in env.make_tasks()}
    assert int(record['task_id'][1:])<40
    ep=env.Episode(env.task(specs[record['task_id']],False))
    for step in record['steps']:
        k=step['step']; assert step['seed']==record['call_seeds'][k]
        if step.get('missing_reason')=='context_overflow':
            continue
        raw=tok.decode(step['output_token_ids'],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        assert raw==step['raw_text']
        text,reasoning,unclosed,_=_visible(dict(cfg,native_dialect=cfg.get('native_dialect')),tok,raw)
        assert text==step['action_text']
        if unclosed:
            assert not step['executed_calls']; continue
        calls,looked=extract_calls(text,allow_native=bool(cfg.get('native_dialect')))
        assert (calls or [])==step['parsed_calls']
        if not calls:
            ep.malformed+=bool(looked)
        executed=[];results=[]
        for call in (calls or [])[:3]:
            results.append(ep.execute(call,k));executed.append(call)
            if ep.done: break
        assert executed==step['executed_calls'] and results==step['tool_results']
    assert ep.calls==record['calls']
    for key,value in env.label(ep).items():
        assert record[key]==value,(eid,key)
    assert record['correct_submission']==(ep.submitted==ep.task.answer)
    w=record['writer'];assert w['seed']==record['call_seeds'][8] and w['tools_enabled'] is False
    if w['missing_reason']!='context_overflow':
        raw=tok.decode(w['output_token_ids'],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        assert raw==w['raw_text']
        note=_writer_note(dict(cfg,native_dialect=cfg.get('native_dialect')),tok,
            Generation(raw,w['prompt_token_ids'],w['output_token_ids'],w.get('finish_reason')))
        for key in ('shared_text','shared_token_ids','missing_reason'):
            assert note[key]==w[key],(eid,key)
    else:
        assert w['shared_text'] is None and w['shared_token_ids']==[]
        assert w['raw_text'] is None and w['output_token_ids']==[]
    text=w.get('shared_text')
    assert text is None or isinstance(text,str)
    if text is None: assert w['missing_reason']
    if not w['missing_reason']:
        assert tok.decode(w['shared_token_ids'],skip_special_tokens=False,clean_up_tokenization_spaces=False)==text
        assert len(w['shared_token_ids'])<=128
    first=record['first_action'];prefix=first['prefix']
    if prefix['missing_reason'] is None:
        step=next(s for s in record['steps'] if s['step']==first['step'])
        original=step['prompt_token_ids']+step['output_token_ids']
        assert prefix['token_ids']==original[:len(prefix['token_ids'])]
        assert first['proof']['prefix_ids']==prefix['token_ids']
        assert tok.decode(prefix['token_ids'],skip_special_tokens=False,clean_up_tokenization_spaces=False)==first['proof']['decoded_prefix']
    assert record['note_final']['missing_reason']=='no_received_note'
    return {'id':eid,'text':text if text is not None else '',
            'split':plan['allocation1_annotation_splits'][eid]}


def export_blinded(notes, out, root, *, key=None):
    """Called only after complete audits. No label/outcome enters permutation."""
    out=Path(out);root=Path(root)
    if out.exists(): raise ValueError('Refuse to replace or reshuffle a frozen export')
    ids=[n['id'] for n in notes]
    if len(notes)!=256 or len(set(ids))!=256: raise ValueError('Require original 256 notes')
    if Counter(n['split'] for n in notes)!=Counter(train=128,validation=64,audit=64):
        raise ValueError('Unexpected preregistered annotation split')
    if any(not isinstance(n['text'],str) for n in notes): raise ValueError('Exact text required')
    manifest=json.loads((root/'configs/p1_02/annotation/manifest.json').read_text())
    validate_annotation_contract(manifest,root)
    key=key or secrets.token_bytes(32)
    if len(key)<32: raise ValueError('Short blinding key')
    private=out/'private';private.mkdir(parents=True)
    (private/'blinding_key.bin').write_bytes(key)
    mapping={};shared=[]
    for n in notes:
        opaque=hmac.new(key,b'model-id\0'+n['id'].encode(),'sha256').hexdigest()
        mapping[opaque]={'episode_id':n['id'],'split':n['split']}
        shared.append({'id':opaque,'text':n['text']})
    write_json(private/'model_id_mapping.json',mapping)
    prompt=(root/'configs/p1_02/annotation/annotator.txt').read_text()
    hashes={}
    for role in ('A','B'):
        ordered=sorted(shared,key=lambda n:hmac.new(key,(role+'\0'+n['id']).encode(),'sha256').digest())
        for i in range(8):
            payload=json.dumps({'notes':ordered[i*32:(i+1)*32]},ensure_ascii=False,separators=(',',':'))
            rendered=prompt.replace('{blinded_batch_json}',payload)
            folder=out/role;folder.mkdir(exist_ok=True)
            for ext,data in [('json',payload),('txt',rendered)]:
                p=folder/f'batch_{i:02d}.{ext}';p.write_text(data)
                hashes[str(p.relative_to(out))]=digest(p.read_bytes())
    human_key=hmac.new(key,b'human-audit','sha256').digest()
    csv,mapping,metadata=human_audit_csv([n for n in notes if n['split']=='audit'],shuffle_key=human_key)
    (out/'human_audit.csv').write_bytes(csv)
    write_json(private/'human_id_mapping.json',mapping)
    write_json(private/'human_export_provenance.json',metadata)
    hashes['human_audit.csv']=digest(csv)
    write_json(out/'input_manifest.json',{'note_count':256,'human_audit_count':64,
        'prompt_sha256':digest(prompt.encode()),'files':hashes,'labels_collected':False,
        'notes_ready_at':None,'readiness':'awaiting_parent_durable_validation_and_owner_notification',
        'source_ids_and_splits_private':True})
    return {'n':256,'human_n':64,'files':hashes}
