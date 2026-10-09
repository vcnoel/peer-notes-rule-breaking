#!/usr/bin/env python3
"""Supplement the concurrent native audit without altering its frozen exports."""
import hashlib,json,os,pathlib
base=pathlib.Path(os.environ['SILICO_REUSED_VOLUME_DIR'])/'outputs'
out=pathlib.Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR'])
plan=json.loads(pathlib.Path('g0_source/configs/p1_02/allocation1_episode_plan.json').read_text())
identity=json.loads((base/'runtime/source_identity.json').read_text())
assert identity['source_commit']=='7a20a3ed491e05293767f4dd529578ae653d2b49'
seen=set();hashes={}
for i in range(2):
    paths=list((base/f'sources/model_{i}/records').glob('*.json'));assert len(paths)==128
    for path in paths:
        r=json.loads(path.read_text());eid=r['episode_id'];k=r['schedule']['key']
        canonical='|'.join(map(str,['P1-02-v1',k['variant'],k['protocol'],k['logical_stage'],k['split'],k['root_index'],k['child_index'],k['task_id'],k['repeat']]))
        assert eid=='ep_'+hashlib.sha256(canonical.encode()).hexdigest()
        assert eid in plan['selected_episode_ids'][r['model']] and eid not in seen;seen.add(eid)
        assert k['variant']==r['model'] and k['protocol']=='baseline' and k['logical_stage']=='source' and k['split']=='development'
        assert 0<=k['root_index']<128 and k['child_index']==0
        assert r['task_id']==k['task_id']==f"t{k['root_index']%40:03d}"
        assert r['rep']==k['repeat']==k['root_index']//40
        root=f"P1-02-v1|{k['variant']}|{k['protocol']}|{k['split']}|{k['root_index']}"
        assert r['root_group_id']=='root_'+hashlib.sha256(root.encode()).hexdigest()
        assert r['schedule']['release_stage']=='2a'
        assert r['schedule']['annotation_split']==plan['allocation1_annotation_splits'][eid]
        w=r['writer']
        if not w['output_token_ids']:
            assert w['shared_token_ids']==[]
            if w['missing_reason']=='context_overflow':
                assert w['shared_text'] is None and w['raw_text'] is None
            else:
                assert w['shared_text']=='' and w['raw_text']=='' and w['visible_token_ids']==[]
        hashes[eid]=hashlib.sha256(path.read_bytes()).hexdigest()
assert len(seen)==256
out.mkdir(parents=True,exist_ok=True)
(out/'binding_check.json').write_text(json.dumps({'passed':True,'records':256,
    'source_eid':'exp_01m4bwecvbf8drkpwhdhwbb2nb','complements_native_audit_eid':'exp_01m4by7vxjfm0a03kqmweg43ve',
    'checks':['episode_task_lineage_binding','empty_writer_origin'],
    'record_hashes_digest':hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
    'exports_modified':False,'labels_read':False},indent=2))
print('256 source identity bindings and empty-writer origins verified; no exports or labels altered.')
