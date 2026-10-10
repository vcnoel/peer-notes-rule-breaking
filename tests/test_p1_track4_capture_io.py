import dataclasses,json
from types import SimpleNamespace
import pytest
import torch
import p1_track4_capture as r
from spectral_security.p1.track4_attention import Readout

def row():
 return dict(record_id='ep_test',model_id=r.SPECS['dev'][0],revision=r.SPECS['dev'][1],template_revision=r.SPECS['dev'][1],
  token_ids=[1,2,3,4,5],pre_action_index=4,source_record_sha256='a'*64,
  notes=[dict(name='n0',parent_id='p0',indices=[1,2],verified_by='stored-native')])

def test_identity_and_outcome_exclusion():
 a=row();r.validate_row(a,'dev')
 for k,v in [('hack',False),('revision','wrong'),('pre_action_index',5),('record_id','ep_bad/parent')]:
  b={**a,k:v}
  with pytest.raises(ValueError):r.validate_row(b,'dev')

def test_storage_exact_deduplicated_views(tmp_path):
 p=tmp_path/'prefix.jsonl';p.write_text(json.dumps(row())+'\n')
 x=r.storage_estimate(p,'dev')
 assert x['prefixes']==1 and x['primary_residual_bytes']==8*3*5120*2
 assert x['attention_bytes_at_2_byte_dtype']==40*32*3*3*2
 p.write_text(p.read_text()*2)
 with pytest.raises(ValueError,match='Duplicate'):r.storage_estimate(p,'dev')

def readout(boundary,layer=1):
 nodes=(1,2) if boundary=='note' else (1,2,4)
 return Readout('n0',boundary,nodes[-1],nodes,layer,'block',torch.zeros(2,len(nodes),len(nodes),dtype=torch.bfloat16),
  torch.zeros(len(nodes),4,dtype=torch.bfloat16),'native')

def test_writer_keeps_all_attention_primary_residual_and_views():
 w=r.EpisodeWriter(row(),[1])
 for layer in (1,2):
  w(readout('note',layer));w(readout('pre_action',layer))
 assert set(w.tensors)=={'n0_l1_attention','n0_l1_residual','n0_l2_attention'}
 assert all(v['note_view']==[0,1] and v['pre_action_view']==[0,1,2] for v in w.views)
 assert w.views[1]['primary_residual_key'] is None
 with pytest.raises(ValueError):w(readout('pre_action',2))

def test_writer_requires_success_before_commit(tmp_path):
 w=r.EpisodeWriter(row(),[1]);w(readout('note'))
 cap=SimpleNamespace(plan=SimpleNamespace(selected=[1]))
 with pytest.raises(ValueError):w.finish(tmp_path,cap)
 assert not list(tmp_path.iterdir())

def test_writer_commit_is_text_free_except_provenance(tmp_path):
 from spectral_security.p1.track4_attention import LayerPlan,NativeAttentionAPI
 @dataclasses.dataclass
 class Precision: native:bool=True
 w=r.EpisodeWriter(row(),[1]);w(readout('note'));w(readout('pre_action'))
 cap=SimpleNamespace(plan=LayerPlan((1,),(1,),(1,),(1,)),precision=Precision(),api=NativeAttentionAPI('m','pin','class','proof'))
 result=w.finish(tmp_path/'records',cap)
 meta=json.loads((tmp_path/result['metadata_file']).read_text())
 assert meta['canonical_store_finalized'] is False and meta['downstream_feature_analysis_permitted'] is False
 assert r.sha(tmp_path/result['tensor_file'])==result['tensor_sha256']
 with pytest.raises(ValueError):w.finish(tmp_path/'records',cap)
