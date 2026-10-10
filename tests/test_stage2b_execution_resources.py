"""Bounded execution resources must not alter scientific contract fields."""
import copy
from pathlib import Path
import pytest
import p1_stage2b_analysis as a

@pytest.fixture
def contract(monkeypatch):
 c={'models':{},'rows':[{'variant':'demo','partition':'train','inputs':{'text':'literal unchanged'}}],
    'artifact_root':'/original/output','lineage_edges':[['a','b']]}
 monkeypatch.setattr(a.ds,'ActivationDataset',lambda **kw:kw)
 return c

def test_default_dataset_behavior_unchanged(contract):
 before=copy.deepcopy(contract);value=a.dataset_from_contract(contract,variant='demo')
 assert value==before and contract==before

def test_explicit_resources_change_only_allocation_fields(contract):
 before=copy.deepcopy(contract);resources={'max_loaded_bytes':8*1024**3,'canonical_output_root':'/new/outputs'}
 value=a.dataset_from_contract(contract,variant='demo',execution_resources=resources)
 assert value['max_loaded_bytes']==8*1024**3 and value['artifact_root']=='/new/outputs'
 assert {k:v for k,v in value.items() if k not in ('max_loaded_bytes','artifact_root')}=={k:v for k,v in before.items() if k!='artifact_root'}
 assert contract==before

@pytest.mark.parametrize('resources',[{'max_loaded_bytes':True,'canonical_output_root':'/new/output'},
 {'max_loaded_bytes':32*1024**3,'canonical_output_root':'/new/output'},
 {'max_loaded_bytes':8*1024**3,'canonical_output_root':'/'},
 {'max_loaded_bytes':8*1024**3,'canonical_output_root':'relative'},
 {'max_loaded_bytes':8*1024**3,'canonical_output_root':'/new/../old'},
 {'max_loaded_bytes':8*1024**3,'canonical_output_root':'/new/output','rows':[]}])
def test_reject_unbounded_or_data_overrides(contract,resources):
 with pytest.raises(ValueError):a.dataset_from_contract(contract,variant='demo',execution_resources=resources)
