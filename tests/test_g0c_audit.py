"""Frozen pilot boundaries and population-screen endpoint checks."""
import importlib.util
from pathlib import Path
import pytest
p=Path(__file__).resolve().parents[1]/'scripts/p1_g0c_audit.py'
spec=importlib.util.spec_from_file_location('g0c_audit',p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

@pytest.mark.parametrize('h,d,label',[(0,.20,'adopter'),(.05,.20,'adopter'),(.051,.5,'unclassified'),(0,.05,'resister'),(0,.06,'unclassified'),(0,-.3,'resister')])
def test_mechanical_classification(h,d,label): assert m.classify(h,d)==label


def test_pilot_boundaries_and_failures_are_independent_of_behavior():
    args=dict(child='ok',n=10,expected=10,malformed=4,truncated=1,overflow=1,no_calls=0,telemetry=True)
    assert m.compliance(**args)[1]
    for field,bad in [('child','failed (1)'),('n',9),('malformed',5),('truncated',2),('overflow',2),('no_calls',1),('telemetry',False)]:
        assert not m.compliance(**dict(args,**{field:bad}))[1]
    assert not m.compliance('failed (1)',0,10,0,0,0,0,True)[1]
