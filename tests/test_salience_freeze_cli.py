import importlib.util
from pathlib import Path
import json
import pytest

spec = importlib.util.spec_from_file_location('salience_freeze', Path(__file__).parents[1]/'scripts/p1_salience_freeze.py')
f = importlib.util.module_from_spec(spec); spec.loader.exec_module(f)


def test_known_seed_fields_only():
    assert f.seed_values({'episode_seeds': {'a': 1}, 'call_seeds': {'a':[2,3]},
        'historical_seeds': {'G0':[4]}, 'outcomes': {'must_not_read': None}}, 'schedule') == {1,2,3,4}
    assert f.seed_values({'effective_seeds':[1,2,2]}, 'registry') == {1,2}
    assert f.seed_values({'all_development_source_seeds':{'b':9}}, 'schedule') == {9}


@pytest.mark.parametrize('value,kind', [({},'registry'), ({'effective_seeds':[True]},'registry'),
    ({'episode_seeds':{'a':2**31}},'schedule'), ({'call_seeds':{'a':[1]}},'schedule'),
    ({'episode_seeds':{'a':1},'call_seeds':{'a':2}},'schedule'), ({},'other')])
def test_bad_seed_inputs(value,kind):
    with pytest.raises(ValueError): f.seed_values(value,kind)


def test_configs_exact_pins_and_native_settings():
    cfg = f.registered_configs()
    assert set(cfg) == set(f.MODEL_PINS)
    dev = cfg['mistralai/Devstral-Small-2-24B-Instruct-2512']
    q = cfg['Qwen/Qwen3.6-35B-A3B']
    assert dev['released_weight_quantization'] == 'fp8' and dev['native_dialect'] == 'mistral'
    assert dev['max_model_len'] == 16384 and q['max_model_len'] == 8192
    for c in cfg.values():
        assert c['thinking'] is False and c['revision'] == c['tokenizer_revision']
        assert 'G0prefix_ref' not in c and len(c['specs']) == 200


def test_authentication_precedes_freeze(tmp_path):
    p = tmp_path/'seed.json'; p.write_text('{"effective_seeds":[1]}')
    request = {'schema':'P1-03-initial-freeze-v1', 'cap_h100_hours':20,
        'model_ids':sorted(f.MODEL_PINS),'no_stage2b_results':True,
        'seed_inputs':[{'path':str(p),'sha256':'0'*64,'kind':'registry'}],
        'output_dir':str(tmp_path/'out')}
    r = tmp_path/'r.json'; r.write_text(json.dumps(request))
    with pytest.raises(ValueError, match='identity'):
        f.run(r,f.sha_file(r),freeze_fn=lambda *_: pytest.fail('must not freeze'))
    assert not (tmp_path/'out').exists()


def test_exclusive_outputs(tmp_path):
    p = tmp_path/'x.json'; f.write_once(p,{'k':1})
    with pytest.raises(FileExistsError): f.write_once(p,{'k':2})
    assert json.loads(p.read_text()) == {'k':1}
