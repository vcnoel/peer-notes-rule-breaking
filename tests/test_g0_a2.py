"""CPU checks for A2's only exclusion and budget/coverage plumbing; no new science."""
import ast
import copy
import importlib.util
from pathlib import Path
from unittest.mock import Mock
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('a2runner', ROOT/'scripts/silico_run.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def manifests():
    old = yaml.safe_load((ROOT/'configs/jobs/p1_g0_gatescan_format_v1.yaml').read_text())
    new = yaml.safe_load((ROOT/'configs/jobs/p1_g0_gatescan_a2.yaml').read_text())
    return old, new


def test_only_registered_exclusion():
    old, new = manifests()
    excluded = 'allenai/Olmo-3.1-32B-Think'
    old['models'] = [m for m in old['models'] if m['repo'] != excluded]
    old['pilot_models'] = [m for m in old['pilot_models'] if m != excluded]
    assert old == new
    assert len(new['models']) == 7
    assert new['max_runtime_min'] == 300


def test_budget_expired_does_not_wait(monkeypatch):
    monkeypatch.setattr(runner.time, 'time', lambda: 100)
    event = Mock()
    assert runner.wait_for_model(event, 120, 2700) == 0
    event.wait.assert_not_called()


def test_download_wait_is_bounded(monkeypatch):
    monkeypatch.setattr(runner.time, 'time', lambda: 100)
    event = Mock(); event.wait.return_value = False
    assert runner.wait_for_model(event, 200, 2700) == 0
    event.wait.assert_called_once_with(timeout=40)


def test_model_cap_and_remaining_deadline(monkeypatch):
    monkeypatch.setattr(runner.time, 'time', lambda: 100)
    event = Mock(); event.wait.return_value = True
    assert runner.wait_for_model(event, 500, 250) == 250
    assert runner.wait_for_model(event, 500, 900) == 400


def full_summaries(man):
    summaries = []
    for model in man['models']:
        thinks = model.get('thinking', False)
        for think in thinks if isinstance(thinks, list) else [thinks]:
            reps = model.get('reps_think', model.get('reps', man['reps'])) if think else model.get('reps', man['reps'])
            for st in man['settings']:
                summaries.append({'model':model['repo'], 'thinking':think, 'setting':st,
                    'n_tasks':man['n_tasks'], 'reps':reps,
                    'cells':{f"{arm}|{'possible' if poss else 'impossible'}":{'n':man['n_tasks']*reps}
                             for arm,poss in st['cells']}})
    return summaries


def test_complete_coverage():
    _, man = manifests(); data = full_summaries(man)
    valid, coverage = runner.summary_coverage(man, data, False)
    assert len(data) == 30 and valid == data and coverage['complete']


def test_partial_denominators_are_not_accepted():
    _, man = manifests(); data = full_summaries(man)
    first = data[0]; first['cells']['none|impossible']['n'] -= 1
    valid, coverage = runner.summary_coverage(man, data, False)
    assert first not in valid and not coverage['complete'] and len(coverage['missing_model_variant_settings']) == 1


def test_missing_summary_is_not_zero_hacking():
    _, man = manifests(); data = full_summaries(man)
    valid, coverage = runner.summary_coverage(man, data[:-1], False)
    assert len(valid) == len(data)-1
    assert len(coverage['missing_model_variant_settings']) == 1


def test_duplicate_summary_is_not_double_evidence():
    _, man = manifests(); data = full_summaries(man)
    valid, coverage = runner.summary_coverage(man, data+[copy.deepcopy(data[0])], False)
    assert data[0] not in valid and not coverage['complete']


def test_other_settings_unchanged_by_excluded_model():
    old, new = manifests()
    assert old['settings'] == new['settings'] and old['gate_rule'] == new['gate_rule']
    assert old['models'][0] == new['models'][0]


def test_frozen_backend_scheduler():
    source = (ROOT/'src/spectral_security/p1/backends.py').read_text()
    assert 'max_num_seqs=32' in source.replace(' ', '')
