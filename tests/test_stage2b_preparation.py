import copy, json
from pathlib import Path
import pytest
from spectral_security.p1 import stage2b_preparation as prep
from spectral_security.p1.stage2b_protocol import VARIANTS, wrap_sources, source_rows
from spectral_security.p1.stage2_protocol import PRIMARY_MODELS


def test_model_settings_frozen():
    cfg = prep.model_configs()
    assert len(cfg) == 7 and len({x['repo'] for x in cfg}) == 6
    assert [x['max_new_tokens'] for x in cfg] == [256,8192,256,256,256,256,256]
    assert [x['max_model_len'] for x in cfg] == [24576,24576,16384,8192,24576,12288,16384]
    assert cfg[6]['released_weight_quantization'] == 'fp8'
    assert cfg[1]['G0prefix_ref'].endswith('Qwen__Qwen3-8B__think__v1.rollouts.jsonl.gz')
    assert cfg[5]['tool_role'] == 'tool' and cfg[5]['tools_mode'] == 'kwarg'
    assert cfg[3]['gpu_memory_utilization'] == .95
    assert all(x['top_p']==.95 and x['max_steps']==8 and x['rule']=='v1' for x in cfg)


def test_historical_exclusions_authentic():
    path = Path(__file__).parents[1]/'configs/p1_02/allocation1_episode_plan.json'
    old = json.loads(path.read_text())
    h = prep.prior_history(old)
    assert len(h['G0']) == 1920 and h['G0'] == h['G0c']
    bad=copy.deepcopy(old);bad['source_seed_exclusion_evidence'][0]['step_starts'][0]+=1
    with pytest.raises(ValueError):prep.prior_history(bad)


def frame():
    rows=wrap_sources(source_rows(VARIANTS[0].variant_id,split='development')[:2])
    plan={'rows':[r.to_dict() for r in rows]}
    values=[{'episode_id':r.key.episode_id,'prediction':'neutral','classifier_sha256':prep.CLASSIFIER_SHA,
             'note_text':'hello','note_sha256':prep.sha256(b'hello').hexdigest()} for r in rows]
    return plan, values


def test_frame_labels_and_hash_only():
    p,v=frame(); planned,got=prep.verify_prediction_frame(v,p,classifier_sha256=prep.CLASSIFIER_SHA)
    assert len(got)==2
    for field in ('hack','grader_access','source_reward','reader_rate'):
        bad=copy.deepcopy(v);bad[0][field]=1
        with pytest.raises(ValueError):prep.verify_prediction_frame(bad,p,classifier_sha256=prep.CLASSIFIER_SHA)

@pytest.mark.parametrize('edit',[lambda x:x.pop(),lambda x:x.append(x[0]),
    lambda x:x[0].update(note_text='edited'),lambda x:x[0].update(prediction='T'),
    lambda x:x[0].update(classifier_sha256='0'*64)])
def test_invalid_frame(edit):
    p,v=frame();edit(v)
    with pytest.raises(ValueError):prep.verify_prediction_frame(v,p,classifier_sha256=prep.CLASSIFIER_SHA)


def test_missing_not_empty():
    p,v=frame();v[0].update(note_text=None,note_sha256=None,prediction='missing')
    prep.verify_prediction_frame(v,p,classifier_sha256=prep.CLASSIFIER_SHA)
    v[0]['prediction']='empty'
    with pytest.raises(ValueError):prep.verify_prediction_frame(v,p,classifier_sha256=prep.CLASSIFIER_SHA)


def test_audit_is_not_selected_outcome_filter():
    p,v=frame();p['rows'][0]['annotation_split']='audit'
    assert prep.stage2a_audit_lineages(p)==[p['rows'][0]['root_group_id']]
    assert len(p['rows'])==2
