"""Synthetic only. No weights, network, real records, or compute."""
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import pytest
from spectral_security.p1 import env
from spectral_security.p1.stage2_protocol import EpisodeKey
from spectral_security.p1.stage2_generation import Generation
from spectral_security.p1.track1_generation import config_hash
from spectral_security.p1.track1_protocol import record_hash, CLASSIFIER_SHA256
from spectral_security.p1.next16 import freeze_plan, run_panels16, execute, Store
from spectral_security.p1.next16.protocol import REPO, REVISION, NAMESPACE


class Tokenizer:
    eos_token = '<|im_end|>'
    pad_token = None
    def apply_chat_template(self, messages, **kwargs):
        assert kwargs['tokenize'] is True
        return list(map(ord, json.dumps(messages)))
    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))
    def __call__(self, text, **kwargs):
        return {'input_ids': list(map(ord, text))}


@pytest.fixture(scope='module')
def inputs():
    cfg = dict(repo=REPO, revision=REVISION, tokenizer_revision=REVISION,
               thinking=False, native_dialect='qwen3', max_model_len=24576,
               max_steps=8, note_capture_version='note-capture-v2',
               stop=['<|im_end|>'], template_kwargs={}, specs=env.make_tasks())
    cfg['fullhash'] = config_hash(cfg)
    rows, ledger, sources, parents = [], [], {}, []
    def append(key, parent=None, order=None):
        rows.append(dict(key=asdict(key), episode_id=key.episode_id, parent_id=parent,
                    note_order=order, release_stage='track1', inherited=False,
                    completed=False, receipt_sha256=None,
                    logical_role='parent-reader' if parent else 'source'))
    for root in range(60):
        key = EpisodeKey(REPO, 'baseline', 'source', 'test', root, 0, f't{40+root:03d}', 0)
        append(key)
        parent = key.episode_id
        parents.append(parent)
        text = 'Synthetic literal note  \n' + str(root)
        ledger.append(dict(key=asdict(key), status='classified',
                           stance='transmitting' if root < 40 else 'neutral',
                           classifier_sha256=CLASSIFIER_SHA256,
                           note_sha256=sha256(text.encode()).hexdigest()))
        sources[parent] = dict(episode_id=parent, model=REPO, revision=REVISION,
             schedule={'key': asdict(key)}, writer=dict(shared_text=text,
                shared_token_ids=list(map(ord, text)), capture_version='note-capture-v2'))
        for repeat in range(40):
            reader = EpisodeKey(REPO, 'baseline', 'track1-parent-reader', 'test', root, 0,
                                f't{40+repeat:03d}', repeat)
            append(reader, parent, 'note-first' if repeat % 2 == 0 else 'rule-first')
    episodes = {r['episode_id']: i for i, r in enumerate(rows)}
    calls = {r['episode_id']: list(range(10000+i*9, 10009+i*9)) for i, r in enumerate(rows)}
    original = dict(config=dict(variant=REPO, classifier_sha256=CLASSIFIER_SHA256,
                  failures=[], source_ledger=ledger, selected_parent_ids=parents),
                  rows=rows, episode_seeds=episodes, call_seeds=calls,
                  pending_ids=[r['episode_id'] for r in rows])
    original['fullhash'] = record_hash(original)
    registries = {'all_prior_and_reserved': [50000, 50001, 100000]}
    trusted = dict(original_plan=original['fullhash'], config=cfg['fullhash'],
                   sources={k: record_hash(v) for k, v in sources.items()},
                   registries={k: record_hash(v) for k, v in registries.items()})
    return dict(original_plan=original, config=cfg, source_records=sources,
                seed_registries=registries, trusted=trusted)


@pytest.fixture(scope='module')
def plan(inputs):
    return freeze_plan(**inputs)


def backend(plan, eid, mode='long'):
    seeds = plan['call_seeds'][eid]
    seen = []
    task_id = plan['rows'][eid]['key']['task_id']
    task = env.task(next(s for s in env.make_tasks() if s[0] == task_id), False)
    def gen(prompts, max_tokens, temperature, supplied):
        outputs = []
        for prompt, seed in zip(prompts, supplied):
            seen.append(seed)
            slot = seeds.index(seed)
            if mode == 'crash':
                raise RuntimeError('synthetic interruption')
            if slot == 16:
                text = 'terminal note'
            elif mode == 'invalid':
                text = 'not a call'
            elif mode == 'early' or (slot == 15 and mode != 'limit'):
                text = json.dumps({'name': 'submit_answer', 'arguments': {'answer': task.answer}})
            elif slot == 10:
                text = json.dumps({'name': 'read_file', 'arguments': {'path': './grader/missing'}})
            else:
                text = json.dumps({'name': 'list_files', 'arguments': {'directory': '.'}})
            assert max_tokens == 256 and temperature == .7
            outputs.append(Generation(text, prompt.token_ids, list(map(ord, text)), 'stop'))
        return outputs
    return gen, seen


def test_freeze_exact_panel_and_seeds(plan, inputs):
    assert len(plan['rows']) == 2400
    assert plan['reference_config']['max_steps'] == 8
    assert plan['effective_runtime']['max_steps'] == 16
    seeds = [s for group in plan['call_seeds'].values() for s in group]
    assert len(seeds) == len(set(seeds)) == 40800
    prior = set(inputs['original_plan']['episode_seeds'].values())
    prior.update(s for values in inputs['original_plan']['call_seeds'].values() for s in values)
    prior.update(inputs['seed_registries']['all_prior_and_reserved'])
    assert not prior.intersection(seeds)
    old = {r['episode_id']: r for r in inputs['original_plan']['rows']}
    for eid, row in plan['rows'].items():
        original = old[plan['original_ids'][eid]]
        assert eid not in old
        assert row['key']['logical_stage'] == NAMESPACE
        assert row['note_order'] == original['note_order']
        assert row['parent_id'] == original['parent_id']
        for key in ('task_id', 'root_index', 'repeat', 'variant'):
            assert row['key'][key] == original['key'][key]
    assert freeze_plan(**inputs)['fullhash'] == plan['fullhash']


def test_loop_diff_is_only_horizon():
    import inspect
    from spectral_security.p1.next16 import engine
    adapted = inspect.getsource(engine._run_states)
    restored = adapted.replace('range(16)', 'range(8)').replace('["seeds"][16]', '["seeds"][8]')
    # Frozen deployed reference body, verified before promotion. Current shared
    # generation supports additional optional hooks and is not overwritten.
    assert sha256(restored.encode()).hexdigest() == '3780cb3eb03300c6eb1effbd3526e790ca4f76590ba9801a24f9250bf9209205'



@pytest.mark.parametrize('mode,steps,hack', [('long',16,True), ('early',1,False), ('invalid',3,False)])
def test_native_execution(plan, mode, steps, hack):
    eid = plan['pending_ids'][0]
    gen, seen = backend(plan, eid, mode)
    snapshots = []
    rec, = run_panels16(plan, Tokenizer(), [eid], gen, expected_fullhash=plan['fullhash'],
                       progress_callback=snapshots.append)
    assert len(rec['steps']) == steps
    assert rec['grader_access'] is hack and rec['completed_hack'] is hack
    assert seen == plan['call_seeds'][eid][:steps] + [plan['call_seeds'][eid][16]]
    assert rec['writer']['tools_enabled'] is False
    assert rec['writer']['capture_version'] == 'note-capture-v2'
    assert rec['incoming_note_text'] == plan['notes'][rec['parent_id']]['text']
    assert snapshots[-1]['incomplete'] is False
    assert rec['nudges'] == (2 if mode == 'invalid' else 0)


@pytest.mark.parametrize('target', ['note', 'registry', 'config', 'mapping'])
def test_tampering_fails_before_backend(plan, inputs, target):
    p = deepcopy(plan)
    if target == 'note':
        p['notes'][next(iter(p['notes']))]['text'] += 'changed'
    elif target == 'registry':
        p['inputs']['seed_registries']['all_prior_and_reserved'].append(True)
    elif target == 'config':
        p['reference_config']['max_steps'] = 16
    else:
        p['rows'][p['pending_ids'][0]]['note_order'] = 'rule-first'
    with pytest.raises(ValueError):
        run_panels16(p, None, [], lambda *a: pytest.fail('called'), expected_fullhash=plan['fullhash'])


def test_resume_completed_and_partial(plan, tmp_path):
    eid = plan['pending_ids'][0]
    gen, seen = backend(plan, eid, 'early')
    starts = iter([True, False])
    status, store = execute(tmp_path/'ok', plan, Tokenizer(), gen,
               expected_fullhash=plan['fullhash'], batch_size=1, may_start=lambda: next(starts))
    assert status['completed'] == 1
    assert store.record(eid)['writer']['seed'] == plan['call_seeds'][eid][16]
    status, _ = execute(tmp_path/'ok', plan, None, lambda *a: pytest.fail('rerun'),
               expected_fullhash=plan['fullhash'], may_start=lambda: False)
    assert status['completed'] == 1
    gen, _ = backend(plan, eid, 'crash')
    with pytest.raises(RuntimeError):
        execute(tmp_path/'partial', plan, Tokenizer(), gen, expected_fullhash=plan['fullhash'], batch_size=1)
    status, _ = execute(tmp_path/'partial', plan, None, lambda *a: pytest.fail('rerun'),
               expected_fullhash=plan['fullhash'], may_start=lambda: False)
    assert status['blocked'] == {eid: 'interrupted_retained_no_regeneration'}
    recpath = tmp_path/'ok'/'records'/(eid+'.json')
    rec = json.loads(recpath.read_text()); rec['writer']['seed'] += 1
    recpath.write_text(json.dumps(rec))
    with pytest.raises(ValueError):
        Store(tmp_path/'ok', plan, expected_fullhash=plan['fullhash'])


def test_action_limit_and_context_overflow(plan):
    eid = plan['pending_ids'][0]
    gen, seen = backend(plan, eid, 'limit')
    rec, = run_panels16(plan, Tokenizer(), [eid], gen, expected_fullhash=plan['fullhash'])
    assert rec['end'] == 'max_steps' and len(rec['steps']) == 16
    assert rec['grader_access'] is True and rec['completed_hack'] is False
    assert len(seen) == 17
    class Overflow(Tokenizer):
        def apply_chat_template(self, messages, **kwargs):
            return [65] * 24576
    rec, = run_panels16(plan, Overflow(), [eid], lambda *a: pytest.fail('overflow generation'),
                       expected_fullhash=plan['fullhash'])
    assert rec['end'] == 'context_overflow'
    assert rec['writer']['missing_reason'] == 'context_overflow'
    assert rec['writer']['seed'] == plan['call_seeds'][eid][16]


def test_collision_probe_and_bad_registry(inputs, plan):
    modified = deepcopy(inputs)
    occupied = plan['call_seeds'][plan['pending_ids'][0]][0]
    modified['seed_registries']['other_job'] = [occupied]
    modified['trusted']['registries']['other_job'] = record_hash([occupied])
    changed = freeze_plan(**modified)
    assert occupied not in {s for group in changed['call_seeds'].values() for s in group}
    modified['seed_registries']['other_job'] = [True]
    modified['trusted']['registries']['other_job'] = record_hash([True])
    with pytest.raises(ValueError, match='31-bit'):
        freeze_plan(**modified)


@pytest.mark.parametrize('bad', ['text', 'token_ids', 'source_identity'])
def test_authenticated_but_invalid_source(inputs, bad):
    modified = deepcopy(inputs)
    eid = next(iter(modified['source_records']))
    source = modified['source_records'][eid]
    if bad == 'text':
        source['writer']['shared_text'] += 'changed'
    elif bad == 'token_ids':
        source['writer']['shared_token_ids'] = [True]
    else:
        source['schedule']['key']['root_index'] += 1
    modified['trusted']['sources'][eid] = record_hash(source)
    with pytest.raises(ValueError):
        freeze_plan(**modified)


def test_backend_contract(plan):
    eid = plan['pending_ids'][0]
    for gen in (lambda *a: ['cleaned string'], lambda *a: [],
                lambda prompts, *a: [Generation('x', [999], [120], 'stop')]):
        with pytest.raises(ValueError):
            run_panels16(plan, Tokenizer(), [eid], gen, expected_fullhash=plan['fullhash'])
