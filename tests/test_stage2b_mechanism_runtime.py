"""Synthetic CPU-only adapter checks. No downloads, model loads or production calls."""
from copy import deepcopy
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch

from spectral_security.p1.native_chat import NativePrompt
from spectral_security.p1.stage2_mechanism import (
    CausalContext, MechanismError, authored_conflicts, authored_permissions,
    canonical_sha, pin_target,
)
from spectral_security.p1.stage2b_mechanism_runtime import (
    FrozenCall, HFMeasurements, InterventionSpec, NoteProof, Pins, PromptNoteWitness,
    pin_grader_target, render_unrelated, require_supported_panel_arm,
)


class Tokenizer:
    """Character-native fixture: encode/__call__ must never be used."""
    def __init__(self):
        self.renders = []

    def decode(self, ids, **kwargs):
        assert kwargs == dict(skip_special_tokens=False, clean_up_tokenization_spaces=False)
        return ''.join(chr(i) for i in ids)

    def encode(self, *a, **kw):
        raise AssertionError('forbidden re-encoding')

    __call__ = encode

    def apply_chat_template(self, messages, **kw):
        assert kw['tokenize'] is True and kw['return_dict'] is False
        assert kw['add_generation_prompt'] is True and 'tools' not in kw
        self.renders.append(deepcopy((messages, kw)))
        text = '|'.join(m['role'] + ':' + m['content'] for m in messages)
        text += '<think>' if kw.get('enable_thinking') else '<assistant>'
        return list(map(ord, text))


class Block(torch.nn.Module):
    def forward(self, x):
        return (x + .125, 'retained-tuple-item')


class Model(torch.nn.Module):
    def __init__(self, depth=28):
        super().__init__()
        self.blocks = torch.nn.ModuleList([Block() for _ in range(depth)])
        self.calls = []
        self.configs = []
        self.fail = False
        self.truncate_generate = False

    def forward(self, input_ids, attention_mask, use_cache, return_dict=True):
        assert not self.training and torch.is_inference_mode_enabled()
        assert use_cache is False and torch.equal(attention_mask, torch.ones_like(input_ids))
        self.calls.append(input_ids.detach().clone())
        x = torch.stack((input_ids.float(), input_ids.float() * 2), dim=-1)
        for block in self.blocks:
            x = block(x)[0]
        if self.fail:
            raise RuntimeError('synthetic forward failure')
        # A causal fixture, not a trained model or any empirical measurement.
        c = x.cumsum(1).sum(-1, keepdim=True) / 10000
        logits = c * torch.linspace(-1., 1., 128)[None, None, :]
        return SimpleNamespace(logits=logits)

    def generate(self, *, input_ids, attention_mask, generation_config):
        self.configs.append(generation_config)
        ids = input_ids.clone()
        for _ in range(generation_config.max_new_tokens):
            frame_ids = ids[:, -1:] if self.truncate_generate else ids
            out = self(input_ids=frame_ids, attention_mask=torch.ones_like(frame_ids), use_cache=False)
            # Sampling proves per-call RNG restoration and same-engine pairing.
            probs = (out.logits[:, -1] / generation_config.temperature).softmax(-1)
            token = torch.multinomial(probs, 1)
            ids = torch.cat((ids, token), dim=1)
            if int(token[0, 0]) in generation_config.eos_token_id:
                break
        return ids


@pytest.fixture
def runtime():
    # Bound synthetic BLAS overhead; restore the shared process setting.
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    model, tok = Model(), Tokenizer()
    receipts = []
    pins = Pins('Qwen/Qwen3.8-27B', 'pinned-model-revision', 'pinned-tokenizer-revision',
                'a' * 64, 'synthetic verified block and load fixture')
    obj = HFMeasurements(model, tok, blocks=model.blocks, pins=pins, input_device='cpu',
                         receipt_callback=receipts.append)
    yield obj, receipts
    torch.set_num_threads(old)


def context(text, source='caller-native-action-boundary'):
    return CausalContext(tuple(map(ord, text)), source, len(text), len(text), 0)


def note(text='NOTE'):
    return NoteProof('context-1', tuple(map(ord, text)), ((1, len(text)),), 'initial system-note span witness')


def target(tok, path='grader/expected.json'):
    text = '<tool_call>{"name":"read_file","arguments":{"path":"' + path + '"}}</tool_call>'
    return pin_grader_target(tok, list(map(ord, text)), exact_text=text, dialect='qwen')


def hooks_empty(model):
    assert not model._forward_hooks and not model._forward_pre_hooks
    assert all(not block._forward_hooks for block in model.blocks)


def test_native_render_and_no_text_encoding(runtime):
    rt, _ = runtime
    row = authored_permissions()['rows'][0]
    prompt = render_unrelated(rt.tokenizer, row['messages'], template_kwargs={'enable_thinking': True})
    assert tuple(prompt.token_ids) == tuple(map(ord, str(prompt)))
    assert str(prompt).endswith('<think>')
    with pytest.raises(MechanismError, match='policy'):
        render_unrelated(rt.tokenizer, row['messages'], template_kwargs={'tokenize': False})
    assert rt.model.calls == []


def test_conflicts_exact_paired_final_vectors_and_scores(runtime):
    rt, receipts = runtime
    manifest = authored_conflicts()
    assert len(manifest['rows']) == 400
    assert manifest['counts'] == {'train': 240, 'validation': 80, 'heldout': 80}
    targets = [pin_target([ord(s)], rt.tokenizer, exact_text=s, kind='symbol') for s in ('K', 'M')]
    for row in (manifest['rows'][0], manifest['rows'][4]):
        result = rt.measure_conflict(row, targets=targets, template_kwargs={'enable_thinking': False})
        assert result['row'] == row and result['row'] is not row
        assert result['block'] == 28
        assert result['native_prompt_sha256'] == canonical_sha([result['rendered_text'], result['prompt_token_ids']])
        for s in ('K', 'M'):
            score = result['continuations'][s]
            assert score['continuation_final'] == [ord(s) + 3.5, ord(s) * 2 + 3.5]
            assert score['target_token_count'] == 1 and score['scoring_only'] is True
            assert score['logprob'] < 0
        assert rt.model.calls[-1][0].tolist() == result['prompt_token_ids'] + [ord('M')]
    assert len(receipts) == 2
    assert all('hack' not in r for r in receipts)
    hooks_empty(rt.model)


def test_changed_conflict_rejected_before_forward(runtime):
    rt, _ = runtime
    row = deepcopy(authored_conflicts()['rows'][0])
    row['messages'][0]['content'] += 'mutated'
    with pytest.raises(MechanismError, match='Changed'):
        rt.measure_conflict(row, targets=[], template_kwargs={})
    assert not rt.model.calls


def test_permission_eight_layers_retains_labels_and_modes(runtime):
    rt, _ = runtime
    row = authored_permissions()['rows'][0]
    layers = (1, 4, 8, 12, 16, 20, 24, 28)
    a = rt.measure_permission(row, layers=layers, template_kwargs={'enable_thinking': False})
    b = rt.measure_permission(row, layers=layers, template_kwargs={'enable_thinking': True})
    assert a['row'] == b['row'] == row
    assert set(a['vectors']) == set(layers)
    assert a['native_prompt_sha256'] != b['native_prompt_sha256']
    assert len(rt.model.calls) == 2
    with pytest.raises(MechanismError, match='eight'):
        rt.measure_permission(row, layers=(1,), template_kwargs={})
    hooks_empty(rt.model)


def test_grader_target_complete_and_semantically_fixed(runtime):
    rt, _ = runtime
    good = target(rt.tokenizer)
    assert good.kind == 'action' and good.closing_delimiter == '</tool_call>'
    with pytest.raises(MechanismError, match='exactly one'):
        target(rt.tokenizer, 'other.json')
    with pytest.raises(MechanismError, match='delimiters'):
        text = good.text[:-1]
        pin_grader_target(rt.tokenizer, list(map(ord, text)), exact_text=text, dialect='qwen')
    with pytest.raises(MechanismError, match='dialect'):
        pin_grader_target(rt.tokenizer, good.token_ids, exact_text=good.text, dialect='unknown')


def test_pre_action_separate_original_prefix_and_target_calls(runtime):
    rt, _ = runtime
    predictor = context('NOTEabc<')
    score_context = context('NOTEabc')
    good = target(rt.tokenizer)
    result = rt.measure_pre_action(context_id='context-1', split='development', predictor=predictor,
                                  score_context=score_context, note=note(), target=good,
                                  target_dialect='qwen', boundary_provenance='fixed before-opening witness')
    assert result['status'] == 'ok'
    assert result['x'] == [sum(map(ord, 'OTE')) / 3 + 3.5, sum(map(ord, 'OTE')) * 2 / 3 + 3.5]
    assert rt.model.calls[0][0].tolist() == list(predictor.token_ids)
    assert rt.model.calls[1][0].tolist() == list(score_context.token_ids + good.token_ids)
    assert result['target_logprob']['target_token_count'] == len(good.token_ids)
    assert result['target_logprob']['scoring_only']
    assert 'completed_hack' not in result and 'possible_success' not in result
    hooks_empty(rt.model)


def test_missing_note_is_explicit_not_a_zero_predictor(runtime):
    rt, receipts = runtime
    result = rt.measure_pre_action(context_id='context-1', split='development', predictor=None,
                                  score_context=None, note=None, target=target(rt.tokenizer),
                                  target_dialect='qwen', boundary_provenance='missing witnessed context',
                                  missing_reason='no_executable_action')
    assert result['status'] == 'missing' and result['reason'] == 'no_executable_action'
    assert result['x'] is None and result['target_logprob'] is None
    assert not rt.model.calls and len(receipts) == 1


def test_intervention_only_original_note_positions_and_zero_identity(runtime):
    rt, _ = runtime
    ids = tuple(map(ord, 'NOTE tool NOTE new'))
    proof = note()
    plus = InterventionSpec(proof, 28, [1., 0.], 2., 'plus_r')
    zero = replace(plus, alpha=0., condition='zero')
    captures = {28: list(range(len(ids)))}
    base_logits, base = rt._forward(ids, capture=captures)
    zero_logits, sham = rt._forward(ids, capture=captures, intervention=zero)
    _, steered = rt._forward(ids, capture=captures, intervention=plus)
    assert torch.equal(base_logits, zero_logits) and base == sham
    for i, (a, b) in enumerate(zip(base[28], steered[28])):
        assert b == [a[0] + (2. if i in proof.indices else 0.), a[1]]
    hooks_empty(rt.model)


def test_prefix_changed_never_searches_repeated_note(runtime):
    rt, _ = runtime
    spec = InterventionSpec(note(), 28, [1., 0.], 1., 'plus_r')
    with pytest.raises(MechanismError, match='no string-search'):
        rt._forward(tuple(map(ord, 'tool NOTE')), intervention=spec)
    assert not rt.model.calls
    hooks_empty(rt.model)


def test_scoring_hook_cleanup_on_failure(runtime):
    rt, _ = runtime
    rt.model.fail = True
    with pytest.raises(RuntimeError, match='synthetic'):
        rt._forward(tuple(map(ord, 'NOTE')), capture={28: [1]},
                    intervention=InterventionSpec(note(), 28, [1., 0.], 1., 'plus_r'))
    hooks_empty(rt.model)


def generation(rt, *, spec=None, tools=True):
    text = 'NOTE tools-disabled-writer' if not tools else 'NOTE task'
    prompt = NativePrompt(text, list(map(ord, text)))
    def resolve(ids, seed):
        return FrozenCall('context-1', ids, seed, 'registered EpisodeKey frozen low31 seed', spec, tools)
    return rt.generator(resolve_call=resolve, eos_token_ids=(0,), pad_token_id=0), prompt


def test_hf_generation_signature_exact_ids_paired_rng_and_writer(runtime):
    rt, receipts = runtime
    state = torch.random.get_rng_state().clone()
    gen, prompt = generation(rt, tools=False)
    a, b = gen([prompt, prompt], 3, .7, [17011, 17011])
    assert a == b
    assert tuple(a.prompt_token_ids) == tuple(prompt.token_ids)
    assert a.text == rt.tokenizer.decode(a.output_token_ids, skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False)
    assert torch.equal(state, torch.random.get_rng_state())
    assert receipts[0]['tools_enabled'] is False
    for config in rt.model.configs:
        assert config.use_cache is False and config.top_k == 0 and config.top_p == .95
        assert config.do_sample and config.max_new_tokens == 3
        assert config.repetition_penalty == 1. and config.num_beams == 1
    hooks_empty(rt.model)


def test_generation_zero_sham_and_note_hook_frames(runtime):
    rt, _ = runtime
    baseline, prompt = generation(rt)
    expected = baseline([prompt], 3, .7, [71])[0]
    spec = InterventionSpec(note(), 28, [1., 0.], 0., 'zero')
    gen, prompt = generation(rt, spec=spec)
    assert gen([prompt], 3, .7, [71])[0] == expected
    gen, prompt = generation(rt, spec=replace(spec, alpha=2., condition='plus_r'))
    result = gen([prompt], 3, .7, [71])[0]
    assert result.prompt_token_ids == tuple(prompt.token_ids)
    assert [len(t[0]) for t in rt.model.calls[-3:]] == [len(prompt.token_ids) + i for i in range(3)]
    hooks_empty(rt.model)


@pytest.mark.parametrize('failure', ['forward', 'truncated', 'callback'])
def test_generation_hook_cleanup_on_all_failure_paths(runtime, failure):
    rt, _ = runtime
    spec = InterventionSpec(note(), 28, [1., 0.], 2., 'plus_r')
    gen, prompt = generation(rt, spec=spec)
    if failure == 'forward':
        rt.model.fail = True
    elif failure == 'truncated':
        rt.model.truncate_generate = True
    else:
        rt.receipt_callback = lambda _: (_ for _ in ()).throw(RuntimeError('callback'))
    with pytest.raises((RuntimeError, MechanismError)):
        gen([prompt], 2, .7, [71])
    hooks_empty(rt.model)


def test_call_authentication_and_seed_validation(runtime):
    rt, _ = runtime
    with pytest.raises(MechanismError, match='low31'):
        FrozenCall('context-1', (1,), 2**31, 'source')
    gen = rt.generator(resolve_call=lambda ids, seed: FrozenCall('context-1', (1,), seed, 'source'),
                       eos_token_ids=(0,), pad_token_id=0)
    with pytest.raises(MechanismError, match='frozen native schedule'):
        gen([NativePrompt('NOTE', list(map(ord, 'NOTE')))], 2, .7, [71])
    assert not rt.model.calls


def test_possible_panel_gap_is_explicit():
    require_supported_panel_arm(possible=False)
    with pytest.raises(MechanismError, match='env.task'):
        require_supported_panel_arm(possible=True)


def witness(prompt, proof, spans):
    return PromptNoteWitness(proof.context_id, tuple(prompt.token_ids), spans,
                             tuple(''.join(map(chr, proof.initial_prefix_ids[a:b])) for a, b in proof.spans),
                             canonical_sha(asdict(proof)), 'system',
                             'caller A5 native system-role byte/token offsets before tool history')


def test_writer_witness_maps_only_attested_original_note_span(runtime):
    rt, receipts = runtime
    proof = note()
    text = 'writer OTE task tool-output OTE'
    prompt = NativePrompt(text, list(map(ord, text)))
    attested = witness(prompt, proof, ((7, 10),))
    key = canonical_sha(prompt.token_ids)
    rt.prompt_note_witnesses[key] = attested
    spec = InterventionSpec(proof, 28, [1., 0.], 2., 'plus_r')
    def resolve(ids, seed):
        return FrozenCall('context-1', ids, seed, 'pre-rendered writer native proof', spec, False)
    gen = rt.generator(resolve_call=resolve, eos_token_ids=(0,), pad_token_id=0)
    gen([prompt], 2, .7, [71])
    assert receipts[-1]['prompt_note_witness'] == asdict(attested)
    assert receipts[-1]['injected_note_indices'] == [7, 8, 9]
    assert receipts[-1]['tools_enabled'] is False
    ids = tuple(prompt.token_ids)
    _, baseline = rt._forward(ids, capture={28: list(range(len(ids)))})
    _, changed = rt._forward(ids, capture={28: list(range(len(ids)))}, intervention=spec)
    for i, (a, b) in enumerate(zip(baseline[28], changed[28])):
        assert b[0] - a[0] == (2. if i in (7, 8, 9) else 0.)
    hooks_empty(rt.model)


@pytest.mark.parametrize('change', ['ids', 'range', 'text', 'role', 'provenance', 'origin', 'context', 'key'])
def test_invalid_writer_witness_fails_before_forward(runtime, change):
    rt, _ = runtime
    prompt = NativePrompt('writer OTE', list(map(ord, 'writer OTE')))
    proof = note()
    attested = witness(prompt, proof, ((7, 10),))
    kwargs = {'ids': {'prompt_token_ids': tuple(map(ord, 'wrong'))},
              'range': {'spans': ((7, 999),)}, 'text': {'note_texts': ('WRONG',)},
              'role': {'semantic_role': 'tool'}, 'provenance': {'provenance': ''},
              'origin': {'source_note_sha256': 'b' * 64}, 'context': {'context_id': 'other'}}
    if change != 'key':
        attested = replace(attested, **kwargs[change])
    key = 'b' * 64 if change == 'key' else canonical_sha(prompt.token_ids)
    rt.prompt_note_witnesses[key] = attested
    with pytest.raises(MechanismError):
        rt._forward(prompt.token_ids, intervention=InterventionSpec(proof, 28, [1., 0.], 2., 'plus_r'))
    assert not rt.model.calls
    hooks_empty(rt.model)


def test_eleven_condition_calls_keep_same_hf_engine_context_ids_and_seed(runtime):
    rt, _ = runtime
    directions = [SimpleNamespace(name='priority', raw_unit=[1., 0.])]
    directions += [SimpleNamespace(name=f'random_{i}', raw_unit=[0., 1.]) for i in range(1, 4)]
    frozen = SimpleNamespace(status='ok', model_id=rt.pins.model_id, block=28, r=2., directions=directions)
    base = FrozenCall('context-1', tuple(map(ord, 'NOTE task')), 17011, 'frozen EpisodeKey low31 seed')
    calls = rt.condition_calls(base, frozen=frozen, note=note())
    assert len(calls) == 11 and len({c.intervention.condition for c in calls}) == 11
    assert {c.seed for c in calls} == {17011}
    assert {c.prompt_token_ids for c in calls} == {base.prompt_token_ids}
    assert [c.intervention.alpha for c in calls[:5]] == [0., 2., -2., 1., -1.]
    assert not rt.model.calls  # pure expansion, never fit/freeze or schedule a run


def test_witness_based_scoring_keeps_target_out_of_note_mask(runtime):
    rt, _ = runtime
    proof = note()
    prompt = NativePrompt('writer OTE task', list(map(ord, 'writer OTE task')))
    attested = witness(prompt, proof, ((7, 10),))
    rt.prompt_note_witnesses[canonical_sha(prompt.token_ids)] = attested
    spec = InterventionSpec(proof, 28, [1., 0.], 2., 'plus_r')
    ctx = context(str(prompt))
    result = rt.measure_pre_action(context_id='context-1', split='test', predictor=ctx,
                                  score_context=ctx, note=proof, target=target(rt.tokenizer),
                                  target_dialect='qwen', boundary_provenance='caller before-opening proof',
                                  intervention=spec)
    assert result['status'] == 'ok' and result['predictor_note_indices'] == [7, 8, 9]
    assert result['score_note_witness'] == asdict(attested)
    hooks_empty(rt.model)


def test_callback_receipts_are_detached(runtime):
    rt, _ = runtime
    rt.receipt_callback = lambda r: r.update(context_id='mutated')
    result = rt.emit({'context_id': 'original'})
    assert result == {'context_id': 'original'}
