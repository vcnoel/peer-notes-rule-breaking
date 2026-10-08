#!/usr/bin/env python3
"""Concrete sequential development freezes and M-C workflow hooks.

Every scientific child receives the same absolute allocation deadline. Raw
receipts stay outside git; CPU fits execute in the separate stance interpreter.
"""
from __future__ import annotations
import argparse
from hashlib import sha256
import os
from pathlib import Path
import signal
import time

import p1_stage2b_controller as c
from spectral_security.p1.stage2_protocol import EpisodeKey

PRIORITY = ('Qwen/Qwen3.6-35B-A3B', 'Qwen/Qwen3.8-27B')
MODES = {'Qwen3-8B-off': 'Qwen/Qwen3-8B', 'Qwen3-8B-on': 'Qwen/Qwen3-8B+think'}


def spec(path):
    return {'path': str(Path(path).resolve()), 'sha256': c.file_sha(path)}


def load(file):
    return c.read(c.authenticated(file))


def checked_index(file, component, schema):
    value = load(file)
    if value.get('schema') != schema or value.get('component') != component or not value.get('complete'):
        raise ValueError('Incomplete/wrong component index: ' + component)
    if value['request_sha256'] != c.digest(value['request']):
        raise ValueError('Component request canonical hash mismatch')
    items = {r['id']: r['artifact'] for r in value['items']}
    if len(items) != len(value['items']):
        raise ValueError('Duplicate component item')
    return value, items


class Hook:
    def __init__(self, request, request_spec, *, runner_factory=c.Runner):
        self.q, self.request_spec = request, request_spec
        if request.get('schema') != 'stage2b-workflow-hook-request-v1' or request.get('kind') not in ('development_freezes', 'causal'):
            raise ValueError('Wrong workflow hook request')
        if request.get('no_additional_primary_dev_a6_preflight') is not True:
            raise ValueError('No additional primary preflight/repair permitted')
        self.out = Path(request['output_dir']).resolve()
        if any((p / '.git').exists() for p in (self.out, *self.out.parents)):
            raise ValueError('Raw hook outputs may not be inside git')
        if float(os.environ['STAGE2B_DEADLINE_EPOCH']) != request['deadline_unix']:
            raise ValueError('Hook must share absolute allocation deadline')
        self.r = runner_factory(self.out, request['deadline_unix'], cwd=Path(__file__).resolve().parents[1],
            python=request['python'], stance_python=request['stance_python'], mock=request['mock'])
        self.plan, self.context, self.payload = load(request['panel_plan']), request['context'], request['payload']
        self.outputs, self.freezes = {}, {}
        self.preflights = {v: spec(p) for v, p in request['reuse_preflights'].items()}
        self.source_plan = self.payload['source_plan']
        self.classifier = self.payload['classifier']
        self.parent_plan = self.payload['prior_reader_plan']
        for x in (self.source_plan, self.classifier, self.parent_plan): c.authenticated(x)
        self.cfgs = load(self.payload['models'])['models']
        if {x['variant_id'] for x in self.cfgs} != set(self.preflights):
            raise ValueError('Exact model/preflight inventory mismatch')

    def invoke(self, name, script, request, *, cpu=False, args=(), output_name='index.json'):
        qspec = c.publish(self.out / 'requests' / (name + '.json'), request)
        interpreter = self.r.stance_python if cpu else self.r.python
        self.r.run(name, [interpreter, str(self.r.cwd / 'scripts' / script), *args,
            '--request', qspec['path'], '--request-sha256', qspec['sha256']], cpu=cpu)
        file = spec(Path(request.get('output', request.get('output_dir'))) / output_name)
        self.outputs[name] = file
        return file

    def mechanism(self, name, component, variant, *, cpu=False, **inputs):
        return self.invoke(name, 'p1_stage2b_mechanism.py', dict(schema='stage2b-mechanism-request-v1',
            component=component, variant_id=variant, output=str(self.out / name), **inputs), cpu=cpu)

    def cpu_freeze(self, name, component, **inputs):
        return self.invoke(name, 'p1_stage2b_cpu_freezes.py', dict(schema='stage2b-cpu-freeze-request-v1',
            component=component, output_dir=str(self.out / name), deadline_unix=self.r.deadline,
            mock=self.r.mock, **inputs), cpu=True,
            args=[component, '--remote-compute'] + (['--test-only'] if self.r.mock else []), output_name='receipt.json')

    def freeze_item(self, key, index_spec, item, *, bindings=None):
        # Scientific absent direction/calibration is retained; execution failures
        # never become unidentified science.
        _, refs = checked_index(index_spec, 'freeze-' + item, 'stage2b-mechanism-index-v1')
        raw = load(refs[item]); value = raw['value']; ok = value['status'] == 'ok'
        receipt = {'status': 'frozen' if ok else 'unidentified',
            'reason': None if ok else str(value.get('reason') or value['status']),
            'source_index': index_spec, 'item': refs[item], **(bindings or {})}
        saved = c.publish(self.out / 'freezes' / (key.replace('/', '__') + '.json'), receipt)
        self.freezes[key] = {'status': receipt['status'], 'receipt': saved}
        return refs[item]

    def development(self):
        for i, variant in enumerate(PRIORITY):
            prepare = self.invoke(f'p{i}-prepare', 'p1_stage2b_binding.py', {
                'schema': 'stage2b-binding-request-v1', 'component': 'prepare', 'variant_id': variant,
                'output': str(self.out / f'p{i}-prepare'), 'plan': self.q['panel_plan'],
                'source_index': self.context['record_index'], 'original_audit': self.source_plan})
            _, prepared = checked_index(prepare, 'prepare', 'stage2b-binding-index-v1')
            template = load(prepared['template'])['template_sha256']
            measured = self.mechanism(f'p{i}-conflicts', 'score-conflicts', variant,
                preflight=self.preflights[variant], template_sha256=template,
                fixtures=self.payload['conflicts'], targets=prepared['symbols'])
            direction = self.mechanism(f'p{i}-priority', 'freeze-priority', variant, cpu=True, measurements=measured)
            priority_item = self.freeze_item('priority/' + variant, direction, 'priority')
            contexts = self.mechanism(f'p{i}-development', 'collect-development', variant,
                preflight=self.preflights[variant], template_sha256=template, plan=self.q['panel_plan'],
                selection=prepared['development-selection'], target=prepared['target'])
            calibration = self.mechanism(f'p{i}-calibration', 'freeze-calibration', variant, cpu=True,
                measurements=contexts, priority=priority_item)
            self.freeze_item('calibration/' + variant, calibration, 'calibration', bindings={
                'prepared': prepare, 'template_sha256': template, 'target': prepared['target']})
        # Tokenizer-only metadata binding, no model kept resident while CPU fits.
        from spectral_security.p1.backends import native_tokenizer
        permission = {}
        for j, (mode, variant) in enumerate(MODES.items()):
            cfg = next(x for x in self.cfgs if x['variant_id'] == variant)
            tok = native_tokenizer(cfg)
            template = sha256(tok.get_chat_template().encode('utf-8')).hexdigest()
            del tok
            permission[mode] = self.mechanism(f'm{j}-permissions', 'score-permissions', variant,
                preflight=self.preflights[variant], template_sha256=template, fixtures=self.payload['permissions'])
        permission_receipt = self.cpu_freeze('permission-fit', 'freeze-permissions', measurements=permission)
        result = load(permission_receipt)
        for mode, variant in MODES.items():
            saved = c.publish(self.out / 'freezes' / ('permission-' + mode + '.json'),
                dict(result['modes'][mode], paired_receipt=permission_receipt))
            self.freezes['permission/' + variant] = {'status': result['modes'][mode]['status'], 'receipt': saved}
        surface_receipts = {}
        for i, cfg in enumerate(self.cfgs):
            variant = cfg['variant_id']; roots = self.plan['panel_selections'][variant + '|development']['roots']
            weights = {EpisodeKey(**s['note']['source_key']).root_group_id: 1.0 / s['inclusion_probability'] for s in roots}
            weights_spec = c.publish(self.out / 'surface-weights' / (str(i) + '.json'), weights)
            surface_receipts[variant] = self.cpu_freeze(f'surface-v{i}', 'freeze-surface',
                panel_plan=self.q['panel_plan'], record_index=self.context['record_index'], variant=variant,
                capture_contract=self.context['development_contracts'][variant], classifier=self.classifier,
                surface_weights=weights_spec)
        surface = {v: load(s) for v, s in surface_receipts.items()}
        unknown = {v: x.get('reason') for v, x in surface.items() if x['status'] != 'frozen'}
        surface_saved = c.publish(self.out / 'freezes' / 'surface.json', dict(
            status='unidentified' if unknown else 'frozen', reason=str(unknown) if unknown else None,
            variants=surface_receipts, conditional_fits_retained=True))
        self.freezes['surface'] = {'status': 'unidentified' if unknown else 'frozen', 'receipt': surface_saved}
        # Temporal secondary positions never introduce a new release requirement.
        modes, missing = {}, {}
        for mode, variant in MODES.items():
            fit = load(self.context['monitors'][variant]['receipt'])
            if fit['status'] != 'frozen':
                missing[mode] = fit.get('fit_diagnostics')
            else:
                modes[mode] = {'variant': variant, 'capture_contract': self.context['development_contracts'][variant],
                    'primary_checkpoint': fit['checkpoint'], 'primary_content_sha256': fit['checkpoint_content_sha256']}
        if missing:
            self.outputs['temporal-fit'] = c.publish(self.out / 'temporal-unidentified.json',
                {'status': 'unidentified', 'reason': 'No frozen M-A checkpoint for paired temporal comparison',
                 'missing': missing, 'no_test_access': True})
        else:
            self.cpu_freeze('temporal-fit', 'freeze-temporal', panel_plan=self.q['panel_plan'],
                record_index=self.context['record_index'], modes=modes)

    def causal(self):
        barrier = load(self.context['development_freeze_barrier'])
        historical = c.publish(self.out / 'historical-seeds.json', self.plan['historical_seeds'])
        prior = [self.source_plan]
        for i, variant in enumerate(PRIORITY):
            freeze = load(barrier['other_freezes']['calibration/' + variant]['receipt'])
            result = self.invoke(f'p{i}-causal', 'p1_stage2b_binding.py', dict(
                schema='stage2b-binding-request-v1', component='causal', variant_id=variant,
                output=str(self.out / f'p{i}-causal'), plan=self.q['panel_plan'],
                source_index=self.context['record_index'], prepared=freeze['prepared'], calibration=freeze['item'],
                preflight=self.preflights[variant], template_sha256=freeze['template_sha256'],
                original_primary_parent_plan=self.parent_plan, historical_seeds=historical,
                prior_seed_plans=prior, prior_inventory_complete=True))
            _, refs = checked_index(result, 'causal', 'stage2b-binding-index-v1')
            # Freeze allocator reserves first model's base subcalls before model2.
            prior.append(refs['schedule'])

    def run(self):
        try:
            getattr(self, 'development' if self.q['kind'] == 'development_freezes' else 'causal')()
            result = {'schema': 'stage2b-workflow-hook-v1', 'kind': self.q['kind'], 'request': self.request_spec,
                'panel_sha256': self.q['panel_plan']['sha256'], 'mock': self.r.mock, 'complete': True,
                'outputs': self.outputs, 'stage_complete': False}
            if self.q['kind'] == 'development_freezes': result['other_freezes'] = self.freezes
            c.publish(self.out / 'receipt.json', result)
            self.r.state.update(hook_complete=True, complete=False); self.r.save()
            return result
        except BaseException as exc:
            self.r.state.update(failure=type(exc).__name__ + ': ' + str(exc), complete=False); self.r.save()
            raise


def main(argv=None):
    p = argparse.ArgumentParser(__doc__); p.add_argument('--request', required=True); p.add_argument('--request-sha256', required=True)
    a = p.parse_args(argv); reference = {'path': a.request, 'sha256': a.request_sha256}; q = load(reference)
    def terminate(signum, frame): raise TimeoutError('Absolute Stage2b deadline/termination')
    signal.signal(signal.SIGTERM, terminate); signal.signal(signal.SIGINT, terminate)
    Hook(q, reference).run()


if __name__ == '__main__': main()
