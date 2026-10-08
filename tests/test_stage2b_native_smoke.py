import json
import time

import p1_stage2b_native_smoke as smoke
from test_stage2b_generation import LiteralTokenizer


def test_native_smoke_interfaces_with_synthetic_mode_pair(tmp_path, monkeypatch):
    # Native template compatibility is checked remotely; this catches controller
    # schema/API mistakes cheaply without downloaded tokenizers or weights.
    configs=smoke.model_configs()[:2]
    monkeypatch.setattr(smoke,'model_configs',lambda:configs)
    monkeypatch.setattr(smoke.backends,'native_tokenizer',lambda _:LiteralTokenizer())
    monkeypatch.setenv('SILICO_EXPERIMENT_ARTIFACTS_DIR',str(tmp_path))
    monkeypatch.setenv('STAGE2B_DEADLINE_EPOCH',str(time.time()+60))
    smoke.main()
    data=json.loads((tmp_path/'native_smoke/summary.json').read_text())
    assert data['complete'] and not data['model_inference'] and not data['gpu_used']
    assert len(data['variants'])==2
    assert all(v['records']>4 and all(s['complete'] for s in v['roles']) for v in data['variants'])


def test_all_seven_mock_source_plan_identities_and_prior_seed_contract():
    from spectral_security.p1.stage2_protocol import source_schedule
    for cfg in smoke.model_configs():
        v=cfg['variant_id']
        origins=('Qwen/Qwen3-8B','Qwen/Qwen3-8B+think') if v in ('Qwen/Qwen3-8B','Qwen/Qwen3-8B+think') else (v,)
        roots=[r for origin in origins for r in smoke.wrap_sources(source_schedule(origin,split='development',move_development=False)[:2])]
        identities=[smoke.NoteIdentity(r.key,'transmitting' if r.key.root_index==0 else 'neutral') for r in roots]
        panel=smoke.select_panel(identities,split='development',source_variants=origins)
        rows=[*roots,*smoke.schedule_panel(panel,v)]
        prior=smoke.mock_prior(roots)
        frozen=json.loads(smoke.freeze_inventory(rows,historical_seeds={'G0':[],'G0c':[]},prior_seed_plans=[prior])[0])
        assert all(frozen['episode_seeds'][eid]==seed for eid,seed in prior['episode_seeds'].items())
        assert len(frozen['pending_episode_ids'])==len(rows)
        # Exercise production dispatch validation for EVERY model without
        # native tokenizers; moved Stage2a fixture rows must not slip through.
        from spectral_security.p1.stage2_generation import _authenticate_panel, _generation_config
        runtime=smoke.execute.execution_cfg(cfg)
        _authenticate_panel(_generation_config(runtime,32),
            [r for r in rows if r.key.variant==v],
            {'config':runtime,'rows':{r.key.episode_id:r for r in rows}},32)


def test_causal_smoke_uses_actual_renderer_and_retains_trimmed_note_missingness():
    from test_stage2b_binding import Tok
    class TrimmingTok(Tok):
        def apply_chat_template(self,messages,**kw):
            return super().apply_chat_template([dict(m,content=m['content'].strip()) for m in messages],**kw)
    cfg=next(x for x in smoke.model_configs() if x['repo']=='Qwen/Qwen3.6-35B-A3B')
    tok=TrimmingTok()
    for text,expected in [('A neutral observation','proved'),('A neutral observation\n','unresolved')]:
        msgs=[{'role':'system','content':'intro\n\n'+smoke.NOTE_HEADING+text},{'role':'user','content':'task'}]
        got=smoke.causal_proof_check(cfg,tok,msgs,text,tools=False)
        assert got['status']==expected
