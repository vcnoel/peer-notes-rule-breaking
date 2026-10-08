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
