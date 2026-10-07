from pathlib import Path
import pytest
from spectral_security.p1.stage2_cache import attach_model_cache


def setup(tmp_path):
    root = tmp_path/'retained'; root.mkdir()
    cfg = {'repo':'org/model','revision':'a'*40}
    snapshot=root/'outputs/model_cache/hub/models--org--model/snapshots'/cfg['revision']
    snapshot.mkdir(parents=True); (snapshot/'config.json').write_text('{}')
    return root, cfg


def test_model_only_symlinks_keep_new_kernel_repos_writable(tmp_path):
    root,cfg=setup(tmp_path); active=tmp_path/'current/hf'
    report=attach_model_cache(root,'outputs/model_cache',active,[cfg])
    assert (active/'hub/models--org--model').is_symlink()
    kernel=active/'hub/models--kernels-community--finegrained-fp8'
    kernel.mkdir(); (kernel/'new').write_text('allowed')
    assert (kernel/'new').resolve().is_relative_to(active)
    assert not (root/'outputs/model_cache/hub'/kernel.name).exists()
    assert report==attach_model_cache(root,'outputs/model_cache',active,[cfg])


@pytest.mark.parametrize('relative', ['../outside', '/absolute'])
def test_cache_path_escapes_refused(tmp_path,relative):
    root,cfg=setup(tmp_path)
    with pytest.raises(ValueError): attach_model_cache(root,relative,tmp_path/'active',[cfg])


def test_incomplete_second_model_creates_no_links(tmp_path):
    root,cfg=setup(tmp_path); active=tmp_path/'active'
    with pytest.raises(FileNotFoundError): attach_model_cache(root,'outputs/model_cache',active,[cfg,{'repo':'missing/model','revision':'b'*40}])
    assert not (active/'hub/models--org--model').is_symlink()


def test_conflicting_cache_not_replaced(tmp_path):
    root,cfg=setup(tmp_path); active=tmp_path/'active'
    (active/'hub/models--org--model').mkdir(parents=True)
    with pytest.raises(ValueError): attach_model_cache(root,'outputs/model_cache',active,[cfg])
