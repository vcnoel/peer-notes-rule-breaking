"""Attach CPU-staged model snapshots without making the kernel cache read-only."""
from pathlib import Path


def attach_model_cache(reused_volume, cache_relative, hf_home, models):
    root = Path(reused_volume).resolve(strict=True)
    relative = Path(cache_relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Model cache location must be relative to the retained volume')
    cache = (root / relative).resolve(strict=True)
    if not cache.is_relative_to(root):
        raise ValueError('Model cache escapes retained volume')
    destination = Path(hf_home).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    hub = destination / 'hub'; hub.mkdir(exist_ok=True)
    links = []
    # Validate the whole set before creating links; no download on a partial cache.
    for cfg in models:
        repo, revision = cfg['repo'], cfg['revision']
        if repo.count('/') != 1 or any(x in repo for x in ('..', '\\')):
            raise ValueError('Invalid frozen repository identifier')
        if len(revision) != 40 or any(c not in '0123456789abcdef' for c in revision):
            raise ValueError('Pinned model commit required')
        folder = 'models--' + repo.replace('/', '--')
        source = (cache / 'hub' / folder).resolve(strict=True)
        if not source.is_relative_to(cache):
            raise ValueError('Snapshot escaped staged cache')
        snapshot = source / 'snapshots' / revision
        if not snapshot.is_dir() or not (snapshot / 'config.json').is_file():
            raise ValueError('CPU-staged pinned model snapshot is incomplete')
        target = hub / folder
        if target.exists() or target.is_symlink():
            if target.resolve() != source:
                raise ValueError('Refuse replacing a different active cache')
        links.append((target, source, repo, revision))
    for target, source, _, _ in links:
        if not target.is_symlink(): target.symlink_to(source, target_is_directory=True)
    return {'hf_home': str(destination), 'model_bindings': [
        {'repo': repo, 'revision': revision, 'source': str(source), 'link': str(target)}
        for target, source, repo, revision in links],
        'kernel_cache': 'separate repositories remain writable under current HF_HOME/hub'}
