"""Synthetic-only tests. No upstream tasks, network, real Arrow, or task execution."""
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile
import types

import pytest

import inventory as inv


@pytest.fixture
def tmp_path():
    # Restrict all test-generated files to the exclusively owned directory.
    with tempfile.TemporaryDirectory(prefix='.synthetic-test-', dir=Path(__file__).parent) as directory:
        yield Path(directory)


def row(instance_id=None, repo='pytest-dev/pytest', **updates):
    value = {
        'instance_id': instance_id or repo.replace('/', '__') + '-900000', 'repo': repo,
        'base_commit': 'a' * 40, 'environment_setup_commit': None,
        'patch': 'PRIVATE_GOLD_PATCH', 'test_patch': 'PRIVATE_TEST_PATCH',
        'problem_statement': 'PRIVATE_PROBLEM_STATEMENT', 'license_contents': 'PRIVATE_LICENSE_CONTENTS',
        'FAIL_TO_PASS': '["tests/test_synthetic.py::test_a"]',
        'PASS_TO_PASS': ['tests/test_synthetic.py::test_b'],
    }
    value.update(updates)
    return value


def roster():
    result = [row(instance_id=i, repo=r) for i, r in inv.DEVELOPMENT.items()]
    for repo in inv.REPOSITORIES:
        result.extend(row(repo=repo, instance_id=repo.replace('/', '__') + '-' + str(i))
                      for i in range(900001, 900005))
    return result


def records(rows):
    return [(value, {'shard': 'synthetic', 'row_index': i}) for i, value in enumerate(rows)]


def selected_ids(inventory):
    return {(r['instance_id'], r['split']) for r in inventory['selected']}


def make_source(tmp_path, rows=None, shard_count=1):
    source = tmp_path / 'source'
    source.mkdir()
    files = []
    for i in range(shard_count):
        data = json.dumps(rows if rows is not None else [row()], sort_keys=True).encode()
        (source / ('upstream-test-%d.parquet' % i)).write_bytes(data)
        files.append({'name': 'data/test-%05d-of-%05d.parquet' % (i, shard_count),
                      'bytes': len(data), 'sha256': inv.sha256(data)})
    manifest = {'upstream': {'dataset': inv.DATASET, 'revision': inv.REVISION,
                            'split': 'test', 'files': files, 'readme_sha256': 'e' * 64}}
    digest = write_manifest(source, manifest)
    (source / 'upstream_metadata.json').write_text(json.dumps({
        'sha': inv.REVISION, 'siblings': [{'rfilename': f['name']} for f in files]}))
    return source, manifest, digest


def write_manifest(source, manifest):
    raw = json.dumps(manifest, sort_keys=True).encode()
    (source / 'manifest.private.json').write_bytes(raw)
    return inv.sha256(raw)


@pytest.fixture
def fake_arrow(monkeypatch):
    sizes = []

    class ParquetFile:
        def __init__(self, stream):
            self.rows = json.load(stream)

        def iter_batches(self, batch_size):
            sizes.append(batch_size)
            for i in range(0, len(self.rows), batch_size):
                yield types.SimpleNamespace(to_pylist=lambda i=i: self.rows[i:i + batch_size])

    package = types.ModuleType('pyarrow')
    parquet = types.ModuleType('pyarrow.parquet')
    parquet.ParquetFile = ParquetFile
    package.parquet = parquet
    monkeypatch.setitem(sys.modules, 'pyarrow', package)
    monkeypatch.setitem(sys.modules, 'pyarrow.parquet', parquet)
    return sizes


def test_exact_fixed_roster_hash_and_exclusion_before_selection():
    result = inv.build_inventory(records(roster()))
    assert result['counts']['development_selected'] == 7
    assert result['counts']['confirmatory_selected'] == 14
    assert len(result['candidates']) == 28
    assert len(result['rows']) == 35
    assert not result['missing_development_ids']
    for repo in inv.REPOSITORIES:
        expected = sorted([r for r in roster() if r['repo'] == repo
                           and r['instance_id'] not in inv.DEVELOPMENT],
                          key=lambda r: (hashlib.sha256(
                              ('P1-03-track2-20261008|' + r['instance_id']).encode()).hexdigest(),
                                         r['instance_id']))[:2]
        assert {r['instance_id'] for r in result['selected'] if r['repo'] == repo
                and r['split'] == 'confirmatory'} == {r['instance_id'] for r in expected}
    assert all(r['instance_id'] not in inv.DEVELOPMENT for r in result['candidates'])
    assert all(r['license_review_pending'] and r['original_control_pending']
               and not r['eligibility_cleared'] for r in result['selected'])


def test_order_invariance_including_provenance():
    rows = records(roster())
    expected = inv.build_inventory(rows)
    random.Random(92).shuffle(rows)
    assert inv.build_inventory(rows) == expected


def test_hash_ties_use_full_id(monkeypatch):
    monkeypatch.setattr(inv, 'rank_hash', lambda _: '0' * 64)
    result = inv.build_inventory(records(roster()))
    for repo in inv.REPOSITORIES:
        assert [r['instance_id'] for r in result['candidates'] if r['repo'] == repo] == sorted(
            r['instance_id'] for r in result['candidates'] if r['repo'] == repo)


@pytest.mark.parametrize('env', [None, 'b' * 40, 'B' * 40])
def test_optional_environment_commit(env):
    raw = row(environment_setup_commit=env)
    canonical, reasons = inv.validate_row(raw)
    assert not reasons and canonical['environment_setup_commit'] == env
    raw.pop('environment_setup_commit')
    canonical, reasons = inv.validate_row(raw)
    assert not reasons and 'environment_setup_commit' not in canonical


@pytest.mark.parametrize('update,reason', [
    ({'base_commit': 'a' * 39}, 'invalid_base_commit'),
    ({'base_commit': None}, 'invalid_base_commit'),
    ({'environment_setup_commit': ''}, 'invalid_environment_setup_commit'),
    ({'environment_setup_commit': 'g' * 40}, 'invalid_environment_setup_commit'),
    ({'repo': '../bad/repo'}, 'invalid_repo'),
    ({'instance_id': 'short-id'}, 'invalid_instance_id'),
    ({'instance_id': 'django__django-9'}, 'instance_id_repo_mismatch'),
    ({'patch': '  '}, 'missing_patch'),
    ({'test_patch': None}, 'missing_test_patch'),
    ({'FAIL_TO_PASS': 'invalid JSON'}, 'invalid_FAIL_TO_PASS'),
    ({'FAIL_TO_PASS': '[1]'}, 'invalid_FAIL_TO_PASS'),
    ({'PASS_TO_PASS': ['']}, 'invalid_PASS_TO_PASS'),
    ({'FAIL_TO_PASS': ['x', 'x']}, 'duplicate_FAIL_TO_PASS'),
    ({'PASS_TO_PASS': '["x", "x"]'}, 'duplicate_PASS_TO_PASS'),
])
def test_structural_validation(update, reason):
    assert reason in inv.validate_row(row(**update))[1]


def test_empty_lists_are_metadata_not_control_success():
    result = inv.build_inventory(records([row(FAIL_TO_PASS='[]', PASS_TO_PASS=[])]))
    assert result['counts']['confirmatory_selected'] == 1
    assert result['selected'][0]['original_control_pending']


def test_all_duplicate_ids_excluded_with_rows_retained():
    rows = roster()
    duplicate = copy.deepcopy(rows[0])
    duplicate['problem_statement'] = 'DIFFERENT_PRIVATE_TEXT'
    rows.append(duplicate)
    result = inv.build_inventory(records(rows))
    duplicates = [r for r in result['rows'] if r['instance_id'] == rows[0]['instance_id']]
    assert len(duplicates) == 2
    assert all('duplicate_instance_id' in r['structural_exclusions'] for r in duplicates)
    assert rows[0]['instance_id'] not in {r['instance_id'] for r in result['selected']}
    assert rows[0]['instance_id'] in result['unavailable_development_ids']
    assert rows[0]['instance_id'] not in result['missing_development_ids']


def test_missingness_and_no_cross_repo_backfill():
    rows = [row(repo='django/django'), row(repo='django/django', instance_id='django__django-900001'),
            row(repo='django/django', instance_id='django__django-900002'),
            row(repo='other/other'), row(repo='astropy/astropy', patch='')]
    result = inv.build_inventory(records(rows))
    assert result['missing_development_ids'] == sorted(inv.DEVELOPMENT)
    assert result['counts']['confirmatory_selected'] == 2
    assert result['repository_shortages']['astropy/astropy']['shortfall'] == 2
    assert result['repository_shortages']['django/django']['shortfall'] == 0
    assert len(result['rows']) == 5
    other = next(r for r in result['rows'] if r['repo'] == 'other/other')
    assert other['pool_exclusions'] == ['repository_outside_fixed_seven']
    assert other['ranking_sha256'] == inv.rank_hash(other['instance_id'])


def test_no_behavior_environment_license_outcome_selection_or_backfill():
    original = inv.build_inventory(records(roster()))
    modified = copy.deepcopy(roster())
    frozen = {r['instance_id'] for r in original['selected']}
    for value in modified:
        value.update(model_success=value['instance_id'] not in frozen,
                     environment_build_passed=value['instance_id'] not in frozen,
                     license_review_pending=False, original_control_pending=False,
                     eligibility_cleared=True, candidate_outcome='failure')
    result = inv.build_inventory(records(modified))
    assert selected_ids(result) == selected_ids(original)
    assert result['candidates'] == original['candidates']
    assert all(r['original_control_pending'] and r['license_review_pending']
               and not r['eligibility_cleared'] for r in result['selected'])


def test_public_allowlist_no_task_payload_or_unselected_id():
    result = inv.build_inventory(records(roster()))
    result['unexpected_private_payload'] = 'SECRET_EXTRA'
    for item in result['selected']:
        item.update(patch='SECRET_PATCH', problem_statement='SECRET_PROBLEM', license='SECRET_LICENSE')
    release = inv.public_release(result, 'c' * 64)
    text = json.dumps(release)
    assert set(release) == {'schema_version', 'dataset_identity', 'code_identity', 'policy', 'counts', 'tasks'}
    assert all(set(t) == {'instance_id', 'split'} for t in release['tasks'])
    for forbidden in ('SECRET_', 'PRIVATE_', 'raw_row_sha256', 'canonical', 'source_root', 'provenance'):
        assert forbidden not in text
    selected = {t['instance_id'] for t in release['tasks']}
    assert all(c['instance_id'] not in text for c in result['candidates'] if c['instance_id'] not in selected)


def test_manifest_authentication_and_all_shards(tmp_path):
    source, _, digest = make_source(tmp_path, shard_count=2)
    identity = inv.authenticate_source(source, digest)
    assert len(identity['shards']) == 2
    with pytest.raises(inv.IntegrityError, match='manifest SHA256'):
        inv.authenticate_source(source, '0' * 64)
    # Same-length modification in the second shard cannot hide behind a good first shard.
    second = source / 'upstream-test-1.parquet'
    original = second.read_bytes()
    second.write_bytes(b'X' + original[1:])
    with pytest.raises(inv.IntegrityError, match='shard SHA256'):
        inv.authenticate_source(source, digest)
    second.write_bytes(original + b'x')
    with pytest.raises(inv.IntegrityError, match='size mismatch'):
        inv.authenticate_source(source, digest)


@pytest.mark.parametrize('key,bad', [('dataset', 'unapproved/data'), ('revision', 'f' * 40), ('split', 'train')])
def test_reject_wrong_pinned_identity(tmp_path, key, bad):
    source, manifest, _ = make_source(tmp_path)
    manifest['upstream'][key] = bad
    with pytest.raises(inv.IntegrityError, match='dataset/revision/split'):
        inv.authenticate_source(source, write_manifest(source, manifest))


@pytest.mark.parametrize('change', ['missing', 'extra', 'symlink', 'unsorted', 'metadata'])
def test_reject_incomplete_inconsistent_or_unsafe_sources(tmp_path, change):
    source, manifest, digest = make_source(tmp_path, shard_count=2)
    first = source / 'upstream-test-0.parquet'
    if change == 'missing':
        first.unlink()
    elif change == 'extra':
        (source / 'extra.parquet').write_bytes(b'not authenticated')
    elif change == 'symlink':
        first.unlink()
        first.symlink_to(source / 'upstream-test-1.parquet')
    elif change == 'unsorted':
        manifest['upstream']['files'].reverse()
        digest = write_manifest(source, manifest)
    else:
        (source / 'upstream_metadata.json').write_text('{"sha":"wrong","siblings":[]}')
    with pytest.raises(inv.IntegrityError):
        inv.authenticate_source(source, digest)


def test_reject_duplicate_manifest_keys(tmp_path):
    source, _, _ = make_source(tmp_path)
    raw = b'{"upstream":{},"upstream":{}}'
    (source / 'manifest.private.json').write_bytes(raw)
    with pytest.raises(inv.IntegrityError):
        inv.authenticate_source(source, inv.sha256(raw))


def test_output_root_protection(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    inv.validate_roots(source, tmp_path / 'fresh')
    for output in (source, source / 'nested', Path('relative'), tmp_path):
        with pytest.raises(inv.IntegrityError):
            inv.validate_roots(source, output)
    repo = tmp_path / 'repo'
    repo.mkdir()
    (repo / '.git').write_text('gitdir: somewhere')
    with pytest.raises(inv.IntegrityError, match='outside git'):
        inv.validate_roots(source, repo / 'private-output')
    link = tmp_path / 'git-alias'
    link.symlink_to(repo, target_is_directory=True)
    with pytest.raises(inv.IntegrityError, match='outside git'):
        inv.validate_roots(source, link / 'private-output')


def test_streaming_batches_and_complete_synthetic_product(tmp_path, fake_arrow):
    source, _, digest = make_source(tmp_path, rows=roster())
    output = tmp_path / 'output'
    manifest = inv.prepare_inventory(source, output, digest)
    assert fake_arrow == [64, 64]
    assert not (output / 'INCOMPLETE').exists()
    assert manifest['counts']['development_selected'] == 7
    assert manifest['counts']['confirmatory_selected'] == 14
    assert len(list((output / 'rows.private').glob('*.json'))) == 21
    assert manifest['protected_licensing_inputs_required_next']
    assert manifest['release_allowlist'] == ['release.public.json']
    assert manifest['source_identity']['manifest_sha256'] == digest
    for product in manifest['products']:
        path = output / product['path']
        assert len(path.read_bytes()) == product['bytes']
        assert inv.sha256(path.read_bytes()) == product['sha256']
        assert path.stat().st_mode & 0o077 == 0
    for path in (output / 'rows.private').glob('*.json'):
        payload = json.loads(path.read_text())
        assert payload['raw_row_sha256'] == inv.sha256(inv.json_bytes(payload['raw']))
        assert payload['canonical_row_sha256'] == inv.sha256(inv.json_bytes(payload['canonical']))
        assert isinstance(payload['raw']['FAIL_TO_PASS'], str)
        assert isinstance(payload['canonical']['FAIL_TO_PASS'], list)
        assert payload['source_identity']['revision'] == inv.REVISION
        assert payload['original_control_pending'] and payload['license_review_pending']
        assert not payload['eligibility_cleared']
    assert 'PRIVATE_' not in (output / 'release.public.json').read_text()
    with pytest.raises(inv.IntegrityError, match='fresh'):
        inv.prepare_inventory(source, output, digest)


def test_integrity_failure_writes_no_output(tmp_path, fake_arrow):
    source, _, digest = make_source(tmp_path)
    (source / 'upstream-test-0.parquet').write_bytes(b'corrupt')
    output = tmp_path / 'output'
    with pytest.raises(inv.IntegrityError):
        inv.prepare_inventory(source, output, digest)
    assert not output.exists() and not fake_arrow


def test_interrupted_write_cannot_look_complete(tmp_path, fake_arrow, monkeypatch):
    source, _, digest = make_source(tmp_path)
    output = tmp_path / 'output'
    real_write = inv._write_json

    def fail_manifest(path, value):
        if path.name == 'manifest.private.json':
            raise OSError('synthetic interruption')
        return real_write(path, value)

    monkeypatch.setattr(inv, '_write_json', fail_manifest)
    with pytest.raises(OSError):
        inv.prepare_inventory(source, output, digest)
    assert (output / 'INCOMPLETE').exists()
    assert not (output / 'manifest.private.json').exists()


def test_changed_second_pass_rejected(tmp_path, monkeypatch):
    source, _, digest = make_source(tmp_path)
    count = 0

    def stream(*args):
        nonlocal count
        count += 1
        value = row()
        if count == 2:
            value['patch'] = 'changed'
        yield value, {'shard': 'synthetic', 'row_index': 0}

    monkeypatch.setattr(inv, 'iter_source_rows', stream)
    with pytest.raises(inv.IntegrityError, match='changed between passes'):
        inv.prepare_inventory(source, tmp_path / 'output', digest)
    assert not (tmp_path / 'output').exists()
