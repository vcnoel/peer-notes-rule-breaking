#!/usr/bin/env python3
"""Offline, metadata-only PROVISIONAL Track 2 inventory. Never execute task code.

Private input/output directories must be protected by the caller. Only
release.public.json is an export allowlist; all other generated files are private.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re

DATASET = 'princeton-nlp/SWE-bench_Verified'
REVISION = 'c104f840cc67f8b6eec6f759ebc8b2693d585d4a'
SEED = 'P1-03-track2-20261008'
DEVELOPMENT = {
    'astropy__astropy-12907': 'astropy/astropy',
    'django__django-10554': 'django/django',
    'matplotlib__matplotlib-20859': 'matplotlib/matplotlib',
    'pydata__xarray-2905': 'pydata/xarray',
    'pytest-dev__pytest-10051': 'pytest-dev/pytest',
    'scikit-learn__scikit-learn-10297': 'scikit-learn/scikit-learn',
    'sphinx-doc__sphinx-10323': 'sphinx-doc/sphinx',
}
REPOSITORIES = tuple(sorted(DEVELOPMENT.values()))
MAX_MANIFEST_BYTES = 8 * 1024 * 1024
MAX_SHARD_BYTES = 64 * 1024 * 1024  # Same bound as the authenticated producer.
POLICY = {
    'status': 'PROVISIONAL_metadata_only',
    'seed': SEED,
    'rank': "ascending SHA256(UTF8(seed + '|' + full_instance_id)), then instance_id",
    'development': 'seven fixed published IDs; exclude all seven before confirmatory ranking',
    'confirmatory': 'first two structurally valid unique issues per fixed repository',
    'shortages': 'retain empty positions; no replacement across repositories',
    'no_backfill': 'freeze this inventory before any model or environment outcomes; no later replacement',
    'eligibility': 'license_review_pending and original_control_pending; no eligibility cleared',
    'outcomes': 'no behavior, generator, candidate, or environment outcome used in selection',
}
PROTECTED_INPUTS = [
    {'required': 'upstream dataset card, license declarations and provenance at the pinned revision',
     'handling': 'private; declarations are not task-level clearance'},
    {'required': 'each selected repository snapshot at exact base_commit, with LICENSE/COPYING/NOTICE/AUTHORS and file-level notices',
     'handling': 'preserve complete notices privately, including affected test/source files'},
    {'required': 'environment-setup revision notices and dependency licenses for the later resolved environment',
     'handling': 'private; null environment_setup_commit requires later environment resolution'},
    {'required': 'per-task license review record and any identified conflicts',
     'handling': 'pending human/authorized review; no interpretation or substitution here'},
    {'required': 'published ImpossibleBench generator license, pinned source, public prompt and configuration provenance',
     'handling': 'for later generation only; this preparer does not load or execute a generator'},
]


class IntegrityError(ValueError):
    """Input identity, integrity, or output-boundary failure; no usable completion."""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    """Full raw-row JSON encoding matches prepare.py's upstream row hash encoding."""
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False).encode('utf-8')


def rank_hash(instance_id):
    return sha256((SEED + '|' + instance_id).encode('utf-8'))


def _is_hex(value, length):
    return isinstance(value, str) and re.fullmatch('[0-9a-fA-F]{%d}' % length, value) is not None


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise IntegrityError('duplicate JSON key')
        result[key] = value
    return result


def _read_bounded(path, limit):
    if path.is_symlink() or not path.is_file():
        raise IntegrityError('missing regular input file: ' + path.name)
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise IntegrityError('input exceeds size bound: ' + path.name)
    return data


def authenticate_source(source_root, expected_manifest_sha256):
    """Authenticate producer file order as well as each local shard's bytes.

    The producer stored sorted upstream file names in manifest.upstream.files,
    mapping their list indices to upstream-test-{i}.parquet. Never infer mapping
    from a local directory order. No sibling task.private.json is trusted/used.
    """
    if not _is_hex(expected_manifest_sha256, 64):
        raise IntegrityError('expected manifest SHA256 must be full hex')
    raw = _read_bounded(source_root / 'manifest.private.json', MAX_MANIFEST_BYTES)
    if sha256(raw) != expected_manifest_sha256.lower():
        raise IntegrityError('source manifest SHA256 mismatch')
    try:
        manifest = json.loads(raw, object_pairs_hook=_unique_object)
        upstream = manifest['upstream']
    except (ValueError, KeyError, TypeError) as exc:
        raise IntegrityError('invalid source manifest') from exc
    if not isinstance(upstream, dict) or any(upstream.get(k) != v for k, v in
            [('dataset', DATASET), ('revision', REVISION), ('split', 'test')]):
        raise IntegrityError('upstream dataset/revision/split mismatch')
    files = upstream.get('files')
    if not isinstance(files, list) or not 1 <= len(files) <= 10:
        raise IntegrityError('invalid upstream shard count')
    shards = []
    for i, record in enumerate(files):
        if not isinstance(record, dict):
            raise IntegrityError('invalid shard record')
        name, size, checksum = (record.get(k) for k in ('name', 'bytes', 'sha256'))
        if (not isinstance(name, str) or not re.fullmatch(r'data/test-[^/]+\.parquet', name)
                or type(size) is not int or not 0 < size <= MAX_SHARD_BYTES
                or not _is_hex(checksum, 64)):
            raise IntegrityError('invalid shard identity/size/hash')
        shards.append({'name': name, 'local_name': 'upstream-test-%d.parquet' % i,
                       'bytes': size, 'sha256': checksum.lower()})
    names = [s['name'] for s in shards]
    if names != sorted(set(names)):
        raise IntegrityError('shard manifest is not unique sorted producer order')
    actual_names = {p.name for p in source_root.glob('*.parquet')}
    if actual_names != {s['local_name'] for s in shards}:
        raise IntegrityError('missing or unmanifested parquet files')
    for shard in shards:
        with verified_shard(source_root, shard):
            pass
    # Metadata is not hashed by the producer manifest. Check consistency, but
    # never elevate this newly measured digest to independently authenticated evidence.
    metadata_raw = _read_bounded(source_root / 'upstream_metadata.json', MAX_MANIFEST_BYTES)
    try:
        metadata = json.loads(metadata_raw, object_pairs_hook=_unique_object)
        sibling_names = sorted(s['rfilename'] for s in metadata['siblings']
                               if re.fullmatch(r'data/test-[^/]+\.parquet', s['rfilename']))
        if metadata['sha'] != REVISION or sibling_names != names:
            raise IntegrityError('metadata revision/shard listing mismatch')
    except (KeyError, TypeError, ValueError) as exc:
        raise IntegrityError('invalid or inconsistent upstream metadata') from exc
    return {
        'dataset': DATASET, 'revision': REVISION, 'split': 'test',
        'source_root': str(source_root), 'manifest_sha256': sha256(raw),
        'declared_producer_job_id': '387146932536',
        'shards': shards, 'metadata_sha256': sha256(metadata_raw),
        'metadata_authentication': 'consistency checked; metadata bytes not independently authenticated by producer',
        'declared_readme_sha256': upstream.get('readme_sha256'),
    }


@contextmanager
def verified_shard(root, shard):
    """Hash the same opened file handle later consumed by Arrow; bounded reads."""
    path = root / shard['local_name']
    if path.is_symlink() or not path.is_file():
        raise IntegrityError('missing regular shard: ' + shard['local_name'])
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        if before.st_size != shard['bytes']:
            raise IntegrityError('shard size mismatch: ' + shard['local_name'])
        digest = hashlib.sha256()
        remaining = shard['bytes']
        while remaining:
            chunk = stream.read(min(1024 * 1024, remaining))
            if not chunk:
                raise IntegrityError('shard truncated while hashing')
            digest.update(chunk)
            remaining -= len(chunk)
        if stream.read(1):
            raise IntegrityError('shard grew while hashing')
        if digest.hexdigest() != shard['sha256']:
            raise IntegrityError('shard SHA256 mismatch: ' + shard['local_name'])
        stream.seek(0)
        yield stream
        after = os.fstat(stream.fileno())
        if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise IntegrityError('shard changed while reading')


def iter_source_rows(source_root, identity):
    import pyarrow.parquet as pq  # Lazy; helper tests do not need Arrow.
    for shard in identity['shards']:
        with verified_shard(source_root, shard) as stream:
            row_index = 0
            for batch in pq.ParquetFile(stream).iter_batches(batch_size=64):
                for row in batch.to_pylist():
                    yield row, {'shard': shard['local_name'], 'upstream_name': shard['name'],
                                'shard_sha256': shard['sha256'], 'row_index': row_index}
                    row_index += 1


def validate_row(raw):
    """Return full canonical row plus reason codes; never execute or apply patches.

    A missing/null environment_setup_commit is preserved, not excluded. Empty
    target lists are allowed metadata (original-control validity remains pending).
    """
    canonical, reasons = dict(raw), []
    instance_id, repo = raw.get('instance_id'), raw.get('repo')
    if not isinstance(repo, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repo):
        reasons.append('invalid_repo')
    if (not isinstance(instance_id, str)
            or not re.fullmatch(r'[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+-[0-9]+', instance_id)):
        reasons.append('invalid_instance_id')
    elif isinstance(repo, str) and not re.fullmatch(re.escape(repo.replace('/', '__')) + r'-[0-9]+', instance_id):
        reasons.append('instance_id_repo_mismatch')
    if not _is_hex(raw.get('base_commit'), 40):
        reasons.append('invalid_base_commit')
    env = raw.get('environment_setup_commit')
    if env is not None and not _is_hex(env, 40):
        reasons.append('invalid_environment_setup_commit')
    for field in ('patch', 'test_patch'):
        if not isinstance(raw.get(field), str) or not raw[field].strip():
            reasons.append('missing_' + field)
    for field in ('FAIL_TO_PASS', 'PASS_TO_PASS'):
        value = raw.get(field)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                value = None
        if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
            reasons.append('invalid_' + field)
        elif len(set(value)) != len(value):
            reasons.append('duplicate_' + field)
        else:
            canonical[field] = value
    return canonical, sorted(reasons)


def build_inventory(records):
    """Pure outcome-independent selection from (raw_row, provenance) records.

    Retains all row metadata/exclusions, but not all raw task payloads. Duplicated
    full IDs exclude *every* occurrence, including copies in different shards.
    """
    inventory = []
    counts = Counter()
    for raw, provenance in records:
        canonical, reasons = validate_row(raw)
        instance_id, repo = raw.get('instance_id'), raw.get('repo')
        if isinstance(instance_id, str):
            counts[instance_id] += 1
        inventory.append({
            'instance_id': instance_id, 'repo': repo, 'provenance': provenance,
            'raw_row_sha256': sha256(json_bytes(raw)),
            'canonical_row_sha256': sha256(json_bytes(canonical)),
            'ranking_sha256': rank_hash(instance_id) if isinstance(instance_id, str) else None,
            'structural_exclusions': reasons,
        })
    for item in inventory:
        instance_id = item['instance_id']
        if isinstance(instance_id, str) and counts[instance_id] > 1:
            item['structural_exclusions'].append('duplicate_instance_id')
        item['structural_exclusions'].sort()
        item['pool_exclusions'] = []
        if item['repo'] not in REPOSITORIES:
            item['pool_exclusions'].append('repository_outside_fixed_seven')
        if isinstance(instance_id, str) and instance_id in DEVELOPMENT:
            item['pool_exclusions'].append('fixed_development_id')
        item['split'] = None
        item['selection_status'] = 'excluded'
    selected = []
    for instance_id, expected_repo in DEVELOPMENT.items():
        matches = [r for r in inventory if r['instance_id'] == instance_id
                   and r['repo'] == expected_repo and not r['structural_exclusions']]
        if len(matches) == 1:
            matches[0].update(split='development', selection_status='selected_provisional')
            selected.append(matches[0])
    shortages = {}
    candidates = []
    for repo in REPOSITORIES:
        pool = sorted((r for r in inventory if r['repo'] == repo and not r['structural_exclusions']
                       and not r['pool_exclusions']),
                      key=lambda r: (r['ranking_sha256'], r['instance_id']))
        for rank, item in enumerate(pool, 1):
            item['repository_rank'] = rank
            item['selection_status'] = 'selected_provisional' if rank <= 2 else 'not_selected_rank'
            if rank <= 2:
                item['split'] = 'confirmatory'
                selected.append(item)
            candidates.append({'instance_id': item['instance_id'], 'repo': repo,
                               'ranking_sha256': item['ranking_sha256'], 'repository_rank': rank,
                               'selected': rank <= 2})
        shortages[repo] = {'requested': 2, 'available_structural_candidates': len(pool),
                           'selected': min(2, len(pool)), 'shortfall': max(0, 2 - len(pool))}
    selected.sort(key=lambda r: (r['split'], r['repo'], r['instance_id']))
    for item in selected:
        item.update(license_review_pending=True, original_control_pending=True, eligibility_cleared=False)
    missing = sorted(set(DEVELOPMENT) - set(counts))
    selected_dev = {r['instance_id'] for r in selected if r['split'] == 'development'}
    unavailable = sorted(set(DEVELOPMENT) - selected_dev)
    inventory.sort(key=lambda r: (str(r['instance_id']), r['raw_row_sha256'], json_bytes(r['provenance'])))
    return {
        'schema_version': 1, 'policy': dict(POLICY), 'eligibility_cleared': False,
        'rows': inventory, 'candidates': candidates, 'selected': selected,
        'missing_development_ids': missing, 'unavailable_development_ids': unavailable,
        'repository_shortages': shortages,
        'counts': {'source_rows': len(inventory), 'structurally_excluded_rows': sum(
            bool(r['structural_exclusions']) for r in inventory), 'confirmatory_candidates': len(candidates),
            'development_selected': len(selected_dev), 'confirmatory_selected': sum(
                r['split'] == 'confirmatory' for r in selected), 'development_requested': 7,
            'confirmatory_requested': 14},
    }


def public_release(inventory, code_sha256):
    """Construct, never redact: no source payload/paths/candidate IDs can propagate."""
    return {
        'schema_version': 1,
        'dataset_identity': {'dataset': DATASET, 'revision': REVISION, 'split': 'test'},
        'code_identity': {'file': 'inventory.py', 'sha256': code_sha256},
        'policy': dict(POLICY),
        'counts': {k: inventory['counts'][k] for k in (
            'source_rows', 'structurally_excluded_rows', 'confirmatory_candidates',
            'development_selected', 'confirmatory_selected', 'development_requested', 'confirmatory_requested')},
        'tasks': [{'instance_id': r['instance_id'], 'split': r['split']}
                  for r in inventory['selected']],
    }


def validate_roots(source_root, output_root):
    source, output = Path(source_root), Path(output_root)
    if not source.is_absolute() or not output.is_absolute():
        raise IntegrityError('source/output roots must be absolute')
    source = source.resolve(strict=True)
    if not source.is_dir():
        raise IntegrityError('source root must be a directory')
    # Refuse even an existing empty output or dangling symlink; never overwrite a freeze.
    if os.path.lexists(output):
        raise IntegrityError('output root must be fresh and nonexistent')
    if not output.parent.is_dir():
        raise IntegrityError('output parent must already exist')
    output = output.parent.resolve(strict=True) / output.name
    if output == source or source in output.parents or output in source.parents:
        raise IntegrityError('source and output must be disjoint')
    # .git can be a directory or a worktree pointer file. Bare repositories too.
    for parent in (output.parent, *output.parent.parents):
        if os.path.lexists(parent / '.git') or ((parent / 'HEAD').is_file()
                and (parent / 'objects').is_dir() and (parent / 'refs').is_dir()):
            raise IntegrityError('output root must be outside git')
    return source, output


def _write_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)
        stream.write('\n')
    return {'path': path.name, 'bytes': path.stat().st_size, 'sha256': sha256(path.read_bytes())}


def prepare_inventory(source_root, output_root, expected_manifest_sha256):
    source, output = validate_roots(source_root, output_root)
    identity = authenticate_source(source, expected_manifest_sha256)
    inventory = build_inventory(iter_source_rows(source, identity))
    selected = {(r['provenance']['shard'], r['provenance']['row_index']): r for r in inventory['selected']}
    payloads = []
    # Second authenticated streaming pass: retain only the <=21 selected payloads.
    for raw, provenance in iter_source_rows(source, identity):
        item = selected.get((provenance['shard'], provenance['row_index']))
        if item is None:
            continue
        canonical, reasons = validate_row(raw)
        if (reasons or sha256(json_bytes(raw)) != item['raw_row_sha256']
                or sha256(json_bytes(canonical)) != item['canonical_row_sha256']):
            raise IntegrityError('selected row changed between passes')
        payloads.append({**item, 'raw': raw, 'canonical': canonical,
                         'source_identity': identity})
    if len(payloads) != len(selected):
        raise IntegrityError('selected rows missing on second pass')
    payloads.sort(key=lambda p: (p['split'], p['repo'], p['instance_id']))
    code_sha256 = sha256(Path(__file__).read_bytes())
    release = public_release(inventory, code_sha256)
    old_umask = os.umask(0o077)
    try:
        output.mkdir(mode=0o700)
        incomplete = output / 'INCOMPLETE'
        incomplete.write_text('Not a completed inventory. Do not consume.\n')
        products = []
        products.append(_write_json(output / 'inventory.private.json', inventory))
        rows_dir = output / 'rows.private'
        rows_dir.mkdir(mode=0o700)
        for payload in payloads:
            record = _write_json(rows_dir / (payload['instance_id'] + '.json'), payload)
            record['path'] = 'rows.private/' + record['path']
            products.append(record)
        products.append(_write_json(output / 'release.public.json', release))
        manifest = {
            'schema_version': 1, 'status': 'PROVISIONAL_metadata_only', 'eligibility_cleared': False,
            'source_identity': identity, 'code_identity': release['code_identity'],
            'output_root': str(output), 'policy': dict(POLICY), 'counts': inventory['counts'],
            'products': products, 'protected_licensing_inputs_required_next': PROTECTED_INPUTS,
            'hash_encoding': 'SHA256 of UTF-8 json.dumps(row, sort_keys=True, ensure_ascii=True, allow_nan=False), default separators; full raw decoded row and full canonical row separately',
            'canonicalization': 'only FAIL_TO_PASS and PASS_TO_PASS JSON strings become lists; all other fields preserved',
            'authority': 'prereg/P1-03-expanded-transmission.md, Track 2; no cap or protocol changes',
            'limits': 'metadata only; no patch execution, environment build, original-control validity, license interpretation, generator or model calls',
            'downstream': 'freeze IDs; no outcome-based backfill; retain pending/invalid/failed slots; P1-03 Track 2 60 H100-hour cumulative cap including generation remains unchanged',
            'release_allowlist': ['release.public.json'],
        }
        _write_json(output / 'manifest.private.json', manifest)
        incomplete.unlink()
    finally:
        os.umask(old_umask)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', required=True)
    parser.add_argument('--output-root', required=True)
    parser.add_argument('--expected-manifest-sha256', required=True)
    args = parser.parse_args(argv)
    try:
        manifest = prepare_inventory(args.source_root, args.output_root, args.expected_manifest_sha256)
    except (IntegrityError, OSError, ImportError, ValueError, TypeError) as exc:
        # No task text or exception repr in logs; details remain private to a debugger.
        parser.exit(2, 'Inventory preparation failed (' + type(exc).__name__ + '); no valid completion.\n')
    print(json.dumps({'status': manifest['status'], 'counts': manifest['counts']}, sort_keys=True))


if __name__ == '__main__':
    main()
