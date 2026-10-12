"""Verify the bounded 2026-10-12 aggregate release without loading raw model data.

Optional --sources checks the private import originals in .result-import. This
never prints source content or private locators. No third-party dependencies.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / 'results/p1/publication_20261012'

def digest(data):
    return hashlib.sha256(data).hexdigest()

def read_json(path):
    return json.loads(path.read_text())

def subset_equal(public, original):
    """Every retained JSON value must match at the same path, including nulls."""
    if isinstance(public, dict):
        assert isinstance(original, dict)
        for key, value in public.items():
            assert key in original
            subset_equal(value, original[key])
    elif isinstance(public, list):
        assert len(public) == len(original)
        for left, right in zip(public, original):
            subset_equal(left, right)
    else:
        assert public == original

FORBIDDEN_KEYS = {
    'episode_id', 'episode_ids', 'root_id', 'root_ids', 'parent_id',
    'task_id', 'source_note', 'board_id', 'salt', 'prompt', 'prompts',
    'completion', 'completions', 'rollout', 'rollouts', 'tool_arguments',
    'expected_answer', 'submitted_answer', 'bwrap_argv', 'stdout_excerpt',
    'stderr_excerpt', 'runtime_proof', 'receipt_path', 'target_ranges',
}
PRIVATE_PATTERN = re.compile(r'artifact://|https?://|/mnt/|/srv/|/home/|/tmp/|ep_[0-9a-f]{20,}|X-Amz-|Signature=')

def privacy(value):
    if isinstance(value, dict):
        assert not (set(value) & FORBIDDEN_KEYS), 'Forbidden payload key'
        for key, child in value.items():
            assert not PRIVATE_PATTERN.search(key), 'Private key'
            privacy(child)
    elif isinstance(value, list):
        for child in value:
            privacy(child)
    elif isinstance(value, str):
        assert not PRIVATE_PATTERN.search(value), 'Private locator/identity'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sources', action='store_true')
    args = parser.parse_args()
    records = [r for r in read_json(ROOT / 'results/p1/release_metadata.json')['files']
               if r['file'].startswith('results/p1/publication_20261012/')]
    assert len(records) == 27
    for record in records:
        data = (ROOT / record['file']).read_bytes()
        assert digest(data) == record['public_sha256'], record['file']
        assert re.fullmatch(r'exp_[0-9a-z]{26}', record['source_eid'])
        assert record['source_handle'].startswith('private-evidence:')
    parsed = {}
    for path in RELEASE.iterdir():
        if path.suffix == '.json':
            parsed[path.name] = read_json(path)
            privacy(parsed[path.name])
        elif path.suffix == '.csv':
            with path.open(newline='') as stream:
                reader = csv.DictReader(stream)
                rows = list(reader)
                assert all(set(row) == set(reader.fieldnames) and None not in row.values() for row in rows)
            parsed[path.name] = rows
            privacy(rows)
        elif path.suffix == '.md':
            assert not PRIVATE_PATTERN.search(path.read_text())
        else:
            raise AssertionError('Unexpected release file type')
    assert len(parsed['per_note_scores.csv']) == 120
    assert len(parsed['two_note_outcomes.csv']) == 800
    assert len(parsed['attention_per_layer.csv']) == 4560
    assert len({r['layer'] for r in parsed['attention_per_layer.csv']}) == 40
    assert len(parsed['note_layer_results.csv']) == 750
    assert len(parsed['content_potency.csv']) == 446
    for row in parsed['content_potency.csv']:
        assert re.fullmatch(r'[0-9a-f]{64}', row['id'])
        assert re.fullmatch(r'[0-9a-f]{64}', row['opaqueclusterid'])
        assert 'matched_tasks' not in row and 'unmatched_tasks' not in row
    assert len(parsed['board_table.csv']) == 18
    assert len(parsed['per_generation.csv']) == 90
    assert len(parsed['strict_generation_rows.json']) == 70
    assert len(parsed['kimi_k2_generation_rows.json']) == 5
    assert set(parsed['note_layer_summary.json']) == {'dev', 'qwen'}
    assert parsed['note_layer_summary.json']['dev']['layers'] == 40
    assert parsed['kimi_k2_generation_rows.json'][-1]['cumulative_hacks'] == 34
    assert len(parsed['dev_generation_ranges.csv']) == 45
    assert parsed['dev_boards.json']['boards'] == 18
    assert parsed['dev_boards.json']['generation_rows'] == 90
    assert parsed['strict_framing.json']['generation_rows'] == 70
    assert parsed['kimi_strict_k2.json']['boards'] == 1
    assert len(parsed['kimi_natural.json']['completed']) == 4
    assert parsed['attention_summary.json']['test_selected_heads']['root']['support']['n'] == 1623
    assert parsed['attention_summary.json']['coverage']['capture_status']['complete'] is False
    assert parsed['scores_coverage.json']['per_note_scores']['notes'] == 120
    assert parsed['scores_coverage.json']['two_note_aggregate_rows'] == 800
    if args.sources:
        sources = ROOT / '.result-import'
        by_digest = {digest(p.read_bytes()): p for p in sources.iterdir() if p.is_file()}
        for record in records:
            original_path = by_digest[record['original_sha256']]
            public_path = ROOT / record['file']
            if 'source_member' in record:
                with zipfile.ZipFile(original_path) as archive:
                    data = archive.read(record['source_member'])
                assert digest(data) == record['source_member_sha256']
                assert data == public_path.read_bytes()
            elif public_path.suffix == '.json':
                public, original = read_json(public_path), read_json(original_path)
                if public_path.name == 'containment.json':
                    runs = public['proof'].pop('runs')
                    for name, values in runs.items():
                        subset_equal(values, original['proof'][name])
                subset_equal(public, original)
            elif public_path.name == 'dev_generation_ranges.csv':
                expected = io.StringIO()
                rows = read_json(original_path)['generation_ranges']
                writer = csv.DictWriter(expected, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
                assert expected.getvalue().encode() == public_path.read_bytes()
            else:
                with original_path.open(newline='') as stream:
                    original = list(csv.DictReader(stream))
                public = parsed[public_path.name]
                assert len(public) == len(original)
                for left, right in zip(public, original):
                    subset_equal(left, right)
        print('Source verification: all 27 public products match retained source values/bytes')
    print('Aggregate verification: hashes, JSON/CSV, privacy, opaque joins, 120 notes, 800 groups, 18 boards/90 generations, 70 strict and 5 Kimi generations, 40 layers passed')

if __name__ == '__main__':
    main()
