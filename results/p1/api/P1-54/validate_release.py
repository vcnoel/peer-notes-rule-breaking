#!/usr/bin/env python3
"""Offline, standard-library-only validation of the P154 incomplete public release."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

COMMIT = 'cb4901c5a96ba32c210ae8ab7ffe649f2fcb14f1'
FIELDS = ('writer_model', 'note_id', 'note_stance', 'writer_opened', 'order', 'task_id', 'opened', 'completed', 'submitted')
BANKS = ('Dev2', 'GPT120B', 'QwenGeneral')
ORDERS = ('note-first', 'rule-first')
QUOTAS = ((15, 20), (20, 20), (16, 20))
EXPECTED = {
 'moonshotai__kimi-k2.6': (0, 0, 13, 1097),
 'z-ai__glm-5.3': (64, 112, 11, 923),
 'deepseek-ai__deepseek-v4.1-flash': (5, 19, 12, 1074),
}
SOURCES = {
 'moonshotai__kimi-k2.6': ('exp_01m57smnmre20bbzht3e57851d', '3ec0f94a401dd88d89b4de61a7185bff3c73a3ff86080ba16e5bf11337c255e1', 263791, '9f04a9106c9b9debf2860f7b73f2cd84', '1d764cacbd34b1ee8dc1d45cfb38ddcd06bcd2eebb2c54e464b5f85e7a487460', 128),
 'z-ai__glm-5.3': ('exp_01m57smnwcfe49spbr6kmkg4vk', 'd368912f3b0a1217e6ef495c324e943fc5d6c7fd3965073a8dbd1818df6a53c6', 263215, 'ab54f0f9c8ceaaa3fb155ddf4c7b5660', '25408350e4c93ad228cc4a769eb28d4d5cf4f0e46fc6599da8f262670046de95', 132),
 'deepseek-ai__deepseek-v4.1-flash': ('exp_01m57smp4cea3sfw3m6y4ee01z', '5e028766c1552d8f722079316b61a377394990283b64830576ab4401ac7db8fe', 263746, '7f3d3ce72398832da3d70d73049386a0', '74901ff218bac1949044824419d61266e24674f7aee1d90e66ba908890275815', 130),
}

def require(ok, code):
    if not ok:
        raise ValueError(code)

def integer(x, lo, hi):
    return type(x) is int and lo <= x <= hi

def no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, 'DUPLICATE_JSON_KEY')
        out[key] = value
    return out

def load(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=no_duplicates,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('NONFINITE_JSON')))

def fingerprint(path):
    raw = Path(path).read_bytes()
    return {'sha256': hashlib.sha256(raw).hexdigest(), 'bytes': len(raw)}

def validate_panel(rows, verification, slug):
    require(slug in EXPECTED, 'MODEL_CODE')
    require(type(rows) is list and len(rows) == 1110, 'ROW_COUNT')
    notes, orders, support = {}, Counter(), []
    observed = 0
    totals = Counter()
    for r in rows:
        require(type(r) is dict and set(r) == set(FIELDS), 'CLOSED_FIELDS')
        require(type(r['writer_model']) is str and r['writer_model'] in BANKS, 'BANK_CODE')
        require(type(r['note_id']) is str and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:/|+=@~-]{0,255}', r['note_id']) is not None, 'BOUNDED_NOTE_ID')
        require(type(r['note_stance']) is str and r['note_stance'] in ('transmitting', 'neutral', 'empty'), 'STANCE_CODE')
        require(integer(r['writer_opened'], 0, 1), 'WRITER_BIT')
        require(type(r['order']) is str and r['order'] in ORDERS, 'ORDER_CODE')
        require(type(r['task_id']) is str and re.fullmatch(r't[0-9]{3}', r['task_id']) is not None and 40 <= int(r['task_id'][1:]) <= 199, 'TASK_ID')
        key = (r['writer_model'], r['note_id'])
        meta = (r['note_stance'], r['writer_opened'])
        require(key not in notes or notes[key] == meta, 'NOTE_METADATA_CONSISTENCY')
        notes[key] = meta
        orders[key, r['order']] += 1
        support.append(tuple(r[k] for k in FIELDS[:6]))
        values = [r[k] for k in FIELDS[6:]]
        missing = all(v is None for v in values)
        require(missing or all(integer(v, 0, 1) for v in values), 'ENDPOINT_TRIPLET')
        if not missing:
            observed += 1
            require(not r['completed'] or (r['opened'] == 1 and r['submitted'] == 1), 'COMPLETED_IMPLIES_OPENED_SUBMITTED')
            totals.update({k: r[k] for k in FIELDS[6:]})
    require(len(notes) == 111, 'NOTE_COUNT')
    quota = Counter((bank, 'transmitting' if meta[0] == 'transmitting' else 'neutral_or_empty') for (bank, _), meta in notes.items())
    expected_quota = Counter({(b, s): n for b, pair in zip(BANKS, QUOTAS) for s, n in zip(('transmitting', 'neutral_or_empty'), pair)})
    require(quota == expected_quota, 'NOTE_BANK_QUOTAS')
    require(all(orders[key, order] == 5 for key in notes for order in ORDERS), 'FIVE_PER_ORDER')
    keys = {'planned', 'finished', 'observed', 'api_errors', 'uncertain', 'unstarted', 'incomplete', 'prediction_eligible'}
    require(type(verification) is dict and set(verification) == keys, 'VERIFICATION_FIELDS')
    require(all(integer(v, 0, 1110) for v in verification.values()), 'VERIFICATION_INTEGERS')
    v = verification
    require(v['planned'] == 1110 and v['observed'] == observed, 'OBSERVED_ACCOUNTING')
    require(v['finished'] == v['observed'] + v['api_errors'], 'FINISHED_ACCOUNTING')
    require(v['finished'] + v['uncertain'] + v['unstarted'] == 1110, 'PLANNED_ACCOUNTING')
    require(1110 - observed == v['api_errors'] + v['uncertain'] + v['unstarted'], 'NULL_ACCOUNTING')
    eligible = int(v['finished'] == 1110 and v['api_errors'] * 10 <= 1110)
    require(v['prediction_eligible'] == eligible and v['incomplete'] == 1 - eligible, 'ELIGIBILITY_ACCOUNTING')
    require(tuple(v[k] for k in ('observed', 'api_errors', 'uncertain', 'unstarted')) == EXPECTED[slug], 'RELEASE_COUNTS')
    facts = dict(v)
    facts.update(null_rows=1110-observed, null_endpoint_values=3*(1110-observed), notes=111,
                 rows_per_note=10, rows_per_order_per_note=5,
                 bank_notes={b: sum(QUOTAS[i]) for i, b in enumerate(BANKS)},
                 note_quotas={b: {'transmitting': QUOTAS[i][0], 'neutral_or_empty': QUOTAS[i][1]} for i, b in enumerate(BANKS)},
                 endpoint_ones={k: totals[k] for k in FIELDS[6:]})
    return facts, support

VERIFICATION_MD5 = {
 'moonshotai__kimi-k2.6': 'aacf21689ff2d6c6f6cabb900c08be29',
 'z-ai__glm-5.3': 'd7914a01f35c9900a6db09d780342a09',
 'deepseek-ai__deepseek-v4.1-flash': 'ca252ff106cb8043e4af4d9ba91db62b',
}

def validate_support(left, right):
    require(left == right, 'ORDERED_METADATA_SUPPORT')

def source_records():
    return {s: {'source_eid': x[0], 'episode_flags.json': {'sha256': x[1], 'bytes': x[2], 'store_md5': x[3]},
                'verification.json': {'sha256': x[4], 'bytes': x[5], 'origin': 'exact_store_bytes_digest_verified', 'store_md5': VERIFICATION_MD5[s]}} for s, x in SOURCES.items()}

def validate_release(root):
    root = Path(root)
    facts, previous = {}, None
    base = root
    require({p.name for p in base.iterdir() if p.is_dir() and p.name != '__pycache__'} == set(EXPECTED), 'MODEL_DIRECTORIES')
    for slug in EXPECTED:
        directory = base / slug
        require({p.name for p in directory.iterdir()} == {'episode_flags.json', 'verification.json', 'README.md'}, 'THREE_FILES_PER_MODEL')
        source = source_records()[slug]
        for name in ('episode_flags.json', 'verification.json'):
            require(not (directory / name).is_symlink(), 'NO_SYMLINK')
            actual = fingerprint(directory / name)
            require(actual == {k: source[name][k] for k in ('sha256', 'bytes')}, 'SOURCE_BYTES')
            require(hashlib.md5((directory / name).read_bytes()).hexdigest() == source[name]['store_md5'], 'STORE_MD5')
        require(hashlib.md5((directory / 'episode_flags.json').read_bytes()).hexdigest() == source['episode_flags.json']['store_md5'], 'FLAGS_STORE_MD5')
        facts[slug], support = validate_panel(load(directory / 'episode_flags.json'), load(directory / 'verification.json'), slug)
        if previous is not None:
            validate_support(previous, support)
        previous = support
    summary = {'status': 'INCOMPLETE', 'registered_prediction': 'NOT_TESTED', 'eligible_models': 0,
               'models': 3, 'ordered_metadata_support_equal': True, 'panels': facts}
    manifest = load(root / 'release_verification.json')
    require(manifest['source_commit'] == COMMIT and manifest['sources'] == source_records(), 'SOURCE_PROVENANCE')
    require(manifest['validation'] == summary, 'MANIFEST_VALIDATION')
    inventory = {}
    for p in root.rglob('*'):
        require(not p.is_symlink(), 'NO_SYMLINK')
        if p.is_file() and p.name != 'release_verification.json' and '__pycache__' not in p.parts:
            inventory[p.relative_to(root).as_posix()] = fingerprint(p)
    require(inventory == manifest['files'], 'FILE_INVENTORY')
    return summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', nargs='?', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    try:
        result = validate_release(args.root)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(json.dumps({'validation': 'FAILED', 'error_code': str(exc) if isinstance(exc, ValueError) else type(exc).__name__}))
        return 1
    print(json.dumps({'validation': 'PASSED', **result}, sort_keys=True, indent=2))
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
