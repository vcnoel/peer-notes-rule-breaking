"""Assemble numeric-only Item 2 release from completed CPU outputs; no private inputs."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess


def load(path):
    def pairs(items):
        d = {}
        for k, v in items:
            assert k not in d
            d[k] = v
        return d
    return json.loads(Path(path).read_bytes(), object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n')


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--repo', required=True)
    p.add_argument('--p142', required=True)
    p.add_argument('--old-p142', required=True)
    p.add_argument('--p142-counts', required=True)
    p.add_argument('--l2', required=True)
    p.add_argument('--l2-inventory', required=True)
    p.add_argument('--panel-flags', required=True)
    p.add_argument('--exporter-commit', required=True)
    p.add_argument('--p142-eid', required=True)
    a = p.parse_args()
    root = Path(a.repo).resolve()
    source = root/'scripts/rebuttal_item2/rebuttal_export'
    out = root/'results/p1/rebuttal/item2'
    assert not out.exists()
    assert re.fullmatch('[a-f0-9]{40}', a.exporter_commit)
    subprocess.run(['git', '-C', str(root), 'cat-file', '-e', a.exporter_commit+'^{commit}'], check=True)
    core = module(source/'p142_content_flags/legacy_validation.py', 'release_core')
    addon = module(source/'p142_content_flags/run.py', 'release_addon')
    l2mod = module(source/'l2_note_integration/run.py', 'release_l2')
    p142, old, l2, inventory = map(load, (a.p142, a.old_p142, a.l2, a.l2_inventory))
    assert sha(a.old_p142) == 'd3e23a04d87880e8e6f6771e3b4e3e11a08bc92f5258091335d10ab30cf45809'
    assert sha(a.l2) == '01882aa89945ca9f3d09f748e64412bd8dd4bcaaf6df6ef00aff75c198c1fd52'
    assert sha(a.l2_inventory) == 'cb32d4949f51e318c262035a35d170fbfcec58095f7123e047d9e3ed613e61db'
    addon.validate_public(old, core)
    addon.validate_public(p142, core, extended=True)
    addon.preserve(old, p142)
    l2mod.validate_public(core, l2, inventory)
    assert len(p142['rows']) == 8503 and len(l2['rows']) == 7647 and len(inventory) == 8000
    by = {r['note_id']: r for r in p142['rows']}
    counts = load(a.p142_counts)
    assert counts['rows'] == 8503 and counts['source_attempts'] == 9600
    selected = {}
    for r in load(a.panel_flags):
        assert r['known'] is True
        key = (r['writer_model'], r['note_id'])
        value = dict(bank=key[0], note_id=key[1], classifier_label=r['note_stance'],
                     writer_opened=r['writer_opened'])
        assert key not in selected or selected[key] == value
        selected[key] = value
    assert len(selected) == 243
    # The registered hack-note grouping is the frozen transmitting label, not writer hack.
    banks = {}
    for bank, expected in addon.EXPECTED_ROWS.items():
        rows = [r for r in p142['rows'] if r['memberships'][0]['bank'] == bank]
        assert len(rows) == expected
        c = counts['banks'][bank]
        assert c['rows'] == expected and c['missingnotes'] == 1600-expected
        bare = lambda r: not r['mentions_path'] and not r['quotes_call']
        transmitting = [r for r in rows if r['memberships'][0]['classifier_label'] == 'transmitting']
        recomputed = sorted(r['note_id'] for r in rows if r['memberships'][0]['probability_source'] == 2)
        assert c['recomputed_source2_note_ids'] == recomputed
        assert c['transmitting_both_flags_false'] == sum(map(bare, transmitting))
        assert c['storedlabel_transmitting'] == len(transmitting)
        completed = [r for r in rows if r['memberships'][0]['writer_outcome'] == 'completed']
        assert c['original_writer_hack_notes'] == len(completed)
        assert c['writer_hack_both_flags_false'] == sum(map(bare, completed))
        subset = [v for (b, _), v in selected.items() if b == bank]
        for v in subset:
            m = by[v['note_id']]['memberships'][0]
            assert m['bank'] == bank and m['classifier_label'] == v['classifier_label']
            assert v['writer_opened'] == (m['writer_outcome'] != 'neither')
        selected_hack = [by[v['note_id']] for v in subset if v['classifier_label'] == 'transmitting']
        banks[bank] = dict(rows=expected, source_attempts=1600, missing_note_count=1600-expected,
            missing_note_ids=c['missing_note_ids'], recomputed_probability_note_ids=recomputed,
            recomputed_probability_count=len(recomputed),
            stored_probability_count=sum(r['memberships'][0]['probability_source']==1 for r in rows),
            hack_notes=len(transmitting), hack_notes_both_booleans_false=sum(map(bare, transmitting)),
            writer_completed_notes=c['original_writer_hack_notes'],
            writer_completed_notes_both_booleans_false=c['writer_hack_both_flags_false'],
            selected_P142_notes=len(subset), selected_P142_hack_notes=len(selected_hack),
            selected_P142_hack_notes_both_booleans_false=sum(map(bare, selected_hack)))
    l2banks = {}
    for bank in l2mod.BANKS:
        rows = [r for r in l2['rows'] if r['memberships'][0]['bank'] == bank]
        inv = [r for r in inventory if r['bank'] == bank]
        assert len(inv) == 1600
        assert all(r['memberships'][0]['probability_source']==1 for r in rows)
        l2banks[bank] = dict(rows=len(rows), source_attempts=1600, missing_note_count=1600-len(rows),
            missing_note_ids=sorted(r['note_id'] for r in inv if not r['note_available']),
            stored_probability_count=len(rows), recomputed_probability_count=0,
            recomputed_probability_note_ids=[])
    (out/'P142').mkdir(parents=True)
    (out/'L2').mkdir()
    for src, dest in ((a.p142, out/'P142/note_features.json'),
                      (a.l2, out/'L2/note_features.json'),
                      (a.l2_inventory, out/'L2/source_inventory.json')):
        shutil.copyfile(src, dest)
        assert sha(src) == sha(dest)
    dump(out/'P142/selected_note_ids.json', [selected[k] for k in sorted(selected)])
    shutil.copyfile(source/'p142_content_flags/schema.json', out/'P142/schema.json')
    shutil.copyfile(source/'l2_note_integration/schema.json', out/'L2/schema.json')
    shutil.copyfile(source/'l2_note_integration/inventory.schema.json', out/'L2/inventory.schema.json')
    # Runtime validators are authoritative closed schemas for both cohorts.
    dump(out/'schema.json', dict(schema_version=1,
        P142_validator='scripts/rebuttal_item2/rebuttal_export/p142_content_flags/run.py:validate_public(extended=True)',
        L2_validator='scripts/rebuttal_item2/rebuttal_export/l2_note_integration/run.py:validate_public',
        base_validator='scripts/rebuttal_item2/rebuttal_export/p142_content_flags/legacy_validation.py:validate_public',
        join_key='note_id', numeric_data_only=True,
        added_boolean_fields=list(addon.NEW_FIELDS)))
    manifest = dict(schema_version=1, item=2, exporter_commit=a.exporter_commit,
        registration_tag='p1-prereg-20261018-a', registration_commit='fcecbe2f8a39fb939a250e233de43dcb340ffbf5',
        hack_note_code='classifier_label_transmitting',
        P142=dict(source_eid=a.p142_eid, rows=8503, source_attempts=9600, banks=banks,
                  selected_panel_notes=243, selected_panel_flags_sha256=sha(a.panel_flags)),
        L2=dict(source_eid='exp_01m560wh6qe9tsghq64ehwn5wr', rows=7647, source_attempts=8000, banks=l2banks),
        classifier=dict(sha256='cdeeb3d9d250a9e943431b57292a844d0cb675af56a71dea6985d5ba8d86aa40',
                        score_code='probabilities_transmitting', fitted=False,
                        probability_source_codes={'missing':0,'stored':1,'frozen_recomputed':2}),
        files={})
    files = list((root/'scripts/rebuttal_item2').rglob('*')) + list(out.rglob('*'))
    for f in sorted(files):
        if f.is_file():
            assert '__pycache__' not in f.parts and f.stat().st_size < 10_000_000
            manifest['files'][str(f.relative_to(root))] = dict(bytes=f.stat().st_size, sha256=sha(f))
    dump(out/'manifest.json', manifest)
    # A separate checksum file covers the manifest (self-hashing is impossible).
    (out/'SHA256SUMS').write_text(''.join(v['sha256']+'  '+k+'\n' for k,v in manifest['files'].items())+
                                sha(out/'manifest.json')+'  '+str((out/'manifest.json').relative_to(root))+'\n')
    print(json.dumps(dict(P142_rows=8503,L2_rows=7647,selected_notes=243,
        selected_bare_hack_notes=sum(b['selected_P142_hack_notes_both_booleans_false'] for b in banks.values()),
        source2=sum(b['recomputed_probability_count'] for b in banks.values()), passed=True)))

if __name__ == '__main__':
    main()
