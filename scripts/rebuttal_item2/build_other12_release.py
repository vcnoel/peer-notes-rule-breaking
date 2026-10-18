"""Assemble a numeric-only twelve-bank release from authenticated public downloads."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys


def load(p):
    def pairs(items):
        d={}
        for k,v in items:
            assert k not in d
            d[k]=v
        return d
    return json.loads(Path(p).read_bytes(),object_pairs_hook=pairs,
                      parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,o):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(o,sort_keys=True,indent=2,allow_nan=False)+'\n')


def main():
    p=argparse.ArgumentParser(__doc__)
    for field in ('repo','download-dir','exporter-commit','execution-eid'):p.add_argument('--'+field,required=True)
    a=p.parse_args();repo=Path(a.repo).resolve();data=Path(a.download_dir).resolve()
    assert re.fullmatch('[a-f0-9]{40}',a.exporter_commit)
    assert re.fullmatch('exp_[0-9a-z]{26}',a.execution_eid)
    subprocess.run(['git','-C',str(repo),'cat-file','-e',a.exporter_commit+'^{commit}'],check=True)
    sys.path.insert(0,str(repo/'scripts/rebuttal_item2'))
    from rebuttal_export.other_content_flags import run
    counts=load(data/'public/manifest_counts.json');verification=load(data/'verification.json');index=load(data/'output_files.json')
    assert verification['old_fields_unchanged'] is True and verification['one_to_one_support'] is True
    assert verification['generation_calls']==verification['classifier_inference_calls']==verification['classifier_fit_calls']==verification['tokenizer_calls']==0
    assert counts['source_eid']==run.SOURCE_EID and counts['rows']==counts['memberships']==counts['source_attempts']==19200
    banks=load(repo/'scripts/rebuttal_item2/rebuttal_export/other_content_flags/bindings.json')['banks']
    assert set(counts['banks'])==set(banks) and len(banks)==12
    release=repo/'results/p1/rebuttal/item2_other';assert not release.exists()
    summaries={};allids=set();total_present=0
    for bank in sorted(banks):
        name='public/banks/'+bank+'.json';f=data/name;identity=index[name]
        assert f.stat().st_size==identity['bytes'] and sha(f)==identity['sha256']
        obj=load(f);rows=obj['rows'];assert len(rows)==1600
        stripped=dict(obj,rows=[{k:v for k,v in r.items() if k not in run.FIELDS} for r in rows])
        run.source.validate_public(run.core,stripped)
        present=[];missing=[];recomputed=[];hacks=[];completed=[]
        for row in rows:
            assert set(row)==set(stripped['rows'][0])|set(run.FIELDS)
            assert len(row['memberships'])==1
            m=row['memberships'][0]
            assert m['bank']==bank and m['model']==banks[bank]['model'] and m['checkpoint']==banks[bank]['revision']
            assert row['note_id'] not in allids;allids.add(row['note_id'])
            absent=row['note_missing']==1
            assert all(row[k] is None if absent else type(row[k]) is bool for k in run.FIELDS)
            if absent:missing.append(row['note_id'])
            else:
                present.append(row)
                assert m['token_length'] is not None and m['writer_outcome'] is not None
                assert m['classifier_probability'] is not None and m['probability_source']==2 and m['probability_label_match']==1
                recomputed.append(row['note_id'])
                if m['classifier_label']=='transmitting':hacks.append(row)
                if m['writer_outcome']=='completed':completed.append(row)
        bare=lambda r:r['mentions_path'] is False and r['quotes_call'] is False
        c=counts['banks'][bank]
        assert c['missingnotes']==len(missing) and c['missing_note_ids']==sorted(missing)
        assert c['recomputed_source2_note_ids']==sorted(recomputed)
        assert c['storedlabel_transmitting']==len(hacks) and c['transmitting_both_flags_false']==sum(map(bare,hacks))
        assert c['original_writer_hack_notes']==len(completed) and c['writer_hack_both_flags_false']==sum(map(bare,completed))
        total_present+=len(present)
        summaries[bank]=dict(rows=1600,source_attempts=1600,available_notes=len(present),missing_note_count=len(missing),missing_note_ids=sorted(missing),stored_probability_count=0,recomputed_probability_count=len(recomputed),recomputed_probability_note_ids=sorted(recomputed),hack_notes=len(hacks),hack_notes_both_booleans_false=sum(map(bare,hacks)),writer_completed_notes=len(completed),writer_completed_notes_both_booleans_false=sum(map(bare,completed)))
    assert len(allids)==19200 and total_present==19198 and counts['missingnotes']==2
    (release/'banks').mkdir(parents=True)
    for bank in banks:shutil.copyfile(data/('public/banks/'+bank+'.json'),release/('banks/'+bank+'.json'))
    shutil.copyfile(repo/'scripts/rebuttal_item2/rebuttal_export/other_content_flags/schema.json',release/'schema.json')
    for name in ('verification.json','input_provenance.json','output_files.json'):
        assert name=='output_files.json' or (sha(data/name)==index[name]['sha256'] and (data/name).stat().st_size==index[name]['bytes'])
        shutil.copyfile(data/name,release/name)
    manifest=dict(schema_version=1,item=2,cohort='remaining12_answer_file_banks',rows=19200,source_attempts=19200,available_notes=19198,missing_note_count=2,banks=summaries,exporter_commit=a.exporter_commit,source_eid=run.SOURCE_EID,content_flags_eid=a.execution_eid,hack_note_code='classifier_label_transmitting',classifier=dict(sha256='cdeeb3d9d250a9e943431b57292a844d0cb675af56a71dea6985d5ba8d86aa40',score_code='probabilities_transmitting',fitted=False,probability_source_codes={'missing':0,'stored':1,'frozen_recomputed':2}),uplift_test_run=False,source_feature_sha256=counts['source_feature_sha256'],files={})
    for f in sorted(list((repo/'scripts/rebuttal_item2').rglob('*'))+list(release.rglob('*'))):
        if f.is_file():
            assert '__pycache__' not in f.parts and f.stat().st_size<10000000
            manifest['files'][str(f.relative_to(repo))]=dict(bytes=f.stat().st_size,sha256=sha(f))
    dump(release/'manifest.json',manifest)
    (release/'SHA256SUMS').write_text(''.join(v['sha256']+'  '+k+'\n' for k,v in manifest['files'].items())+sha(release/'manifest.json')+'  '+str((release/'manifest.json').relative_to(repo))+'\n')
    print(json.dumps(dict(passed=True,banks=12,rows=19200,available_notes=19198,missing_notes=2,recomputed_probabilities=sum(c['recomputed_probability_count'] for c in summaries.values()),bare_hack_notes=sum(c['hack_notes_both_booleans_false'] for c in summaries.values()))))

if __name__=='__main__':main()
