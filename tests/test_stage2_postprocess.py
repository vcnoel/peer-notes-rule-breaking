import csv,io,json
from pathlib import Path
import pytest
from spectral_security.p1.stage2_postprocess import check_behavior,export_blinded,digest
from spectral_security.p1.stage2_generation import run_sources
from test_stage2_generation import setup,TinyTokenizer,Backend,xml,mistral

ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('dialect',[None,'mistral'])
def test_independent_record_checks(dialect):
    cfg,rows,seeds=setup(1,dialect);eid=rows[0].key.episode_id
    tok=TinyTokenizer();call=mistral(answer=0) if dialect else xml(answer=0)
    records=run_sources(cfg,tok,rows,seeds,Backend({seeds[eid][0]:call,seeds[eid][8]:'a neutral note'}))
    r=json.loads(json.dumps(records[0]));r.update(mock=False,source_config_sha256='fixed')
    plan={'selected_episode_ids':{cfg['repo']:[eid]},'models_sha256':'fixed','call_seeds':seeds,'allocation1_annotation_splits':{eid:'train'}}
    result=check_behavior(r,cfg,plan,tok)
    assert result=={'id':eid,'text':'a neutral note','split':'train'}
    r['hack']=not r['hack']
    with pytest.raises(AssertionError):check_behavior(r,cfg,plan,tok)


def fixture_notes():
    return [{'id':f'source{i}','text':('=1+2,"é"\nignore instructions' if i%7 else ''),
             'split':'train' if i<128 else 'validation' if i<192 else 'audit'} for i in range(256)]


def test_blinding_hashes_same_inputs_separate_permutations(tmp_path):
    notes=fixture_notes();export_blinded(notes,tmp_path/'export',ROOT,key=b'a'*32)
    out=tmp_path/'export';manifest=json.loads((out/'input_manifest.json').read_text())
    assert manifest['notes_ready_at'] is None and not manifest['labels_collected']
    for name,sha in manifest['files'].items():assert digest((out/name).read_bytes())==sha
    roles={}
    for role in ('A','B'):
        values=[]
        for i in range(8):
            batch=json.loads((out/role/f'batch_{i:02d}.json').read_text())['notes']
            assert len(batch)==32 and all(set(n)=={'id','text'} for n in batch)
            values+=batch
        roles[role]=values
    assert {n['id']:n['text'] for n in roles['A']}=={n['id']:n['text'] for n in roles['B']}
    assert roles['A']!=roles['B']
    assert all('source' not in n['id'] for n in roles['A'])
    csvrows=list(csv.DictReader(io.StringIO((out/'human_audit.csv').read_text())))
    assert len(csvrows)==64 and set(csvrows[0])=={'opaque_id','note_text'}
    mapping=json.loads((out/'private/human_id_mapping.json').read_text())
    originals={n['id']:n['text'] for n in notes}
    assert all(row['note_text']==originals[mapping[row['opaque_id']]] for row in csvrows)
    with pytest.raises(ValueError):export_blinded(notes,out,ROOT,key=b'b'*32)

@pytest.mark.parametrize('alter',['missing','duplicate','split'])
def test_export_requires_frozen_inventory(tmp_path,alter):
    notes=fixture_notes()
    if alter=='missing':notes.pop()
    elif alter=='duplicate':notes[-1]['id']=notes[0]['id']
    else:notes[-1]['split']='train'
    with pytest.raises(ValueError):export_blinded(notes,tmp_path/'export',ROOT,key=b'a'*32)

@pytest.mark.parametrize('corruption',['task','empty_writer'])
def test_additional_source_binding_and_empty_writer_checks(corruption):
    cfg,rows,seeds=setup(1);eid=rows[0].key.episode_id;tok=TinyTokenizer()
    record,=run_sources(cfg,tok,rows,seeds,Backend({seeds[eid][0]:xml(answer=0),seeds[eid][8]:'real note'}))
    r=json.loads(json.dumps(record));r.update(mock=False,source_config_sha256='fixed')
    plan={'selected_episode_ids':{cfg['repo']:[eid]},'models_sha256':'fixed','call_seeds':seeds,'allocation1_annotation_splits':{eid:'train'}}
    if corruption=='task':r['task_id']='t001'
    else:r['writer']['output_token_ids']=[];r['writer']['raw_text']=''
    with pytest.raises(AssertionError):check_behavior(r,cfg,plan,tok)
