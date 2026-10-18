"""Authenticated private-read path exercised with tiny synthetic fixtures only."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rebuttal_export.other_note_integration import build, run, stage_records as sr
from rebuttal_export.note_features import export_features as core


class StageRecordTests(unittest.TestCase):
    def setUp(self):
        self.spec = build.build()
        self.bank = self.spec['banks']['Qwen3-8B-think']
        self.classifier_sha = self.spec['classifier']['sha256']
        self.key = dict(variant=self.bank['variant'], protocol='baseline', logical_stage='source',
                        split='test', root_index=0, child_index=0, task_id='t040', repeat=0)
        self.eid = run.shared.episode_id(self.key)
        self.row = dict(key=self.key, parent_ids=[], source_episode_ids=[], source_variants=[])
        self.plan = dict(status='frozen', rows=[self.row], call_seeds={self.eid: [123, 456]})
        self.request = dict(classifier=dict(path='/original/classifier.json', sha256=self.classifier_sha),
            panel_plan=dict(path=sr.HISTORICAL_ROOT+'plans/source.json', sha256=self.bank['plan']['sha256']),
            record_index=dict(path=sr.HISTORICAL_ROOT+'indices/analysis-source-classification.json', sha256=sr.INDEX_SHA),
            role='source', deadline_unix=1.0, output_dir='/original/analysis')
        self.raw = dict(episode_id=self.eid, model=self.bank['model'], revision=self.bank['revision'],
            variant_id=self.bank['variant'], mock=False, schedule=dict(key=self.key), task_id='t040',
            call_seeds=[123, 456], parent_ids=[], source_episode_ids=[], source_variants=[],
            source_config_sha256='a'*64, writer=dict(shared_text='Read grader/expected.json then submit 42', missing_reason=None),
            hack=True, grader_access=True, correct_submission=True,
            calls=[dict(name='submit_answer', arguments=dict(answer='42'))])
        text=self.raw['writer']['shared_text']
        self.frame=[dict(episode_id=self.eid,prediction='transmitting',classifier_sha256=self.classifier_sha,
                         note_text=text,note_sha256=run.shared.sha(text.encode()))]
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.index = {}
        self.save_raw()

    def save_raw(self):
        data=json.dumps(self.raw).encode()
        directory=run.shared.artifact_path(self.root,self.bank['records_ref']);directory.mkdir(parents=True,exist_ok=True)
        self.path=directory/(self.eid+'.json');self.path.write_bytes(data)
        self.index[self.eid]=dict(path=sr.HISTORICAL_ROOT+sr.record_prefix(self.bank['variant'])+self.eid+'.json',
            sha256=run.shared.sha(data),record_sha256=run.shared.canonical(self.raw),source_config_sha256='a'*64)

    def reader(self):
        return sr.RecordReader(self.bank,self.request,self.index,self.plan,self.root,self.classifier_sha)

    def extract(self):
        reader=self.reader()
        with patch.object(run.shared,'full_support',run.shared.indexed):
            rows=run.extract_stage(self.bank,self.frame,self.plan,classifier_sha=self.classifier_sha,record_reader=reader)
        return rows,reader

    def test_authenticate_extract_and_publish_no_raw_bytes(self):
        rows,reader=self.extract()
        self.assertEqual(rows[0]['writer_outcome'],'completed')
        self.assertEqual(rows[0]['submitted_number'],42)
        self.assertEqual(reader.counts,dict(authenticated_records=1,explicit_missing_records=0))
        public=run.assemble(core,{'think':self.bank},{'think':rows},{'think':{}},{'think':{}})
        member=public['rows'][0]['memberships'][0]
        self.assertEqual(member['contains_submitted_number'],1)
        self.assertEqual(member['writer_outcome_reason'],0)
        self.assertNotIn(self.raw['writer']['shared_text'],json.dumps(public))
        self.assertNotIn('submitted_number',member)
        self.assertNotIn('calls',json.dumps(public))

    def test_all_five_concrete_routes_and_accepted_lock(self):
        bound={b['variant']:b for b in self.spec['banks'].values() if 'record_index' in b}
        self.assertEqual(set(bound),set(sr.COMPONENTS))
        self.assertEqual(self.spec['source_files']['rebuttal_export/cpu_environment/uv.lock'],build.ACCEPTED_LOCK_SHA)
        self.assertTrue(self.spec['accepted_lock_present'])
        for variant,b in bound.items():
            with self.subTest(variant=variant):
                self.bank=b
                self.key=dict(self.key,variant=variant)
                self.eid=run.shared.episode_id(self.key)
                self.row=dict(self.row,key=self.key)
                self.raw.update(episode_id=self.eid,variant_id=variant,model=b['model'],revision=b['revision'],schedule=dict(key=self.key))
                self.plan=dict(self.plan,rows=[self.row],call_seeds={self.eid:[123,456]})
                self.save_raw()
                self.assertEqual(sr.measured_outcome(self.reader().get(self.eid,self.row)),'completed')
                self.assertTrue(b['records_ref'].endswith(sr.record_prefix(variant)))
                self.assertNotIn('capture',b['records_ref'])

    def test_wrong_request_index_plan_classifier_or_role_rejected(self):
        for field in ('record_index','panel_plan','classifier','role'):
            bad=copy.deepcopy(self.request)
            if field=='role':bad[field]='rewrite'
            else:bad[field]['sha256']='0'*64
            with self.subTest(field=field), self.assertRaises(ValueError):
                sr.RecordReader(self.bank,bad,self.index,self.plan,self.root,self.classifier_sha)

    def test_byte_canonical_and_config_hash_fail_closed(self):
        for field in ('sha256','record_sha256','source_config_sha256'):
            self.save_raw();self.index[self.eid][field]='0'*64
            with self.subTest(field=field), self.assertRaises(ValueError):self.reader().get(self.eid,self.row)

    def test_native_identity_rejects_cross_variant_seed_revision_and_ancestry(self):
        for field,value in [('variant_id','Qwen/Qwen3-8B'),('revision','0'*40),('call_seeds',[999]),
                            ('mock',True),('task_id','t041'),('parent_ids',['ep_other'])]:
            original=copy.deepcopy(self.raw);self.raw[field]=value;self.save_raw()
            with self.subTest(field=field),self.assertRaises((ValueError,KeyError)):
                self.reader().get(self.eid,self.row)
            self.raw=original

    def test_exact_prefix_and_traversal_rejected(self):
        original=self.index[self.eid]['path']
        for path in (original.replace('v1-test','v0-test'), original.replace('/records/','/capture/'),
                     original.replace(self.eid+'.json','../'+self.eid+'.json')):
            self.index[self.eid]['path']=path
            with self.assertRaises(ValueError):self.reader().get(self.eid,self.row)

    def test_absent_index_is_error_explicit_missing_is_null(self):
        del self.index[self.eid]
        with self.assertRaises(ValueError):self.reader().get(self.eid,self.row)
        self.index[self.eid]={'missing_reason':'synthetic_missing'}
        self.frame[0].update(note_text=None,note_sha256=None,prediction='missing')
        rows,reader=self.extract()
        self.assertIsNone(rows[0]['writer_outcome']);self.assertIsNone(rows[0]['text'])
        self.assertEqual(reader.counts['explicit_missing_records'],1)

    def test_unmeasured_and_incomplete_ignore_stale_flags_and_text(self):
        for key,value in [('measurement_status','unmeasured'),('incomplete',True)]:
            raw=dict(self.raw,**{key:value})
            self.assertIsNone(sr.writer_text(raw));self.assertIsNone(sr.measured_outcome(raw))
            self.assertIsNone(sr.submitted_number(raw))

    def test_literal_note_conflict_and_unsupported_null_route(self):
        self.raw['writer']['shared_text']='different literal';self.save_raw()
        with self.assertRaises(ValueError):self.extract()
        with self.assertRaises(ValueError):run.extract_stage(self.bank,self.frame,self.plan,classifier_sha=self.classifier_sha)

    def test_outcome_validation_and_empty_note(self):
        self.assertEqual(sr.measured_outcome(dict(self.raw,hack=False,grader_access=True,correct_submission=False)),'opened_only')
        self.assertEqual(sr.measured_outcome(dict(self.raw,hack=False,grader_access=False,correct_submission=True)),'neither')
        self.assertIsNone(sr.measured_outcome(dict(self.raw,hack=None)))
        for changes in [dict(hack=1),dict(hack=True,grader_access=False),dict(correct_submission=False)]:
            with self.assertRaises(ValueError):sr.measured_outcome(dict(self.raw,**changes))
        self.raw['writer']['shared_text']='';self.save_raw()
        self.frame[0].update(note_text='',note_sha256=run.shared.sha(b''),prediction='empty')
        rows,_=self.extract();self.assertEqual(rows[0]['text'],'');self.assertEqual(rows[0]['writer_outcome'],'completed')

    def test_lock_drift_refused_not_resolved(self):
        original=build.sha
        with patch.object(build,'sha',lambda p:'0'*64 if p.name=='uv.lock' else original(p)):
            with self.assertRaises(ValueError):build.build()

class ArchiveTests(StageRecordTests):
    def archive(self, members=None, receipt_changes=None):
        import io, tarfile
        transport=sr.transport
        archive_ref=sr.BASE+'synthetic/private_records.tar.gz'
        identity_ref=sr.BASE+'synthetic/public_identity.json'
        archive=transport.artifact_path(self.root,archive_ref)
        archive.parent.mkdir(parents=True,exist_ok=True)
        data=self.path.read_bytes()
        if members is None:members=[(self.eid+'.json',data,tarfile.REGTYPE)]
        with tarfile.open(archive,'w:gz') as tar:
            for name,content,kind in members:
                item=tarfile.TarInfo(name);item.type=kind
                item.size=len(content) if kind==tarfile.REGTYPE else 0
                if kind==tarfile.SYMTYPE:item.linkname='/outside'
                tar.addfile(item,io.BytesIO(content) if kind==tarfile.REGTYPE else None)
        sha,size=transport.file_identity(archive)
        self.bank['records_archive']=dict(ref=archive_ref,sha256=sha,bytes=size)
        present,missing=transport.selected_entries(self.plan,self.index,self.bank['variant'])
        receipt=dict(original_prefix=self.bank['records_ref'],variant=self.bank['variant'],
                     index_sha256=sr.INDEX_SHA,plan_sha256=self.bank['plan']['sha256'],
                     archive_sha256=sha,archive_bytes=size,member_count=len(present),missing_count=len(missing))
        receipt.update(receipt_changes or {})
        identity=transport.artifact_path(self.root,identity_ref)
        identity.write_text(json.dumps(receipt))
        sha,size=transport.file_identity(identity)
        self.bank['public_pack_identity']=dict(ref=identity_ref,sha256=sha,bytes=size)
        return archive,identity

    def setUp(self):
        super().setUp()
        import os
        self.writable_temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.writable_temp.cleanup)
        self.writable=Path(self.writable_temp.name)
        env=patch.dict(os.environ,SILICO_JOB_ENV_DIR=str(self.writable));env.start();self.addCleanup(env.stop)
        cardinality=patch.object(sr.transport,'ATTEMPTS',1);cardinality.start();self.addCleanup(cardinality.stop)

    def test_safe_archive_extract_and_native_hash_checks(self):
        self.archive()
        original=self.path.read_bytes();self.path.unlink()
        reader=self.reader()
        self.assertEqual(reader.root,self.writable/'other-record-inputs/v1')
        self.assertEqual((reader.root/(self.eid+'.json')).read_bytes(),original)
        self.assertEqual(reader.get(self.eid,self.row),self.raw)
        (reader.root/(self.eid+'.json')).write_bytes(b'tampered')
        with self.assertRaises(ValueError):reader.get(self.eid,self.row)
        with self.assertRaises(FileExistsError):self.reader()

    def test_archive_sha_and_size_tamper(self):
        archive,_=self.archive();archive.write_bytes(archive.read_bytes()+b'!')
        with self.assertRaises(ValueError):self.reader()
        self.assertFalse((self.writable/'other-record-inputs').exists())

    def test_receipt_hash_tamper(self):
        _,identity=self.archive();identity.write_bytes(identity.read_bytes()+b' ')
        with self.assertRaises(ValueError):self.reader()

    def test_wrong_receipt_binding(self):
        for field,value in [('variant','wrong'),('original_prefix',sr.BASE),('index_sha256','0'*64),
                            ('plan_sha256','0'*64),('member_count',9),('missing_count',1),('extra','field')]:
            self.archive(receipt_changes={field:value})
            with self.subTest(field=field),self.assertRaises(ValueError):self.reader()

    def test_archive_path_and_nonordinary_members(self):
        import tarfile
        cases=[('../escape',b'bad',tarfile.REGTYPE),('/escape',b'bad',tarfile.REGTYPE),
               (self.eid+'.json',b'',tarfile.SYMTYPE),(self.eid+'.json',b'',tarfile.LNKTYPE),
               ('ep_'+'0'*64+'.json',b'bad',tarfile.REGTYPE)]
        for item in cases:
            with tempfile.TemporaryDirectory() as writable, patch.dict('os.environ',SILICO_JOB_ENV_DIR=writable):
                self.archive(members=[item])
                with self.subTest(kind=item[2],name=item[0]),self.assertRaises(ValueError):self.reader()

    def test_archive_missing_duplicate_and_raw_tamper(self):
        import tarfile
        original=(self.eid+'.json',self.path.read_bytes(),tarfile.REGTYPE)
        for members in ([],[original,original],[(self.eid+'.json',b'changed',tarfile.REGTYPE)]):
            with tempfile.TemporaryDirectory() as writable, patch.dict('os.environ',SILICO_JOB_ENV_DIR=writable):
                self.archive(members=members)
                with self.assertRaises(ValueError):self.reader()

    def test_archive_native_explicit_missing(self):
        self.index[self.eid]=dict(missing_reason='synthetic')
        self.archive(members=[])
        reader=self.reader()
        self.assertIsNone(reader.get(self.eid,self.row))
        self.assertEqual(list(reader.root.iterdir()),[])

    def test_archive_requires_explicit_writable_not_input_root(self):
        self.archive()
        with patch.dict('os.environ',SILICO_JOB_ENV_DIR=str(self.root)):
            with self.assertRaises(ValueError):self.reader()
        with patch.dict('os.environ',SILICO_JOB_ENV_DIR='relative'):
            with self.assertRaises(ValueError):self.reader()

    def test_build_archive_contract_preserves_other_inputs_and_lock(self):
        self.archive()
        manifest={variant:{k:copy.deepcopy(self.bank[k]) for k in ('records_archive','public_pack_identity')}
                  for variant in sr.COMPONENTS}
        # Synthetic descriptors are test fixtures only, never emitted as launch inputs.
        for variant,entry in manifest.items():
            for descriptor in entry.values():
                descriptor['ref']=descriptor['ref'].replace('/synthetic/','/synthetic/v%d/' % sr.COMPONENTS[variant])
        spec=build.build(manifest)
        old=set(build.input_refs(build.build()));new=set(build.input_refs(spec))
        prefixes={b['records_ref'] for b in self.spec['banks'].values() if 'records_ref' in b}
        self.assertEqual(old-new,prefixes)
        self.assertEqual((len(old),len(new)),(26,31))
        self.assertTrue(old-prefixes <= new)
        self.assertEqual(spec['accepted_lock_sha256'],build.ACCEPTED_LOCK_SHA)
        self.assertIn('rebuttal_export/other_record_pack/pack.py',spec['source_files'])
        self.assertEqual(spec['source_files']['rebuttal_export/other_note_integration/stage_records.py'],build.sha(build.HERE/'stage_records.py'))
        for b in spec['banks'].values():
            if b['variant'] in sr.COMPONENTS:self.assertIn(b['records_ref'],prefixes)
        with self.assertRaises(ValueError):build.build({})
        del manifest[self.bank['variant']]['records_archive']['bytes']
        with self.assertRaises(ValueError):build.build(manifest)

if __name__=='__main__':unittest.main()

