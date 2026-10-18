"""Local metadata only; never resolves dependencies or submits work."""
import argparse, hashlib, json, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from rebuttal_export.other_note_integration import stage_records
ACCEPTED_LOCK_SHA='77636c1cd889c558bcab8fa60f0e10f7b23f55de2fcee3491e078b7936c05e03'
BASE='artifact://devoteam-069866/experiments/'
STAGE=('Qwen/Qwen3-8B','Qwen/Qwen3-8B+think','Qwen/Qwen3.5-27B','Qwen/Qwen3.6-35B-A3B','Qwen/Qwen3.8-27B','allenai/Olmo-3.1-32B-Instruct')
AUDITS={'google/gemma-4-12B-it':'exp_01m4ed46bkfmht1cb5nrf8mnt6','nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16':'exp_01m4ed46bkfmht1cb5nrf8mnt6','zai-org/GLM-4.7-Flash':'exp_01m4ed46bkfmht1cb5nrf8mnt6','mistralai/Magistral-Small-2509':'exp_01m4gfr15gfrzs93wrg86aky45','mistralai/Mistral-Small-3.2-24B-Instruct-2506':'exp_01m4g7pw98f6yvnjg532wm5etz','Qwen/Qwen3-Coder-Next-FP8':'exp_01m4hv2trtewcav0z9pszxffcf'}
NAMES=('Qwen3-8B','Qwen3-8B-think','Qwen3.5-27B','Qwen3.6-35B','Qwen3.8-27B','Olmo-3.1-32B','Gemma4-12B','Nemotron3.5Lightning','GLM4.7Flash','Magistral','MistralSmall3.2','Next')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def build(pack_identities=None):
 table=json.loads((ROOT/'writer_outcome_analysis/original_table.json').read_text()); reg=json.loads((ROOT/'writer_outcome_analysis/registration.json').read_text())
 pins={k:v['sha256'] for k,v in table['inputs'].items()}; pins.update(reg['input_sha256'])
 def bind(k): return dict(ref=BASE+k,sha256=pins[k])
 rows={r['variant']:r for r in table['rows']}; banks={}
 for name,variant in zip(NAMES,(*STAGE,*AUDITS)):
  r=rows[variant]; cfg=dict(repo=r['repo'],revision=r['revision'],thinking=variant.endswith('+think'),tokenizer_mode='mistral' if variant.startswith('mistralai/') else 'auto')
  b=dict(variant=variant,model=cfg['repo'],revision=cfg['revision'],cfg=cfg,source_attempts=1600)
  if variant in STAGE:
   b.update(kind='stage2b',notes=bind('exp_01m4cw3xrtfmstx9a0c5amg1zz/stage2b/analysis/source-classification/source.predictions.json'),plan=bind('exp_01m4cnxr56e7a82bk859s81epq/source_plan.json'))
   if variant=='Qwen/Qwen3.6-35B-A3B': b['gate']=bind('exp_01m4cgydj5e6ztv1zhj3st8ccb/private/gate_inputs.json')
   else: b.update(stage_records.bindings(variant))
  else:
   eid=AUDITS[variant]; k=eid+'/source_notes.json'
   notes=bind(k) if k in pins else dict(ref=BASE+k,md5='4239f8468e13eaebeedbab1067fb3b00',bytes=1172311)
   b.update(kind='audit',notes=notes,outcomes=bind(eid+'/outcomes.json'),summary=bind(eid+'/summary.json'))
   plan_pins={'Magistral':('2d1ef9ea6d03d4040a789cca23d2cae6',2467695),'MistralSmall3.2':('94108af277704a2fc625885feac4cfe9',2462962),'Next':('e5115267cd894de6a69086178aa5912b',4327680)}
   if name in plan_pins:
    md5,size=plan_pins[name];b['plan']=dict(ref=BASE+eid+'/reader_plan.json',md5=md5,bytes=size)
  banks[name]=b
 if pack_identities is not None:
  stage_records.require(type(pack_identities) is dict and set(pack_identities)==set(stage_records.COMPONENTS))
  for b in banks.values():
   if b['variant'] not in stage_records.COMPONENTS:continue
   entry=pack_identities[b['variant']]
   stage_records.require(type(entry) is dict and set(entry)=={'records_archive','public_pack_identity'})
   for descriptor in entry.values():stage_records.transport.descriptor(descriptor)
   b.update(entry)
 sources=['rebuttal_export/other_note_integration/'+p for p in ('run.py','stage_records.py','job.sh','build.py')]+['rebuttal_export/p142_note_integration/run.py','rebuttal_export/note_features/export_features.py','track1_b_next_job/g0_source/src/spectral_security/p1/stage2_stance.py','writer_outcome_analysis/original_table.json','writer_outcome_analysis/registration.json','stage2b_job/g0_source/src/spectral_security/p1/stage2b_contracts.py','stage2b_job/g0_source/src/spectral_security/p1/stage2b_protocol.py','stage2b_job/g0_source/src/spectral_security/p1/stage2b_preparation.py','track1_sibling_job/g0_source/scripts/p1_track1_sibling.py','rebuttal_export/cpu_environment/run.sh','rebuttal_export/cpu_environment/pyproject.toml','stage2b_analysis/p1_stage2b_analysis.py','stage2b_job/g0_source/scripts/p1_stage2b_controller.py']
 sources.append('rebuttal_export/other_record_pack/pack.py')
 sources.append('track1_b_next_job/g0_source/src/spectral_security/p1/track1_protocol.py')
 lock=ROOT/'rebuttal_export/cpu_environment/uv.lock'
 lock_accepted=lock.exists() and sha(lock)==ACCEPTED_LOCK_SHA
 if lock.exists() and not lock_accepted:raise ValueError('Shared lock differs from parent-accepted SHA256; no resolve permitted')
 if lock_accepted:sources.append(str(lock.relative_to(ROOT)))
 spec=dict(schema='other12-note-export-v1',banks=banks,source_files={p:sha(ROOT/p) for p in sources},core_sha256=sha(ROOT/'rebuttal_export/note_features/export_features.py'),classifier=dict(ref=BASE+'exp_01m4c6a7dxetabec5aggbcvz3e/classifier.json',sha256='cdeeb3d9d250a9e943431b57292a844d0cb675af56a71dea6985d5ba8d86aa40'),accepted_lock_present=lock_accepted,accepted_lock_sha256=ACCEPTED_LOCK_SHA)
 return spec

def input_refs(spec):
 return sorted({v['ref'] for b in spec['banks'].values() for v in b.values() if isinstance(v,dict) and 'ref' in v}|{spec['classifier']['ref']}|{b['records_ref'] for b in spec['banks'].values() if 'records_ref' in b and 'records_archive' not in b})

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--metadata-only',action='store_true');parser.add_argument('--pack-identities',type=Path);args=parser.parse_args()
 spec=build(stage_records.shared.strict(args.pack_identities.read_bytes()) if args.pack_identities else None);data=(json.dumps(spec,indent=2,sort_keys=True)+'\n').encode();(HERE/'bindings.json').write_bytes(data)
 refs=input_refs(spec)
 (HERE/'input_artifacts.json').write_text(json.dumps(refs,indent=2)+'\n')
 if not spec['accepted_lock_present']:
  (HERE/'payload.json').unlink(missing_ok=True)
  if not args.metadata_only:parser.exit(2,'Accepted shared cpu_environment/uv.lock required; no resolve permitted\n')
 else:
  payload=dict(image=dict(public_ref='python:3.12.10-slim'),cpu=4,memory_mib=16384,max_runtime_seconds=1800,command=['bash','rebuttal_export/other_note_integration/job.sh'],input_artifacts=refs,environment=dict(values=dict(OTHER_NOTES_SPEC_SHA256=hashlib.sha256(data).hexdigest()),from_settings=['HF_TOKEN']),outputs=dict(artifact_directory=True))
  (HERE/'payload.json').write_text(json.dumps(payload,indent=2)+'\n')
 print(json.dumps(dict(banks=12,attempts=19200,launch_ready=spec['accepted_lock_present'],attachments=len(refs))))
if __name__=='__main__':main()
