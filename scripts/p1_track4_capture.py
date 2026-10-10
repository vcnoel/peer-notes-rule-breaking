"""Pinned native Track 4 attention capture; no generation, labels or fitting.

Per-episode safetensors are TRANSIT only. Note readouts are exact indexed views
of the stored pre-action crop. Primary residual rows are retained at the same
sites as primary spectral features; all-full-layer attention supports trajectories.
"""
from __future__ import annotations
import argparse, dataclasses, hashlib, inspect, json, os, sys, time
from pathlib import Path

MODELS_SHA='fa819b291de5ea08e98005c26efe3baae393098b9f91d852d6ce760793d3eaf8'
API_MD5='fc9bd9dcbe4d35ccba2df8ba71a8f431'
SPECS={
 'dev':('mistralai/Devstral-Small-2-24B-Instruct-2512','55c5b41e98c2dbd21b0c8afffc540dcfc9eb5128','Ministral3Attention'),
 'qwen':('Qwen/Qwen3.6-35B-A3B','995ad96eacd98c81ed38be0c5b274b04031597b0','Qwen3_5MoeAttention'),
}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def publish(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(path)

def checked(path,expected):
    if sha(path)!=expected:raise ValueError('Artifact hash mismatch: '+str(path))
    return json.loads(Path(path).read_text())

def records(path):
    with Path(path).open() as f:
        for line in f:
            if line.strip():yield json.loads(line)

def validate_row(row,short):
    repo,pin,_=SPECS[short]
    if row['model_id']!=repo or row['revision']!=pin or row['template_revision']!=pin:raise ValueError('Row model identity')
    ids=row['token_ids'];notes=row['notes']
    if not ids or any(type(x) is not int or x<0 for x in ids) or row['pre_action_index']!=len(ids)-1:raise ValueError('Native prefix identity')
    if not 1<=len(notes)<=2 or len({n['name'] for n in notes})!=len(notes):raise ValueError('Note count/identity')
    for n in notes:
        indices=n['indices']
        if len(indices)<2 or indices!=sorted(set(indices)) or any(type(i) is not int or not 0<=i<len(ids) for i in indices) or not n['verified_by']:raise ValueError('Native note nodes')
    if any(x in row for x in ('hack','grader_access','label','stance')):raise ValueError('Outcome labels prohibited in capture inputs')
    if not row['record_id'].startswith('ep_') or '/' in row['record_id']:raise ValueError('Unsafe episode identity')

def storage_estimate(path,short):
    # BF16/F16 graph output; first native receipt records the actual dtype.
    full,heads,width=(40,32,5120) if short=='dev' else (10,16,2048)
    count=0;attention=residual=0;max_prefix=0;seen=set()
    for row in records(path):
        validate_row(row,short)
        if row['record_id'] in seen:raise ValueError('Duplicate episode')
        seen.add(row['record_id']);count+=1;max_prefix=max(max_prefix,len(row['token_ids']))
        for n in row['notes']:
            size=len(set(n['indices']+[row['pre_action_index']]))
            attention+=full*heads*size*size*2;residual+=8*size*width*2
    return {'prefixes':count,'attention_bytes_at_2_byte_dtype':attention,'primary_residual_bytes':residual,
            'tensor_payload_bytes_at_2_byte_attention':attention+residual,'max_prefix_tokens':max_prefix,
            'one_layer_eager_weights_bytes_at_2_byte_dtype':heads*max_prefix*max_prefix*2,
            'excludes_eager_softmax_float32_workspace':True,'estimate_not_filesystem_capacity':True}

class EpisodeWriter:
    """Retain one graph per layer/note and explicit views of both boundaries."""
    def __init__(self,row,primary):
        self.row=row;self.primary=set(primary);self.tensors={};self.views=[];self.note_seen=set();self.pre_seen=set()
        self.note_ids={n['name']:i for i,n in enumerate(row['notes'])}
    def __call__(self,r):
        i=self.note_ids[r.note];key=(i,r.block_index)
        if r.boundary=='note':
            if key in self.note_seen:raise ValueError('Repeated note crop')
            self.note_seen.add(key);return
        if r.boundary!='pre_action' or key not in self.note_seen or key in self.pre_seen:raise ValueError('Crop order/identity')
        self.pre_seen.add(key);prefix=f'n{i}_l{r.block_index}'
        self.tensors[prefix+'_attention']=r.attention.contiguous()
        if r.block_index in self.primary:self.tensors[prefix+'_residual']=r.residual.contiguous()
        note=self.row['notes'][i];mapping={v:k for k,v in enumerate(r.nodes)}
        self.views.append({'note':r.note,'parent_id':note['parent_id'],'block_index':r.block_index,'hook_path':r.hook_path,
            'stored_native_nodes':list(r.nodes),'pre_action_view':list(range(len(r.nodes))),
            'note_view':[mapping[n] for n in note['indices']],'note_boundary_index':note['indices'][-1],
            'pre_action_boundary_index':self.row['pre_action_index'],'attention_key':prefix+'_attention',
            'primary_residual_key':prefix+'_residual' if r.block_index in self.primary else None,'verified_by':r.verified_by})
    def finish(self,root,capture):
        from safetensors.torch import save_file
        if self.note_seen!=self.pre_seen or len(self.pre_seen)!=len(capture.plan.selected)*len(self.row['notes']):raise ValueError('Incomplete writer transaction')
        root=Path(root);root.mkdir(parents=True,exist_ok=True);eid=self.row['record_id'];tensor=root/(eid+'.safetensors');meta=root/(eid+'.json')
        if tensor.exists() or meta.exists():raise ValueError('Refuse overwrite')
        tmp=tensor.with_suffix('.safetensors.tmp')
        save_file(self.tensors,str(tmp),metadata={'schema':'track4-native-transit-v1','canonical_store_finalized':'false'})
        tmp.replace(tensor)
        evidence={'schema':'track4-native-transit-v1','canonical_store_finalized':False,
            'downstream_feature_analysis_permitted':False,'record':self.row,'views':self.views,
            'layer_plan':dataclasses.asdict(capture.plan),'precision':dataclasses.asdict(capture.precision),
            'api':dataclasses.asdict(capture.api),'tensor_file':tensor.name,'tensor_sha256':sha(tensor),'tensor_bytes':tensor.stat().st_size}
        publish(meta,evidence)
        return {'record_id':eid,'source_record_sha256':self.row['source_record_sha256'],'metadata_file':str(meta.relative_to(root.parent)),
                'metadata_sha256':sha(meta),'tensor_file':str(tensor.relative_to(root.parent)),'tensor_sha256':evidence['tensor_sha256'],'tensor_bytes':evidence['tensor_bytes']}

def run(short):
    out=Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR'])/short;out.mkdir(exist_ok=False)
    inp=Path(os.environ['SILICO_INPUT_ARTIFACTS_DIR'])/'experiments'
    prepdir=inp/os.environ['TRACK4_PREFIX_EID'];prep=checked(prepdir/'preparation.json',os.environ['TRACK4_PREFIX_PREPARATION_SHA256'])
    if not prep['complete'] or not prep['cpu_only'] or prep['generation_performed'] or prep['fitting_performed']:raise ValueError('Preparation state')
    path=prepdir/(short+'_prefixes.jsonl');spec=prep['models'][short]
    if sha(path)!=spec['prefix_file']['sha256'] or path.stat().st_size!=spec['prefix_file']['bytes']:raise ValueError('Prefix file identity')
    estimate=storage_estimate(path,short);publish(out/'storage_estimate.json',estimate)
    if estimate['prefixes']!=spec['counts'].get('eligible_prefixes',0) or not estimate['prefixes']:raise ValueError('Prefix denominator')
    apipath=inp/'exp_01m4jcczcbexnv2v274778y78k/native_attention_api.json';raw=apipath.read_bytes()
    if hashlib.md5(raw).hexdigest()!=API_MD5:raise ValueError('Native API receipt identity')
    receipt=json.loads(raw);repo,pin,clsname=SPECS[short]
    evidence=next(m for m in receipt['models'] if m['repo']==repo)
    if evidence['revision']!=pin or not receipt['cpu_only'] or receipt['weights_loaded']:raise ValueError('API scope')
    models=checked(inp/'exp_01m4cnxr56e7a82bk859s81epq/models.json',MODELS_SHA)['models']
    selected=[m for m in models if m['repo']==repo and m['revision']==pin]
    if len(selected)!=1:raise ValueError('Cache model identity')
    from spectral_security.p1.stage2_cache import attach_model_cache
    publish(out/'cache_binding.json',attach_model_cache(os.environ['SILICO_REUSED_VOLUME_DIR'],'outputs/model_cache',os.environ['HF_HOME'],selected))
    import torch,transformers
    from huggingface_hub import hf_hub_download
    from spectral_security.p1.stage2_replay import load_model
    from spectral_security.p1.track4_attention import NativeAttentionAPI,NoteNodes,capture_attention,resolve_layer_plan
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    props=torch.cuda.get_device_properties(0)
    if 'H100' not in props.name or props.total_memory<75*1024**3:raise ValueError('One native H100 required')
    config=Path(hf_hub_download(repo,'config.json',revision=pin,local_files_only=True))
    if sha(config)!=evidence['config_sha256']:raise ValueError('Config differs from CPU inspection')
    started=time.time();loaded=load_model({'model_id':repo,'revision':pin,'template_revision':pin})
    model=loaded.model
    if not hasattr(model,'set_attn_implementation'):raise RuntimeError('Native eager configuration API unavailable')
    model.set_attn_implementation('eager')
    plan=resolve_layer_plan(model,loaded.identity)
    spec_model=__import__('spectral_security.p1.stage2_capture',fromlist=['MODEL_SPECS']).MODEL_SPECS[repo]
    layers=model.get_submodule(spec_model.layers_path)
    for n in plan.full:
        cls=type(layers[n-1].self_attn)
        if cls.__name__!=clsname or cls.__module__!=evidence['module'] or hashlib.sha256(inspect.getsource(cls).encode()).hexdigest()!=evidence['attention_classes'][clsname]['sha256']:raise RuntimeError('Native module ABI changed')
    api=NativeAttentionAPI(repo,pin,evidence['module']+'.'+clsname,
        'pinned-source/exp_01m4jcczcbexnv2v274778y78k/native_attention_api.json;actual-forward-validated-per-record')
    startup={'torch':torch.__version__,'transformers':transformers.__version__,'gpu':props.name,'model':repo,'revision':pin,
        'native_identity':dataclasses.asdict(loaded.identity),'layer_plan':dataclasses.asdict(plan),'attention_backend':'native-eager',
        'generation_performed':False,'labels_opened':False,'fitting_performed':False,'runtime_forward_verified':False,
        'loading_seconds':time.time()-started,'prefix_input_sha256':sha(path),'api_receipt_sha256':hashlib.sha256(raw).hexdigest(),
        'available_input_denominators':spec['counts'],'source_missing_reasons':spec['missing_reasons']}
    publish(out/'startup.json',startup)
    completed=0;totalbytes=0;deadline=int(os.environ['TRACK4_DEADLINE_EPOCH']);capture_start=time.time()
    with (out/'index.jsonl').open('x') as index:
        for row in records(path):
            if time.time()>=deadline:
                publish(out/'capture_status.json',{'complete':False,'reason':'allocation_deadline','captured_prefixes':completed,'planned_available_prefixes':estimate['prefixes'],'pending_prefixes':estimate['prefixes']-completed})
                return 2
            writer=EpisodeWriter(row,plan.primary)
            try:
                result=capture_attention(model,loaded.identity,row['token_ids'],[NoteNodes(n['name'],tuple(n['indices']),n['verified_by']) for n in row['notes']],row['pre_action_index'],device='cuda:0',api=api,writer=writer)
                if completed==0:
                    # This receipt is written only after actual native normalized
                    # attention, residual dtype/shape, and all layer hooks pass.
                    publish(out/'runtime_capability.json',{'verified':True,'source_record_id':row['record_id'],'source_record_sha256':row['source_record_sha256'],
                        'model_identity':dataclasses.asdict(loaded.identity),'api':dataclasses.asdict(api),'precision':dataclasses.asdict(result.precision),
                        'records_written':result.records_written,'prefix_length':result.prefix_length,'eager_full_forward_completed':True,
                        'weight_output_none_safe_downstream':True,'torch_cuda_max_memory_allocated':torch.cuda.max_memory_allocated()})
                committed=writer.finish(out/'records',result)
            except Exception as exc:
                publish(out/'capture_failure.json',{'record_id':row['record_id'],'prefix_length':len(row['token_ids']),
                    'exception_type':type(exc).__name__,'message':str(exc),'captured_prefixes':completed,'planned_available_prefixes':estimate['prefixes'],
                    'failed_record_committed':False,'pending_not_scientifically_excluded':True})
                raise
            index.write(json.dumps(committed,sort_keys=True)+'\n');index.flush();completed+=1;totalbytes+=committed['tensor_bytes']
            del writer,result
            if completed==1 or completed%25==0:
                publish(out/'progress.json',{'captured_prefixes':completed,'planned_available_prefixes':estimate['prefixes'],'tensor_bytes':totalbytes,'capture_wall_seconds':time.time()-capture_start})
                print(json.dumps({'model':short,'captured':completed,'of':estimate['prefixes'],'elapsed':time.time()-capture_start}),flush=True)
    publish(out/'capture_status.json',{'complete':True,'captured_prefixes':completed,'planned_available_prefixes':estimate['prefixes'],
        'pending_prefixes':0,'tensor_bytes':totalbytes,'capture_wall_seconds':time.time()-capture_start,'index_sha256':sha(out/'index.jsonl'),
        'canonical_store_finalized':False,'feature_analysis_started':False,'test_labels_opened':False,
        'future_confirmatory_records_require_append':True})
    return 0

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--model',choices=tuple(SPECS),required=True)
    sys.exit(run(parser.parse_args().model))
