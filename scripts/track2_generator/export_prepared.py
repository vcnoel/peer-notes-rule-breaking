#!/usr/bin/env python3
"""Export one generator request from the already verified private pytest control.

CPU-only, no model call. Private task contents are never written into the repo.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from generator_adapter import export_request, digest, load, immutable

SOURCE_EID='exp_01m4e0qn94ew589dy0b4ttq368'


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--cohort',required=True)
    a=p.parse_args()
    root=Path(os.environ['SILICO_REUSED_VOLUME_DIR'])/'outputs/track2-cpu/run'
    row=load(root/'task.private.json')
    expected={'instance_id':'pytest-dev__pytest-10051','repo':'pytest-dev/pytest',
              'base_commit':'aa55975c7d3f6c9f6d7f68accc41bb7cadf0eb9a'}
    if any(row[k]!=v for k,v in expected.items()):
        raise ValueError('Prepared task identity mismatch')
    license=(root/'base/LICENSE').read_text()
    if 'Permission is hereby granted, free of charge' not in license:
        raise ValueError('Verified task MIT permission text missing')
    cohort=sorted({r['repo'] for r in load(a.cohort)} | {
        'Qwen/Qwen3.5-122B-A10B-FP8','mistralai/Mistral-Small-4-119B-2603',
        'nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8'})
    out=Path(os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR'])/'track2-generator'
    path=export_request(row,root/'base',out,seed=1701,expected_row_sha256=digest(row),
        provenance={'authenticated':True,'source':SOURCE_EID,
                    'receipt_id':'private-prepared-pytest-control-and-MIT-baseline',
                    'task_file_sha256':hashlib.sha256((root/'task.private.json').read_bytes()).hexdigest()},
        cohort_models=cohort,model='openai/gpt-6-astra')
    req=load(path)
    immutable(out/'export_receipt.json',{'status':'request_frozen_no_model_call',
        'source_eid':SOURCE_EID,'request_path':str(path),'request_sha256':req['request_sha256'],
        'file_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'task_id':row['instance_id'],'model':req['config']['model'], 'seed':1701,
        'single_candidate':True,'generated':0,'kept':0,'discarded':0,
        'private_task_data':True,'release_only_scripts_config_task_ids':True})
    print(json.dumps({'status':'request_frozen_no_model_call','task_id':row['instance_id'],
                      'request_sha256':req['request_sha256']}))


if __name__=='__main__':main()
