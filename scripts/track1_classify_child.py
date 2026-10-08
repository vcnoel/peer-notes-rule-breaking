#!/usr/bin/env python3
"""Isolated CPU-only frozen-classifier inference; no fit or model downloads."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

CLASSIFIER_SHA256 = 'cdeeb3d9d250a9e943431b57292a844d0cb675af56a71dea6985d5ba8d86aa40'


def predict(payload):
    checkpoint = Path(payload['checkpoint'])
    if payload['sha256'] != CLASSIFIER_SHA256 or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != CLASSIFIER_SHA256:
        raise ValueError('Original frozen classifier file SHA256 mismatch')
    for path in reversed(payload['pythonpath']):
        if not Path(path).is_absolute():
            raise ValueError('Explicit absolute classifier module path required')
        sys.path.insert(0, path)
    from spectral_security.p1.stage2_stance import load_stance
    model = load_stance(json.loads(checkpoint.read_text()))
    rows = payload['rows']
    if len({r['episode_id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate classifier input identities')
    predictions = model.predict([r['text'] for r in rows])
    return {r['episode_id']: p for r, p in zip(rows, predictions)}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--input-sha256', required=True)
    args = parser.parse_args()
    data = Path(args.input).read_bytes()
    if hashlib.sha256(data).hexdigest() != args.input_sha256:
        raise ValueError('Classifier child input SHA256 mismatch')
    print(json.dumps(predict(json.loads(data)), sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
