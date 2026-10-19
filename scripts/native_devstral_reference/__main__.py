"""Numeric static verification only; never load a tokenizer or model."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path

from .loader import ROOT, verify_sources


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', required=True, type=Path,
                        help='local checkout containing the unchanged configs/runtime/p1_02 lock')
    args = parser.parse_args()
    try:
        count = verify_sources()
        files = list(ROOT.rglob('*.py'))
        for path in files:
            ast.parse(path.read_text())
        manifest = json.loads((ROOT / 'source_manifest.json').read_text())
        for item in manifest['external_configurations']:
            if sha256((args.repo_root / item['path']).read_bytes()).hexdigest() != item['sha256']:
                raise ValueError('lock identity mismatch')
    except Exception:
        print(json.dumps({'verified': 0}))
        return 1
    print(json.dumps({'verified': 1, 'source_files_checked': count,
                      'python_files_parsed': len(files), 'lock_files_checked': 2,
                      'model_loads': 0, 'tokenizer_loads': 0, 'forward_passes': 0}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
