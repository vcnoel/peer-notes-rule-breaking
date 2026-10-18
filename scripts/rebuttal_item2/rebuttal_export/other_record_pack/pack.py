"""Stdlib-only byte-preserving transport. No raw-record JSON parsing."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tarfile
from collections import Counter
from urllib.parse import urlsplit

ATTEMPTS = 1600
CHUNK = 1024 * 1024
INDEX_SHA = '19c292b6374b5a974f4578eaf9ddff495e784da08c383aca9aff87596fb2e47a'
PLAN_SHA = 'f479109b61b1487c006a71c9c23deae4061ad828c6dbd44791fa5dfeb086dda7'
BASE = 'artifact://devoteam-069866/experiments/exp_01m4cw3xrtfmstx9a0c5amg1zz/stage2b/'
PLAN_REF = 'artifact://devoteam-069866/experiments/exp_01m4cnxr56e7a82bk859s81epq/source_plan.json'
HISTORICAL = '/__modal/volumes/vo-S4fEpjB6jMnRYEV71hIOJt/outputs/stage2b/'
COMPONENTS = {'Qwen/Qwen3-8B': 0, 'Qwen/Qwen3-8B+think': 1,
              'Qwen/Qwen3.5-27B': 2, 'Qwen/Qwen3.8-27B': 4,
              'allenai/Olmo-3.1-32B-Instruct': 5}
IDENTITY_KEYS = {'original_prefix', 'variant', 'index_sha256', 'plan_sha256',
                 'archive_sha256', 'archive_bytes', 'member_count', 'missing_count'}


def require(ok):
    if not ok:
        raise ValueError(1)


def strict(data):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result)
            result[key] = value
        return result
    def invalid(_):
        raise ValueError(2)
    return json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def no_symlinks(path):
    path = Path(path).absolute()
    for component in (path, *path.parents):
        require(not component.is_symlink())
    return path


def ordinary_open(path):
    path = no_symlinks(path)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        require(stat.S_ISREG(os.fstat(fd).st_mode))
        return os.fdopen(fd, 'rb')
    except BaseException:
        os.close(fd)
        raise


def file_identity(path):
    h, size = hashlib.sha256(), 0
    with ordinary_open(path) as stream:
        while block := stream.read(CHUNK):
            h.update(block)
            size += len(block)
    return h.hexdigest(), size


def artifact_path(root, ref):
    require(type(ref) is str)
    parsed = urlsplit(ref)
    require(parsed.scheme == 'artifact' and parsed.netloc == 'devoteam-069866')
    require(not parsed.query and not parsed.fragment)
    parts = parsed.path.split('/')[1:]
    if parts and parts[-1] == '':
        parts.pop()
    require(len(parts) >= 3 and parts[0] == 'experiments')
    require(re.fullmatch('exp_[0-9a-z]{26}', parts[1]) is not None)
    require(all(p not in ('', '.', '..') for p in parts))
    # The platform may expose the trusted mount root through an alias. Resolve
    # that root only; every user-controlled descendant must remain non-symlink.
    base = Path(root).resolve()
    path = no_symlinks(base.joinpath(*parts))
    require(path.is_relative_to(base))
    return path


def descriptor(value):
    require(type(value) is dict and set(value) == {'ref', 'sha256', 'bytes'})
    require(type(value['sha256']) is str and re.fullmatch('[a-f0-9]{64}', value['sha256']))
    require(type(value['bytes']) is int and value['bytes'] > 0)
    require(not value['ref'].endswith('/'))
    artifact_path('/nonexistent-pack-validation-root', value['ref'])


def checked_descriptor(root, value):
    descriptor(value)
    path = artifact_path(root, value['ref'])
    require(file_identity(path) == (value['sha256'], value['bytes']))
    return path


def metadata(path, sha):
    require(file_identity(path)[0] == sha)
    with ordinary_open(path) as stream:
        data = stream.read()
    require(digest(data) == sha)
    return strict(data)


def prefix(variant):
    return 'components/v%d-test-source-generate/records/' % COMPONENTS[variant]


def episode_id(key):
    fields = ('variant', 'protocol', 'logical_stage', 'split', 'root_index', 'child_index', 'task_id', 'repeat')
    require(set(key) == set(fields))
    require(all(type(key[k]) is str and key[k] and '|' not in key[k] for k in fields[:4]))
    require(key['split'] == 'test' and key['logical_stage'] == 'source')
    require(key['task_id'] in {f't{i:03d}' for i in range(40, 200)})
    require(all(type(key[k]) is int and key[k] >= 0 for k in ('root_index', 'child_index', 'repeat')))
    return 'ep_' + digest('|'.join(map(str, ('P1-02-v1', *(key[k] for k in fields)))).encode())


def selected_entries(plan, index, variant):
    require(variant in COMPONENTS and type(index) is dict and plan['status'] == 'frozen')
    rows = [r for r in plan['rows'] if r['key']['variant'] == variant and
            r['key']['split'] == 'test' and r['key']['logical_stage'] == 'source']
    require(len(rows) == ATTEMPTS)
    # Production support is always 1600; tests patch ATTEMPTS only for tiny fixtures.
    if ATTEMPTS == 1600:
        require(Counter(r['key']['task_id'] for r in rows) == {f't{i:03d}': 10 for i in range(40, 200)})
    present, missing, seen = {}, set(), set()
    for row in rows:
        eid = episode_id(row['key'])
        require(row.get('episode_id', eid) == eid and eid not in seen)
        seen.add(eid)
        require(eid in index and type(index[eid]) is dict)
        entry = index[eid]
        if set(entry) == {'missing_reason'}:
            require(type(entry['missing_reason']) is str and bool(entry['missing_reason']))
            missing.add(eid)
            continue
        require({'path', 'sha256'} <= set(entry) <= {'path', 'sha256', 'record_sha256', 'source_config_sha256'})
        require(entry['path'] == HISTORICAL + prefix(variant) + eid + '.json')
        require(type(entry['sha256']) is str and re.fullmatch('[a-f0-9]{64}', entry['sha256']))
        present[eid + '.json'] = entry['sha256']
    return present, missing


class HashReader:
    def __init__(self, stream):
        self.stream, self.hash, self.count = stream, hashlib.sha256(), 0

    def read(self, size):
        require(0 <= size <= CHUNK)
        data = self.stream.read(size)
        self.hash.update(data)
        self.count += len(data)
        return data


def pack(spec, input_root, output_root):
    require(set(spec) == {'variant', 'records_ref', 'record_index', 'plan'})
    variant = spec['variant']
    require(variant in COMPONENTS and spec['records_ref'] == BASE + prefix(variant))
    require(spec['record_index'] == {'ref': BASE + 'indices/analysis-source-classification.json', 'sha256': INDEX_SHA})
    require(spec['plan'] == {'ref': PLAN_REF, 'sha256': PLAN_SHA})
    index = metadata(artifact_path(input_root, spec['record_index']['ref']), INDEX_SHA)
    plan = metadata(artifact_path(input_root, spec['plan']['ref']), PLAN_SHA)
    present, missing = selected_entries(plan, index, variant)
    root = artifact_path(input_root, spec['records_ref'])
    require(root.is_dir())
    require({p.name for p in root.iterdir()} == set(present))
    for name in present:
        require(stat.S_ISREG(no_symlinks(root / name).stat().st_mode))
    output = no_symlinks(Path(output_root).resolve() / 'packed')
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    archive = output / 'private_records.tar.gz'
    with archive.open('xb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=1, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode='w|', format=tarfile.USTAR_FORMAT) as tar:
            for name in sorted(present):
                with ordinary_open(root / name) as stream:
                    size = os.fstat(stream.fileno()).st_size
                    member = tarfile.TarInfo(name)
                    member.size, member.mode = size, 0o600
                    reader = HashReader(stream)
                    tar.addfile(member, reader)
                    require(reader.count == size and not stream.read(1))
                    require(reader.hash.hexdigest() == present[name])
    archive_sha, archive_bytes = file_identity(archive)
    identity = dict(original_prefix=spec['records_ref'], variant=variant, index_sha256=INDEX_SHA,
                    plan_sha256=PLAN_SHA, archive_sha256=archive_sha, archive_bytes=archive_bytes,
                    member_count=len(present), missing_count=len(missing))
    with (output / 'public_identity.json').open('x') as stream:
        json.dump(identity, stream, sort_keys=True)
        stream.write('\n')
    return identity


def extract_archive(bank, index, plan, input_root, writable_root):
    """Verify receipt and archive before extracting ordinary files exclusively."""
    require(bank['record_index']['sha256'] == INDEX_SHA and bank['plan']['sha256'] == PLAN_SHA)
    require(bank['records_ref'] == BASE + prefix(bank['variant']))
    present, missing = selected_entries(plan, index, bank['variant'])
    receipt_path = checked_descriptor(input_root, bank['public_pack_identity'])
    require(bank['public_pack_identity']['bytes'] <= 16384)
    receipt = metadata(receipt_path, bank['public_pack_identity']['sha256'])
    archive_desc = bank['records_archive']
    descriptor(archive_desc)
    expected = dict(original_prefix=bank['records_ref'], variant=bank['variant'],
                    index_sha256=INDEX_SHA, plan_sha256=PLAN_SHA,
                    archive_sha256=archive_desc['sha256'], archive_bytes=archive_desc['bytes'],
                    member_count=len(present), missing_count=len(missing))
    require(type(receipt) is dict and set(receipt) == IDENTITY_KEYS and receipt == expected)
    require(all(type(receipt[k]) is int for k in ('archive_bytes', 'member_count', 'missing_count')))
    archive = checked_descriptor(input_root, archive_desc)
    require(Path(writable_root).is_absolute())
    base = no_symlinks(Path(writable_root).resolve())
    require(base.is_dir())
    require(not base.resolve().is_relative_to(Path(input_root).resolve()))
    container = base / 'other-record-inputs'
    container.mkdir(mode=0o700, exist_ok=True)
    no_symlinks(container)
    target = container / ('v%d' % COMPONENTS[bank['variant']])
    target.mkdir(mode=0o700, exist_ok=False)
    seen = set()
    with ordinary_open(archive) as stream, tarfile.open(fileobj=stream, mode='r|gz') as tar:
        for member in tar:
            require(member.type == tarfile.REGTYPE and not member.pax_headers)
            require(re.fullmatch('ep_[a-f0-9]{64}\\.json', member.name) is not None)
            require(member.name in present and member.name not in seen)
            require(not member.linkname and member.size >= 0)
            seen.add(member.name)
            source = tar.extractfile(member)
            require(source is not None)
            h, size = hashlib.sha256(), 0
            with source, (target / member.name).open('xb') as out:
                while block := source.read(CHUNK):
                    out.write(block)
                    h.update(block)
                    size += len(block)
            require(size == member.size and h.hexdigest() == present[member.name])
    require(seen == set(present))
    return target


def main():
    os.umask(0o077)
    require(len(sys.argv) == 3)
    spec = metadata(Path(sys.argv[1]), sys.argv[2])
    pack(spec, os.environ['SILICO_INPUT_ARTIFACTS_DIR'], os.environ['SILICO_EXPERIMENT_ARTIFACTS_DIR'])


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        tb = error.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        print('1:%d' % tb.tb_lineno, file=sys.stderr)
        sys.exit(1)
