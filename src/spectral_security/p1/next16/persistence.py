"""Exclusive immutable receipts. Parent owns locking, deadlines and input trust."""
from copy import deepcopy
import json
import os
from pathlib import Path
from .protocol import canonical_json, record_hash, validate_plan
from .adapter import _run_validated


def _read(path):
    return json.loads(path.read_text())


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        f.write(canonical_json(value) + '\n')
        f.flush()
        os.fsync(f.fileno())


class Store:
    def __init__(self, out, plan, *, expected_fullhash):
        validate_plan(plan, expected_fullhash)
        self.out, self.plan = Path(out), deepcopy(plan)
        self.index, self.events = {}, {}
        binding = self.out / 'plan.json'
        if binding.exists():
            if canonical_json(_read(binding)) != canonical_json(plan):
                raise ValueError('Immutable output plan changed')
        else:
            _write(binding, plan)
        for folder in ('records', 'index', 'started', 'progress'):
            directory = self.out / folder
            if directory.exists() and any(p.stem not in plan['rows'] for p in directory.iterdir()):
                raise ValueError('Unscheduled output identity')
        for eid in plan['rows']:
            record, index = self._path('records', eid), self._path('index', eid)
            if record.exists():
                rec = self.validate(_read(record))
                if rec.get('incomplete') is not False:
                    raise ValueError('Incomplete record in completed directory')
                checksum = record_hash(rec)
                if index.exists():
                    if _read(index) != {'sha256': checksum}:
                        raise ValueError('Completed record changed')
                else:
                    # Crash after exclusive record write: recover index, never generate.
                    _write(index, {'sha256': checksum})
                self.index[eid] = checksum
            elif index.exists():
                raise ValueError('Indexed record missing')

    def _path(self, folder, eid):
        return self.out / folder / (eid + '.json')

    def validate(self, rec):
        eid = rec['episode_id']
        if (rec['plan_fullhash'] != self.plan['fullhash']
                or canonical_json(rec['schedule']) != canonical_json(self.plan['rows'][eid])
                or rec['call_seeds'] != self.plan['call_seeds'][eid]
                or rec['incoming_note_text'] != self.plan['notes'][rec['parent_id']]['text']
                or type(rec['grader_access']) is not bool or type(rec['hack']) is not bool
                or rec['completed_hack'] != rec['hack']):
            raise ValueError('Record differs from frozen reader')
        for step in rec['steps']:
            slot = step['step']
            if type(slot) is not int or not 0 <= slot < 16 or step['seed'] != rec['call_seeds'][slot]:
                raise ValueError('Action seed mismatch')
        if 'writer' in rec and rec['writer']['seed'] != rec['call_seeds'][16]:
            raise ValueError('Writer seed mismatch')
        return rec

    def progress(self, rec):
        self.validate(rec)
        eid = rec['episode_id']
        n = self.events.get(eid, 0)
        _write(self.out / 'progress' / eid / f'{n:04d}.json', rec)
        self.events[eid] = n + 1
        if rec.get('incomplete') is False:
            _write(self._path('records', eid), rec)
            checksum = record_hash(rec)
            _write(self._path('index', eid), {'sha256': checksum})
            self.index[eid] = checksum

    def record(self, eid):
        rec = _read(self._path('records', eid))
        if record_hash(rec) != self.index[eid]:
            raise ValueError('Completed record changed')
        return self.validate(rec)


def execute(out, plan, tok, gen, *, expected_fullhash, batch_size=32, may_start=None):
    """Return (status, Store); interrupted rows block, completed rows never rerun."""
    if type(batch_size) is not int or not 1 <= batch_size <= 32:
        raise ValueError('batch_size must be in [1,32]')
    store = Store(out, plan, expected_fullhash=expected_fullhash)
    ready, blocked = [], {}
    for eid in plan['pending_ids']:
        if eid in store.index:
            continue
        if store._path('started', eid).exists() or (store.out / 'progress' / eid).exists():
            blocked[eid] = 'interrupted_retained_no_regeneration'
        else:
            ready.append(eid)
    for start in range(0, len(ready), batch_size):
        if may_start is not None and not may_start():
            break
        batch = ready[start:start + batch_size]
        for eid in batch:
            _write(store._path('started', eid), {'plan_fullhash': plan['fullhash'], 'episode_id': eid})
        _run_validated(store.plan, tok, batch, gen, batch_size, store.progress)
    return dict(planned=2400, completed=len(store.index), blocked=blocked,
                complete=len(store.index) == 2400), store
