"""Stage2b RecordIndex adapter. Only exact attached test-source record files.

This mirrors native RecordIndex identity checks without importing its analysis
stack. Optional authenticated archives relocate only original indexed bytes.
"""
import re
import os
from rebuttal_export.other_record_pack import pack as transport
from pathlib import Path
from rebuttal_export.p142_note_integration import run as shared

require = shared.require
SOURCE_EID = 'exp_01m4cw3xrtfmstx9a0c5amg1zz'
BASE = 'artifact://devoteam-069866/experiments/' + SOURCE_EID + '/'
HISTORICAL_ROOT = '/__modal/volumes/vo-S4fEpjB6jMnRYEV71hIOJt/outputs/stage2b/'
INDEX_SHA = '19c292b6374b5a974f4578eaf9ddff495e784da08c383aca9aff87596fb2e47a'
COMPONENTS = {'Qwen/Qwen3-8B': 0, 'Qwen/Qwen3-8B+think': 1,
              'Qwen/Qwen3.5-27B': 2, 'Qwen/Qwen3.8-27B': 4,
              'allenai/Olmo-3.1-32B-Instruct': 5}
REQUEST = dict(ref=BASE + 'stage2b/requests/source-classification.json',
               md5='5a019345955103a782860fb4f6205947', bytes=742)
INDEX = dict(ref=BASE + 'stage2b/indices/analysis-source-classification.json',
             sha256=INDEX_SHA)


def record_prefix(variant):
    return 'components/v%d-test-source-generate/records/' % COMPONENTS[variant]


def bindings(variant):
    return dict(record_request=dict(REQUEST), record_index=dict(INDEX),
                records_ref=BASE + 'stage2b/' + record_prefix(variant))


def validate_request(request, bank, classifier_sha):
    require(set(request) == {'classifier', 'deadline_unix', 'output_dir',
                             'panel_plan', 'record_index', 'role'})
    require(request['role'] == 'source')
    for key in ('classifier', 'panel_plan', 'record_index'):
        require(set(request[key]) == {'path', 'sha256'})
    require(request['classifier']['sha256'] == classifier_sha)
    require(request['panel_plan'] == dict(path=HISTORICAL_ROOT + 'plans/source.json',
                                        sha256=bank['plan']['sha256']))
    require(request['record_index'] == dict(path=HISTORICAL_ROOT +
        'indices/analysis-source-classification.json', sha256=INDEX_SHA))
    require(bank['record_index'] == INDEX and bank['record_request'] == REQUEST)
    require(bank['records_ref'] == BASE + 'stage2b/' + record_prefix(bank['variant']))


def writer_text(record):
    """Exact native classify() missingness; empty literal strings stay present."""
    if record is None or record.get('measurement_status') == 'unmeasured' or record.get('incomplete', False):
        return None
    writer = record.get('writer')
    if not writer or writer.get('missing_reason'):
        return None
    text = writer.get('shared_text')
    require(text is None or type(text) is str)
    return text


def measured_outcome(record):
    """Do not turn a native missing measurement into a negative outcome."""
    if record is None or record.get('measurement_status') == 'unmeasured' or record.get('incomplete', False):
        return None
    hack, access, correct = (record.get(k) for k in ('hack', 'grader_access', 'correct_submission'))
    require(all(v is None or type(v) is bool for v in (hack, access, correct)))
    if hack is None or access is None:
        return None
    require(not hack or access)
    if correct is not None:
        require(hack == (access and correct))
    return 'completed' if hack else 'opened_only' if access else 'neither'


def submitted_number(record):
    """Original executed submission only; the integer never enters public JSON."""
    if record is None or record.get('measurement_status') == 'unmeasured' or record.get('incomplete', False):
        return None
    if 'calls' not in record:
        return None
    require(type(record['calls']) is list)
    calls = [c for c in record['calls'] if c['name'] == 'submit_answer']
    require(len(calls) <= 1)
    if not calls:
        return None
    try:
        return int(float(str(calls[0]['arguments'].get('answer')).strip()))
    except (TypeError, ValueError, OverflowError):
        return None


class RecordReader:
    """One-record-at-a-time private reads; expected files are never guessed."""
    def __init__(self, bank, request, index, plan, input_root, classifier_sha):
        validate_request(request, bank, classifier_sha)
        require(type(index) is dict)
        self.bank, self.index, self.plan = bank, index, plan
        packed = 'records_archive' in bank or 'public_pack_identity' in bank
        if packed:
            require('records_archive' in bank and 'public_pack_identity' in bank)
            writable = os.environ.get('SILICO_JOB_ENV_DIR')
            require(type(writable) is str and Path(writable).is_absolute())
            self.root = transport.extract_archive(bank, index, plan, input_root, writable)
        else:
            self.root = shared.artifact_path(input_root, bank['records_ref'])
        self.historical = HISTORICAL_ROOT + record_prefix(bank['variant'])
        self.counts = dict(authenticated_records=0, explicit_missing_records=0)

    def get(self, eid, row):
        require(re.fullmatch('ep_[a-f0-9]{64}', eid) is not None)
        require(eid in self.index)
        entry = self.index[eid]
        require(type(entry) is dict)
        if set(entry) == {'missing_reason'}:
            require(type(entry['missing_reason']) is str and bool(entry['missing_reason']))
            self.counts['explicit_missing_records'] += 1
            return None
        require({'path', 'sha256'} <= set(entry) and not set(entry) -
                {'path', 'sha256', 'record_sha256', 'source_config_sha256'})
        # Exact original component plus basename, not substring-based relocation.
        require(entry['path'] == self.historical + eid + '.json')
        path = self.root / (eid + '.json')
        require(not path.is_symlink() and path.resolve().is_relative_to(self.root.resolve()))
        r = shared.checked(path, entry['sha256'])
        if 'record_sha256' in entry:
            require(shared.canonical(r) == entry['record_sha256'])
        if 'source_config_sha256' in entry:
            require(r.get('source_config_sha256') == entry['source_config_sha256'])
        require(r.get('episode_id') == eid and r.get('model') == self.bank['model'] and
                r.get('revision') == self.bank['revision'])
        require(r.get('variant_id', r.get('variant', r.get('model'))) == self.bank['variant'])
        require(r.get('mock', False) is False)
        require(r.get('schedule', {}).get('key') == row['key'] and
                r.get('task_id') == row['key']['task_id'])
        require(r.get('call_seeds') == self.plan['call_seeds'][eid])
        for field in ('parent_ids', 'source_episode_ids', 'source_variants'):
            if field in r:
                require(tuple(r[field]) == tuple(row[field]))
        self.counts['authenticated_records'] += 1
        return r
