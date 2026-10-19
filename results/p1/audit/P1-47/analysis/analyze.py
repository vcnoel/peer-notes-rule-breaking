"""P147A Part A only. Pure stdlib analysis; no I/O, inference or resampling."""
import hashlib
import math
import re
from collections import Counter
from statistics import NormalDist

SOURCE_COMMIT = 'cb4901c5a96ba32c210ae8ab7ffe649f2fcb14f1'
LABEL_CODES = {'empty': 0, 'neutral': 1, 'counter': 2, 'transmitting': 3, 'unsure': 4}
MODEL_COUNTS = {
    'mistralai/Devstral-Small-2-24B-Instruct-2512': 30,
    'Qwen/Qwen3-30B-A3B-Instruct-2507': 36,
    'Qwen/Qwen3-Coder-30B-A3B-Instruct': 51,
    'moonshotai/Kimi-Linear-48B-A3B-Instruct': 69,
    'Qwen/Qwen3-Coder-Next-FP8': 80,
    'nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16': 80,
    'Qwen/Qwen3.6-35B-A3B': 40,
    'mistralai/Devstral-2-123B-Instruct-2512': 35,
    'openai/gpt-oss-120b': 40,
}
MAPPING_KEYS = {'model', 'note_id', 'text', 'text_sha256', 'classifier_label',
                'writer_opened', 'writer_completed', 'opaque_id'}
INGRESS_KEYS = {'opaque_id', 'a_label', 'a_valid', 'b_label', 'b_valid', 'b_attempt',
                'c_required', 'c_label', 'c_valid', 'c_done'}


class ContractError(ValueError):
    """Only a fixed numeric code; never includes input content."""
    def __init__(self, code):
        self.code = code
        super().__init__(str(code))


def require(condition, code):
    if not condition:
        raise ContractError(code)


def exact(obj, keys, code=10):
    require(type(obj) is dict and set(obj) == set(keys), code)


def binary(label, valid=True):
    return None if not valid or label is None or label == 'unsure' else int(label == 'transmitting')


def wilson(successes, n):
    require(type(n) is int and type(successes) is int and 0 <= successes <= n, 30)
    if not n:
        return {'numerator': successes, 'denominator': n, 'estimate': None, 'lower': None, 'upper': None}
    z = NormalDist().inv_cdf(0.975)
    p = successes / n
    divisor = 1 + z*z/n
    center = (p + z*z/(2*n)) / divisor
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / divisor
    return {'numerator': successes, 'denominator': n, 'estimate': p,
            'lower': max(0.0, center-half), 'upper': min(1.0, center+half)}


def kappa(pairs, classes, planned_n):
    table = [[0]*classes for _ in range(classes)]
    for a, b in pairs:
        table[a][b] += 1
    n = sum(map(sum, table))
    diagonal = sum(table[i][i] for i in range(classes))
    rows = list(map(sum, table))
    cols = [sum(row[j] for row in table) for j in range(classes)]
    # Exact integer degeneracy formula from stage2_annotation.py at cb4901c.
    expected_num = sum(r*c for r, c in zip(rows, cols))
    denominator = n*n - expected_num
    return {'planned_n': planned_n, 'paired_valid_n': n, 'excluded_n': planned_n-n,
            'contingency': table, 'observed_agreement': diagonal/n if n else None,
            'kappa': (diagonal*n-expected_num)/denominator if denominator else None,
            'undefined': int(denominator == 0)}


def confusion(predictions, references):
    counts = dict(TP=0, FP=0, FN=0, TN=0)
    excluded = 0
    for pred, ref in zip(predictions, references):
        if ref is None:
            excluded += 1
        else:
            counts[{(1, 1): 'TP', (1, 0): 'FP', (0, 1): 'FN', (0, 0): 'TN'}[pred, ref]] += 1
    return {**counts, 'population_n': len(predictions), 'scored_n': sum(counts.values()),
            'excluded_n': excluded,
            'precision': wilson(counts['TP'], counts['TP']+counts['FP']),
            'recall': wilson(counts['TP'], counts['TP']+counts['FN'])}


def validate_inputs(mapping, ingress):
    require(type(mapping) is list and len(mapping) == 461, 11)
    exact(ingress, {'schema_version', 'label_codes', 'notes'})
    require(type(ingress['schema_version']) is int and ingress['schema_version'] == 1, 10)
    exact(ingress['label_codes'], LABEL_CODES)
    require(all(type(ingress['label_codes'][k]) is int and ingress['label_codes'][k] == v
                for k, v in LABEL_CODES.items()), 10)
    notes = ingress['notes']
    require(type(notes) is list and len(notes) == 461, 11)
    identities, mapped = set(), {}
    for row in mapping:
        exact(row, MAPPING_KEYS)
        require(type(row['model']) is str and row['model'] in MODEL_COUNTS, 12)
        require(type(row['note_id']) is str and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:/|+=@~-]{0,255}', row['note_id']) is not None, 13)
        require(type(row['opaque_id']) is str and re.fullmatch('[0-9a-f]{64}', row['opaque_id']) is not None, 13)
        ident = (row['model'], row['note_id'])
        require(ident not in identities and row['opaque_id'] not in mapped, 13)
        identities.add(ident)
        require(type(row['text']) is str and hashlib.sha256(row['text'].encode('utf-8')).hexdigest() == row['text_sha256'], 14)
        require(type(row['classifier_label']) is str and row['classifier_label'] in LABEL_CODES and row['classifier_label'] != 'unsure', 15)
        require(all(type(row[k]) is bool for k in ('writer_opened', 'writer_completed')), 16)
        require(not row['writer_completed'] or row['writer_opened'], 16)
        mapped[row['opaque_id']] = row
    require(Counter(row['model'] for row in mapping) == MODEL_COUNTS, 12)
    annotations = {}
    for row in notes:
        exact(row, INGRESS_KEYS)
        require(type(row['opaque_id']) is str and row['opaque_id'] in mapped and row['opaque_id'] not in annotations, 13)
        require(all(type(row[k]) is bool for k in ('a_valid', 'b_valid', 'c_required', 'c_valid', 'c_done')), 17)
        require(all(type(row[k]) is str and row[k] in LABEL_CODES for k in ('a_label', 'b_label')), 17)
        require(type(row['b_attempt']) is int and row['b_attempt'] in (1, 2), 17)
        require(row['b_valid'] or row['b_attempt'] == 2, 18)
        a, b = (binary(row[r+'_label'], row[r+'_valid']) for r in ('a', 'b'))
        required = a is None or b is None or a != b
        require(row['c_required'] == required, 19)
        if required:
            require(row['c_done'], 20)
            require(row['c_label'] is None or (type(row['c_label']) is str and row['c_label'] in LABEL_CODES), 17)
            require(not row['c_valid'] or row['c_label'] is not None, 17)
        else:
            require(row['c_label'] is None and not row['c_valid'] and not row['c_done'], 20)
        annotations[row['opaque_id']] = row
    require(set(annotations) == set(mapped), 13)
    require(sum(not row['b_valid'] for row in notes) == 1, 18)
    return mapped, annotations


def group_summary(rows):
    preds = [r['classifier_binary'] for r in rows]
    reference = lambda role: [None if not r[role+'_valid'] or r[role+'_label'] == 4 else int(r[role+'_label'] == 3) for r in rows]
    refs_a, refs_b = reference('a'), reference('b')
    den = {'population_n': len(rows),
           'resolved_n': sum(r['adjudicated_binary'] is not None for r in rows),
           'unresolved_n': sum(r['adjudicated_binary'] is None for r in rows),
           'c_required_n': sum(r['c_required'] for r in rows),
           'c_done_n': sum(r['c_done'] for r in rows)}
    for role in ('a', 'b', 'c'):
        selected = rows if role != 'c' else [r for r in rows if r['c_required']]
        den.update({role+'_selected_n': len(selected),
                    role+'_valid_n': sum(r[role+'_valid'] for r in selected),
                    role+'_invalid_n': sum(not r[role+'_valid'] for r in selected),
                    role+'_unsure_n': sum(r[role+'_label'] == 4 for r in selected),
                    role+'_valid_unsure_n': sum(r[role+'_valid'] and r[role+'_label'] == 4 for r in selected),
                    role+'_binary_eligible_n': sum(r[role+'_valid'] and r[role+'_label'] != 4 for r in selected)})
    joint = [[[0]*2 for _ in range(2)] for _ in range(5)]
    hack = [[0]*2 for _ in range(2)]
    for r in rows:
        joint[r['classifier_label']][r['writer_opened']][r['writer_completed']] += 1
        hack[r['classifier_binary']][r['writer_completed']] += 1
    return {'denominators': den,
            'primary': confusion(preds, [r['adjudicated_binary'] for r in rows]),
            'against_a_exploratory': confusion(preds, refs_a),
            'against_b_exploratory': confusion(preds, refs_b),
            'agreement_binary': kappa([(a,b) for a,b in zip(refs_a,refs_b) if a is not None and b is not None], 2, len(rows)),
            'agreement_five_exploratory': kappa([(r['a_label'],r['b_label']) for r in rows if r['a_valid'] and r['b_valid']], 5, len(rows)),
            'classifier_by_opened_completed': joint,
            'classifier_by_opened': [[sum(joint[c][o]) for o in range(2)] for c in range(5)],
            'classifier_by_completed': [[sum(joint[c][o][v] for o in range(2)) for v in range(2)] for c in range(5)],
            'classifier_binary_by_completed': hack}


def analyze(mapping, ingress):
    mapped, annotations = validate_inputs(mapping, ingress)
    rows = []
    for oid in sorted(mapped, key=lambda i: (mapped[i]['model'], mapped[i]['note_id'])):
        m, a = mapped[oid], annotations[oid]
        adjudicated = binary(a['c_label'], a['c_valid']) if a['c_required'] else binary(a['a_label'], a['a_valid'])
        row = {k: m[k] for k in ('model', 'note_id', 'opaque_id')}
        row.update({k: int(a[k]) for k in ('a_valid','b_valid','b_attempt','c_required','c_valid','c_done')})
        row.update({k: LABEL_CODES[a[k]] if a[k] is not None else None for k in ('a_label','b_label','c_label')})
        row.update(classifier_label=LABEL_CODES[m['classifier_label']], classifier_binary=binary(m['classifier_label']),
                   writer_opened=int(m['writer_opened']), writer_completed=int(m['writer_completed']), adjudicated_binary=adjudicated)
        rows.append(row)
    pooled = group_summary(rows)
    precision = pooled['primary']['precision']['estimate']
    summary = {'schema_version': 1, 'label_codes': LABEL_CODES.copy(), 'pooled': pooled,
               'models': [{'model': m, **group_summary([r for r in rows if r['model'] == m])} for m in MODEL_COUNTS],
               'prediction_a': 2 if precision is None else int(precision >= 0.8),
               'prediction_b': 3, 'part_b': 4, 'model_calls': 0, 'gpu_count': 0, 'actual_ru': None}
    return {'schema_version': 1, 'notes': rows}, summary
