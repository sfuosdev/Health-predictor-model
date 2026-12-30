"""Prepare cardio_train.csv with pandas and fixed, grouped split assignments.
Run: python3 src/data_cleaning/prepare_cardio.py --input /path/cardio_train.csv
Requires pandas, numpy, scikit-learn. Outputs are draft v1 for team review.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

RAW = ['id', 'age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo',
       'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'cardio']
FEATURES = ['age_years', 'sex', 'height', 'weight', 'ap_hi', 'ap_lo',
            'cholesterol', 'glucose', 'smoking', 'alcohol', 'physical_activity']
RENAME = dict(zip(['gender', 'height', 'weight', 'cholesterol', 'gluc', 'smoke', 'alco', 'active'],
                  ['sex', 'height', 'weight', 'cholesterol', 'glucose', 'smoking', 'alcohol', 'physical_activity']))
CODES = {'gender': [1, 2], 'cholesterol': [1, 2, 3], 'gluc': [1, 2, 3],
         'smoke': [0, 1], 'alco': [0, 1], 'active': [0, 1], 'cardio': [0, 1]}
INTEGER = ['age', 'gender', 'height', 'ap_hi', 'ap_lo', 'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'cardio']


def clean_rows(raw):
    """Return retained rows and a row-level audit, preserving source IDs.

    All numeric inputs are required in draft v1. Extreme positive height/weight
    are flagged later, because no validated population-specific limits were supplied.
    """
    if list(raw.columns) != RAW:
        raise ValueError(f'Expected these columns in order: {RAW}')
    ids = raw['id'].astype('string').str.strip()
    if ids.isna().any() or ids.eq('').any() or ids.duplicated().any():
        raise ValueError('Source IDs must be present and unique; resolve before splitting.')
    data = raw.copy()
    data['id'] = ids
    reasons = pd.Series('', index=data.index)

    def flag(mask, reason):
        mask = pd.Series(mask, index=data.index).fillna(False)
        reasons.loc[mask] = reasons.loc[mask].map(lambda old: f'{old}|{reason}' if old else reason)

    for col in RAW[1:]:
        text = raw[col].astype('string').str.strip()
        missing = text.isna() | text.isin(['', '?'])
        numeric = pd.to_numeric(text, errors='coerce')
        flag(missing, 'missing_target' if col == 'cardio' else f'missing_{col}')
        flag(~missing & (numeric.isna() | ~np.isfinite(numeric.astype(float))), f'invalid_numeric_{col}')
        data[col] = numeric
        if col in INTEGER:
            flag(numeric.notna() & numeric.mod(1).ne(0), f'noninteger_{col}')
        if col in CODES:
            flag(~missing & numeric.notna() & ~numeric.isin(CODES[col]), f'invalid_code_{col}')
    for col in ['age', 'height', 'weight', 'ap_hi', 'ap_lo']:
        flag(data[col].le(0), f'nonpositive_{col}')
    # Reviewable engineering guardrail for obvious magnitude/unit errors, not a clinical cutoff.
    flag(data['ap_hi'].gt(1000) | data['ap_lo'].gt(1000), 'bp_over_1000_review_rule')
    flag(data['ap_hi'].le(data['ap_lo']), 'systolic_not_above_diastolic')
    eligible = data.loc[reasons.eq('')].sort_values('id', kind='stable')
    duplicate = eligible.duplicated(subset=RAW[1:], keep='first')
    flag(data.index.isin(eligible.index[duplicate]), 'duplicate_non_id_record')
    audit = pd.DataFrame({'record_key': 'cardio-' + ids, 'reason': reasons})
    audit = audit.loc[audit.reason.ne('')].sort_values('record_key').reset_index(drop=True)
    result = data.loc[reasons.eq('')].sort_values('id', kind='stable').reset_index(drop=True)
    return result, audit


def make_manifest(data, seed=42):
    # Identical predictor profiles stay together, including conflicting labels.
    # The dataset does not provide a verified longitudinal patient identifier.
    profile = data[RAW[1:-1]].astype(float).to_csv(index=False, header=False, float_format='%.12g').splitlines()
    groups = pd.Series([hashlib.sha256(row.encode()).hexdigest() for row in profile])
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    folds = np.full(len(data), -1, dtype=int)
    for fold, (_, held) in enumerate(splitter.split(data, data.cardio.astype(int), groups)):
        folds[held] = fold
    assignment = np.where(folds < 2, 'test', np.where(folds == 2, 'validation', 'training'))
    manifest = pd.DataFrame({'record_key': 'cardio-' + data.id,
                             'group_key': groups, 'partition': np.where(folds < 2, 'test', 'development'),
                             'assignment': assignment, 'split_version': f'cardio-v1-seed{seed}'})
    if manifest.record_key.duplicated().any() or manifest.groupby('group_key').assignment.nunique().max() != 1:
        raise ValueError('Split keys/groups are inconsistent.')
    return manifest


def prepare(source, destination):
    source = Path(source)
    destination = Path(destination)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    previous = destination / 'preparation_summary.json'
    if previous.exists() and json.loads(previous.read_text())['input_sha256'] != source_hash:
        raise ValueError('Input version changed. Use a new output directory.')
    raw = pd.read_csv(source, sep=';', dtype='string')
    cleaned, audit = clean_rows(raw)
    manifest = make_manifest(cleaned)
    model = cleaned.rename(columns=RENAME).copy()
    model['age_years'] = model.age / 365.25
    model = model[FEATURES + ['cardio']]
    model.insert(0, 'record_key', manifest.record_key)
    model.insert(1, 'assignment', manifest.assignment)
    for col in FEATURES + ['cardio']:
        if col not in ['age_years', 'weight']:
            model[col] = model[col].astype('int64')
    destination.mkdir(parents=True, exist_ok=True)
    # An established manifest is authoritative; abort rather than silently reassigning.
    path = destination / 'split_manifest.csv'
    if path.exists():
        existing = pd.read_csv(path, dtype=str).fillna('')
        if not existing.equals(manifest.astype(str).fillna('')):
            raise ValueError('Existing manifest differs. Use a new version directory for changed inputs/rules.')
    development = model.loc[manifest.partition.eq('development')].copy()
    test = model.loc[manifest.partition.eq('test')].copy()
    assert set(development.record_key).isdisjoint(test.record_key)
    counts = pd.crosstab(manifest.assignment, cleaned.cardio.astype(int)).to_dict(orient='index')
    summary = {'status': 'draft for team review', 'input_sha256': source_hash,
               'split_version': 'cardio-v1-seed42', 'seed': 42,
               'requested_proportions': {'training': .7, 'validation': .1, 'test': .2},
               'raw_rows': len(raw), 'retained_rows': len(cleaned), 'excluded_rows': len(audit),
               'class_counts_by_assignment': counts,
               'exclusion_reason_counts': audit.reason.str.split('|').explode().value_counts().to_dict(),
               'source_class_counts': raw.cardio.value_counts().to_dict(),
               'review_flags_retained': {'height_outside_120_220': int((cleaned.height.lt(120) | cleaned.height.gt(220)).sum()),
                                         'weight_outside_30_250': int((cleaned.weight.lt(30) | cleaned.weight.gt(250)).sum())},
               'limitations': ['No verified patient identifier or visit timestamps supplied. Matching feature profiles are grouped as a proxy; unseen repeat patients cannot be ruled out.',
                              'Source release version and official split not verified; SHA-256 pins uploaded bytes.',
                              'Positive extreme measurements require team review. Draft exclusion rules are not clinical thresholds.']}
    properties = {}
    for field in FEATURES:
        props = {'type': 'number' if field in ['age_years', 'weight'] else 'integer'}
        properties[field] = props
    for field, codes in {'sex':[1,2], 'cholesterol':[1,2,3], 'glucose':[1,2,3], 'smoking':[0,1], 'alcohol':[0,1], 'physical_activity':[0,1]}.items():
        properties[field]['enum'] = codes
    for field in ['age_years', 'height', 'weight', 'ap_hi', 'ap_lo']:
        properties[field]['exclusiveMinimum'] = 0
    for field in ['ap_hi', 'ap_lo']:
        properties[field]['maximum'] = 1000
    for field, desc in {'age_years':'Source age in days divided by 365.25; retain fractional years.', 'height':'Centimetres.', 'weight':'Kilograms.', 'ap_hi':'Systolic pressure, mmHg. Must exceed ap_lo; enforce in application.', 'ap_lo':'Diastolic pressure, mmHg. Must be below ap_hi.', 'sex':'Original gender code preserved; confirm code meanings with source.', 'cholesterol':'Original ordinal code 1, 2 or 3.', 'glucose':'Original ordinal code 1, 2 or 3.'}.items():
        properties[field]['description'] = desc
    schema = {'$schema':'https://json-schema.org/draft/2020-12/schema', 'title':'Cardio prediction inputs — draft v1',
              'type':'object', 'additionalProperties':False, 'required':FEATURES, 'properties':properties}
    example = dict(zip(FEATURES, [50.0, 2, 168, 62.0, 110, 80, 1, 1, 0, 0, 1]))
    for filename, table in [('split_manifest.csv',manifest), ('excluded_rows.csv',audit), ('development.csv',development), ('test.csv',test)]:
        table.to_csv(destination / filename, index=False, float_format='%.12g', lineterminator='\n')
    for filename, obj in [('input_schema.json',schema), ('example_request.json',example), ('preparation_summary.json',summary)]:
        (destination / filename).write_text(json.dumps(obj, indent=2, sort_keys=True) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', default='data/processed')
    args = parser.parse_args()
    prepare(args.input, args.output)
