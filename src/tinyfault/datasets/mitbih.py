"""WFDB MLII reader, full-record SOS filtering and patient-disjoint beats."""
from collections import Counter
from itertools import combinations

import numpy as np
from scipy.signal import butter, sosfiltfilt
import wfdb

from ..utils.seeds import ordered_split_ids
from .common import ArrayDataset, check_disjoint, file_hash, finish, inventory


def normalize_beats(signal, peaks):
    x = np.stack([signal[r-90:r+166] for r in peaks])
    x = (x-x.mean(axis=1, keepdims=True))/np.maximum(x.std(axis=1, keepdims=True, ddof=0),1e-8)
    return x[:,None,:].astype(np.float32)


def choose_validation(record_counts):
    pool = sorted(record_counts)
    ids = [','.join(map(str,c)) for c in combinations(pool,4)]
    for name in ordered_split_ids('mitbih-val-records', ids):
        chosen = list(map(int,name.split(',')))
        a = np.sum([record_counts[r] for r in chosen],axis=0)
        b = np.sum([record_counts[r] for r in pool if r not in chosen],axis=0)
        if np.all(a[:4]>0) and np.all(b[:4]>0):
            return chosen
    raise ValueError('No valid four-record MIT-BIH validation combination')


def label_map(recipe):
    return {symbol:i for i,c in enumerate(recipe['classes']) for symbol in recipe['preprocessing']['label_map'][c]}


def filter_coefficients():
    return butter(4,[0.5,40],btype='bandpass',fs=360,output='sos')


def read_record(root, rec, mapping, sos):
    base = root/str(rec)
    header = wfdb.rdheader(str(base))
    if header.fs != 360 or header.sig_name.count('MLII') != 1:
        raise ValueError(f'Missing MLII / wrong sample rate: {rec}')
    channel = header.sig_name.index('MLII')
    record = wfdb.rdrecord(str(base),channels=[channel],physical=True)
    signal = record.p_signal[:,0]
    if len(signal) != header.sig_len or not np.isfinite(signal).all():
        raise ValueError(f'Invalid MIT-BIH signal {rec}')
    filtered = sosfiltfilt(sos,signal)
    ann = wfdb.rdann(str(base),'atr')
    selected = [(int(r),mapping[s]) for r,s in zip(ann.sample,ann.symbol) if s in mapping]
    valid = [(r,y) for r,y in selected if r>=90 and r+166<=len(signal)]
    x = normalize_beats(filtered,[r for r,_ in valid])
    labels = np.array([y for _,y in valid],dtype=np.int64)
    ids = [f'{rec}/{r}' for r,_ in valid]
    details = {'lead_index':channel,'samples':len(signal),
        'mapped_raw_counts':np.bincount([y for _,y in selected],minlength=5).tolist(),
        'kept_counts':np.bincount(labels,minlength=5).tolist(),
        'boundary_dropped':len(selected)-len(valid),
        'unmapped_symbols':dict(Counter(s for s in ann.symbol if s not in mapping))}
    return x, labels, ids, details


def build(config, root, manifest_root, processed_root):
    root = root / 'mit-bih-arrhythmia-database-1.0.0'
    recipe = config['dataset']; split = recipe['split']
    checksum_path = root/'SHA256SUMS.txt'
    expected = dict((line.split()[1].lstrip('*'),line.split()[0]) for line in checksum_path.read_text().splitlines())
    files = [root/f'{r}.{ext}' for r in range(100,235) if (root/f'{r}.hea').exists() for ext in ('hea','dat','atr')]
    for path in files:
        if expected.get(path.name) != file_hash(path):
            raise ValueError(f'MIT-BIH checksum mismatch: {path.name}')
    mapping = label_map(recipe)
    arrays, targets, ids, details = {}, {}, {}, {}
    records = split['development_records'] + split['test_records']
    sos = filter_coefficients()
    for rec in records:
        arrays[rec], targets[rec], ids[rec], details[str(rec)] = read_record(root, rec, mapping, sos)
    val = choose_validation({r:np.bincount(targets[r],minlength=5) for r in split['development_records']})
    groups = {'train':sorted(set(split['development_records'])-set(val)), 'validation':val,
              'test':split['test_records']}
    patients = {s:[201 if r==202 else r for r in rs] for s,rs in groups.items()}
    check_disjoint(patients)
    ds, splits, labels = {}, {}, {}
    for s,rs in groups.items():
        x=np.concatenate([arrays[r] for r in rs]); y=np.concatenate([targets[r] for r in rs])
        ds[s]=ArrayDataset(x,y,np.arange(len(y)))
        splits[s]=[item for r in rs for item in ids[r]]; labels[s]=y.tolist()
    counts=np.bincount(np.array(labels['train']),minlength=5)
    weights=np.zeros(5); present=counts>0; weights[present]=1/counts[present]; weights[present]/=weights[present].mean()
    return finish(config,ds,splits,inventory(root,files+[checksum_path]),
        {'labels':labels,'records':groups,'patients':patients,'record_details':details,
         'excluded_records':[102,104,107,201,217], 'class_weights_train_only':weights.tolist(),
         'filter':'scipy 1.16.3 butter(4,[0.5,40],fs=360,bandpass,sos); sosfiltfilt defaults',
         'reader':'wfdb 4.3.0; physical MLII by header name'},manifest_root)
