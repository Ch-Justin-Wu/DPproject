"""Stage 2B. CPU-only analysis of the three archived CSVs per category.

The sampling unit is a test folder, a proxy for one object. The primary
estimand still weights images equally. The secondary estimand conditions on
objects with eligible images in both size groups and gives each object one vote.
"""
import csv
import hashlib
import re
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

SEED, REPS = 20261212, 10000
MODELS = ('dinomaly', 'inp')
POLICIES = ('nonzero', 'gt05', 'shared_nn')
CODES = ('AK', 'HS', 'QS', 'ZW')
METHODS = [(m, p) for m in MODELS for p in POLICIES]
# Table 4: all objects, anomaly views, Q25 source pixels, eligible small/other, both.
LOCK = {'toy': (755, 2190, 565, 550, 1640, 179),
        'toy_brick': (754, 1536, 698.5, 383, 1152, 110)}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _index(path):
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    index = {r['sample_id']: r for r in rows}
    _require(len(rows) == len(index), 'duplicate sample_id in ' + str(path))
    return index


def _load(results, cat):
    n, positives, q25, ns, nr, nb = LOCK[cat]
    meta = _index(results / 'masks' / cat / 'meta.csv')
    data = {m: _index(results / m / cat / 'localization_by_image.csv') for m in MODELS}
    _require(all(t.keys() == meta.keys() for t in data.values()), 'unmatched CSV IDs')
    areas = [int(r['source_pixels']) for r in meta.values() if r['label'] == '1']
    _require(len(areas) == positives and np.quantile(areas, .25) == q25, 'Q25 mismatch')
    folders, stamp_of, owner = defaultdict(list), {}, {}
    selected = [[], []]
    empty = []
    # Each row is six exact percentage coverages. Keep empty folders in the frame.
    groups = defaultdict(lambda: [[], []])
    normal_ng = 0
    for sid in sorted(meta):
        r = meta[sid]
        folder, name = sid.rsplit('/', 1)
        parts = folder.split('/')
        _require(parts[0] == cat and re.fullmatch(r'S\d+', parts[-1])
                 and (parts[1:-1] == ['OK'] or (len(parts) == 4 and parts[1] == 'NG'
                     and parts[2] in CODES)), 'folder mismatch: ' + sid)
        stem = '_'.join((cat, parts[-1][1:], *parts[1:-1], r['view']))
        match = re.fullmatch(re.escape(stem) + r'_(\d{14})\.jpg', name)
        _require(match is not None, 'filename mismatch: ' + sid)
        stamp = match.group(1)
        _require(stamp_of.setdefault(folder, stamp) == stamp
                 and owner.setdefault(stamp, folder) == folder, 'timestamp mismatch: ' + sid)
        folders[folder].append(r)
        pair = groups[folder]
        px = int(r['source_pixels'])
        pos = r['label'] == '1'
        _require(r['label'] in ('0', '1') and pos == (px > 0) == (r['anomaly_class'] != 'OK')
                 and int(r['source_total']) == 1024**2, 'metadata mismatch: ' + sid)
        normal_ng += int(not pos and parts[1] == 'NG')
        small = pos and px <= q25
        for m in MODELS:
            t = data[m][sid]
            _require(t['label'] == r['label'] and int(t['small']) == int(small)
                     and float(t['source_fraction']) == px / 1024**2, 'group mismatch: ' + sid)
        sizes = [int(r[p + '_pixels']) for _, p in METHODS]
        hits = [int(data[m][sid][p + '_hits']) for m, p in METHODS]
        _require(all(int(data[m][sid][p + '_pixels']) == a and 0 <= h <= min(655, a)
                     for (m, p), h, a in zip(METHODS, hits, sizes)), 'count mismatch: ' + sid)
        _require(not any(sizes) or (pos and all(sizes)), 'inconsistent nonempty IDs: ' + sid)
        if pos and all(sizes):
            g = 0 if small else 1
            selected[g].append(sid)
            pair[g].append([Fraction(100 * h, a) for h, a in zip(hits, sizes)])
        elif pos:
            empty.append(sid)

    keys = sorted(folders)
    codes = []
    for key in keys:
        rows = folders[key]
        _require(sorted(r['view'] for r in rows) == ['C1', 'C2', 'C3', 'C4', 'C5'],
                 'view set mismatch: ' + key)
        code = key.split('/')[-2]
        actual = {r['anomaly_class'] for r in rows} - {'OK'}
        _require(actual == (set() if code == 'OK' else {code}), 'defect codes: ' + key)
        codes.append(code)
    _require(len(keys) == len(owner) == n and list(map(len, selected)) == [ns, nr],
             'unexpected object or eligible view counts')

    # Additive per-object totals preserve the multiplicity of every eligible view.
    totals = np.zeros((n, 2, 1 + len(METHODS)), dtype=np.float64)
    differences = []
    for i, key in enumerate(keys):
        pair = groups[key]
        sums = []
        for j, rows in enumerate(pair):
            sums.append([sum(row[k] for row in rows) for k in range(len(METHODS))])
            totals[i, j] = [len(rows)] + sums[-1]
        if all(pair):
            differences.append([a / len(pair[0]) - b / len(pair[1])
                                for a, b in zip(*sums)])
    _require(len(differences) == nb, 'unexpected cross-group population')

    def counts(block):
        s, r = block[:, :, 0].T
        return dict(small_views=int(s.sum()), remaining_views=int(r.sum()),
                    small_objects=int((s > 0).sum()), remaining_objects=int((r > 0).sum()),
                    cross_objects=int(((s > 0) & (r > 0)).sum()))

    codes = np.array(codes)
    info = dict(objects=n, timestamps=len(owner), views=len(meta), anomaly_views=positives,
                ng_objects=int((codes != "OK").sum()), normal_views_in_ng=normal_ng, common_views=ns + nr, empty_ids=empty,
                small_before_exclusion=sum(a <= q25 for a in areas),
                q25_ties=sum(a == q25 for a in areas), **counts(totals))
    info['by_code'] = {c: counts(totals[codes == c]) for c in CODES}
    info['id_sha256'] = {k: hashlib.sha256(''.join(s + '\n' for s in ids).encode()).hexdigest()
                         for k, ids in zip(('small', 'remaining'), selected)}
    return info, codes, totals, np.array(differences, dtype=np.float64)


def _draws(n):
    # Each RNG is fresh. Fix dtype, ordering and byte order for cross-host replay.
    draws = np.random.RandomState(SEED).randint(0, n, size=(REPS, n), dtype=np.int32)
    return draws, hashlib.sha256(draws.astype('<i4', copy=False).tobytes()).hexdigest()


def _stat(series):
    """Index zero is the observed value. Undefined replicates are counted, never redrawn."""
    values = series[1:][np.isfinite(series[1:])]
    valid = int(values.size)
    return dict(point=float(series[0]) if np.isfinite(series[0]) else None,
                boot_mean=float(values.mean()) if valid else None,
                se=float(values.std(ddof=1)) if valid > 1 else None,
                ci95=np.percentile(values, [2.5, 97.5]).tolist() if valid else [None, None],
                valid=valid, invalid=REPS - valid)


def _means(block):
    counts, sums = block[:, :1], block[:, 1:]
    return np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts > 0)


def run_category(results: Path, cat: str) -> dict:
    """Return a strict JSON-compatible summary. No disk writes or GPU operations."""
    info, codes, totals, differences = _load(Path(results), cat)
    n, m = len(totals), len(differences)
    draws, full_hash = _draws(n)
    # Row 0 uses every object once. Subsequent rows are multinomial multiplicities.
    weights = np.ones((REPS + 1, n), dtype=np.float64)
    for i, row in enumerate(draws, 1):
        weights[i] = np.bincount(row, minlength=n)
    del draws
    _require(np.all(weights.sum(axis=1) == n), 'incorrect draw size')
    code_totals = {}
    for c in CODES:
        idx = codes == c
        sums = weights[:, idx] @ totals[idx].reshape(idx.sum(), -1)
        code_totals[c] = sums.reshape(REPS + 1, 2, -1)
    # Folders with no eligible views have zero totals, but take part in every draw.
    all_totals = sum(code_totals.values())
    measures = {'overall': _means(all_totals.sum(axis=1)),
                'small': _means(all_totals[:, 0]), 'remaining': _means(all_totals[:, 1])}
    strata = {c: (_means(t[:, 0]), _means(t[:, 1])) for c, t in code_totals.items()}
    del weights
    cross_draws, cross_hash = _draws(m)
    cross_means = np.vstack((differences.mean(axis=0), differences[cross_draws].mean(axis=1)))

    image, shift, within = {}, {}, {}
    for model in MODELS:
        image[model], within[model] = {}, {}
        nz, gt = (METHODS.index((model, p)) for p in ('nonzero', 'gt05'))
        shift[model] = {g + '_pp': _stat(x[:, gt] - x[:, nz]) for g, x in measures.items()}
        for p in POLICIES:
            j = METHODS.index((model, p))
            row = {g + '_pct': _stat(x[:, j]) for g, x in measures.items()}
            row['gap_pp'] = _stat(measures['small'][:, j] - measures['remaining'][:, j])
            row['by_code'] = {c: dict(small_pct=_stat(s[:, j]), remaining_pct=_stat(r[:, j]),
                                      gap_pp=_stat(s[:, j] - r[:, j]))
                              for c, (s, r) in strata.items()}
            image[model][p] = row
            x = differences[:, j]
            lo, mid, hi = np.percentile(x, [25, 50, 75]).tolist()
            within[model][p] = dict(mean_pp=_stat(cross_means[:, j]), q25_pp=lo,
                                    median_pp=mid, q75_pp=hi, negative_n=int((x < 0).sum()),
                                    negative_fraction=float((x < 0).mean()))

    protocol = dict(verified='C1-C5 exactly once, timestamp bijective, one non-OK code per NG folder',
                    seed=SEED, replicates=REPS, q25_pixels=LOCK[cat][2], source_total=1024**2,
                    q25_fraction=LOCK[cat][2] / 1024**2,
                    rng='numpy.random.RandomState(MT19937).randint(0,n,(10000,n),dtype=int32)',
                    reset='each category and each population; shared across methods and strata',
                    order='lexicographic sample_id parent; cross subset retains order',
                    draw_sha256_le_i4={'full': full_hash, 'cross': cross_hash},
                    interval='linear percentile 2.5%,97.5%; finite replicates; SE ddof=1',
                    groups='fixed Q25 of all anomalous source fractions, <= small; common nonempty only',
                    image='all test objects sampled; equal eligible view weights; gap=small-remaining',
                    shift='paired gt05-nonzero on identical eligible views',
                    within='cross objects sampled; equal weight for each within-object small-remaining')
    return dict(protocol=protocol, counts=info, image=image, shift=shift, within=within)
