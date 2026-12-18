"""Second CPU calculation from the arrays, independent of proposal_a.
Positive finite IEEE-754 binary32 scores have ordered int32 bit patterns.
One counter per bit pattern is lossless (no approximate AP bins).
"""
from pathlib import Path
import math
import numpy as np

POL = ('nonzero', 'gt05', 'shared_nn')


def audit_ranks(results: Path, model: str, cat: str):
    folder, ref = results/model/cat, results/'masks'/cat
    y = np.load(folder/'maps.npy', mmap_mode='r', allow_pickle=False)
    idx = {s: i for i, s in enumerate((folder/'ids.txt').read_text().splitlines())}
    ids = (ref/'ids.txt').read_text().splitlines()
    assert len(ids) == len(idx) == len(y) and set(ids) == set(idx)
    assert y.dtype == np.float32 and 0 < y.min() <= y.max() < np.inf
    lo = int(y.min().view('i4'))
    assert int(y.max().view('i4')) - lo < 70000000  # bound memory on these caches
    freq = np.bincount(y.view('i4').ravel() - lo)
    cdf = freq.cumsum()
    N = int(cdf[-1])
    assert N == y.size
    def at(rank):  # ascending, zero based
        return (np.searchsorted(cdf, rank, side='right') + np.int32(lo)).astype('i4').view('f4')
    def ge(a):
        bit = a.view('i4') - lo
        return N - cdf[bit] + freq[bit]

    # Reverse lookup: follow the mask file order and join each image from the map file.
    masks = [np.load(ref/(s+'.npy'), mmap_mode='r', allow_pickle=False) for s in POL]
    parts = {s: [] for s in (*POL, 'R')}
    ties = []
    case = {}
    for j, sid in enumerate(ids):
        f = y[idx[sid]]
        b, k, nn = [m[j] == 1 for m in masks]
        r = b ^ k
        for key, m in zip(parts, [b, k, nn, r]):
            parts[key].append(f[m])
        cut = np.partition(f, -655, axis=None)[-655]
        if (f >= cut).sum() > 655:
            ties.append(sid)
        if Path(sid).name.startswith(('toy_0088_NG_HS_C4_', 'toy_brick_0092_NG_QS_C2_')):
            assert sid not in ties
            union = b | k | nn
            yy, xx = np.nonzero(union)
            pad = max(8, int(max(np.ptp(yy), np.ptp(xx)) * 0.22))
            case = dict(sample_id=sid, areas=[int(m.sum()) for m in (b,k,nn,r)],
                        hits=[int((m & (f>=cut)).sum()) for m in (b,k,nn,r)],
                        window_xyxy=[max(0,int(xx.min())-pad),max(0,int(yy.min())-pad),
                                     min(256,int(xx.max())+pad+1),min(256,int(yy.max())+pad+1)],
                        xor=int((k^nn).sum()), k_only=int((k & ~nn).sum()),
                        nn_only=int((nn & ~k).sum()), min=float(f.min()), max=float(f.max()))
    assert case
    pos = {s: np.sort(np.concatenate(v)) for s, v in parts.items()}
    K, R = pos['gt05'], pos['R']
    def positive_ge(sorted_positive, thresholds):
        return len(sorted_positive) - np.searchsorted(sorted_positive, thresholds)
    def old_precision(scores):
        return positive_ge(pos['nonzero'], scores) / ge(scores)
    # Each positive contributes separately. Inclusive ranks give identical precision at a tie.
    ap = {p: math.fsum(positive_ge(pos[p], pos[p]) / ge(pos[p])) / len(pos[p]) for p in POL}
    direct = old_precision(R)
    evaluated = old_precision(K) - positive_ge(K, K) / ge(K)
    # For each R, sum 1/H for every K scoring no more than it, including ties.
    source = np.r_[np.longdouble(0), np.cumsum(1 / ge(K), dtype=np.longdouble)][
        np.searchsorted(K, R, side='right')]
    assert abs(math.fsum(evaluated)-math.fsum(source)) < 1e-10
    output = dict(ap=ap, P_K_old=math.fsum(old_precision(K))/len(K),
                  P_R_old=math.fsum(direct)/len(R), L_direct=math.fsum(direct),
                  L_fp_penalty=math.fsum(source), ties=ties, case=case, bands=[])
    # Audit quantiles via exact order statistics, means via the score frequencies.
    bounds = [0]
    for d in [1,5,10,50]:
        x = at(N - (d*N+999)//1000)
        bounds.append(int(ge(x)))
    bounds.append(N)
    def measure(start, end):
        if start == end:
            return None
        ranks = (end-start-1) * np.array([.1,.25,.5,.75,.9]) + (N-end)
        a = at(np.floor(ranks)).astype(float)
        b = at(np.ceil(ranks)).astype(float)
        q = a + (b-a)*(ranks-np.floor(ranks))
        l,h = [int(at(rank).view('i4'))-lo for rank in [N-end,N-start-1]]
        acc = []
        for i in range(l,h+1,1000000):
            w = freq[i:min(i+1000000,h+1)]
            vals = np.arange(lo+i,lo+i+len(w),dtype='i4').view('f4')
            acc.append(np.sum(vals*w, dtype=np.float64))
        return [*q.tolist(),math.fsum(acc)/(end-start)]
    for start, end in list(zip(bounds[:-1],bounds[1:])) + [(0,e) for e in bounds[1:5]]:
        l, h = at(N-end), at(N-start-1)
        row = dict(lower=float(l), upper=float(h), count=end-start,
                   all_stats=measure(start,end))
        filt = {}
        for tag, v in [('K',K),('R',R)]:
            f = (v >= l) & (v <= h)
            filt[tag] = f
            vals = v[f].astype(float)
            row[tag] = len(vals)
            row[tag+'_stats'] = (np.percentile(vals,[10,25,50,75,90]).tolist()+
                                  [float(vals.mean())] if len(vals) else None)
        row.update(direct=math.fsum(direct[filt['R']]), source=math.fsum(source[filt['R']]),
                   evaluated=math.fsum(evaluated[filt['K']]))
        row['at_lower'] = int(freq[int(l.view('i4'))-lo])
        output['bands'].append(row)
    return output
