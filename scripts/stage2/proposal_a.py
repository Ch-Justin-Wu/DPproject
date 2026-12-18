"""Exact pixel AP audit for one fixed-score model/category pair. CPU and NumPy only.

B = nonzero, K = gt05, R = B \\ K. Scores descend over the distinct B levels.
H, K, R with a level index denote counts at or above the level, including ties.
At that level k_t and r_t positives contribute (k_t + r_t)(K_t + R_t)/H_t
to n*A, and k_t*K_t/H_t to k*G. Subtraction gives two nonnegative losses.
The spillover k_t*R_t/H_t can also be assigned to its originating R scores s
as r_s * sum_{t <= s}(k_t/H_t). Ties are inclusive in both directions.
"""
import csv
import math
from pathlib import Path

import numpy as np

POLICIES = ("nonzero", "gt05", "shared_nn")
CUTS = ((1, "0.1"), (5, "0.5"), (10, "1"), (50, "5"))  # per thousand
TOL = 1e-10


def _require(ok, *detail):
    if not ok:
        raise ValueError(detail)


def _csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _indexed(rows, key, expected, source):
    table = {row[key]: row for row in rows}
    _require(len(rows) == len(table) == len(expected) and set(table) == set(expected),
             "duplicate, missing, or unexpected " + key, str(source))
    return table


def _scan(results, model, cat):
    folder, mdir = results / model / cat, results / "masks" / cat
    ids, mids = [(p / "ids.txt").read_text().splitlines() for p in (folder, mdir)]
    mask_index = {v: i for i, v in enumerate(mids)}
    _require(len(ids) == len(set(ids)) == len(mids) == len(mask_index) > 0
             and set(ids) == set(mids) and all(s.strip() for s in ids), "ids", model, cat)
    meta = _indexed(_csv(mdir / "meta.csv"), "sample_id", ids, "meta.csv")
    loc = _indexed(_csv(folder / "localization_by_image.csv"), "sample_id", ids,
                   "localization_by_image.csv")
    summaries = [row for row in _csv(results / "summary.csv")
                 if row["model"] == model and row["category"] == cat]
    ref = _indexed(summaries, "policy", POLICIES, "summary.csv")
    maps = np.load(str(folder / "maps.npy"), mmap_mode="r", allow_pickle=False)
    masks = {p: np.load(str(mdir / (p + ".npy")), mmap_mode="r", allow_pickle=False)
             for p in POLICIES}
    _require(maps.shape == (len(ids), 256, 256) and maps.dtype == np.float32,
             "map shape/dtype", maps.shape, maps.dtype)
    for p, arr in masks.items():
        _require(arr.shape == maps.shape and arr.dtype == np.uint8, p, arr.shape, arr.dtype)

    pieces = {p: [] for p in POLICIES + ("R",)}
    empty = dict.fromkeys(POLICIES, 0)
    anomalies, at_cut_ties, max_score_err, straddlers = 0, 0, 0.0, []
    for i, sid in enumerate(ids):
        j, mrow, lrow = mask_index[sid], meta[sid], loc[sid]
        label = int(mrow["label"])
        _require(label in (0, 1) and int(lrow["label"]) == label, sid, "label")
        anomalies += label
        f = maps[i].reshape(-1)
        _require(np.isfinite(f).all(), sid, "nonfinite scores")
        # Reproduce stage 1 exactly. A tie across rank 655 does NOT expand this set.
        top = np.argpartition(f, f.size - 655)[-655:]
        cutoff = f[top].min()
        above = int(np.count_nonzero(f > cutoff))
        tied = int(np.count_nonzero(f == cutoff))
        _require(above < 655 <= above + tied, sid, "top-655 rank")
        at_cut_ties += int(tied > 1)
        if above + tied > 655:
            straddlers.append(dict(sample_id=sid, cutoff=float(cutoff), strictly_above=above,
                                   tied=tied, taken=655 - above, excluded=above + tied - 655))
        err = abs(float(f[top].mean(dtype=np.float64)) - float(lrow["score"]))
        _require(err < TOL, sid, "top655 score", err)
        max_score_err = max(max_score_err, err)
        b = {}
        for p, arr in masks.items():
            raw = arr[j].reshape(-1)
            _require(raw.max() <= 1, sid, p, "nonbinary uint8")
            b[p] = raw.astype(bool)
            area = int(np.count_nonzero(b[p]))
            hits = int(np.count_nonzero(b[p][top]))
            _require(area == int(mrow[p + "_pixels"]) == int(lrow[p + "_pixels"]),
                     sid, p, "area", area)
            _require(hits == int(lrow[p + "_hits"]), sid, p, "hits", hits, lrow[p + "_hits"])
            _require(label or area == 0, sid, p, "positive in normal image")
            empty[p] += int(label and area == 0)
            if area:
                pieces[p].append(f[b[p]])
        _require(not (b["gt05"] & ~b["nonzero"]).any(), sid, "gt05 outside nonzero")
        if label:
            pieces["R"].append(f[b["nonzero"] & ~b["gt05"]])
    for p, row in ref.items():
        _require(int(row["n"]) == len(ids) and int(row["n_anomaly"]) == anomalies
                 and int(row["empty"]) == empty[p], p, "summary totals")
    checks = dict(images=len(ids), anomalies=anomalies, normal_images=len(ids) - anomalies,
                  reordered_images=sum(mask_index[sid] != i for i, sid in enumerate(ids)),
                  unique_equal_id_sets=True, scores_all_finite=True, binary_masks=True,
                  gt05_subset=True, areas_compared_per_csv=3 * len(ids), area_mismatches=0,
                  top655_hits_compared=3 * len(ids), top655_hit_mismatches=0,
                  top655_max_score_error=max_score_err, top655_tied_images=at_cut_ties,
                  top655_straddling_images=len(straddlers), top655_tie_details=straddlers)
    # Only one full-size float32 workspace. The read-only maps are never sorted in place.
    scores = np.array(maps.reshape(-1), dtype=np.float32, copy=True)
    return scores, {p: np.concatenate(parts) for p, parts in pieces.items()}, ref, checks


def _ap(scores, positives):
    """Stand-alone AP for each mask, with all tied positives sharing precision."""
    levels, freq = np.unique(positives, return_counts=True)
    predicted = scores.size - np.searchsorted(scores, levels, side="left")
    tp = np.cumsum(freq[::-1], dtype=np.int64)[::-1]
    return math.fsum(freq * (tp / predicted)) / positives.size


def _stats(sorted_values, start, stop):
    """Bounds are ranks in descending order. Interpolate order statistics without copying."""
    size = sorted_values.size
    x = sorted_values[size - stop:size - start]
    out = dict(count=int(x.size), fraction=x.size / size,
               mean=float(x.mean(dtype=np.float64)) if x.size else None)
    for pct in (10, 25, 50, 75, 90):
        if x.size:
            lo, rem = divmod((x.size - 1) * pct, 100)
            val = float(x[lo])
            if rem:
                val += (float(x[lo + 1]) - val) * (rem / 100)
        else:
            val = None
        out["q" + str(pct)] = val
    return out


def _compute(scores, pos, ref, checks):
    scores.sort()
    N = int(scores.size)
    n, k, r = (int(pos[p].size) for p in ("nonzero", "gt05", "R"))
    _require(n == k + r and k > 0 and r > 0, "expected both retained and stripped pixels")
    aps = {}
    for p in POLICIES:
        estimate, reported = _ap(scores, pos[p]), float(ref[p]["ap"])
        err = abs(estimate - reported)
        _require(err < TOL, p, "AP vs. summary.csv", estimate, reported, err)
        aps[p] = dict(ap=estimate, summary_ap=reported, abs_error=err,
                      pixels=int(pos[p].size), empty=int(ref[p]["empty"]))
    kept, removed = pos["gt05"], pos["R"]
    kept.sort()
    removed.sort()
    levels, freq = np.unique(pos["nonzero"], return_counts=True)
    # Work in descending score order. Differencing inclusive counts handles exact ties.
    K = (k - np.searchsorted(kept, levels, side="left"))[::-1]
    R = (r - np.searchsorted(removed, levels, side="left"))[::-1]
    kt, rt = np.diff(np.r_[0, K]), np.diff(np.r_[0, R])
    _require(np.array_equal(kt + rt, freq[::-1]) and K[-1] == k and R[-1] == r,
             "positive tie groups")
    H = (N - np.searchsorted(scores, levels, side="left"))[::-1]
    old, new = (K + R) / H, K / H
    A = math.fsum((kt + rt) * old) / n
    G = math.fsum(kt * new) / k
    loss = dict(L_direct=rt * old, L_fp_penalty=kt * (R / H))
    # Extended precision for long cumulative chains. fsum on float64 elsewhere.
    loss["L_fp_source"] = rt * np.cumsum((kt / H)[::-1], dtype=np.longdouble)[::-1]
    totals = {key: math.fsum(x) for key, x in loss.items()}
    D, F = totals["L_direct"], totals["L_fp_penalty"]
    PK, PR = (n * A - D) / k, D / r
    fraction = r / n
    gain, penalty = fraction * (PK - PR), -F / k
    delta = G - A
    residuals = dict(ap_A=A - aps["nonzero"]["ap"], ap_G=G - aps["gt05"]["ap"],
                     precision_sum=(n*A - k*G) - (D + F),
                     ap_three_term=delta - (fraction*G - D/n - F/n),
                     ap_two_term=delta - (gain + penalty),
                     retained_old=PK - math.fsum(kt * old)/k,
                     retained_new=G - (PK + penalty),
                     mixture=A - (k/n * PK + fraction * PR),
                     reverse_credit=F - totals["L_fp_source"])
    out = dict(N=N, n=n, k=k, r=r, r_over_n=fraction, A=A, G=G, delta_ap=delta,
               delta_pp=100*delta, P_K_old=PK, P_R_old=PR, P_K_new=G,
               L_fp_per_stripped=F/r, P_R_over_P_K=PR/PK, selection_gain=gain, fp_penalty=penalty,
               selection_gain_pp=100*gain, fp_penalty_pp=100*penalty,
               fp_penalty_per_fraction=penalty/fraction,
               fp_penalty_per_10pct_pp=10*penalty/fraction,
               fp_penalty_per_10000_pp=100*penalty*10000/r,
               normalization_pp=100*fraction*G, direct_pp=-100*D/n,
               spillover_pp=-100*F/n, L_direct_pp=-100*D/n, L_fp_penalty_pp=-100*F/k,
               L_fp_source_pp=-100*totals["L_fp_source"]/k,
               ap_checks=aps, checks=checks, residuals=residuals,
               precision_sum_before=n*A, precision_sum_after=k*G,
               distinct_positive_scores=int(levels.size), **totals)
    vectors = dict(ALL=scores, K=kept, R=removed)
    cutoffs, bands, cumulative = [], [], []
    zero = dict.fromkeys(vectors, 0)
    zero["levels"] = 0

    def band(label, left, right):
        row = dict(label=label)
        for key, vector in vectors.items():
            row[key] = _stats(vector, left[key], right[key])
        size = row["ALL"]["count"]
        for key in ("K", "R"):
            row[key]["fraction_of_band"] = row[key]["count"] / size if size else None
        sl = slice(left["levels"], right["levels"])
        for key, values in loss.items():
            value = math.fsum(values[sl])
            row[key] = value
            row[key + "_share"] = value/totals[key] if totals[key] else None
            row[key + "_pp"] = -100 * value/(n if key == "L_direct" else k)
            row[key + "_three_term_pp"] = -100 * value/n
        row["fp_penalty_pp"] = -100 * row["L_fp_penalty"]/k
        row["fp_source_pp"] = -100 * row["L_fp_source"]/k
        row["normalization_pp"] = 100 * row["R"]["count"] * G/n
        row["selection_gain_pp"] = 100 * (row["R"]["count"]*PK - row["L_direct"])/n
        # Source-based two-term allocation. Other conventions only agree on totals.
        row["delta_source_pp"] = row["selection_gain_pp"] + row["fp_source_pp"]
        return row

    left, previous = zero, "0"
    for per_mille, pct in CUTS:
        target = (N * per_mille + 999) // 1000
        t = scores[N - target]
        right = {key: int(x.size - np.searchsorted(x, t, side="left"))
                 for key, x in vectors.items()}
        right["levels"] = int(levels.size - np.searchsorted(levels, t, side="left"))
        realized = right["ALL"]
        above = int(N - np.searchsorted(scores, t, side="right"))
        _require(above < target <= realized, "cutoff rank", pct)
        label = "top" + pct + "%"
        cutoffs.append(dict(label=label, requested_fraction=per_mille/1000,
                            requested_count=target, cutoff=float(t), strictly_above=above,
                            tied=realized-above, straddles=realized > target,
                            extra=realized-target, realized_count=realized,
                            realized_fraction=realized/N, realized_percent=100*realized/N))
        bands.append(band(previous + "–" + pct + "%", left, right))
        cumulative.append(band(label, zero, right))
        left, previous = right, pct
    end = {key: int(x.size) for key, x in vectors.items()}
    end["levels"] = int(levels.size)
    bands.append(band(previous + "–100%", left, end))
    for key in vectors:
        _require(sum(row[key]["count"] for row in bands) == end[key], "band counts", key)
    for key, value in totals.items():
        residuals["bands_" + key] = math.fsum(row[key] for row in bands) - value
    residuals["bands_delta"] = math.fsum(row["delta_source_pp"] for row in bands)/100 - delta
    for key, err in residuals.items():
        _require(abs(err) < TOL, key, err)
    out.update(cutoffs=cutoffs, bands=bands, cumulative=cumulative)
    return out


def run_pair(results: Path, model: str, cat: str) -> dict:
    """Read project/results without writing. Call sequentially to bound peak memory."""
    out = _compute(*_scan(Path(results), model, cat))
    return dict(model=model, category=cat, **out)
