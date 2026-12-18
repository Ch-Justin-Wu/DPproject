"""Evaluate a fixed float32 anomaly map against three reference masks, on CPU."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
POLICIES = ("nonzero", "gt05", "shared_nn")
MODELS = ("dinomaly", "inp")
CATEGORIES = ("toy", "toy_brick")


def write_csv(path, rows):
    tmp = path.with_suffix(".partial")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def exact_ap(all_sorted, positives):
    # Only recall increments at distinct scores with at least one positive.
    # Left search in all scores counts every example tied at the boundary.
    scores, counts = np.unique(positives, return_counts=True)
    tp = np.cumsum(counts[::-1], dtype=np.int64)[::-1]
    predicted = len(all_sorted) - np.searchsorted(all_sorted, scores, side="left")
    return float(np.dot(counts, tp / predicted) / len(positives))


def self_test():
    rng = np.random.RandomState(711)
    for n in (12, 320):
        for dtype in (np.int32, np.float32):
            scores = (rng.random_sample(n)*5).astype(dtype)
            mask = rng.random_sample(n)>.7
            mask[0] = True
            expected = average_precision_score(mask,scores)
            actual = exact_ap(np.sort(scores), scores[mask])
            assert abs(expected-actual)<1e-12,(expected,actual)


def analyze(model, category):
    folder = RESULTS / model / category
    mdir = RESULTS / "masks" / category
    assert (folder / "READY").exists() and (mdir / "READY").exists()
    maps = np.load(folder/"maps.npy", mmap_mode="r")
    ids = (folder/"ids.txt").read_text().splitlines()
    mids = (mdir/"ids.txt").read_text().splitlines()
    assert len(set(ids)) == len(ids) == len(mids) == len(maps)
    assert set(ids) == set(mids)
    index = {v:i for i,v in enumerate(mids)}
    with (mdir/"meta.csv").open() as handle:
        meta = {r["sample_id"]:r for r in csv.DictReader(handle)}
    labels = np.array([int(meta[k]["label"]) for k in ids], dtype=bool)
    size = np.array([int(meta[k]["source_pixels"]) / int(meta[k]["source_total"]) for k in ids])
    q25 = float(np.quantile(size[labels], .25))
    small = labels & (size<=q25)
    masks = [np.load(mdir/(p+".npy"), mmap_mode="r") for p in POLICIES]
    ap_positive = [[] for _ in masks]
    cov = np.full((len(ids),3), np.nan)
    areas = np.zeros((len(ids),3), np.int32)
    scores = np.zeros(len(ids))
    rows = []
    for i,k in enumerate(ids):
        f = maps[i].ravel()
        assert np.isfinite(f).all()
        top = np.argpartition(f, f.size-655)[-655:]
        scores[i]=np.mean(f[top], dtype=np.float64)
        row={"sample_id":k, "label":int(labels[i]), "small":int(small[i]), "source_fraction":size[i],"score":scores[i]}
        for j,(policy,ms) in enumerate(zip(POLICIES,masks)):
            m = ms[index[k]].reshape(-1).astype(bool)
            n = int(m.sum())
            hits = int(m[top].sum())
            areas[i,j] = n
            assert n == int(meta[k][policy+"_pixels"])
            if n:
                assert labels[i]
                ap_positive[j].append(f[m])
                cov[i,j] = hits / n
            row[policy+"_pixels"]=n
            row[policy+"_hits"]=hits
        rows.append(row)
    write_csv(folder/"localization_by_image.csv",rows)
    auc = float(roc_auc_score(labels,scores))
    # A single in-memory copy (~1 GiB) is sorted once across the entire category.
    sorted_scores=np.sort(maps.reshape(-1))
    summary=[]
    common = (areas>0).all(axis=1) & labels
    for j,policy in enumerate(POLICIES):
        nonempty = labels & (areas[:,j]>0)
        values = np.concatenate(ap_positive[j])
        assert len(values) == areas[:,j].sum()
        summary.append(dict(model=model,category=category,policy=policy,n=len(ids),n_anomaly=int(labels.sum()),
                            empty=int((labels & ~nonempty).sum()),ap=exact_ap(sorted_scores,values),image_auc=auc,
                            coverage=float(np.mean(cov[nonempty,j])),small_coverage=float(np.mean(cov[small & nonempty,j])),
                            small_n=int((small & nonempty).sum()),small_area_fraction_q25=q25,
                            common_n=int(common.sum()),common_coverage=float(np.mean(cov[common,j]))))
    write_csv(folder/"metrics.csv",summary)
    print(model,category,"complete",flush=True)
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--recompute", action="store_true",
                        help="Rebuild the archived per-image and metric CSVs from complete arrays.")
    args=parser.parse_args()
    self_test()
    if not args.self_test:
        all_rows=[]
        for model in MODELS:
            for category in CATEGORIES:
                path=RESULTS/model/category/"metrics.csv"
                if args.recompute or not path.exists():
                    analyze(model,category)
                else:
                    print("Reusing existing", path, "(use --recompute to read the full arrays)")
                with path.open() as stream:
                    all_rows.extend(csv.DictReader(stream))
        write_csv(RESULTS/"summary.csv",all_rows)
        print("complete: 12 metrics rows")
