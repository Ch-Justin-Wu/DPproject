#!/usr/bin/env python3
"""离线核验表 2–5 和图 1。只读结果文件，不导入实验代码。

逐图量用整数和有理数重算。像素 AP 和按分数段统计的精度损失取自
全精度导出结果。核对代数关系及已导出的区间，不重排热图或重跑抽样。
"""
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby
from pathlib import Path
from statistics import mean, median, quantiles

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = REPO_ROOT / "results"
MODELS = ("dinomaly", "inp")
MASKS = ("nonzero", "gt05", "shared_nn")
CODES = ("AK", "HS", "QS", "ZW")

# 报告中的目标值只用于最后比对。所有差值都在舍入前计算。
# 图数、异常数、面积不同数、面积比中位数、三者均空数、阈值前后总面积、改标比例
TABLE2 = {
    "toy": (3775, 2190, 2190, 71.93, 0, 352447, 251430, 28.66),
    "toy_brick": (3770, 1536, 1535, 74.90, 1, 482914, 391925, 18.84),
}
# Native、统一 >0、统一 >0.5、统一 Shared-NN，列为 D、INP、INP - D
TABLE3 = {
    "toy": ((21.93, 21.59, -0.34), (21.93, 23.84, 1.92),
            (19.66, 21.59, 1.92), (19.64, 21.56, 1.92)),
    "toy_brick": ((28.94, 30.79, 1.85), (28.94, 30.49, 1.55),
                  (28.82, 30.79, 1.97), (28.79, 30.76, 1.96)),
}
# 每种掩码按 MASKS 排列，列为小缺陷、其余、差值、总体
TABLE4 = {
    "toy/dinomaly": ((61.03, 70.64, -9.61, 68.23), (63.08, 71.40, -8.32, 69.31),
                     (62.76, 71.35, -8.59, 69.19)),
    "toy/inp": ((64.25, 71.58, -7.34, 69.74), (66.02, 72.28, -6.26, 70.71),
                (65.68, 72.21, -6.53, 70.57)),
    "toy_brick/dinomaly": ((25.10, 57.25, -32.15, 49.23), (25.27, 58.93, -33.66, 50.53),
                           (25.21, 58.91, -33.71, 50.50)),
    "toy_brick/inp": ((20.79, 58.26, -37.47, 48.91), (20.69, 60.13, -39.44, 50.29),
                      (20.60, 60.09, -39.49, 50.24)),
}
# P_K、P_R、选择收益、TP->FP 惩罚、净变化、每删 10% 正像素的惩罚
TABLE5 = {
    "toy/dinomaly": (23.61, 17.73, 1.687, -3.951, -2.264, -1.378),
    "toy/inp": (25.59, 19.50, 1.746, -4.003, -2.257, -1.397),
    "toy_brick/dinomaly": (31.40, 18.35, 2.459, -2.580, -0.121, -1.369),
    "toy_brick/inp": (33.21, 18.76, 2.722, -2.420, 0.302, -1.284),
}


def expect(name, actual, expected):
    if actual != expected:
        raise ValueError(f"{name}: got {actual!r}, expected {expected!r}")


def close(name, actual, expected, tol=1e-10):
    error = abs(float(actual) - float(expected))
    if not error < tol:  # 同时拒绝 NaN 与无穷值
        raise ValueError(f"{name}: {actual} vs {float(expected)} (tolerance {tol})")
    return error


def read_csv(path, *fields):
    rows = {}
    with (RESULTS / path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, strict=True):
            key = tuple(row[f] for f in fields)
            if len(fields) == 1:
                key = key[0]
            if key in rows or None in row or None in row.values():
                raise ValueError(f"{path}: duplicate or malformed row {key}")
            rows[key] = row
    return rows


def percentages(*values, digits=2):
    return tuple(round(float(x) * 100, digits) for x in values)


@dataclass
class View:
    sample_id: str
    label: int
    code: str
    source: Fraction
    small: bool
    areas: tuple
    hits: dict
    scores: dict


def load_views(cat, protocol):
    meta = read_csv(f"masks/{cat}/meta.csv", "sample_id")
    records = {m: read_csv(f"{m}/{cat}/localization_by_image.csv", "sample_id") for m in MODELS}
    for m, rows in records.items():
        if rows.keys() != meta.keys():
            raise ValueError(f"{m}/{cat}: unmatched sample {next(iter(rows.keys() ^ meta.keys()))}")

    # 包含裁空图，用全部异常原图的前景占比做线性插值，再按 <= Q25 划组。
    source = {s: Fraction(int(r["source_pixels"]), int(r["source_total"])) for s, r in meta.items()}
    q25 = quantiles([source[s] for s, r in meta.items() if r["label"] == "1"],
                    n=4, method="inclusive")[0]
    expect(f"{cat} Q25", q25 * 1024**2, 565 if cat == "toy" else 698.5)
    close(f"{cat} Q25 fraction", protocol["q25_fraction"], q25, 1e-14)
    views = []
    for sid, row in meta.items():
        label, code = int(row["label"]), row["anomaly_class"]
        areas = tuple(int(row[p + "_pixels"]) for p in MASKS)
        expect(sid + " category", sid.split("/")[0], cat)
        expect(sid + " source grid", int(row["source_total"]), 1024**2)
        expect(sid + " label", label, int(source[sid] > 0))
        expect(sid + " code", code, sid.split("/")[2] if label else "OK")
        if any(areas) and not (label and 0 < areas[1] < areas[0] <= 256**2 and 0 < areas[2] <= 256**2):
            raise ValueError(f"{sid}: invalid mask areas {areas}")
        small = bool(label and source[sid] <= q25)
        hits, scores = {}, {}
        for m in MODELS:
            loc = records[m][sid]
            name = m + "/" + sid
            expect(name + " labels", (int(loc["label"]), int(loc["small"])), (label, small))
            close(name + " source fraction", loc["source_fraction"], source[sid], 1e-14)
            expect(name + " areas", tuple(int(loc[p + "_pixels"]) for p in MASKS), areas)
            hits[m] = tuple(int(loc[p + "_hits"]) for p in MASKS)
            scores[m] = float(loc["score"])
            if not math.isfinite(scores[m]) or any(not 0 <= h <= min(655, a) for h, a in zip(hits[m], areas)):
                raise ValueError(f"{name}: invalid score or top-655 hits")
            if not 0 <= hits[m][0] - hits[m][1] <= areas[0] - areas[1]:
                raise ValueError(f"{name}: threshold masks violate nesting")
        views.append(View(sid, label, code, source[sid], small, areas, hits, scores))
    return views, q25


def check_areas(cat, views, counts):
    positives = [v for v in views if v.label]
    empty = [v.sample_id for v in positives if not any(v.areas)]
    eligible = [v for v in positives if all(v.areas)]
    totals = tuple(sum(v.areas[i] for v in views) for i in range(3))
    n, k, _ = totals
    retention = median(Fraction(v.areas[1], v.areas[0]) for v in eligible)
    changed = sum(v.areas[0] != v.areas[1] for v in positives)
    stats = (len(views), len(positives), changed, *percentages(retention), len(empty),
             n, k, *percentages(Fraction(n - k, n)))
    expect(f"Table 2 {cat}", stats, TABLE2[cat])
    expect(f"{cat} empty IDs", sorted(empty), sorted(counts["empty_ids"]))
    small_n = sum(v.small for v in eligible)
    sizes = (small_n, len(eligible) - small_n)
    expect(f"{cat} disjoint groups", sizes, (550, 1640) if cat == "toy" else (383, 1152))
    expect(f"{cat} stage2 counts", sizes, (counts["small_views"], counts["remaining_views"]))
    print(f"PASS Table 2  {cat}: {n} -> {k}, median {stats[3]:.2f}%, empty {len(empty)}")
    return eligible, totals, sizes


def image_auc(views, model):
    # Mann–Whitney U，分数并列计半分。保留正常图和异常裁空图。
    positives = negatives = wins2 = 0
    def score(v):
        return v.scores[model]

    for _, group in groupby(sorted(views, key=score), score):
        labels = [v.label for v in group]
        pos, neg = sum(labels), len(labels) - sum(labels)
        wins2 += pos * (2 * negatives + neg)
        positives += pos
        negatives += neg
    return Fraction(wins2, 2 * positives * negatives)


def check_ranking(cat, ap):
    d, inp = (ap[m] for m in MODELS)
    pairs = [(d[0], inp[1]), *zip(d, inp)]
    comparison = tuple(percentages(x, y, y - x) for x, y in pairs)
    expect(f"Table 3 {cat}", comparison, TABLE3[cat])
    gaps = [y - x for x, y in pairs]
    expect(f"{cat} INP leads", [g > 0 for g in gaps], [cat != "toy", True, True, True])
    outcome = "reversal" if gaps[0] < 0 else "no reversal"
    print(f"PASS Table 3  {cat} {outcome}: INP-D (Native, >0, >0.5, NN) "
          + ", ".join(f"{g * 100:+.2f}" for g in gaps) + " pp")


def check_coverage(name, model, i, eligible, sizes, row, boot, image):
    policy = MASKS[i]
    tag = f"Table 4 {name}/{policy}"
    ratios = [Fraction(v.hits[model][i], v.areas[i]) for v in eligible]
    small = mean(x for v, x in zip(eligible, ratios) if v.small)
    rest = mean(x for v, x in zip(eligible, ratios) if not v.small)
    overall = mean(ratios)
    weighted = (small * sizes[0] + rest * sizes[1]) / len(eligible)
    expect(tag + " weighted identity", weighted == overall, True)
    values = (small, rest, small - rest, overall)
    expect(tag, percentages(*values), TABLE4[name][i])
    expect(tag + " sizes", (int(row["small_n"]), int(row["common_n"])), (sizes[0], len(eligible)))
    close(tag + " small", row["small_coverage"], small, 1e-14)
    residual = close(tag + " weighted vs CSV", row["coverage"], weighted, 1e-14)
    close(tag + " common", row["common_coverage"], overall, 1e-14)
    for field, value in zip(("small_pct", "remaining_pct", "gap_pp", "overall_pct"), values):
        close(tag + " " + field, float(boot["all", field]["point"]) / 100, value, 1e-14)
        close(tag + " " + field, image[field]["point"] / 100, value, 1e-14)
    if policy == "shared_nn":
        gap = boot["all", "gap_pp"]
        expect(tag + " draws", (gap["valid"], gap["invalid"]), ("10000", "0"))
        ci = [float(gap[key]) for key in ("lo95", "hi95")]
        expect(tag + " archived CI", ci, image["gap_pp"]["ci95"])
        limits = {"toy/dinomaly": (-13.67, -3.42), "toy/inp": (-11.65, -1.38),
                  "toy_brick/dinomaly": (-38.92, -28.01), "toy_brick/inp": (-44.41, -34.04)}
        expect(tag + " reported CI", tuple(round(x, 2) for x in ci), limits[name])
    return residual, ratios


def check_strata(cat, model, views, ratios, boot, within, counts):
    tag = f"{cat}/{model} Shared-NN"
    gaps = []
    paired = defaultdict(lambda: ([], []))
    for v, x in zip(views, ratios):
        # 用工件目录和缺陷码配对。每个工件先分别平均两组视角，再取差。
        paired[v.sample_id.rsplit("/", 1)[0], v.code][v.small].append(x)
    for code in CODES:
        small = [x for v, x in zip(views, ratios) if v.small and v.code == code]
        rest = [x for v, x in zip(views, ratios) if not v.small and v.code == code]
        ref = counts["by_code"][code]
        expect(tag + " " + code, (len(small), len(rest)), (ref["small_views"], ref["remaining_views"]))
        if cat == "toy" and code == "QS":
            expect(tag + " QS unavailable", (len(small), boot[code, "gap_pp"]["point"]), (0, ""))
            continue
        gap = mean(small) - mean(rest)
        close(tag + " " + code, boot[code, "gap_pp"]["point"], 100 * gap)
        close(tag + " " + code, within[code + "_gap_pp"], 100 * gap)
        if cat == "toy" and code == "HS":
            expect(tag + " HS counts", (len(small), len(rest)), (357, 274))
            interval = tuple(round(float(boot[code, "gap_pp"][k]), 2) for k in ("lo95", "hi95"))
            expected = (-0.14, -6.49, 6.09) if model == "dinomaly" else (0.56, -5.88, 6.74)
            expect(tag + " HS gap and archived CI", (*percentages(gap), *interval), expected)
        else:
            gaps.append(gap)
    diffs = [mean(s) - mean(r) for r, s in paired.values() if r and s]
    expect(tag + " paired count", len(diffs), 179 if cat == "toy" else 110)
    expect(tag + " paired CSV", (int(within["cross_objects"]), int(within["negative_n"])),
           (len(diffs), sum(d < 0 for d in diffs)))
    close(tag + " paired mean", within["point"], 100 * mean(diffs))
    close(tag + " paired median", within["median_pp"], 100 * median(diffs))
    return gaps


def check_bands(cat, model, bands, cutoffs, exported):
    """同分像素全收，累计分数段的实际像素数可能超过目标。"""
    parts = []
    for index, band in enumerate(exported["bands"]):
        part = bands[cat, model, "bands", band["label"]]
        parts.append(part)
        if index == 4:
            continue
        ref = exported["cutoffs"][index]
        label = ref["label"]
        tag = f"{cat}/{model} {label}"
        cutoff = cutoffs[cat, model, label]
        cumulative = bands[cat, model, "cumulative", label]
        close(tag + " cutoff", cutoff["cutoff"], ref["cutoff"], 1e-14)
        count = int(cutoff["strictly_above"]) + int(cutoff["tied"])
        expect(tag + " ties", count, int(cutoff["realized_count"]))
        expect(tag + " global pixels", count, int(cumulative["ALL_count"]))
        for key in ("ALL_count", "K_count", "R_count"):
            expect(tag + " " + key, sum(int(p[key]) for p in parts), int(cumulative[key]))
    expect(f"{cat}/{model} band count", len(parts), 5)
    return parts


def check_decomposition(name, n_images, totals, ap, dec, rank, exported, bands):
    n, k, _ = totals
    r = n - k
    # 汇总互斥分数段上的损失，各段覆盖所有测试像素（含正常图）。
    counts = tuple(sum(int(b[key + "_count"]) for b in bands) for key in ("ALL", "K", "R"))
    expect(name + " band counts", counts, (n_images * 256**2, k, r))
    loss = math.fsum(float(b["L_fp_penalty"]) for b in bands)
    pk, pr = rank["P_K_old"], rank["P_R_old"]
    close(name + " loss", rank["L_fp_penalty"], loss)
    close(name + " old AP", (k * pk + r * pr) / n, ap[0])
    close(name + " new AP", pk - loss / k, ap[1])
    gain, penalty = (r / n) * (pk - pr), -loss / k
    delta = ap[1] - ap[0]
    per10 = penalty * 0.1 / (r / n)
    fields = dict(N=counts[0], n=n, k=k, r=r, r_over_n=r / n, A=ap[0], G=ap[1],
                  P_K_old=pk, P_R_old=pr, L_fp_penalty=loss, selection_gain=gain,
                  fp_penalty=penalty, delta_ap=delta, selection_gain_pp=100 * gain,
                  fp_penalty_pp=100 * penalty, delta_pp=100 * delta, fp_penalty_per_10pct_pp=100 * per10)
    for key, value in fields.items():
        close(name + " CSV " + key, dec[key], value)
        close(name + " JSON " + key, exported[key], value)
    expect("Table 5 " + name, (*percentages(pk, pr), *percentages(gain, penalty, delta, per10, digits=3)),
           TABLE5[name])
    residual = close(name + " AP closure", gain + penalty, delta, 1e-10)
    close(name + " exported closure", float(dec["selection_gain_pp"]) + float(dec["fp_penalty_pp"]),
          dec["delta_pp"], 1e-10)
    print(f"PASS Table 5  {name}: {gain*100:+.3f} {penalty*100:+.3f} = {delta*100:+.3f} pp, "
          f"per 10% {per10*100:+.3f} pp")
    return residual


def check_cases(cat, views, stage2):
    case = stage2["figure"]["rows"][0 if cat == "toy" else 1]
    target, areas, d, inp, only = {
        "toy": ("toy_0088_NG_HS_C4", [110, 45, 47], [80, 40, 37], [85, 42, 43], (5, 7)),
        "toy_brick": ("toy_brick_0092_NG_QS_C2", [184, 137, 137], [18, 11, 10], [0, 0, 0], (4, 4)),
    }[cat]
    v, = [v for v in views if Path(v.sample_id).stem.rsplit("_", 1)[0] == target]
    hits = {m: list(v.hits[m]) for m in MODELS}
    expect(target + " CSV counts", (list(v.areas), hits), (areas, dict(dinomaly=d, inp=inp)))
    expect(target + " figure data", (case["sample_id"], case["areas"], case["top655_hits_by_policy"]),
           (v.sample_id, areas, hits))
    expect(target + " exclusive pixels", (case["gt05_only_vs_nearest"], case["nearest_only_vs_gt05"]), only)
    for m, h in hits.items():
        ref = stage2["rank_check"][f"{m}/{cat}"]["case"]
        expect(target + " rank counts", (ref["sample_id"], ref["areas"], ref["hits"]),
               (v.sample_id, areas + [areas[0] - areas[1]], h + [h[0] - h[1]]))
        expect(target + " boundary", (ref["k_only"], ref["nn_only"], ref["xor"]), (*only, sum(only)))
    print(f"PASS Figure 1 {target}: areas {areas}, hits D {d}, INP {inp}")
    if cat == "toy_brick":
        geo = json.loads((RESULTS / "masks/toy_brick/empty_case_geometry.json").read_text(encoding="utf-8"))
        v, = [v for v in views if v.label and not any(v.areas)]
        expect("empty ID", Path(v.sample_id).stem.rsplit("_", 1)[0], "toy_brick_0061_NG_QS_C3")
        expect("empty source", (geo["sample_id"], geo["original_gt05_pixels"], v.source * 1024**2),
               (v.sample_id, 450, 450))
        stages = {s["mode"]: (s["resized448_pixels"], *s["bbox_448_xyxy"][1::2], s["cropped392_pixels"])
                  for s in geo["stages"]}
        expect("empty crop", stages, {"nn": (84, 20, 26, 0), "bilinear_nonzero": (122, 19, 26, 0),
                                      "bilinear_gt05": (83, 20, 26, 0)})
        print("PASS Crop     toy_brick_0061_NG_QS_C3: 450 source pixels, rows 19-26 above crop, 0/0/0")


def check_native(summary):
    """核对两套原生评估记录，区分原生日志值与本实验重算的精确 AP。"""
    native = REPO_ROOT / "reference/native"
    env = json.loads((REPO_ROOT / "config/environments.json").read_text(encoding="utf-8"))
    source = json.loads((RESULTS / "native_metric_reference.json").read_text(encoding="utf-8"))
    checks = json.loads((RESULTS / "verification.json").read_text(encoding="utf-8"))
    logs = (native / "dinomaly/log.txt").read_text(encoding="utf-8").splitlines()
    inp = json.loads((native / "inp/metrics.json").read_text(encoding="utf-8"))
    with (native / "inp/per_class.csv").open(encoding="utf-8", newline="") as f:
        per_class = {r["category"]: r["pixel_ap"] for r in csv.DictReader(f)}
    for model, policy in zip(MODELS, ("nonzero", "gt05")):
        ref = source["historical_full_set"][model]
        expect(model + " revision", env[model]["commit"], ref["commit"])
        expect(model + " native mask", ref["native_mask"], policy)
        for cat in TABLE2:
            tag = model + "/" + cat
            entry = ref["values"][cat]
            if model == "dinomaly":
                line = logs[entry["line"] - 1]
                expect(tag + " log row", line.split(":")[0], cat)
                raw = line.split("P-AP:")[1].split(",")[0]
            else:
                raw = per_class[cat]
                expect(tag + " INP metadata", float(raw), inp["per_class"][cat]["pixel_ap"])
                expect(tag + " weights", ref["checkpoint_sha256"], inp["weights_sha256"])
            audit = checks[tag]["native_ap_crosscheck"]
            expect(tag + " archived AP", raw, entry["archived_literal"])
            expect(tag + " reference", float(raw), entry["value"])
            expect(tag + " archived audit", (audit["archive_value"], audit["native_policy"],
                                            audit["same_ap_definition"]),
                   (float(raw), policy, model == "dinomaly"))
            close(tag + " native re-evaluation", audit["study_exact_ap"], summary[cat, model, policy]["ap"], 1e-14)
    print("PASS Native   two model revisions and four historical AP records")


def verify():
    stage2 = json.loads((RESULTS / "stage2/stage2_results.json").read_text(encoding="utf-8"))
    keys = ("category", "model", "policy")
    summary = read_csv("summary.csv", *keys)
    pixel = read_csv("stage2/pixel_ap.csv", *keys)
    within = read_csv("stage2/within_objects.csv", *keys)
    bootstrap = read_csv("stage2/bootstrap.csv", *keys, "population", "measure")
    dec = read_csv("stage2/decomposition.csv", "category", "model")
    bands = read_csv("stage2/score_bands.csv", "category", "model", "kind", "label")
    cutoffs = read_csv("stage2/cutoffs.csv", "category", "model", "label")
    expect("table sizes", (len(summary), len(pixel), len(within), len(dec)), (12, 12, 12, 4))
    check_native(summary)
    coverage_errors, ap_errors = [], []

    for cat in TABLE2:
        study = stage2["proposal_b"][cat]
        views, q25 = load_views(cat, study["protocol"])
        eligible, totals, sizes = check_areas(cat, views, study["counts"])
        ap, gaps = {}, []
        for model in MODELS:
            name = f"{cat}/{model}"
            rank = stage2["rank_check"][f"{model}/{cat}"]
            exported = stage2["proposal_a"][f"{model}/{cat}"]
            metrics = read_csv(f"{model}/{cat}/metrics.csv", "policy")
            auc = image_auc(views, model)
            ap[model] = []
            for i, policy in enumerate(MASKS):
                key = cat, model, policy
                row, exact = summary[key], pixel[key]
                for field, value in row.items():
                    expect(f"{name} {policy} metrics {field}", metrics[policy][field], value)
                expect(name + " counts", (int(row["n"]), int(row["n_anomaly"]), int(row["empty"])),
                       (len(views), sum(v.label for v in views), sum(v.label for v in views) - len(eligible)))
                close(name + " Q25", row["small_area_fraction_q25"], q25, 1e-14)
                close(name + " AUROC", row["image_auc"], auc, 1e-14)
                expect(name + " AP pixels", (int(exact["pixels"]), exact["empty"]), (totals[i], row["empty"]))
                value = float(exact["ap"])
                for source in (row["ap"], exact["summary_ap"], rank["ap"][policy], exported["ap_checks"][policy]["ap"]):
                    close(name + " " + policy + " AP", source, value, 1e-14)
                ap[model].append(value)
                boot = {(pop, measure): rec for (c, m, p, pop, measure), rec in bootstrap.items()
                        if (c, m, p) == key}
                err, ratios = check_coverage(name, model, i, eligible, sizes, row, boot,
                                             study["image"][model][policy])
                close(f"{name} {policy} gap", within[key]["gap_pp"], boot["all", "gap_pp"]["point"])
                coverage_errors.append(err)
                if policy == "shared_nn":
                    gaps.extend(check_strata(cat, model, eligible, ratios, boot, within[key], study["counts"]))
            if cat == "toy":
                lost = [v for v in eligible if v.hits[model][0] > v.hits[model][1]]
                up = sum(v.hits[model][1] * v.areas[0] > v.hits[model][0] * v.areas[1] for v in lost)
                expect(name + " hits down / coverage up", (len(lost), up),
                       (1971, 679) if model == "dinomaly" else (1972, 654))
                print(f"PASS Hotspots {name}: hits down {len(lost)}, coverage up within these {up}")
            parts = check_bands(cat, model, bands, cutoffs, exported)
            ap_errors.append(check_decomposition(name, len(views), totals, ap[model],
                                                 dec[cat, model], rank, exported, parts))
        check_ranking(cat, ap)
        expect(cat + " defect gap range", percentages(min(gaps), max(gaps)),
               (-20.94, -11.00) if cat == "toy" else (-61.67, -26.24))
        check_cases(cat, views, stage2)

    digest = hashlib.sha256((REPO_ROOT / "figures/figure1_0088_0092.png").read_bytes()).hexdigest()
    ref = stage2["figure"]["alternate_sha256"]["figures/figure1_label_proof_0088_0092.png"]
    expect("Figure 1 SHA-256", digest, ref)
    expect("Figure 1 label proof", digest, "5f93c49436aac59bdd12b9808f1d45224434f26c0608191f396cbfd494c1b85e")
    print(f"PASS Table 4  {len(coverage_errors)} rows, exact weighted means, max CSV error {max(coverage_errors):.2e}")
    print(f"PASS Table 5  {len(ap_errors)} rows, max AP closure error {max(ap_errors):.2e}")
    print("PASS Strata   toy HS -0.14/+0.56 pp, toy_brick AK/HS/QS/ZW -61.67 to -26.24 pp")
    print("PASS Offline verification complete, including Figure 1 SHA-256.")


if __name__ == "__main__":
    try:
        verify()
    except (OSError, ValueError, KeyError, IndexError, TypeError, ArithmeticError, csv.Error) as exc:
        sys.exit(f"FAIL {exc}")
