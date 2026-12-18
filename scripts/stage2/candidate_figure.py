"""Rebuild Figure 1 from two full IDs, read-only map slices and official RGBs.

Run render(root, out) in the original CPU environment. Keep a native tight export and a
label proof alongside the exact-size candidate. The caller records the returned manifest.
"""
import csv
from io import BytesIO
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np
import PIL
from PIL import Image


DATA = Path("/ssd/wjt/Dinomaly/datasets/Real-IAD")
IDS = (
    "toy/NG/HS/S0088/toy_0088_NG_HS_C4_20230928094714.jpg",
    "toy_brick/NG/QS/S0092/toy_brick_0092_NG_QS_C2_20230917150512.jpg",
)
POLICIES = ("nonzero", "gt05", "shared_nn")
TITLES = ("Input", "Anomaly map", "Nonzero", "Threshold 0.5", "Nearest neighbor")
# From reference/data/{dinomaly,inp}/toy_brick/panels.json and panels.npz,
# row 3 (zero based). Arrays are hashed in C order, without an NPY header.
ARCHIVED_0092 = {
    "source_image": "b8541345a54da214dfb198d3d5ea38c34bc76dc3cac38cbd3721e34b78793f2e",
    "source_mask": "fc3c2be596b791b6fe6422e767745bdc96ecd422f0620d3a19eab66e2d5ccf14",
    "input_392": "3677004ac152693718f411a0fd2dd26dc2720180943937cb1c49138d2e9c58a2",
    "dinomaly": "862d27574c499067d0b4aff243b23dc187659699afacd998902664610e610e9e",
    "inp": "94d93ee457c241028c78b33db8fab3c5247fd1755ee8d7dbc6fd231d03598225",
    "nonzero": "51e90ea1e7cadb01e804e5e1bca138289579c668e8f280ddf3cfd42d2fbe408e",
    "gt05": "0f5460dac42e59bff139b08f3643982e571ca23f6223e3899a5a9bfcc2d88cb0",
}


def _check(ok, detail):
    if not ok:
        raise ValueError("Figure source mismatch: " + str(detail))


def _record(folder, filename, sid):
    ids = (folder / "ids.txt").read_text().splitlines()
    with (folder / filename).open(newline="") as stream:
        records = list(csv.DictReader(stream))
    _check(ids == [row["sample_id"] for row in records] and ids.count(sid) == 1, folder)
    index = ids.index(sid)
    _check(records[index]["label"] == "1", sid)
    return index, records[index]


def _inputs(category, sid):
    manifest = DATA / "realiad_jsons/realiad_jsons" / (category + ".json")
    records = json.loads(manifest.read_text())["test"]
    item, = [r for r in records if (Path(category) / r["image_path"]).as_posix() == sid]
    _check(item["category"] == category and item["anomaly_class"] != "OK", sid)
    path = DATA / "realiad_1024" / sid
    mask_path = DATA / "realiad_1024" / category / item["mask_path"]
    hashes = {"source_image": sha256(path.read_bytes()).hexdigest(),
              "source_mask": sha256(mask_path.read_bytes()).hexdigest()}

    # RGB round-trips to uint8 through the archive's normalization, inverse
    # normalization and round(). The retained row verifies this byte for byte.
    box = (28, 28, 420, 420)
    with Image.open(path) as src:
        original_size = src.size
        rgb = src.convert("RGB").resize((448, 448), Image.BILINEAR).crop(box)
    hashes["input_392"] = sha256(rgb.tobytes()).hexdigest()
    image = np.asarray(rgb.resize((256, 256), Image.BILINEAR))
    hashes["display_256"] = sha256(image.tobytes()).hexdigest()
    indices = np.arange(256) * 392 // 256

    def geom(mask, method):
        mid = np.asarray(mask.resize((448, 448), method).crop(box))
        return mid[np.ix_(indices, indices)]

    with Image.open(mask_path) as src:
        _check(src.mode == "L" and src.size == original_size, mask_path)
        source_pixels = int((np.asarray(src) > 127).sum())
        gray = geom(src, Image.BILINEAR)
        nearest = geom(src.point(lambda v: 255 if v > 127 else 0), Image.NEAREST)
    info = dict(image=str(path), mask=str(mask_path), original_size=list(original_size),
                source_pixels=source_pixels, sha256=hashes)
    return image, [gray > 0, gray > 127, nearest > 0], info


def _row(root, sid):
    category = sid.split("/")[0]
    image, masks, info = _inputs(category, sid)
    folder = root / "results/masks" / category
    index, meta = _record(folder, "meta.csv", sid)
    _check(info["source_pixels"] == int(meta["source_pixels"]) and
           info["original_size"] == [int(meta["source_width"]), int(meta["source_height"])], sid)
    areas = [int(m.sum()) for m in masks]
    for p, mask, area in zip(POLICIES, masks, areas):
        ref = np.load(folder / (p + ".npy"), mmap_mode="r", allow_pickle=False)[index]
        _check(np.array_equal(mask, ref) and area == int(meta[p + "_pixels"]), (sid, p))
        info["sha256"][p] = sha256(mask.tobytes()).hexdigest()
    nz, gt, nn = masks
    _check(not (gt & ~nz).any(), sid)
    removed, gt_only, nn_only = nz & ~gt, gt & ~nn, nn & ~gt
    yy, xx = np.where(np.logical_or.reduce(masks))
    pad = max(8, int(max(np.ptp(yy), np.ptp(xx)) * .22))
    bounds = [int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1]
    window = [max(0, bounds[0] - pad), max(0, bounds[1] - pad),
              min(256, bounds[2] + pad), min(256, bounds[3] + pad)]
    stats = dict(sample_id=sid, category=category, model="dinomaly", source=info,
                 csv_line=index + 2, areas=areas, union_bounds_xyxy=bounds, pad=pad,
                 window_xyxy=window, stripped_pixels=int(removed.sum()),
                 gt05_only_vs_nearest=int(gt_only.sum()), nearest_only_vs_gt05=int(nn_only.sum()),
                 symmetric_difference=int((gt ^ nn).sum()), top655_hits_by_policy={},
                 stripped_hits={}, difference_hits={}, tie_details={}, scores={})
    maps = {}
    for model in ("dinomaly", "inp"):
        folder = root / "results" / model / category
        i, row = _record(folder, "localization_by_image.csv", sid)
        flat_map = np.load(folder / "maps.npy", mmap_mode="r", allow_pickle=False)[i]
        _check(i == index and flat_map.shape == (256, 256) and flat_map.dtype == np.float32
               and np.isfinite(flat_map).all(), (sid, model))
        maps[model] = flat_map
        info["sha256"][model] = sha256(flat_map.tobytes()).hexdigest()
        f = flat_map.ravel()
        order = np.argpartition(f, f.size - 655)
        top = order[-655:]
        cutoff = f[top].min()
        above, equal = int((f > cutoff).sum()), int((f == cutoff).sum())
        stats["tie_details"][model] = dict(score_655=float(cutoff),
            score_656=float(f[order[:-655]].max()), strictly_above=above,
            at_cutoff=equal, selected_at_cutoff=655 - above, straddles=above + equal > 655)
        stats["scores"][model] = float(np.mean(f[top], dtype=np.float64))
        hits = [int(m.ravel()[top].sum()) for m in masks]
        stats["top655_hits_by_policy"][model] = hits
        stats["stripped_hits"][model] = int(removed.ravel()[top].sum())
        stats["difference_hits"][model] = dict(gt05_only=int(gt_only.ravel()[top].sum()),
                                                shared_nn_only=int(nn_only.ravel()[top].sum()))
        _check(hits == [int(row[p + "_hits"]) for p in POLICIES] and
               areas == [int(row[p + "_pixels"]) for p in POLICIES] and
               stats["scores"][model] == float(row["score"]) and
               hits[0] - hits[1] == stats["stripped_hits"][model], (sid, model, row))
    if sid == IDS[1]:
        for key, expected in ARCHIVED_0092.items():
            _check(info["sha256"][key] == expected, (sid, key, info["sha256"][key]))
        info["matched_archive_fields"] = list(ARCHIVED_0092)
    heat = maps["dinomaly"]
    stats["color_limits"] = [float(heat.min()), float(heat.max())]
    return image, heat, masks, stats


def render(root: Path, out: Path) -> dict:
    """Preserve case_figure.py layout, full-map color limits and crop geometry."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    dest = out / "figures/figure1_candidate_0088_0092.png"
    _check(root.resolve() not in dest.resolve().parents and not dest.is_symlink(), dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    fig, axes = plt.subplots(2, 5, figsize=(11.0, 5.15))
    try:
        for row, sid in enumerate(IDS):
            image, heat, masks, stats = _row(root, sid)
            rows.append(stats)
            l, t, r, b = stats["window_xyxy"]
            vmin, vmax = stats["color_limits"]
            for j, ax in enumerate(axes[row]):
                if j == 0:
                    ax.imshow(image)
                else:
                    ax.imshow(heat, cmap="inferno", vmin=vmin, vmax=vmax)
                if j < 2:
                    ax.add_patch(Rectangle((l, t), r-l, b-t, fill=False,
                                           edgecolor="#52d9dd", lw=1.2))
                else:
                    mask = masks[j-2]
                    ax.contour(mask.astype(float), levels=[.5], colors=["#52d9dd"], linewidths=1.15)
                    ax.set_xlim(l-.5, r-.5)
                    ax.set_ylim(b-.5, t-.5)
                    ax.set_xlabel(f"{mask.sum()} px", fontsize=10)
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(TITLES[j], fontsize=11)
            axes[row, 0].set_ylabel(stats["category"].replace("_", " "), fontsize=11)
        fig.tight_layout(pad=.5)
        # Tight output changes height when switching from portrait to landscape
        # crops. Keep this exact native render. For the fixed report canvas put
        # the surplus white space between rows without scaling a single axis.
        tight = dest.with_name("figure1_tight_0088_0092.png")
        proof = dest.with_name("figure1_label_proof_0088_0092.png")
        with Image.open(root / "report/cases.png") as old:
            target = old.size

        def export(canvas_path, native=None):
            stream = BytesIO()
            fig.savefig(stream, format="png", dpi=210, bbox_inches="tight", facecolor="white")
            if native:
                native.write_bytes(stream.getvalue())
            stream.seek(0)
            with Image.open(stream) as picture:
                w, h = picture.size
                gap = target[1] - h
                _check(target[0] == w and gap >= 0, (target, w, h))
                split = (h + 30) // 2
                _check(np.all(np.asarray(picture)[split-5:split+5, :, :3] == 255), "row gap")
                canvas = Image.new("RGBA", target, "white")
                canvas.paste(picture.crop((0,0,w,split)), (0,0))
                canvas.paste(picture.crop((0,split,w,h)), (0,split+gap))
                canvas.save(canvas_path, format="PNG", dpi=(210,210))
                return dict(native_size=[w,h], added_row_gap=gap, split=split)

        mount = export(dest, tight)
        # Optional type proof only, same axes/heat/contours. Main candidate
        # keeps all original font sizes.
        for ax in axes[0]:
            ax.title.set_fontsize(12)
        for ax in axes[:,2:].flat:
            ax.xaxis.label.set_fontsize(11)
        proof_mount = export(proof)
    finally:
        plt.close(fig)
    with Image.open(dest) as png:
        size = list(png.size)
        png.verify()
    scale = (8306 / 1440) / (size[0] / 210)
    return dict(path=dest.relative_to(out).as_posix(), sha256=sha256(dest.read_bytes()).hexdigest(),
                mount=mount, proof_mount=proof_mount, proof_title_pt=12, proof_label_pt=11,
                alternate_sha256={p.relative_to(out).as_posix():sha256(p.read_bytes()).hexdigest()
                                  for p in (tight, proof)},
                size_px=size, dpi=210, column_twips=8306, print_scale=scale,
                print_label_pt=10*scale, print_title_pt=11*scale,
                polygons="0.5 contours on binary masks", titles=list(TITLES),
                policies=list(POLICIES), colormap="inferno", limits="per-row full Dinomaly map",
                coordinates="xyxy on 256x256 grid, right and bottom exclusive",
                rgb="RGB -> bilinear 448 -> center crop [28,28,420,420) -> bilinear 256",
                masks="matched pixelwise to three cached masks for each sample",
                csv_checks="IDs, area, top-655 hits and float64 mean score matched",
                versions=dict(python=platform.python_version(), numpy=np.__version__,
                              pillow=PIL.__version__, matplotlib=matplotlib.__version__),
                rows=rows)
