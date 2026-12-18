"""Regenerate the paired Real-IAD sample cache and local jobs for export_maps.

Run once per model, in its original environment. The 16 preflight image
IDs are fixed by the archived diagnostic, independent of score ordering.
"""
import argparse
import csv
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
DEVICE = 'cuda:0'
MEAN = torch.tensor([.485, .456, .406])[None, :, None, None]
STD = torch.tensor([.229, .224, .225])[None, :, None, None]


def digest(path):
    h = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def configuration(args):
    audit = json.loads((HERE.parent / 'results/native_metric_reference.json').read_text())
    model = args.model
    ref = audit['historical_full_set'][model]
    code = args.code.resolve(strict=True)
    root = args.data_root.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    commit = subprocess.check_output(['git', '-C', str(code), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != ref['commit'] or digest(checkpoint) != ref['checkpoint_sha256']:
        raise ValueError('Code revision or checkpoint differs from the archived run')
    classes = []
    for category, n in [('toy', 3775), ('toy_brick', 3770)]:
        ids = audit['sample_diagnostic'][model + '/' + category]['sample_ids']
        assert len(set(ids)) == len(ids) == 8
        classes.append(dict(category=category, count=n, sample_ids=ids))
    source = 'dinomaly/log.txt' if model == 'dinomaly' else 'inp/metrics.json'
    return dict(model='Dinomaly' if model == 'dinomaly' else 'INP-Former',
                stage=ref['stage'], dataset='Real-IAD', data_root=str(root),
                code=str(code), source_commit=commit, checkpoint=str(checkpoint),
                checkpoint_sha256=ref['checkpoint_sha256'], classes=classes,
                result_source=str(HERE / 'native' / source))


def load_realiad(job, checkpoint):
    from models import vit_encoder
    from models import uad, vision_transformer as blocks

    torch.manual_seed(1)
    torch.backends.cudnn.benchmark = job['model'] == 'Dinomaly'
    torch.backends.cudnn.deterministic = job['model'] != 'Dinomaly'
    encoder = vit_encoder.load('dinov2reg_vit_base_14')
    layers = list(range(2, 10))
    groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
    norm = partial(nn.LayerNorm, eps=1e-8)
    block_args = dict(dim=768, num_heads=12, mlp_ratio=4., qkv_bias=True, norm_layer=norm)
    common = dict(encoder=encoder, target_layers=layers, fuse_layer_encoder=groups, fuse_layer_decoder=groups)
    if job['model'] == 'Dinomaly':
        neck = nn.ModuleList([blocks.bMlp(768, 3072, 768, drop=.4)])
        decoder = nn.ModuleList([blocks.Block(**block_args, attn_drop=0., attn=blocks.LinearAttention2)
                                 for _ in range(8)])
        model = uad.ViTill(**common, bottleneck=neck, decoder=decoder, mask_neighbor_size=0)
    else:
        neck = nn.ModuleList([blocks.Mlp(768, 3072, 768, drop=0.)])
        aggregation = nn.ModuleList([blocks.Aggregation_Block(**block_args)])
        decoder = nn.ModuleList([blocks.Prototype_Block(**block_args) for _ in range(8)])
        prototypes = nn.ParameterList([nn.Parameter(torch.randn(6, 768))])
        model = uad.INP_Former(**common, bottleneck=neck, aggregation=aggregation, decoder=decoder,
                               remove_class_token=True, prototype_token=prototypes)
    # These two original Python 3.8 environments use the legacy torch.load API.
    model.load_state_dict(torch.load(str(checkpoint), map_location='cpu'), strict=True)
    return model.to(DEVICE).eval()


@torch.no_grad()
def capture(job, model_id):
    from dataset import RealIADDataset, get_data_transforms
    from utils import cal_anomaly_maps, get_gaussian_kernel

    model = load_realiad(job, Path(job['checkpoint']))
    transform, target = get_data_transforms(448, 392)
    gaussian = get_gaussian_kernel(kernel_size=5, sigma=4).to(DEVICE)
    for spec in job['classes']:
        category = spec['category']
        ids = spec['sample_ids']
        root = Path(job['data_root'])
        data = RealIADDataset(str(root), category, transform, target, 'test')
        loader = DataLoader(data, batch_size=16, shuffle=False, num_workers=4, pin_memory=True)
        samples, saved = [], {}
        dest = HERE / 'data' / model_id / category
        (dest / 'sources').mkdir(parents=True, exist_ok=True)
        for images, masks, labels, paths in loader:
            result = model(images.to(DEVICE, non_blocking=True))
            heat, _ = cal_anomaly_maps(result[0], result[1], 392)
            heat = gaussian(F.interpolate(heat, size=256, mode='bilinear', align_corners=False))
            masks = F.interpolate(masks, size=256, mode='nearest')
            masks = (masks > .5 if model_id == 'inp' else masks.bool()).any(dim=1)
            scores = heat.flatten(1).sort(dim=1, descending=True).values[:, :655].mean(dim=1)
            assert torch.isfinite(heat).all()
            for j, (path, label, score) in enumerate(zip(paths, labels.tolist(), scores.tolist())):
                i = len(samples)
                assert path == str(data.img_paths[i]) and label == bool(data.labels[i])
                sid = Path(path).relative_to(root / 'realiad_1024').as_posix()
                row = dict(sample_id=sid, label=int(label), score_native=score,
                           gt_pixels=int(masks[j].sum()))
                samples.append(row)
                if sid in ids:
                    meta = row.copy()
                    if label:
                        original = Path(data.gt_paths[i])
                        target_file = dest / 'sources' / ('%02d-mask' % (ids.index(sid) + 1) + original.suffix)
                        shutil.copyfile(original, target_file)
                        meta['local_mask'] = str(target_file.relative_to(dest))
                    rgb = ((images[j:j+1] * STD + MEAN).clamp(0, 1) * 255).round().byte()[0]
                    saved[sid] = (meta, rgb.permute(1, 2, 0).numpy(),
                                  masks[j].numpy().copy(), heat[j, 0].cpu().numpy())
        assert len(samples) == len(set(r['sample_id'] for r in samples)) == spec['count']
        assert set(saved) == set(ids)
        rows, rgb, masks, maps = zip(*(saved[sid] for sid in ids))
        auc = roc_auc_score([r['label'] for r in samples], [r['score_native'] for r in samples])
        with (dest / 'class_scores.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(samples[0]))
            writer.writeheader()
            writer.writerows(samples)
        np.savez_compressed(dest / 'panels.npz', inputs=np.stack(rgb), masks=np.stack(masks),
                            raw_maps=np.stack(maps))
        details = dict(job, rows=rows, source_script_sha256=digest(__file__),
                       class_count=len(samples), class_image_auroc=float(auc),
                       map_transform='Feature cosine distance at 392, bilinear to 256, Gaussian 5 sigma 4')
        (dest / 'panels.json').write_text(json.dumps(details, indent=2) + '\n')
        print(model_id, category, len(samples), 'images, AUROC', auc, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=('dinomaly', 'inp'))
    for arg in ('--code', '--checkpoint', '--data-root'):
        parser.add_argument(arg, required=True, type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run with assertions enabled')
    job = configuration(args)
    config = HERE / 'jobs.json'
    jobs = json.loads(config.read_text()) if config.exists() else {}
    if any(x['data_root'] != job['data_root'] for x in jobs.values()):
        parser.error('Both models must use the same Real-IAD directory')
    sys.path.insert(0, str(HERE.parent / 'scripts'))
    from export_maps import initialize_exclusive_gpu
    if not initialize_exclusive_gpu(os.environ.get('CUDA_VISIBLE_DEVICES', '')):
        raise SystemExit('GPU occupied, no samples exported')
    sys.path.insert(0, job['code'])
    os.chdir(job['code'])
    torch.set_num_threads(4)
    capture(job, args.model)
    jobs[args.model] = job
    tmp = config.with_suffix('.partial')
    tmp.write_text(json.dumps(jobs, indent=2) + '\n')
    tmp.replace(config)


if __name__ == '__main__':
    main()
