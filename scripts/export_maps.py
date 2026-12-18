"""Fill missing Real-IAD test maps for the two existing trained models."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / 'reference'
sys.path.insert(0, str(HISTORY))


def write_category(job_id, job, spec, model, transform, target, gaussian, meta):
    import export_samples as native
    from dataset import RealIADDataset
    from utils import cal_anomaly_maps
    category = spec['category']
    out = ROOT / 'results' / job_id / category
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'READY').is_file():
        print('Already complete', job_id, category, flush=True)
        return
    reference = HISTORY / 'data' / job_id / category
    old = json.loads((reference / 'panels.json').read_text())
    assert old['checkpoint_sha256'] == meta['checkpoint_sha256']
    assert old['source_commit'] == meta['source_commit']
    data_root = Path(job['data_root'])
    data = RealIADDataset(str(data_root), category, transform, target, 'test')
    ids = [Path(path).relative_to(data_root / 'realiad_1024').as_posix() for path in data.img_paths]
    with (reference / 'class_scores.csv').open() as stream:
        previous = list(csv.DictReader(stream))
    assert ids == [x['sample_id'] for x in previous]
    assert len(ids) == len(set(ids)) == len(data) == spec['count']
    reference_scores = np.asarray([float(x['score_native']) for x in previous])
    labels = np.asarray([int(x['label']) for x in previous])
    assert np.array_equal(labels, data.labels)
    indices = {sid: i for i, sid in enumerate(ids)}
    cached_indices = [indices[x['sample_id']] for x in old['rows']]
    with np.load(reference / 'panels.npz') as npz:
        cached_maps = npz['raw_maps']
    assert cached_maps.shape == (8, 256, 256) and cached_maps.dtype == np.float32
    assert np.isfinite(cached_maps).all()
    probe = cached_indices[0]
    skip = set(cached_indices[1:])
    missing = [i for i in range(len(ids)) if i not in skip]
    required = len(ids) * 256 * 256 * 4
    if shutil.disk_usage(out).free < required + 1024**3:
        raise RuntimeError('Insufficient free space for complete raw maps')
    stage = Path(tempfile.mkdtemp(dir=out, prefix='.staging-'))
    try:
        mmap = np.lib.format.open_memmap(str(stage / 'maps.npy'), mode='w+', dtype=np.float32,
                                          shape=(len(ids), 256, 256))
        mmap[cached_indices] = cached_maps
        stats = np.full(len(ids), np.nan)
        k = 655
        stats[cached_indices] = np.sort(cached_maps.reshape(8,-1), axis=1)[:, -k:].mean(axis=1)
        batches = DataLoader(Subset(data, missing), batch_size=16, num_workers=4,
                             pin_memory=True, shuffle=False)
        seen = 0
        probe_err = None
        with torch.no_grad():
            for images, _, batch_labels, paths in batches:
                batch = missing[seen:seen+len(paths)]
                assert list(paths) == [str(data.img_paths[i]) for i in batch]
                assert np.array_equal(labels[batch], batch_labels.numpy())
                maps, _ = cal_anomaly_maps(*model(images.to('cuda:0'))[:2], 392)
                heat = gaussian(F.interpolate(maps, size=256, mode='bilinear', align_corners=False))
                flat = heat.flatten(1)
                score = flat.sort(dim=1, descending=True).values[:, :k].mean(1).cpu().numpy()
                heat = heat[:,0].cpu().numpy()
                assert heat.dtype == np.float32 and np.isfinite(heat).all()
                stats[batch] = score
                if probe in batch:
                    probe_map = heat[batch.index(probe)]
                    probe_err = float(np.abs(probe_map - cached_maps[0]).max())
                    if not np.allclose(probe_map, cached_maps[0], atol=2e-5, rtol=2e-4):
                        raise RuntimeError('Map did not reproduce the archived sample: '+str(probe_err))
                mmap[batch] = heat
                seen += len(batch)
                if seen % 256 == 0 or seen == len(missing):
                    print(job_id, category, seen, '/', len(missing), flush=True)
        # Use the exact previous float32 values for all cached records, including the overlap probe.
        mmap[cached_indices] = cached_maps
        mmap.flush()
        del mmap
        stats[cached_indices] = np.sort(cached_maps.reshape(8,-1), axis=1)[:, -k:].mean(axis=1)
        delta = np.abs(stats - reference_scores)
        if probe_err is None or not np.allclose(stats, reference_scores, atol=2e-5, rtol=2e-4):
            raise RuntimeError('Image score audit failed: max difference='+str(delta.max()))
        (stage / 'ids.txt').write_text('\n'.join(ids)+'\n')
        check = dict(meta, category=category, model=job['model'], n=len(ids), cached=8,
                     inferred_missing=len(ids)-8, recomputed_probe=ids[probe],
                     archived_runner_sha256=old['source_script_sha256'], native_runner_sha256=native.digest(native.__file__),
                     probe_max_abs=probe_err, max_image_score_abs=float(delta.max()),
                     image_auroc=float(native.roc_auc_score(labels,stats)), sample_order='ids.txt',
                     shape=[len(ids),256,256], map_definition=old['map_transform'], map_dtype='float32',
                     id_sha256=native.digest(stage/'ids.txt'), maps_sha256=native.digest(stage/'maps.npy'))
        (stage / 'READY').write_text(json.dumps(check,indent=2)+'\n')
        for filename in ['maps.npy','ids.txt','READY']:
            os.replace(stage / filename, out / filename)
        print('COMPLETE', job_id, category, check['max_image_score_abs'], flush=True)
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def initialize_exclusive_gpu(uuid):
    """Check the selected physical device before creating a CUDA context."""
    if not uuid.startswith('GPU-') or ',' in uuid or os.environ.get('CUDA_VISIBLE_DEVICES') != uuid:
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES to the full UUID of one free physical GPU (0 or 1)')
    observed = subprocess.check_output(
        ['nvidia-smi', '-i', uuid, '--query-gpu=index,uuid', '--format=csv,noheader,nounits'],
        text=True, timeout=12).strip()
    index, observed_uuid = (part.strip() for part in observed.split(','))
    if index not in ('0', '1') or observed_uuid != uuid:
        raise RuntimeError('The full UUID must match physical GPU 0 or 1')

    self_pid = os.getpid()

    def compute_pids():
        output = subprocess.check_output(
            ['nvidia-smi', '-i', uuid, '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
            text=True, timeout=12)
        return {int(pid) for pid in output.split()}

    def taken(pids):
        if not (pids - {self_pid}):
            return False
        print('Physical GPU', index, 'is occupied.', flush=True)
        return True

    if taken(compute_pids()):
        return False
    if not torch.cuda.is_available():
        if taken(compute_pids()):
            return False
        raise RuntimeError('CUDA is unavailable on the expected GPU')
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expected exactly one visible CUDA device')
    try:
        device_name = torch.cuda.get_device_name(0)
        if not device_name.endswith('3090'):
            raise RuntimeError('Unexpected CUDA device model')
        device_index = torch.empty(1, device='cuda:0').device.index
    except RuntimeError as error:
        # Exclusive mode or an allocation failure can be the first sign of a race.
        detail = str(error).lower()
        if ('busy' in detail or 'unavailable' in detail or 'out of memory' in detail) and taken(compute_pids()):
            return False
        raise
    if device_index != 0:
        raise RuntimeError('Unexpected CUDA logical device index')
    owners = compute_pids()
    if taken(owners):
        return False
    if self_pid not in owners:
        raise RuntimeError('Own CUDA context is absent from the expected GPU')
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=('dinomaly', 'inp'))
    job_id = parser.parse_args().model
    if not (HISTORY/'jobs.json').is_file():
        parser.error('Create reference/jobs.json and the reference/data caches first (see README).')
    import export_samples as native
    uuid=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not initialize_exclusive_gpu(uuid):
        raise SystemExit('No maps written. Retry when the GPU is idle.')
    job=json.loads((HISTORY/'jobs.json').read_text())[job_id]
    os.chdir(job['code'])
    sys.path.insert(0, job['code'])
    from dataset import get_data_transforms
    from utils import get_gaussian_kernel
    torch.set_num_threads(4)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    assert commit.startswith(job['source_commit'])
    checkpoint=Path(job['checkpoint'])
    checksum=native.digest(checkpoint)
    assert checksum==json.loads((HISTORY/'data'/job_id/'toy'/'panels.json').read_text())['checkpoint_sha256']
    model=native.load_realiad(job,checkpoint)
    transform,target=get_data_transforms(448,392)
    gaussian=get_gaussian_kernel(kernel_size=5,sigma=4).to('cuda:0')
    meta=dict(checkpoint=str(checkpoint),checkpoint_sha256=checksum,source_commit=commit,
              torch=str(torch.__version__),runner_sha256=native.digest(__file__),
              native_runner=str(HISTORY/'export_samples.py'))
    for spec in job['classes']:
        write_category(job_id,job,spec,model,transform,target,gaussian,meta)

if __name__=='__main__':
    main()
