"""Rebuild three mask protocols; CPU only. Run with the original Dinomaly interpreter."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile
from collections import Counter
import numpy as np
import PIL
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / 'results'
ARCHIVE = PROJECT / 'reference'
CATEGORIES = ('toy', 'toy_brick')
PROTOCOLS = ('nonzero', 'gt05', 'shared_nn')
LAST_NEAREST = (np.arange(256) * 392 // 256).astype(np.int64)
NATIVE = {'dinomaly':'nonzero', 'inp':'gt05'}


def store_json(path, obj):
    stage = path.with_suffix(path.suffix+'.tmp')
    stage.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')
    stage.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(category):
    path=ROOT/'realiad_jsons/realiad_jsons'/(category+'.json')
    rows=json.loads(path.read_text())['test']
    ids=[(Path(category)/r['image_path']).as_posix() for r in rows]
    if len(set(ids)) != len(rows):
        raise ValueError('duplicate sample ID in official test set')
    result={}
    for sid,r in zip(ids, rows):
        if r['category']!=category or (r['anomaly_class']=='OK') != (r['mask_path'] is None):
            raise ValueError(f'inconsistent official annotation: {sid}')
        result[sid]=r
    return result


def indexes(img, interpolation):
    # Both model datasets resize to 448 square then center crop 392 (28-pixel margin).
    crop = img.resize((448,448), resample=interpolation).crop((28,28,420,420))
    # PyTorch nearest 392 -> 256 uses floor(output_index * 392 / 256).
    return np.asarray(crop)[np.ix_(LAST_NEAREST,LAST_NEAREST)]


def get_masks(sid,r):
    image=ROOT/'realiad_1024'/sid
    with Image.open(image) as img:
        width,height=img.size
    label=int(r['anomaly_class']!='OK')
    view=image.stem.rsplit('_',2)[1]
    meta=dict(sample_id=sid, label=label, source_pixels=0, source_total=width*height,
              source_nonzero=0, source_midtones=0, source_width=width,source_height=height,
              anomaly_class=r['anomaly_class'], view=view)
    if not label:
        return {k: np.zeros((256,256),dtype=bool) for k in PROTOCOLS},meta
    mask_path=ROOT/'realiad_1024'/r['category']/r['mask_path']
    with Image.open(mask_path) as src:
        if src.mode!='L' or src.size!=(width,height):
            raise ValueError(f'unsupported original mask mode/size at {sid}')
        source=np.asarray(src)
        binary=source>127
        meta['source_pixels']=int(binary.sum())
        meta['source_nonzero']=int(np.count_nonzero(source))
        meta['source_midtones']=int(np.count_nonzero((source>0)&(source<255)))
        gray=indexes(src,Image.BILINEAR)
        shared=indexes(Image.fromarray(binary.astype(np.uint8)*255),Image.NEAREST)>0
    # ToTensor(gray) for L images divides uint8 by 255, equivalent thresholds here.
    return {'nonzero':gray>0,'gt05':gray>127,'shared_nn':shared},meta


def score_records(model,cat):
    with (ARCHIVE/'data'/model/cat/'class_scores.csv').open() as fd:
        rows=list(csv.DictReader(fd))
    records={r['sample_id']:r for r in rows}
    if len(rows)!=len(records):raise ValueError('duplicate archived ID')
    return records


def preflight():
    import torch
    from torch.nn.functional import interpolate
    # Verify the hand-coded geometry against the authors' transforms, including final nearest.
    import importlib.util
    import torchvision
    obs={'versions':dict(python=platform.python_version(),pillow=PIL.__version__,
                         numpy=np.__version__,torch=torch.__version__,torchvision=torchvision.__version__),
         'source_foreground_shared':'raw L > 127; masks may contain midtones',
         'geometry':'448x448 then center crop [(28,28),(420,420)); final torch nearest floor to 256',
         'preflight_subset':'same eight purposively selected IDs per category, sixteen in total; diagnostics only',
         'comparison':{},'definitions':{},'cpu_only':True}
    jobs=json.loads((ARCHIVE/'jobs.json').read_text())
    reference={}
    for model in NATIVE:
        path=Path(jobs[model]['code'])/'dataset.py'
        spec=importlib.util.spec_from_file_location('native_loader_'+model,str(path))
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _,reference[model]=mod.get_data_transforms(448,392)
        obs['definitions'][model]={'path':str(path),'sha256':digest(path),'transform':str(reference[model])}
    for cat in CATEGORIES:
        rec=manifest(cat)
        pair_ids=None
        for model,native in NATIVE.items():
            base=ARCHIVE/'data'/model/cat
            info=json.loads((base/'panels.json').read_text())
            with np.load(base/'panels.npz') as archive:
                maps=archive['raw_maps']
                original=archive['masks']
            ids=[r['sample_id'] for r in info['rows']]
            if pair_ids is not None and ids!=pair_ids:raise ValueError('paired example ID mismatch')
            pair_ids=ids
            labels=np.array([int(rec[sid]['anomaly_class']!='OK') for sid in ids])
            k=maps[0].size//100
            scores=np.partition(maps.reshape(len(ids),-1),-k,axis=1)[:,-k:].mean(axis=1)
            archived_scores=np.array([r['score_native'] for r in info['rows']])
            if not np.allclose(scores,archived_scores,rtol=1e-5,atol=2e-7):raise ValueError('image score mismatch')
            masks={p:[] for p in PROTOCOLS}
            for i,sid in enumerate(ids):
                r=rec[sid]; m,meta=get_masks(sid,r)
                if not np.array_equal(m[native], original[i]):
                    raise ValueError(f'{model} cached mask mismatch at {sid}')
                if labels[i]:
                    with Image.open(ROOT/'realiad_1024'/cat/r['mask_path']) as raw:
                        resized=reference[model](raw).unsqueeze(0)
                    gray=interpolate(resized,size=(256,256),mode='nearest')[0,0].numpy()
                    if not (np.array_equal(gray>0,m['nonzero']) and np.array_equal(gray>.5,m['gt05'])):
                        raise ValueError(f'{model} author transform mismatch at {sid}')
                for p in PROTOCOLS:masks[p].append(m[p])
            out={}
            for p in PROTOCOLS:
                raw=np.stack(masks[p])
                out[p]={'pixel_AP':float(average_precision_score(raw.ravel(),maps.ravel())),
                        'image_AUROC_original_labels':float(roc_auc_score(labels,scores)),
                        'empty_positive_images':int((np.logical_and(labels==1,~raw.any(axis=(1,2)))).sum())}
            obs['comparison'][model+'/'+cat]={'ids':ids,'native_mask_matches':len(ids),
                         'image_score_max_absolute_error':float(np.abs(scores-archived_scores).max()), 'metrics':out}
    store_json(RESULTS/'preflight.json',obs)
    (RESULTS/'preflight.ok').write_text('16 paired IDs (32 model-image checks) passed native mask and fixed-score checks\n')
    print('preflight: native masks match on 16 paired IDs; nonzero and gt05 match both libraries',flush=True)


def generate(cat):
    rows=manifest(cat)
    native={m:score_records(m,cat) for m in NATIVE}
    if not all(set(x)==set(rows) for x in native.values()):raise ValueError('full ID sets mismatch')
    parent=RESULTS/'masks';parent.mkdir(exist_ok=True)
    final=parent/cat
    if (final/'READY').is_file():
        print(f'{cat}: masks already complete',flush=True)
        return
    with tempfile.TemporaryDirectory(prefix=cat+'.',dir=str(parent)) as staging:
        tmp = Path(staging)
        write_masks(cat, rows, native, tmp)
        # A fresh clone already contains the archived per-image CSV and summary.
        # Check them before publishing any new arrays. Keep the geometry audit.
        final.mkdir(exist_ok=True)
        for name in ('meta.csv', 'summary.json'):
            if (final/name).is_file() and (final/name).read_text() != (tmp/name).read_text():
                raise ValueError(f'{cat}: regenerated {name} differs from the archived file')
        for name in ('meta.csv', 'summary.json'):
            if not (final/name).exists():
                os.replace(tmp/name, final/name)
        for name in [p+'.npy' for p in PROTOCOLS] + ['ids.txt', 'READY']:
            os.replace(tmp/name, final/name)


def write_masks(cat, rows, native, tmp):
    arrays={p:np.lib.format.open_memmap(str(tmp/(p+'.npy')), mode='w+',dtype=np.uint8,
                                        shape=(len(rows),256,256)) for p in PROTOCOLS}
    summaries=Counter()
    with (tmp/'meta.csv').open('w',newline='') as fd, (tmp/'ids.txt').open('w') as ids:
        writer=None
        for i,(sid,r) in enumerate(rows.items()):
            m,meta=get_masks(sid,r)
            ids.write(sid+'\n')
            label=meta['label']
            summaries['n']+=1;summaries['n_positive']+=label
            summaries['raw_masks_containing_midtones']+=int(meta['source_midtones']>0)
            summaries['empty_source_gt05']+=int(label and not meta['source_pixels'])
            for p in PROTOCOLS:
                pixels=int(m[p].sum());meta[p+'_pixels']=pixels; arrays[p][i]=m[p]
                summaries['empty_positive_'+p]+=int(label and not pixels)
            for model,native_p in NATIVE.items():
                reference=native[model][sid]
                if int(reference['label'])!=label or int(reference['gt_pixels'])!=meta[native_p+'_pixels']:
                    raise ValueError(f'{model}, {sid}: full archive validation failed')
            if writer is None:
                writer=csv.DictWriter(fd,fieldnames=list(meta));writer.writeheader()
            writer.writerow(meta)
            if (i+1)%750==0: print(f'{cat}: {i+1}/{len(rows)}',flush=True)
    for ar in arrays.values():ar.flush()
    fields=dict(summaries,ground_truth='original official test manifest anomaly_class',native_area_full_archive_match=True)
    store_json(tmp/'summary.json',fields)
    (tmp/'READY').write_text('all three arrays flushed; full native pixel counts match both model archives\n')
    print(cat,fields,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    if not (ARCHIVE/'jobs.json').is_file():
        parser.error('Create reference/jobs.json and the reference/data caches first (see README).')
    ROOT = Path(json.loads((ARCHIVE/'jobs.json').read_text())['dinomaly']['data_root'])
    preflight()
    if not args.preflight_only:
        for c in CATEGORIES:generate(c)
