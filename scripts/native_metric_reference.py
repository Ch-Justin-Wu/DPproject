"""Re-audit two historical native metrics and their definitions on the paired sample set."""
import csv
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import adeval
import numpy as np
from sklearn.metrics import average_precision_score
import torch

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / 'reference'
CATEGORIES = ('toy', 'toy_brick')
MASK = {'dinomaly': 'nonzero', 'inp': 'gt05'}


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def full_reference(model, job, commit):
    checkpoint = Path(job['checkpoint'])
    if model == 'dinomaly':
        log = Path(job['result_source'])
        if not log.is_file():
            log = HISTORY/'native'/'dinomaly'/'log.txt'
        lines = log.read_text().splitlines()
        rows = {}
        for category in CATEGORIES:
            matches = [(i, re.search(r'P-AP:([0-9.]+),', line).group(1))
                       for i, line in enumerate(lines, 1) if line.startswith(category + ':')]
            assert len(matches) == 1
            index, raw = matches[0]
            rows[category] = dict(value=float(raw), archived_literal=raw, line=index)
        return dict(source=str(log), source_sha256=digest(log), values=rows,
                    native_mask='nonzero', precision='four decimal places in the 0–1 log',
                    caller=str(log.parent/'dinomaly_realiad_uni_single.py')+':192,204',
                    evaluator=job['code']+'/utils.py:347-409 @ '+commit,
                    rule='Concatenate each category\'s float anomaly maps and bool masks, flatten across images and pixels, then sklearn.metrics.average_precision_score. No display normalization.',
                    comparable_to_study_exact_ap=True)
    metrics = checkpoint.parents[1]/'evaluation'/'metrics.json'
    if not metrics.is_file():
        metrics = HISTORY/'native'/'inp'/'metrics.json'
    table = metrics.with_name('per_class.csv')
    full = read_json(metrics)
    assert full['weights_sha256'] == job['checkpoint_sha256']
    with table.open() as stream:
        records = {r['category']: r for r in csv.DictReader(stream)}
    rows = {}
    for category in CATEGORIES:
        raw = records[category]['pixel_ap']
        assert float(raw) == full['per_class'][category]['pixel_ap']
        rows[category] = dict(value=float(raw), archived_literal=raw)
    return dict(source=str(table), source_sha256=digest(table), metadata=str(metrics),
                metadata_sha256=digest(metrics), values=rows, native_mask='gt05',
                precision='original CSV decimal serialization of Python float (0–1); preserved verbatim',
                caller=str(checkpoint.parents[1]/'inp_realiad_resume.py')+':91-110',
                evaluator=job['code']+'/utils.py:24-57,224-262 @ '+commit,
                protocol=full['protocol'],
                rule='Class-wide raw float map minimum and maximum. adeval.EvalAccumulatorCuda with nstrips=200 uses equal-width bins and returns p_aupr by trapezoidal PR integration. No display normalization.',
                comparable_to_study_exact_ap=False)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_available()
    assert version('adeval') == '1.1.0'
    jobs = read_json(HISTORY/'jobs.json')
    preflight = read_json(ROOT/'results'/'preflight.json')['comparison']
    paired = {}
    package = Path(adeval.__file__).parent
    audit = dict(units='fraction 0–1', historical_full_set={}, sample_diagnostic={},
                 bounds='Computed within each model/category sample subset; historical full-set values use the entire category.',
                 sample_scope='Same 8 selected test IDs per category, 16 unique test images total; each model contributes a prediction for each image.',
                 diagnostic_method='scikit-learn exact AP and public adeval.EvalAccumulator (CPU, nstrips=200) p_aupr on identical cached float maps and native masks. Component weights only affect PRO. CPU package histogram edge assignment differs from the CUDA backend, including at the exact upper bound. These diagnostic AUPR values are not historical CUDA results.',
                 software=dict(adeval=version('adeval'), numpy=version('numpy'), sklearn=version('scikit-learn'),
                               torch=version('torch'), adeval_files={name:dict(path=str(package/name),sha256=digest(package/name))
                               for name in ('iterative.py','iterative_cuda.py','mem_effic.py','cuda_mem_effic.py')}))
    for model, native_mask in MASK.items():
        job = jobs[model]
        commit = subprocess.check_output(['git','-C',job['code'],'rev-parse',job['source_commit']], text=True).strip()
        historical = full_reference(model, job, commit)
        audit['historical_full_set'][model] = historical
        historical.update(checkpoint=job['checkpoint'], stage=job['stage'], commit=commit)
        for category in CATEGORIES:
            folder = HISTORY/'data'/model/category
            metadata = read_json(folder/'panels.json')
            assert metadata['source_commit'] == commit
            if metadata['checkpoint'] != job['checkpoint']:
                assert digest(Path(job['checkpoint'])) == metadata['checkpoint_sha256']
            h = historical.setdefault('checkpoint_sha256', metadata['checkpoint_sha256'])
            assert h == metadata['checkpoint_sha256']
            if model == 'inp':
                assert h == job['checkpoint_sha256']
            ids = [x['sample_id'] for x in metadata['rows']]
            assert ids == preflight[model+'/'+category]['ids']
            assert len(set(ids)) == 8 and paired.setdefault(category, ids) == ids
            with np.load(folder/'panels.npz') as data:
                maps = data['raw_maps']
                gt = data['masks'].astype(np.uint8)
            assert maps.dtype == np.float32 and maps.shape == gt.shape == (8,256,256)
            assert np.isfinite(maps).all() and set(np.unique(gt)) == {0,1}
            ap = float(average_precision_score(gt.ravel(), maps.ravel()))
            assert abs(ap - preflight[model+'/'+category]['metrics'][native_mask]['pixel_AP']) < 1e-10
            scores = np.array([x['score_native'] for x in metadata['rows']])
            labels = np.array([x['label'] for x in metadata['rows']])
            acc = adeval.EvalAccumulator(scores.min(),scores.max(),maps.min(),maps.max(),
                                         skip_pixel_aupro=True,nstrips=200)
            acc.add_image(scores, labels)
            acc.add_sample(scores, labels)
            acc.add_anomap_batch(maps, gt)
            with np.errstate(divide='ignore',invalid='ignore'):
                binned = float(acc.summary()['p_aupr'])
            assert np.isfinite(binned) and 0 <= binned <= 1
            audit['sample_diagnostic'][model+'/'+category] = dict(
                native_mask=native_mask, sample_ids=ids, size=len(ids), positive_pixels=int(gt.sum()),
                input='reference/data/'+model+'/'+category+'/panels.npz', input_sha256=digest(folder/'panels.npz'),
                map_min=float(maps.min()), map_max=float(maps.max()), sklearn_exact_ap=ap, adeval_cpu_200bin_p_aupr=binned,
                binned_minus_exact=binned-ap)
    path = ROOT/'results'/'native_metric_reference.json'
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as out:
        json.dump(audit,out,ensure_ascii=False,indent=2,allow_nan=False)
        out.write('\n')
    os.replace(out.name,path)
    print(path)


if __name__ == '__main__':
    main()
