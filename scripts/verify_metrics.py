"""Check full evaluation against archive ranks and recompute actual sample AP."""
import csv, json, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from analyze_predictions import exact_ap, CATEGORIES, MODELS, POLICIES, RESULTS

def check_image_table(folder, mask_dir, metrics):
    """Rebuild coverage and AUROC from per-image output and source-image areas."""
    with (mask_dir / 'meta.csv').open() as stream:
        source = {r['sample_id']: r for r in csv.DictReader(stream)}
    with (folder / 'localization_by_image.csv').open() as stream:
        images = list(csv.DictReader(stream))
    assert len(images) == len(source)
    assert set(source) == {r['sample_id'] for r in images}
    rows = [source[r['sample_id']] for r in images]
    labels = np.array([int(r['label']) for r in rows])
    assert np.array_equal(labels, [int(r['label']) for r in images])
    auc = roc_auc_score(labels, [float(r['score']) for r in images])
    fractions = np.array([int(r['source_pixels']) / int(r['source_total']) for r in rows])
    q25 = float(np.percentile(fractions[labels == 1], 25))
    is_small = (labels == 1) & (fractions <= q25)
    assert np.array_equal(is_small, [int(r['small']) for r in images])
    for metric in metrics:
        p = metric['policy']
        counts = np.array([int(r[p+'_pixels']) for r in rows])
        assert np.array_equal(counts, [int(r[p+'_pixels']) for r in images])
        hits = np.array([int(r[p+'_hits']) for r in images])
        assert np.all((0 <= hits) & (hits <= np.minimum(counts, 655)))
        included = (labels == 1) & (counts > 0)
        assert int((is_small & included).sum()) == int(metric['small_n'])
        assert int(((labels == 1) & (counts == 0)).sum()) == int(metric['empty'])
        assert abs(float(metric['small_area_fraction_q25']) - q25) < 1e-12
        assert abs(float(metric['image_auc']) - auc) < 1e-12
        for group, name in [(included, 'coverage'), (included & is_small, 'small_coverage')]:
            expected = sum(h / n for h, n in zip(hits[group], counts[group])) / int(group.sum())
            assert abs(float(metric[name]) - expected) < 1e-12, (folder, p, name)


history=Path(__file__).resolve().parents[1] / 'reference' / 'data'
report={}
for model in MODELS:
    for cat in CATEGORIES:
        ref=history/model/cat
        sample=json.loads((ref/'panels.json').read_text())
        masked=RESULTS/'masks'/cat
        index={sid:i for i,sid in enumerate((masked/'ids.txt').read_text().splitlines())}
        rows=[index[r['sample_id']] for r in sample['rows']]
        with np.load(ref/'panels.npz') as data:
            heat=data['raw_maps'].ravel()
        scores=np.sort(heat)
        entry={}
        prelim=json.loads((RESULTS/'preflight.json').read_text())['comparison'][model+'/'+cat]['metrics']
        for p in POLICIES:
            actual=np.load(masked/(p+'.npy'),mmap_mode='r')[rows].ravel().astype(bool)
            ap=exact_ap(scores,heat[actual]); gold=average_precision_score(actual,heat)
            assert abs(ap-gold)<1e-10 and abs(ap-prelim[p]['pixel_AP'])<1e-10,(model,cat,p)
            entry[p]=ap
        if '--preflight' not in sys.argv:
            folder=RESULTS/model/cat
            meta=json.loads((folder/'READY').read_text())
            with (folder/'metrics.csv').open() as stream:
                metrics=list(csv.DictReader(stream))
            assert len(metrics)==3 and {x['policy'] for x in metrics}==set(POLICIES)
            assert np.allclose([float(x['image_auc']) for x in metrics],float(sample['class_image_auroc']),atol=1e-4)
            for r in metrics:
                assert int(r['n'])==meta['n']==sample['class_count']
                assert int(r['empty'])==(0 if cat=='toy' else 1)
                assert all(0<=float(r[k])<=1 for k in ['ap','coverage','small_coverage'])
            check_image_table(folder, masked, metrics)
            entry['formal']=metrics
        report[model+'/'+cat]=entry
if '--preflight' not in sys.argv:
    native_reference = json.loads((RESULTS / 'native_metric_reference.json').read_text())['historical_full_set']
    for model, ref in native_reference.items():
        for category, archived in ref['values'].items():
            entry = report[model + '/' + category]
            row = next(r for r in entry['formal'] if r['policy'] == ref['native_mask'])
            recomputed = float(row['ap'])
            same_method = bool(ref['comparable_to_study_exact_ap'])
            comparison = dict(native_policy=ref['native_mask'], archive_literal=archived['archived_literal'],
                              archive_value=archived['value'], study_exact_ap=recomputed,
                              same_ap_definition=same_method)
            if same_method:
                comparison['delta_percentage_points'] = (recomputed - archived['value']) * 100
            entry['native_ap_crosscheck'] = comparison
    with (RESULTS / 'summary.csv').open() as stream:
        totals = list(csv.DictReader(stream))
    expected = [r for entry in report.values() for r in entry['formal']]
    keyed = lambda rows: {(r['model'], r['category'], r['policy']): r for r in rows}
    assert len(totals) == len(expected) == 12 and keyed(totals) == keyed(expected)
    for model in MODELS:
        for cat in CATEGORIES:
            rows = report[model+'/'+cat]['formal']
            assert len({r['image_auc'] for r in rows}) == 1
            for r in rows:
                nonempty = int(r['n_anomaly']) - int(r['empty'])
                assert int(r['common_n']) == nonempty
                assert 0 < int(r['small_n']) <= nonempty
                assert abs(float(r['common_coverage']) - float(r['coverage'])) < 1e-10
dest=RESULTS/('sample_ap_check.json' if '--preflight' in sys.argv else 'verification.json')
dest.write_text(json.dumps(report,indent=2))
print('Verified sklearn and archive for',len(report),'model/category sets. Output:',dest)
