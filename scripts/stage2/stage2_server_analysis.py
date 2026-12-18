#!/usr/bin/env python3
"""Replay the CPU analyses in a separate output directory.
Use --part proposal_b for a CSV-only replay with NumPy. The other analyses
require the full arrays. The figure also uses Real-IAD and report/cases.png.
"""
import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import sys

if not __debug__:
    raise SystemExit("Assertions required")
sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parent
CATS = ('toy','toy_brick')
MODELS = ('dinomaly','inp')
POLICIES = ('nonzero','gt05','shared_nn')
SOURCES = {'rank_check':'rank_audit.py','proposal_a':'proposal_a.py',
           'proposal_b':'proposal_b.py','figure':'candidate_figure.py'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+'\n')
    tmp.replace(path)


def calculate(part, root, out, data_root):
    results = root / 'results'
    if part == 'rank_check':
        from rank_audit import audit_ranks as compute
    elif part == 'proposal_a':
        from proposal_a import run_pair as compute
    elif part == 'proposal_b':
        from proposal_b import run_category
        return {c:run_category(results, c) for c in CATS}
    else:
        import candidate_figure
        candidate_figure.DATA = data_root
        return candidate_figure.render(root, out)
    result = {}
    for cat in CATS:
        for model in MODELS:
            print(part,model,cat,flush=True)
            result[model+'/'+cat] = compute(results,model,cat)
    return result


def contrast(pairs, model):
    """Descriptive product identity, toy minus toy_brick, in percentage points."""
    t, b = (pairs[model+'/'+c] for c in CATS)
    qt, qb = t['r_over_n'], b['r_over_n']
    ut, ub = t['fp_penalty_per_fraction'], b['fp_penalty_per_fraction']
    row = dict(delta_pp=t['delta_pp']-b['delta_pp'],
               selection_pp=t['selection_gain_pp']-b['selection_gain_pp'],
               fp_pp=t['fp_penalty_pp']-b['fp_penalty_pp'],
               fp_quantity_pp=50*(qt-qb)*(ut+ub),
               fp_unit_pp=50*(qt+qb)*(ut-ub))
    assert abs(row['fp_quantity_pp']+row['fp_unit_pp']-row['fp_pp']) < 1e-10
    assert abs(row['selection_pp']+row['fp_pp']-row['delta_pp']) < 1e-10
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--part', choices=['all',*SOURCES,'combine'],default='all')
    p.add_argument('--root', type=Path, default=SCRIPTS.parents[1],
                   help='Project containing results/ (default: this repository)')
    p.add_argument('--out', type=Path,
                   help='Separate output directory (default: stage2-replay beside the project)')
    p.add_argument('--data-root', type=Path,
                   help='Real-IAD root for figure rendering (default: reference/jobs.json)')
    args = p.parse_args()
    ROOT = args.root.resolve()
    OUT = args.out.resolve() if args.out else ROOT.parent / 'stage2-replay'
    if ROOT == OUT or ROOT in OUT.parents or OUT in ROOT.parents:
        p.error('Choose a separate --out directory outside the input project.')
    if not (ROOT/'results').is_dir():
        p.error('Expected results/ under --root.')
    if args.part in ('all', 'rank_check', 'proposal_a', 'figure'):
        if not (ROOT/'results/dinomaly/toy/maps.npy').is_file():
            p.error('Full arrays are required. Use --part proposal_b for the CSV-only replay.')
    data_root = args.data_root
    if args.part in ('all', 'figure'):
        jobs = ROOT/'reference/jobs.json'
        if data_root is None and jobs.is_file():
            data_root = Path(json.loads(jobs.read_text())['dinomaly']['data_root'])
        if data_root is None or not (data_root/'realiad_1024').is_dir():
            p.error('Set --data-root to the Real-IAD directory containing realiad_1024/.')
        data_root = data_root.resolve()
        if not (ROOT/'report/cases.png').is_file():
            p.error('Run scripts/case_figure.py to create the reference canvas first.')
    os.umask(0o077)
    OUT.mkdir(exist_ok=True, parents=True)
    os.chdir(OUT)
    for d in ('audit','figures','mpl','cache'):
        assert not Path(d).is_symlink()
        Path(d).mkdir(exist_ok=True)
    os.environ.update(CUDA_VISIBLE_DEVICES='', MPLBACKEND='Agg', MPLCONFIGDIR=str(OUT/'mpl'),
                      XDG_CACHE_HOME=str(OUT/'cache'), OPENBLAS_NUM_THREADS='1',
                      OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    import numpy as np
    def package_version(name):
        try:
            return version(name)
        except PackageNotFoundError:
            return None
    env = dict(python=platform.python_version(), executable=sys.executable, numpy=np.__version__,
               pillow=package_version('Pillow'), matplotlib=package_version('matplotlib'), CUDA_VISIBLE_DEVICES='',
               root=str(ROOT), location=str(OUT))
    bundle = dict(environment=env)
    for name, src in SOURCES.items():
        if args.part not in ('all','combine',name):
            continue
        path = OUT/'audit'/(name+'.json')
        if args.part != 'combine':
            write(path,dict(environment=env, source_sha256=digest(SCRIPTS/src),
                            data=calculate(name, ROOT, OUT, data_root)))
            print('complete',name,flush=True)
        report = json.loads(path.read_text())
        assert report['environment']==env and report['source_sha256']==digest(SCRIPTS/src)
        bundle[name] = report['data']
    if args.part == 'proposal_b':
        from export_results import export_tables
        export_tables(dict(proposal_a={}, proposal_b=bundle['proposal_b']), OUT)
        print('Wrote bootstrap.csv and within_objects.csv to', OUT)
    if args.part in ('all','combine'):
        from export_results import export_tables
        bundle['scripts_sha256'] = {s:digest(SCRIPTS/s) for s in [*SOURCES.values(),
                                     'stage2_server_analysis.py','export_results.py']}
        bundle['figure_sha256'] = digest(OUT/'figures/figure1_candidate_0088_0092.png')
        for pair, a in bundle['proposal_a'].items():
            check = bundle['rank_check'][pair]
            for pol in POLICIES:
                assert abs(check['ap'][pol]-a['ap_checks'][pol]['ap']) < 1e-10
            for key in ['P_K_old','P_R_old','L_direct','L_fp_penalty']:
                assert abs(check[key]-a[key]) < 1e-10, (pair,key,check[key],a[key])
        bundle['toy_minus_toy_brick'] = {m:contrast(bundle['proposal_a'],m) for m in MODELS}
        write(OUT/'stage2_results.json',bundle)
        export_tables(bundle,OUT)
        print('stage2_results.json', digest(OUT/'stage2_results.json'),flush=True)
    assert not any(x in sys.modules for x in ('torch','cupy','tensorflow','jax'))


if __name__ == '__main__':
    main()
