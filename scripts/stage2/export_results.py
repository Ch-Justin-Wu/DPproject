"""Export tidy tables for use in the report. No rounding before export."""
import csv

POLICIES = ('nonzero', 'gt05', 'shared_nn')
MEASURES = ('overall_pct', 'small_pct', 'remaining_pct', 'gap_pp')


def records(data):
    for key, a in data['proposal_a'].items():
        base = dict(zip(['model','category'], key.split('/')))
        yield 'decomposition', {**base, **{k:v for k,v in a.items() if isinstance(v,(int,float))}}
        for policy, checks in a['ap_checks'].items():
            yield 'pixel_ap', dict(base,policy=policy,**checks)
        for cutoff in a['cutoffs']:
            yield 'cutoffs', dict(base,**cutoff)
        for typ in ('bands','cumulative'):
            for band in a[typ]:
                flat = dict(base,kind=typ)
                for k,v in band.items():
                    if isinstance(v,dict):
                        flat.update({k+'_'+s:t for s,t in v.items()})
                    else:
                        flat[k] = v
                yield 'score_bands', flat
    for cat,b in data['proposal_b'].items():
        for model,policies in b['image'].items():
            for policy in POLICIES:
                means = policies[policy]
                within = b['within'][model][policy]
                row = dict(category=cat, model=model, policy=policy)
                for measure in MEASURES:
                    yield 'bootstrap', dict(row, population='all', measure=measure,**means[measure])
                summary = dict(row, gap_pp=means['gap_pp']['point'],
                               cross_objects=b['counts']['cross_objects'])
                for code,sub in means['by_code'].items():
                    for measure in ('small_pct','remaining_pct','gap_pp'):
                        yield 'bootstrap', dict(row,population=code,measure=measure,**sub[measure])
                    summary[code+'_gap_pp'] = sub['gap_pp']['point']
                    summary[code+'_cross_objects'] = b['counts']['by_code'][code]['cross_objects']
                yield 'within_objects',dict(summary,**within['mean_pp'],
                                             **{k:v for k,v in within.items() if k!='mean_pp'})
            for m,s in b['shift'][model].items():
                yield 'bootstrap',dict(category=cat,model=model,policy='gt05-minus-nonzero',
                                       population='all',measure=m,**s)


def export_tables(data,out):
    tables = {}
    for name,row in records(data):
        if 'ci95' in row:
            row['lo95'],row['hi95'] = row.pop('ci95') or (None,None)
        tables.setdefault(name,[]).append(row)
    for name,rows in tables.items():
        with (out/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
