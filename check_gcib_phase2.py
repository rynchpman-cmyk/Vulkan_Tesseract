"""Check Phase 2 measurements without creating a Vulkan device."""
import argparse
import json
from pathlib import Path
import numpy as np


def require(condition, description):
    if not condition:
        raise ValueError(description)


def check(data):
    move = data['translation']
    require(move['exposed']==move['covered']>0 and len(move['rows'])==8,
            'incomplete motion cycle')
    runs = data['mergers']
    require([r['n'] for r in runs]==[144,162,180],'resolution ladder incomplete')
    for r in runs:
        n = r['n']
        motion = r['motion']
        require(motion['exposed']>0 and motion['covered']>0,'no cell handoff')
        c = r['control']
        d = r['dynamic']
        times = [0,.12,.18,.24,.34,.50]
        for rows in (c,d):
            require([x['t'] for x in rows]==times,'misaligned observations')
        require(not d[1]['joined'] and not d[1]['horizon']['qualified'],'early connection')
        require(r['transition']['t']==.18 and not d[2]['joined'] and all(x['joined'] for x in d[3:]),
                'unexpected transition time')
        require(r['transition']['before']==d[2]['cells'] and r['transition']['after']==d[3]['cells'],
                'inconsistent transition counts')
        require(d[0]['cells']+motion['covered']-motion['exposed']==d[-1]['cells'],
                'cell accounting failed')
        for x in d[:2]:
            h=x['individual']
            require(h['found'] and h['clearance']>x['radius'],'individual cut outside sampled surface')
        for i in (2,4,5):
            x=d[i]
            h=x['horizon']
            require(h['qualified'] and h['cells']>=16 and h['eig']>=.005 and
                    h['clearance']>max(x['radius'],x['next_radius']),'unqualified enclosing surface')
            require(c[i]['horizon']['qualified'] and abs(h['area']-c[i]['horizon']['area'])<1e-6,
                    'masked horizon area disagreement')
        for i in (2,5):
            for k in ('H','M'):
                require(abs(d[i][k]/c[i][k]-1)<.01,'constraint disagreement')
    for x in move['rows']+[v for r in runs for v in r['dynamic']]:
        require(x['gap']<1e-11 and x['exterior']<1e-8 and x['active_max']<1e-6,
                'field transfer or accuracy failure')
        for pair in x['speeds'].values():
            require(np.isfinite(pair).all() and pair[0]<pair[1],'invalid relative speeds')
    ns = [r['n'] for r in runs]
    fits = []
    for i in (2,5):
        def order(mode,field):
            values=[r[mode][i][field] for r in runs]
            require(all(a>b>0 for a,b in zip(values,values[1:])),'non-decreasing constraint norm')
            return float(-np.polyfit(np.log(ns),np.log(values),1)[0])
        fits.append(dict(t=runs[0]['dynamic'][i]['t'], **{
            mode+'_'+k: order(mode,k) for mode in ('control','dynamic') for k in ('H','M')}))
    return fits


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--runs',type=Path)
    ap.add_argument('--output',type=Path)
    args=ap.parse_args()
    if args.runs:
        def read(p):
            return json.loads((args.runs/p).read_text())
        data=dict(translation=read('gcib2/move96.json'),
                  mergers=[read(f'gcib2_live/merger{n}.json') for n in (144,162,180)])
    else:
        data=json.loads((Path(__file__).parent/'docs/GCIBM_PHASE2.json').read_text())
    data['fits']=check(data)
    if args.output:
        args.output.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print('Phase 2 checks passed', data['fits'])
