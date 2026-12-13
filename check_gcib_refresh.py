"""Regression checks for the static experiment. No Vulkan device required."""
import argparse
import json
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def collect(root):
    def read(folder,n,amp):
        path = root/folder/f'rolling{n}_{amp}.json'
        run = json.loads(path.read_text())
        require(run['n']==n and run['amp']==amp, f'wrong input in {path}')
        return run

    return {
        'positive': [read('rolling_verify',n,.05) for n in (96,120,144)],
        'spherical': [read('rolling_verify',n,0.) for n in (96,144)],
        'negative': read('rolling_verify',96,-.05),
        'standalone': read('rolling_free',96,.05),
        'single_expansion': read('rolling_once',96,.05),
        'interval_test': read('rolling_pilot',96,.05),
    }


def check(data):
    pos, bg = data['positive'],data['spherical']
    neg, free, pilot = data['negative'],data['standalone'],data['interval_test']
    require([r['n'] for r in pos]==[96,120,144] and [r['n'] for r in bg]==[96,144],
            'incomplete resolution ladder')
    require('0' not in free, 'standalone run has scoring data')
    for run in [*pos,*bg,neg,free,pilot]:
        for key in (['16'] if run is free else ['0','16']):
            rows = run[key]
            require(len(rows)==11 and all(abs(row['t']-.12*i)<1.e-12 for i,row in enumerate(rows)),
                    'missing or misaligned sample')
            require(np.isfinite([row['modes'] for row in rows]).all(),'nonfinite mode')
        if run in bg:
            continue
        require(run['staged'] and max(r['stage_gap'] for r in run['16']) < 1.e-11,
                'stage replay diverged from predictor')
    for a,b in zip(free['16'],pos[0]['16']):
        np.testing.assert_allclose(a['modes'],b['modes'],rtol=1e-10,atol=1e-14)
    for i in (6,7,10):
        require(data['single_expansion']['960'][i]['rms'] > pilot['32'][i]['rms'],
                'no improvement over a single expansion')
        require(pilot['16'][i]['rms'] < .25*pilot['32'][i]['rms'],
                'shortening refresh interval did not reduce temporal error')
        for key in ('rms','edge'):
            errors = [r['16'][i][key] for r in pos]
            require(np.all(np.diff(errors)<0),f'{key} does not refine at sample {i}: {errors}')
        for run in [*pos,neg]:
            a,b = run['0'][i],run['16'][i]
            require(b['rms'] < 1e-8 and b['edge'] < 1e-6,'large exterior or edge discrepancy')
            for key in ('H','M'):
                require(abs(b[key]/a[key]-1)<.01, f'{key} changed by at least 1%')
    induced = []
    for run,zero in ((pos[0],bg[0]),(pos[-1],bg[-1]),(neg,bg[0])):
        for i in range(1,11):
            a,b = [run[k][i]['modes'][2]-zero[k][i]['modes'][2] for k in ('0','16')]
            require(a*b>0 and abs(b-a)<1e-6,'wrong sign or excessive P2 error')
            induced.append(dict(n=run['n'],amp=run['amp'],t=run['16'][i]['t'],
                                control=a,rolling=b,difference=b-a))
    return induced


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,help='read fresh campaigns beneath this directory')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if args.runs:
        data = collect(args.runs)
    else:
        data = json.loads((Path(__file__).parent/'docs/GCIBM_REFRESH.json').read_text())
    data['induced'] = check(data)
    if args.output:
        args.output.write_text(json.dumps(data,allow_nan=False,indent=2)+'\n')
    print('Static checks passed. Peak absolute induced P2 difference:',
          max(abs(r['difference']) for r in data['induced']))
