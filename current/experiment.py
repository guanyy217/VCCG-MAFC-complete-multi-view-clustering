"""Run the five-start study with one example, then verify the reference scores."""
from pathlib import Path
from argparse import ArgumentParser, Namespace
import csv
import replay
import links
from replay import HERE, read, sha, require, torch, threadpool_limits, np

FEATURES=HERE.parent/'data/features.npz'
LABEL_SHA='58556ee022d90cfbefb58876b00b20f04aba0a6d3ff16c49bfced2e93d3a95a9'
def rows(f):
    with f.open(encoding='utf-8-sig',newline='')as h:
        return list(csv.DictReader(h))

def study(action,out):
    d=out/'Image segmentation'
    def run(module,stage):
        fn=replay.main if module==replay else links.launch
        fn(Namespace(stage=stage,input=FEATURES,out=out))
    if action=='fit':
        for name in ('pilot','search','controls','fit'):
            run(replay,name)
        run(links,'pilot')
        run(links,'fit')
        print('Predictions sealed. Score separately with the score command.')
        return
    require(sha(FEATURES)==read(HERE/'study.json')['data'][0]['file'],'Feature file changed')
    require(read(d/'chosen.json')==dict(V=7,T=11),'Calibration differs. Compare calibration.csv first.')
    require(read(d/'config.json')['wrapper']==sha(HERE/'replay.py'),'Training script changed')
    require(read(d/'links/config.json')['code']==sha(HERE/'links.py'),'Link control script changed')
    require(read(d/'links/config.json')['pool']==sha(HERE/'lc_solver.py'),'Link constraint changed')
    require(read(d/'links/config.json')['resumed']==sha(d/'sealed.json'),'Mismatched output directories')
    require(read(d/'links/sealed.json')['pilot']==sha(d/'links/run_0.json'),'Changed pilot metadata')
    require(len(read(d/'sealed.json')['records'])==35 and len(read(d/'links/sealed.json')['runs'])==5,'Missing partitions')
    # Only the score command checks and opens the evaluation labels.
    require(sha(FEATURES.with_name('labels.npy'))==LABEL_SHA,'Unexpected evaluation file')
    run(replay,'score')
    run(links,'score')
    worst=0.
    exact=0
    count=0
    for folder,ref,fields,n in [(d,'scores.csv',('method','candidate','seed'),35),(d/'links','links.csv',('key','seed'),70)]:
        def lookup(f):
            data=rows(f)
            table={tuple(s[k] for k in fields):s for s in data}
            require(len(table)==n==len(data),'Duplicate or missing record')
            return table
        results=lookup(folder/'scores.csv')
        expected=lookup(HERE/'reference'/ref)
        require(results.keys()==expected.keys(),'Unexpected condition')
        for k,s in results.items():
            exact+=int(expected[k]['sha']==s['sha'])
            for m in ('ACC','NMI','ARI'):
                delta=abs(float(s[m])-float(expected[k][m]))
                require(np.isfinite(delta),'Nonfinite score')
                worst=max(worst,delta)
                count+=1
    print(f'Compared {count} scores, largest absolute error {worst:.3g} percentage points.')
    print(f'Bit-identical prediction files: {exact}/105 (cluster renaming can change bytes).')
    require(worst<1e-8,'Numerical result differs. Check software versions, calibration and start logs.')
    for r in rows(d/'summary.csv'):
        print(r['method'],'  '.join(f"{m} {float(r[m]):.2f} +/- {float(r[m+'_SD']):.2f}" for m in ('ACC','NMI','ARI')))

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['fit','score'])
    p.add_argument('--out',type=Path,default=Path('runs'))
    args=p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=4):
        study(args.stage,args.out.resolve())
