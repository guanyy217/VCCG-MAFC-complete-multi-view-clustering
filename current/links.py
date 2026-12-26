"""Reproduce the subsequent common-link controls. Run after replay.py fit on the same input."""
from replay import *
import lc_solver

def prepare(root, path, spec):
    conf=read(root/'config.json')
    require(conf['data']==sha(path)==spec['file'] and conf['study']==sha(HERE/'study.json'),'Wrong input')
    require(conf['wrapper']==sha(HERE/'replay.py'),'Main wrapper changed')
    require(conf['code']=={f.name:sha(f) for f in (HERE/'engine').glob('*.py')},'Solver changed')
    sealed=read(root/'sealed.json')
    require(sealed['protocol']==sha(root/'config.json') and sealed['selection']==sha(root/'chosen.json'),'Missing main run')
    idx=read(root/'chosen.json')['V']
    out=root/'links'
    out.mkdir(exist_ok=True)
    pin(out/'config.json',dict(resumed=sha(root/'sealed.json'),code=sha(Path(__file__)),pool=sha(HERE/'lc_solver.py'),setting=idx))
    return idx,out

@torch.no_grad()
def run(X,C,idx,cfg,s,out):
    p1=algo.Stage1Params(C=C,M=2*C,alpha=cfg['alpha'],beta1=cfg['beta1'],beta2=cfg['beta2'],relu_relations=False,exact_simplex=True)
    p2=algo.Stage2Params(C=C,gamma_a=cfg['gamma'],gamma_r=cfg['gamma'],lambda_=.001,delta=1e-5)
    info={}
    for arm in ('V','J','L','T'):
        solver={'V':algo.stage1,'J':algo.stage1,'T':variants.stage1_unified_common_relation,'L':lc_solver.stage1}[arm]
        for weight in (['A'] if arm=='L' else ['A','F']):
            algo.set_seed(s)
            state=algo._stage1_state(X,p1,None)
            if arm!='V':
                for name in ('Gc','Hc','Lambda_c'):
                    state[name]=[state[name][0].clone() for _ in X]
            a=torch.ones(len(X),dtype=X[0].dtype)/len(X)
            r=torch.full_like(a,.5)
            for j in (1,2):
                key=arm+weight+str(j)
                state=solver(X,p1,a,r,init=state)
                if arm in ('L','T'):
                    require(all(torch.equal(m,state['Gc'][0]) for m in state['Gc']),'Shared G changed')
                if arm=='L':
                    for attr in ('Gc','Hc','Lambda_c'):
                        require(len({m.data_ptr() for m in state[attr]})==len(X),'Lost auxiliary variable')
                if weight=='A':
                    U,_,meta=algo.stage2(state,p2,s,a0=a,r0=r)
                else:
                    U,_,meta=variants.stage2_controlled_reliability(state,p2,s,a,r,use_specific_branch=True,update_a=False,update_r=False)
                a,r=meta['a'],meta['r']
                require(torch.isfinite(a).all() and abs(a.sum()-1)<1e-8 and a.min()>=0,'Invalid view weights')
                require(torch.isfinite(r).all() and r.min()>=0 and r.max()<=1,'Invalid branch gates')
                if weight=='F':
                    require(torch.all(a==1/len(X)) and torch.all(r==.5),'Uniform weighting changed')
                for m in [U,*state['Gc'],*state['Gs']]:
                    require(torch.isfinite(m).all() and m.min()>=0 and abs(m.sum(0)-1).max()<1e-8,'Invalid simplex')
                z=U.argmax(0).numpy().astype(np.int16)
                used=len(np.unique(z))
                require(used>1,'Single occupied cluster')
                dst=out/f'{key}_{s}.npy'
                if not dst.exists():
                    with dst.open('xb') as h:
                        np.save(h,z,allow_pickle=False)
                require(np.array_equal(np.load(dst,allow_pickle=False),z),'Different replay result')
                if key in ('VA2','TA2','VA1','VF2'):
                    name=dict(VA2='V',TA2='T',VA1='D',VF2='C')[key]
                    base=out.parent/f'{name}_{idx:02d}_{s}.npy'
                    require(sha(dst)==sha(base),'Repeated control diverged')
                info[key]=dict(sha=sha(dst),occupied=used)
    require(len(info)==14,'Missing condition')
    pin(out/f'run_{s}.json',info)
    print('Start',s,'14 conditions. Occupied clusters',min(m['occupied'] for m in info.values()),'to',max(m['occupied'] for m in info.values()),'of',C,flush=True)
    return sha(out/f'run_{s}.json')

def score(path,out,order,C):
    seal=read(out/'sealed.json')
    require(sha(out/'config.json')==seal['config'] and len(seal['runs'])==5,'Incomplete fit')
    checks=[]
    for s in range(1,6):
        src=out/f'run_{s}.json'
        require(sha(src)==seal['runs'][s-1],'Metadata error')
        for k,r in read(src).items():
            pred=out/f'{k}_{s}.npy'
            require(sha(pred)==r['sha'],'Prediction error')
            checks.append((k,s,pred))
    require(len(checks)==70,'Missing predictions')
    y=truth(path,order)
    unique_y,i=np.unique(y,return_inverse=True)
    require(len(unique_y)==C,'Unexpected class count')
    results=[]
    for k,s,f in checks:
        z=np.load(f,allow_pickle=False)
        tab=np.zeros((C,C),dtype=np.int64)
        np.add.at(tab,(i,z),1)
        acc=tab[linear_sum_assignment(tab,maximize=True)].sum()/len(y)
        nmi=normalized_mutual_info_score(y,z,average_method='max')
        ari=adjusted_rand_score(y,z)
        results.append(dict(key=k,seed=s,ACC=100*acc,NMI=100*nmi,ARI=100*ari,sha=sha(f)))
    write(out/'scores.csv',results)
    summary=[]
    for k in sorted(set(r['key'] for r in results)):
        stats={m:float(np.mean([r[m] for r in results if r['key']==k])) for m in ['ACC','NMI','ARI']}
        summary.append(dict(key=k,**stats))
        print(k,' '.join(f'{m} {v:.4f}' for m,v in stats.items()))
    write(out/'summary.csv',summary)

def launch(a):
    settings=read(HERE/'study.json')
    path=a.input.resolve()
    token=sha(path)
    spec=next((x for x in settings['data'] if x['file']==token),None)
    require(spec is not None,'Feature archive does not match study.json')
    root=a.out.resolve()/spec['name']
    idx,out=prepare(root,path,spec)
    order=np.random.default_rng(0).permutation(spec['n'])
    require(hashlib.sha256(order.tobytes()).hexdigest()==spec['order'],'Sample order changed')
    C=spec['C']
    if a.stage=='score':
        score(path,out,order,C)
        return
    X=views(path,spec,order)
    if a.stage=='pilot':
        run(X,C,idx,settings['grid'][idx],0,out)
        return
    first=read(out/'run_0.json')
    require(len(first)==14 and all(sha(out/f'{k}_0.npy')==r['sha'] for k,r in first.items()),'Invalid pilot')
    hashes=[run(X,C,idx,settings['grid'][idx],s,out) for s in range(1,6)]
    pin(out/'sealed.json',dict(runs=hashes,pilot=sha(out/'run_0.json'),config=sha(out/'config.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['pilot','fit','score'])
    p.add_argument('--input',type=Path,default=HERE.parent/'data/features.npz')
    p.add_argument('--out',type=Path,default=Path('runs'))
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=4):
        launch(p.parse_args())

