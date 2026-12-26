"""Replay corrected VCCG-MAFC and its internal controls. No label used for calibration."""
from pathlib import Path
import sys, json, argparse, hashlib, csv, time
import numpy as np, torch, sklearn, scipy
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from sklearn.metrics import normalized_mutual_info_score,adjusted_rand_score
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'engine'))
import algo
import ablation_variants as variants
from normalize_utils import normalize_multiview_torch
NAMES=dict(V='Full',T='Ours-a',B='Ours-b',C='Ours-c',D='Ours-d')
read=lambda path:json.loads(path.read_bytes())
def sha(p):
    with p.open('rb')as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def require(t,msg):
    if not t:raise ValueError(msg)
def pin(p,t):
    if not p.exists():
        with p.open('x',encoding='utf-8')as fp:json.dump(t,fp,indent=2,allow_nan=False)
    require(read(p)==t,'Changed file '+p.name)
def write(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig')as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ch(X,y):
    classes,index,m=np.unique(y,return_inverse=True,return_counts=True)
    require(1<len(m)<len(y),'Degenerate occupancy in calibration')
    w=b=0.
    for x in X:
        v=x.numpy()
        centers=np.stack([v[:,index==j].mean(1)for j in range(len(m))])
        mm=v.mean(1)
        w+=float(np.einsum('ij,ij->',v,v))-float(np.einsum('ij,ij->i',centers,centers)@m)
        b+=float(np.einsum('ij,ij->i',centers-mm,centers-mm)@m)
    require(min(w,b)>0,'Degenerate scatter')
    return b*(len(y)-len(m))/(w*(len(m)-1))
def views(f,spec,order):
    with np.load(f,allow_pickle=False)as archive:
        require(set(archive.files)=={'X0','X1'},'Expected two feature arrays')
        mats=[]
        for i,shape in enumerate(spec['shapes']):
            v=archive['X'+str(i)]
            require(list(v.shape)==shape and v.dtype==np.float32 and np.isfinite(v).all(),'Unexpected view')
            mats.append(np.ascontiguousarray(v[order],dtype='float32'))
    return normalize_multiview_torch(mats,'zscore_feat_l2','cpu',dtype=torch.float64)
def truth(path,order):
    values=np.load(path.with_name('labels.npy'),allow_pickle=False).reshape(-1)
    require(len(values)==len(order) and np.isfinite(values).all(),'Invalid label vector')
    return values[order]
def one(X,C,method,idx,seed,output,plan):
    name=f'{method}_{idx:02d}_{seed}'
    doc=output/(name+'.json');labels=output/(name+'.npy')
    if not doc.exists():
        cfg=plan['grid'][idx]
        p1=algo.Stage1Params(C=C,M=2*C,alpha=cfg['alpha'],beta1=cfg['beta1'],beta2=cfg['beta2'],relu_relations=False,exact_simplex=True)
        p2=algo.Stage2Params(C=C,gamma_a=cfg['gamma'],gamma_r=cfg['gamma'],lambda_=.001,delta=1e-5)
        U,graph,info=variants.run_ablation_variant(X,p1,p2,algo.OuterParams(),seed,NAMES[method])
        require(U.shape==(C,X[0].shape[1]) and info['outer_iterations']==(1 if method=='D'else 2),'Invalid output')
        for arr in [U]+graph['Gc']+graph['Gs']:
            require(torch.isfinite(arr).all() and arr.min()>=0 and abs(arr.sum(0)-1).max()<1e-8,'Simplex condition')
        if method=='T':require(all(torch.equal(p,graph['Gc'][0])for p in graph['Gc']),'Tied constraint broken')
        z=U.argmax(0).numpy().astype(np.int16)
        used=len(np.unique(z))
        require(used>1,'Single occupied cluster. Inspect before proceeding.')
        with labels.open('xb')as h:np.save(h,z,allow_pickle=False)
        pin(doc,dict(method=method,candidate=idx,seed=seed,occupied=used,CH=ch(X,z),sha=sha(labels)))
    r=read(doc)
    require(r['sha']==sha(labels) and r['method']==method and r['candidate']==idx and r['seed']==seed,'Prediction changed')
    return r
def evaluate(path,spec,order,out):
    seal=read(out/'sealed.json')
    choices=read(out/'chosen.json')
    require(sha(out/'chosen.json')==seal['selection'],'Selection changed')
    require(sha(out/'config.json')==seal['protocol'],'Protocol changed')
    rows=[]
    for key,h in seal['records'].items():
        doc=out/(key+'.json')
        require(sha(doc)==h,'Run metadata changed')
        r=read(doc);file=doc.with_suffix('.npy')
        require(sha(file)==r['sha'] and r['seed'] in range(1,6),'Prediction changed')
        rows.append((r,file))
    require(len(rows)==5*(3+2*len(set(choices.values()))),'Incomplete controls')
    y=truth(path,order)
    require(len(np.unique(y))==spec['C'],'Class count mismatch')
    scores=[]
    for r,file in rows:
        z=np.load(file,allow_pickle=False)
        a=np.unique(y,return_inverse=True)[1]
        tab=np.zeros((spec['C'],spec['C']),dtype=np.int64)
        np.add.at(tab,(a,z),1)
        acc=tab[linear_sum_assignment(tab,maximize=True)].sum()/len(y)
        nmi=normalized_mutual_info_score(y,z,average_method='max')
        ari=adjusted_rand_score(y,z)
        own=r['candidate']==choices.get(r['method'],choices['V'])
        scores.append(dict(**r,own=own,ACC=100*acc,NMI=100*nmi,ARI=100*ari))
    write(out/'scores.csv',scores)
    summary=[]
    for k in NAMES:
        per=[r for r in scores if r['method']==k and r['own']]
        require(len(per)==5,'Missing seed')
        m=dict(method=k,setting=per[0]['candidate'])
        for name in ['ACC','NMI','ARI']:
            a=np.array([r[name]for r in per])
            m[name]=float(a.mean());m[name+'_SD']=float(a.std(ddof=1))
        summary.append(m);print(k,'ACC %.4f +/- %.4f'%(m['ACC'],m['ACC_SD']))
    write(out/'summary.csv',summary)
def main(args):
    settings=HERE/'study.json'
    plan=read(settings)
    input_file=args.input.resolve()
    token=sha(input_file)
    spec=next((x for x in plan['data'] if x['file']==token),None)
    require(spec is not None,'Expected data/features.npz. See README.md.')
    out=args.out.resolve()/spec['name']
    out.mkdir(exist_ok=True,parents=True)
    order=np.random.default_rng(0).permutation(spec['n'])
    require(hashlib.sha256(order.tobytes()).hexdigest()==spec['order'],'Sample order changed')
    code={f.name:sha(f)for f in (HERE/'engine').glob('*.py')}
    require(code==plan['engine'],'Engine changed')
    pin(out/'config.json',dict(code=code,wrapper=sha(Path(__file__)),data=token,study=sha(settings),versions=[str(v)for v in [torch.__version__,np.__version__,sklearn.__version__,scipy.__version__]]))
    if args.stage=='score':
        evaluate(input_file,spec,order,out);return
    X=views(input_file,spec,order)
    def run(key,c,s):return one(X,spec['C'],key,c,s,out,plan)
    if args.stage=='pilot':
        q={k:run(k,0,0)for k in 'VT'}
        pin(out/'pilot.json',q)
        print(q);return
    require(read(out/'pilot.json')=={k:run(k,0,0)for k in 'VT'},'Pilot changed')
    if args.stage=='search':
        select={};results=[]
        for k in 'VT':
            trials=[run(k,i,0)for i in range(18)]
            results.extend(trials)
            win=max(trials,key=lambda x:(x['occupied'],x['CH'],-x['candidate']))
            select[k]=win['candidate']
            print(k,win)
        write(out/'calibration.csv',results)
        pin(out/'chosen.json',select);return
    choices=read(out/'chosen.json')
    for k in 'VT':
        trial=[run(k,i,0)for i in range(18)]
        require(choices[k]==max(trial,key=lambda x:(x['occupied'],x['CH'],-x['candidate']))['candidate'],'Inconsistent choice')
    if args.stage=='controls':
        pilot={k:run(k,choices['V'],0)for k in 'BCD'}
        pin(out/'control_pilot.json',pilot);print(pilot);return
    require(read(out/'control_pilot.json')=={k:run(k,choices['V'],0)for k in 'BCD'},'Control pilot changed')
    hashes={}
    for s in range(1,6):
        items=[(k,c)for c in sorted(set(choices.values()))for k in 'VT']+[(k,choices['V'])for k in 'BCD']
        for k,c in items:
            r=run(k,c,s);key=f'{k}_{c:02d}_{s}'
            hashes[key]=sha(out/(key+'.json'))
        print('Sealed starts through',s,flush=True)
    pin(out/'sealed.json',dict(records=hashes,selection=sha(out/'chosen.json'),protocol=sha(out/'config.json')))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['pilot','search','controls','fit','score'])
    p.add_argument('--input',type=Path,default=HERE.parent/'data/features.npz')
    p.add_argument('--out',type=Path,default=Path('runs'))
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=4):main(p.parse_args())
