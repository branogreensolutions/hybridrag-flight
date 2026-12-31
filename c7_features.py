
"""Exploratory C7 feature ablation on C6 training rows only. Run in hybridrag-flight."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="2"
import json, time
from pathlib import Path
from collections import Counter
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import KFold
from core import grid, matrix, allowed, choose, cost, best, selected, dump
from prepare import sha,norm

C6=Path("runs/c6-learning-v1")

def probe(a,b):
    # Only the first ten entries from each branch are passed in.
    if max(len(a),len(b))>10:
        raise ValueError("Probe exceeds depth ten")
    ra,rb=({d:i for i,(d,_) in enumerate(branch,1)} for branch in (a,b))
    common=sorted(ra.keys() & rb.keys())
    out=[len(common),sum(ra[d]<=3 and rb[d]<=3 for d in common),
         int(any(ra[d]==rb[d]==1 for d in common)),
         sum(abs(ra[d]-rb[d]) for d in common)/max(1,len(common))]
    for branch in (a,b):
        scores=[float(s) for _,s in branch]
        first=scores[0] if scores else 0.
        gap=first-scores[1] if len(scores)>1 else 0.
        spread=first-scores[-1] if scores else 0.
        out.extend([len(scores),first,gap,spread,gap/spread if spread>0 else 0.])
    return out

def ablate(rows,x):
    n=len(rows)
    if n!=1000 or x.shape!=(n,11) or len({norm(r['q']) for r in rows})!=n:
        raise ValueError("Unexpected training rows or features")
    p=np.array([probe(r['a'][:10],r['b'][:10]) for r in rows])
    if not np.isfinite(p).all() or not np.isfinite(x).all():
        raise ValueError("Non-finite features")
    y=matrix(rows)[:,:,0]
    policies={'fixed10':np.full(n,-1),'fixed':np.full(n,-1)}
    fold=np.zeros(n,dtype=int)
    for f,(tr,va) in enumerate(KFold(5,shuffle=True,random_state=42).split(x),1):
        fold[va]=f
        policies['fixed10'][va]=best(y[tr],allowed(l=10))
        policies['fixed'][va]=best(y[tr])
        for label,features in [('query',x),('combined',np.column_stack((x,p)))]:
            for kind,ix,pen in [('weight10',allowed(l=10),0),('joint',allowed(),.02)]:
                model=DecisionTreeRegressor(max_depth=4,min_samples_leaf=20,random_state=42)
                model.fit(features[tr],y[tr][:,ix])
                pred=np.zeros((len(va),len(grid)))
                pred[:,ix]=model.predict(features[va])
                policies.setdefault(label+'_'+kind,np.full(n,-1))[va]=choose(pred,ix,pen)
    if any((i<0).any() for i in policies.values()):
        raise ValueError('Incomplete predictions')
    scores={k:selected(y,i) for k,i in policies.items()}
    results={}
    for name,i in policies.items():
        d=scores[name]-scores['fixed10']
        c=cost[i]
        # 2L assumes extension reuses the initial hits. A full requery adds 20.
        extra=20*(c>20) if name=='combined_joint' else 0
        results[name]=dict(ndcg5=scores[name].mean(),vs_fixed10=d.mean(),
            candidates=c.mean(),with_requery=(c+extra).mean(),
            depths=dict(Counter(str(grid[j][1]) for j in i)))
    comparisons={}
    for name,ref in [('combined_weight10','query_weight10'),('combined_weight10','fixed10'),
                     ('combined_joint','query_joint'),('combined_joint','combined_weight10'),
                     ('combined_joint','fixed')]:
        d=scores[name]-scores[ref]
        comparisons[name+' minus '+ref]=dict(delta=d.mean(),fold_means=[d[fold==f].mean() for f in range(1,6)],
            wtl=[int(sum(d>1e-9)),int(sum(abs(d)<=1e-9)),int(sum(d< -1e-9))])
    return dict(scope="C6 training only, exploratory 5-fold out-of-fold, fixed depth-4 trees, joint penalty 0.02; no latency measurement",
                results=results,comparisons=comparisons,grid=grid,choices=policies,fold=fold,ids=[r['id'] for r in rows])

def main():
    datafile=C6/'rankings.json'
    samplefile=C6/'sample.json'
    report=json.loads((C6/'report.json').read_text())
    if sha(datafile)!=report['rankings_sha256'] or sha(samplefile)!=report['sample_sha256']:
        raise ValueError('C6 source hash mismatch')
    sample=json.loads(samplefile.read_text())['train']
    data=json.loads(datafile.read_text())
    rows=data['rows'][:1000]
    if len(sample)!=1000 or any(any(a[k]!=b[k] for k in ('id','q','rel')) for a,b in zip(rows,sample)):
        raise ValueError('Training split mismatch')
    r=ablate(rows,np.asarray(data['x'][:1000]))
    r['source']=report['rankings_sha256']
    root=Path('runs/c7-features')
    root.mkdir(parents=True,exist_ok=True)
    dest=root/f'{time.time_ns()}.json'
    dump(dest,r)
    print("Training-only OOF. Depth counts include both branches at the same selected depth.")
    print("Model                 nDCG@5    vs fixed10  2L mean  Requery mean   Depth frequencies")
    for k,v in r['results'].items():
        print(f"{k:20} {v['ndcg5']:.6f}  {v['vs_fixed10']:+.6f}    {v['candidates']:6.2f}      {v['with_requery']:6.2f}",v['depths'])
    for k,v in r['comparisons'].items():
        print(k,round(v['delta'],6),'W/T/L',v['wtl'],'folds',np.round(v['fold_means'],5))
    print('Saved',dest)

if __name__=='__main__':
    main()
