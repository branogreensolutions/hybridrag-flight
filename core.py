"""Offline retrieval, training and paired analysis. Rows: id, q, x, a, b, rel."""
import json, itertools, math, time
from pathlib import Path
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy import sparse

grid=list(itertools.product([0,.25,.5,.75,1],[10,20,50]))
main=['joint','fixed','weight','depth']
def read(f):
    with open(f) as h:
        for line in h: yield json.loads(line)
def dump(f,v):
    Path(f).write_text(json.dumps(v,indent=2,default=lambda x:x.tolist(),allow_nan=False))
def fuse(r,p,k=60):
    w,l=p
    s={}
    for branch,c in [('a',w),('b',1-w)]:
        if not c and k: continue
        hits=r[branch][:l]
        if not hits: continue
        hi,lo=hits[0][1],hits[-1][1]
        for i,(d,x) in enumerate(hits,1):
            val=1/(k+i) if k else ((x-lo)/(hi-lo) if hi!=lo else 0)
            s[d]=s.get(d,0)+c*val
    return sorted(s,key=lambda d:(-s[d],d))[:10]
def metrics(ids,rel):
    y=[rel.get(d,0) for d in ids]
    ideal=sorted(rel.values(),reverse=True)
    def dcg(x,n):return sum(v/math.log2(i+2) for i,v in enumerate(x[:n]))
    h=[i+1 for i,v in enumerate(y[:10]) if v>0]
    n=sum(v>0 for v in ideal)
    if not n:raise ValueError('missing positive labels')
    return [dcg(y,t)/dcg(ideal,t) for t in (5,10)]+[sum(i<=t for i in h)/n for t in (5,10)]+[1/h[0] if h else 0,int(sum(i<=5 for i in h)==n)]
def matrix(rows,k=60):
    return np.array([[metrics(fuse(r,p,k),r['rel'])[:2] for p in grid] for r in rows])
def X(rows):return np.array([r['x'] for r in rows])
def allowed(w=None,l=None):
    return [i for i,(a,b) in enumerate(grid) if (w is None or w==a) and (l is None or l==b)]
cost=np.array([2*l for w,l in grid])
def best(y,ix=None):
    if ix is None:ix=np.where(cost<=40)[0]
    return int(min(ix,key=lambda i:(-y[:,i].mean(),cost[i],abs(grid[i][0]-.5),i)))
def selected(y,i):return y[np.arange(len(y)),i]
def choose(pred,ix,pen):
    order=sorted(ix,key=lambda i:(cost[i],abs(grid[i][0]-.5),i))
    return np.array(order)[np.argmax(pred[:,order]-pen*(cost[order]-20)/20,axis=1)]
def fit(tr,dev,k=60,cache=None):
    y,z=cache if cache is not None else (matrix(tr,k)[:,:,0],matrix(dev,k)[:,:,0])
    w=grid[best(z,allowed(l=20))][0]
    m={'fixed':best(z),'equal':grid.index((.5,20)),'best20':grid.index((w,20)),
       'fixed10':grid.index((w,10)),'fixed50':grid.index((w,50))}
    scores={}
    for name,ix in [('joint',allowed()),('weight',allowed(l=20)),('depth',allowed(w=w))]:
        champion=None
        for d in (2,4,6):
            tree=DecisionTreeRegressor(max_depth=d,min_samples_leaf=20,random_state=42).fit(X(tr),y[:,ix])
            pred=np.zeros_like(z);pred[:,ix]=tree.predict(X(dev))
            for penalty in (0,.001,.002,.005,.01,.02,.05,.1,.25,1):
                i=choose(pred,ix,penalty)
                if cost[i].mean()>40:continue
                val=(selected(z,i).mean(),-cost[i].mean(),-d,-penalty)
                if champion is None or val>champion:
                    champion=val;m[name]=(tree,ix,penalty)
        if champion is None:raise ValueError('no affordable policy')
        scores[name]=champion
    return m,scores
def predict(m,x,name):
    obj=m[name]
    if isinstance(obj,int):return np.full(len(x),obj)
    tree,ix,p=obj
    y=np.zeros((len(x),15));y[:,ix]=tree.predict(x)
    return choose(y,ix,p)
def oracle(y,ix):
    # Exact binary allocation. Keep only the best weight at each possible depth.
    ii=np.array([np.array(j)[y[:,j].argmax(1)] for l in (10,20,50)
                 if (j:=[i for i in ix if grid[i][1]==l])]).T
    n,t=ii.shape
    v=np.take_along_axis(y,ii,axis=1)
    def report(a):return [selected(y,a).mean(),cost[a].mean()]
    raw=selected(ii,v.argmax(1))
    if cost[raw].mean()<=40:return dict(raw=report(raw),matched=report(raw))
    a=sparse.vstack([sparse.kron(sparse.eye(n),np.ones((1,t))),sparse.csr_matrix(cost[ii].reshape(1,-1))])
    res=milp(-v.ravel(),integrality=1,bounds=Bounds(0,1),
             constraints=LinearConstraint(a,np.r_[np.ones(n),0],np.r_[np.ones(n),40*n]),
             options={'mip_rel_gap':0})
    if not res.success:raise RuntimeError(res.message)
    opt=selected(ii,res.x.reshape(n,t).argmax(1))
    assert cost[opt].sum()<=40*n
    return dict(raw=report(raw),matched=report(opt))
def ceilings(y,w):
    return {n:oracle(y,j) for n,j in [('joint',allowed()),('weight',allowed(l=20)),('depth',allowed(w=w))]}
def pilot(rows,dev):
    y=matrix(rows);z=matrix(dev)[:,:,0];fixed=best(z)
    w=grid[best(z,allowed(l=20))][0]
    result={'n':len(y),'fixed':grid[fixed],'flat':int((np.ptp(y[:,:,0],1)<1e-9).sum())}
    for j,t in enumerate([5,10]):
        result[str(t)]=ceilings(y[:,:,j],w)
    o=result['5']
    result['room_vs_tuned']=o['joint']['matched'][0]-y[:,fixed,0].mean()
    result['room_vs_weight']=o['joint']['matched'][0]-o['weight']['matched'][0]
    result['room_vs_pilot_best']=o['joint']['matched'][0]-y[:,best(y[:,:,0]),0].mean()
    for weight in [0,.25,.5,.75,1]:
        for a,b in itertools.combinations(allowed(w=weight),2):
            for j,t in enumerate((5,10)):
                v=[]
                for r in rows:
                    f,g=[fuse(r,grid[i])[:t] for i in (a,b)]
                    def overlap(l):return len({x[0] for x in r['a'][:l]} & {x[0] for x in r['b'][:l]})
                    v.append([f!=g,set(f)!=set(g),overlap(grid[b][1])-overlap(grid[a][1])])
                h=y[:,b,j]-y[:,a,j]
                if weight in (0,1):assert not np.any(np.array(v)[:,:2])
                v=np.column_stack([v,h>1e-9,abs(h)<=1e-9,h< -1e-9])
                result[f'{weight}:{grid[a][1]}-{grid[b][1]}@{t}']={'sum':v.sum(0),'mean':v.mean(0)}
    return result
def paired(delta):
    rng=np.random.default_rng(42);x=np.asarray(delta,float)
    boot=[rng.choice(x,(50,len(x))).mean(1) for _ in range(40)]
    hits=0
    for _ in range(200):
        signs=rng.integers(0,2,(100,len(x)),dtype=np.int8)*2-1
        hits+=np.count_nonzero(abs((signs*x).sum(1))>=abs(x.sum())-1e-12)
    return dict(delta=x.mean(),ci=np.percentile(np.concatenate(boot),[2.5,97.5]),p=(hits+1)/20001)
def holm(results):
    last=0
    for j,r in enumerate(sorted(results,key=lambda r:r['p'])):
        last=max(last,min(1,r['p']*(len(results)-j)))
        r.update(adjusted=last,passes=bool(last<.05 and r['delta']>=.01))
    return results
