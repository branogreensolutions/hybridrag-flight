"""Pilot -> fit and freeze -> lock predictions -> score."""
from core import *
from prepare import R,sets,sha
import sys,joblib
M=R/'models';M.mkdir(exist_ok=True)
def rows(n,s):return list(read(R/n/(s+'.jsonl')))
def runpilot():
    for n in sets[:2]:
        r=rows(n,'pilot');v=pilot(r,rows(n,'tune'))
        v['maxp_vs_dense']=np.mean([q['maxp'] for q in r],0)
        dump(R/n/'pilot.json',v)
        print(n,{k:x for k,x in v.items() if k.startswith('room')})
def train():
    for n in sets[:2]:assert (R/n/'pilot.json').exists()
    if (M/'lock.json').exists():raise RuntimeError('already frozen')
    start=time.time()
    if not all((R/n/'pilot.time.json').exists() for n in sets[:2]):print('WARNING: timing not recorded')
    for n,sources in zip(sets,[[sets[1]],[sets[0]],sets[:2]]):
        tr=[rows(s,'train') for s in sources];dev=sum([rows(s,'tune') for s in sources],[])
        log={};started=time.time()
        for k in (60,20,100):
            y=[matrix(t,k)[:,:,0] for t in tr];z=matrix(dev,k)[:,:,0]
            for num in ([500,1000,2500,5000] if k==60 else [5000]):
                t=sum([r[:num] for r in tr],[]);yy=np.concatenate([a[:num] for a in y])
                m,sc=fit(t,dev,k,(yy,z))
                sc['fixed']=grid[m['fixed']]
                sc['validation']={b:selected(z,predict(m,X(dev),b)).mean() for b in main}
                sc['choices']=np.bincount(predict(m,X(dev),'joint'),minlength=15)
                sc['flat_rate']=(np.ptp(yy,1)<=1e-9).mean()
                sc['multiple_best_nonflat']=(((yy.max(1)[:,None]-yy<=1e-9).sum(1)>1)&(np.ptp(yy,1)>1e-9)).mean()
                sc['features']=np.percentile(X(dev),[25,50,75],axis=0)
                sc['type_freq']=X(dev)[:,1:9].mean(0)
                sc['leaves']=np.bincount(m['joint'][0].apply(X(dev)))
                log[f'{k}.{num}']=sc
            joblib.dump(m,M/f'{n}.{k}.pkl')
        log['linear']=best(matrix(dev,0)[:,:,0]);log['seconds']=time.time()-started
        dump(M/f'{n}.json',log)
    print('fit seconds',time.time()-start)
    dump(M/'lock.json',{str(p):sha(p) for p in [*M.glob('*.pkl'),*M.glob('*.json'),*Path('.').glob('*.py'),R/'splits.json']})
def check():
    for p,v in json.load(open(M/'lock.json')).items():
        if sha(p)!=v:raise RuntimeError('changed: '+p)
def lock():
    check()
    for n in sets:
        data=rows(n,'eval');x=X(data)
        for k in (60,20,100):
            m=joblib.load(M/f'{n}.{k}.pkl')
            dump(M/f'{n}.{k}.choices',{b:predict(m,x,b) for b in m})
    dump(R/'predictions.lock',{str(p):sha(p) for p in [*M.glob('*.choices'),*[R/n/'eval.jsonl' for n in sets]]})
def analyse():
    check()
    for p,v in json.load(open(R/'predictions.lock')).items():assert sha(p)==v
    tests=[]
    for n in sets:
        data=rows(n,'eval');x=X(data);summary={}
        for k in [20,100,60]:
            choices=json.load(open(M/f'{n}.{k}.choices'))
            mat=matrix(data,k)
            summary[str(k)]={b:selected(mat,np.array(i)).mean(0) for b,i in choices.items()}
        y=mat[:,:,0];j=np.array(choices['joint']);base=selected(y,j)
        for b in main[1:]:
            tests.append(dict(dataset=n,vs=b,**paired(base-selected(y,np.array(choices[b])))))
        rng=np.random.default_rng(42)
        shuffled=np.array([selected(y,rng.permutation(j)).mean() for _ in range(1000)])
        summary['shuffle']={'mean':shuffled.mean(),'gain':base.mean()-shuffled.mean(),'p':(1+int((shuffled>=base.mean()).sum()))/1001}
        summary['target_reference']=grid[best(y)]
        summary['features']=np.percentile(x,[25,50,75],axis=0)
        summary['type_freq']=x[:,1:9].mean(0)
        summary['leaves']=np.bincount(joblib.load(M/f'{n}.60.pkl')['joint'][0].apply(x))
        summary['choices']=np.bincount(j,minlength=15)
        summary['flat_rate']=(np.ptp(y,1)<=1e-9).mean()
        summary['multiple_best_nonflat']=(((y.max(1)[:,None]-y<=1e-9).sum(1)>1)&(np.ptp(y,1)>1e-9)).mean()
        for a,t in enumerate([5,10]):summary['ceilings'+str(t)]=ceilings(mat[:,:,a],grid[choices['best20'][0]][0])
        linear=json.load(open(M/f'{n}.json'))['linear']
        qarf=json.load(open(R/n/'qarf.json'))
        methods={b:[] for b in [*choices,'qarf','bm25','bge','linear','target']}
        with open(R/n/'ranked.jsonl','w') as h:
            for i,r in enumerate(data):
                out={}
                for b in methods:
                    w,l={'qarf':(qarf[r['id']],20),'bm25':(1,40),'bge':(0,40),'linear':grid[linear],'target':summary['target_reference']}.get(b,grid[choices[b][i]] if b in choices else None)
                    ids=fuse(r,(w,l),0 if b=='linear' else 60)
                    arms='a' if b=='bm25' else 'b' if b=='bge' else 'ab'
                    docs=[d for arm in arms for d,_ in r[arm][:l]]
                    vals=metrics(ids,r['rel'])+[l*len(arms),len(docs),len(set(docs))]
                    methods[b].append(vals);out[b]=dict(ids=ids,pair=[w,l],values=vals)
                print(json.dumps(dict(id=r['id'],q=r['q'],methods=out)),file=h)
        summary['averages']={b:np.mean(v,0) for b,v in methods.items()}
        summary['largest_losses']=[data[i]['id'] for i in np.argsort(base-selected(y,np.array(choices['fixed'])))[:20]]
        dump(R/n/'analysis.json',summary)
    dump(R/'holm.json',holm(tests))
if __name__=='__main__':{'pilot':runpilot,'train':train,'lock':lock,'score':analyse}[sys.argv[1]]()
