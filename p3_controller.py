"""Exploratory P3 controller diagnostic. No new retrieval, downloads or formal test usage."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[k]="2"
import json, re, math, time, argparse
from collections import Counter
from pathlib import Path
from core import np, grid, cost, matrix, best, allowed, choose, selected, paired, dump
from prepare import sha, norm
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import KFold

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def features(rows,pool):
    def tokens(s):
        return re.findall(r"\w+",s.casefold())
    queries=[tokens(r["q"]) for r in rows]
    vocab=set().union(*queries)
    freq=Counter()
    for _,text in pool:
        freq.update(vocab.intersection(tokens(text)))
    x=[]
    for t in queries:
        start=t[0] if t else ""
        one=[int(start==v) for v in "who what when where which why how".split()]
        z=[math.log((len(pool)+1)/(freq[w]+1)) for w in t] or [0.]
        x.append([len(t),*one,1-sum(one),sum(z)/len(z),max(z)])
    return np.array(x)

def learn(x,y,xt,ix):
    # The reference weight for the depth-only comparator is fixed on development data.
    def tree(d,idx):
        return DecisionTreeRegressor(max_depth=d,min_samples_leaf=20,random_state=42).fit(x[idx],y[idx][:,ix])
    champion=None
    for d in (2,4,6):
        pred=np.zeros_like(y)
        for a,b in KFold(5,shuffle=True,random_state=42).split(x):
            pred[np.ix_(b,ix)]=tree(d,a).predict(x[b])
        for penalty in (0,.001,.002,.005,.01,.02,.05,.1,.25,1):
            i=choose(pred,ix,penalty)
            budget=cost[i].mean()
            if budget>40:
                continue
            key=(selected(y,i).mean(),-budget,-d,-penalty)
            if champion is None or key>champion:
                champion=key
    check(champion is not None,"No affordable policy")
    _,neg_budget,neg_d,neg_pen=champion
    model=tree(-neg_d,np.arange(len(y)))
    pred=np.zeros((len(xt),len(grid)))
    pred[:,ix]=model.predict(xt)
    return choose(pred,ix,-neg_pen),dict(depth=-neg_d,penalty=-neg_pen,cv_cost=-neg_budget,leaves=model.get_n_leaves())

def run(folder):
    root=folder.parent.parent
    def read(name):
        return json.loads((folder/name).read_text())
    r=read("report.json")
    s=read("sample.json")
    rows=read("rankings.json")
    p=root/"pool.json"
    check(r["documents"]==100000 and sha(p)==r["pool_sha256"],"Wrong P3 pool")
    pool=json.loads(p.read_text())
    ids=[d for d,_ in pool]
    check(ids==s["documents"] and len(set(ids))==len(ids)==100000,"Pool order or IDs changed")
    check(len(s["tune"])==len(s["pilot"])==100 and len(rows)==200,"Incorrect split size")
    check(len({a["id"] for a in rows})==len({norm(a["q"]) for a in rows})==200,"Duplicate query")
    for a,b in zip(rows,s["tune"]+s["pilot"]):
        check(all(a[k]==b[k] for k in ("id","q","rel")),"Ranking alignment error")
    x=features(rows,pool)
    y=matrix(rows[:100])[:,:,0]
    fixed=best(y)
    check(list(grid[fixed])==r["fixed"],"Fixed pair mismatch")
    w=grid[best(y,allowed(l=20))][0]
    choices={"fixed":np.full(100,fixed),"fixed10":np.full(100,best(y,allowed(l=10)))}
    params={}
    for name,ix in [("weight10",allowed(l=10)),("weight20",allowed(l=20)),
                    ("depth",allowed(w=w)),("joint",allowed())]:
        choices[name],params[name]=learn(x[:100],y,x[100:],ix)
    # All selections are now frozen. Evaluate on the previously explored pilot.
    z=matrix(rows[100:])
    values={k:selected(z[:,:,0],v) for k,v in choices.items()}
    check(abs(values["fixed"].mean()-r["fixed_metrics"]["ndcg5"])<1e-9,"P3 score mismatch")
    summary={}
    for name,i in choices.items():
        budget=cost[i].mean()
        summary[name]=dict(ndcg5=values[name].mean(),ndcg10=selected(z[:,:,1],i).mean(),
                           candidates=budget,within_budget=bool(budget<=40),
                           settings=dict(Counter(str(grid[j]) for j in i)))
    comparisons={}
    for name in choices:
        if name=="joint":
            continue
        diff=values["joint"]-values[name]
        stats=paired(diff)
        comparisons[name]=dict(delta=stats["delta"],ci95=stats["ci"],
            wins=int(sum(diff>1e-9)),ties=int(sum(abs(diff)<=1e-9)),losses=int(sum(diff < -1e-9)))
    out=folder/("controller-"+str(time.time_ns())+".json")
    report=dict(scope="Exploratory P3. Tune 100 with 5-fold CV, refit, score on previously inspected pilot 100. Conditional paired bootstrap.",
                source=sha(folder/"rankings.json"),fixed=grid[fixed],depth_reference_weight=w,
                results=summary,joint_minus=comparisons,models=params,
                pilot_ids=[a["id"] for a in rows[100:]],grid=grid,choices=choices,ndcg5=values)
    dump(out,report)
    print("Saved",out)
    print("Fixed pair",grid[fixed])
    for name,v in summary.items():
        print("%-10s @5 %.6f  @10 %.6f  candidates %.2f  %s"%(name,v["ndcg5"],v["ndcg10"],v["candidates"],
              "within budget" if v["within_budget"] else "OVER BUDGET"))
    print("Joint settings",summary["joint"]["settings"])
    for name,v in comparisons.items():
        print("Joint minus %-9s %+.6f  95%% CI [%+.6f, %+.6f]  W/T/L %d/%d/%d"%(
            name,v["delta"],*v["ci95"],v["wins"],v["ties"],v["losses"]))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",nargs="?",type=Path)
    folder=parser.parse_args().folder
    if folder is None:
        paths=list(Path("runs/hotpot-nested/43001-3fda2e9ae35e1901/100000").glob("*/report.json"))
        check(len(paths)==1,"Supply the exact P3 directory as argument if zero or multiple reports found")
        folder=paths[0].parent
    run(folder)

