"""P3 exploratory target ablation. Same features, tree parameters, and scoring rule."""
from p3_controller import (np, Path, features, check, matrix, grid, cost, selected, choose,
                           allowed, best, DecisionTreeRegressor, KFold, Counter, sha, dump)
import json, time

ROOT = Path("runs/hotpot-nested/43001-3fda2e9ae35e1901/100000/1798622444802622879")
NAMES = "length who what when where which why how other mean_idf max_idf".split()

def predict_variants(x,y,test):
    # Estimate the reference inside each training fold, never on validation rows.
    ref = best(y)
    targets = {"absolute": y, "relative": y-y[:,[ref]], "centred": y-y.mean(1,keepdims=True)}
    picks, details = {}, {}
    for name,t in targets.items():
        model=DecisionTreeRegressor(max_depth=2,min_samples_leaf=20,random_state=42).fit(x,t)
        pred=model.predict(test)
        details[name]=dict(leaves=model.get_n_leaves(),features=[NAMES[i] for i in model.tree_.feature if i>=0])
        for pen in (0,.01):
            picks[f"{name}_{pen}"]=choose(pred,allowed(),pen)
    picks["fixed"]=np.full(len(test),ref)
    picks["fixed10"]=np.full(len(test),best(y,allowed(l=10)))
    return picks,details

def evaluate(x,y):
    train=y[:100]
    choices,details=predict_variants(x[:100],train,x[100:])
    repeats={k:[] for k in choices}
    for seed in range(42,62):
        oof={k:np.full(100,-1) for k in choices}
        for a,b in KFold(5,shuffle=True,random_state=seed).split(train):
            fold,_=predict_variants(x[a],train[a],x[b])
            for k,v in fold.items():
                oof[k][b]=v
        for k,v in oof.items():
            check(np.all(v>=0),"Incomplete prediction")
            repeats[k].append([selected(train,v).mean(),cost[v].mean()])
    result={}
    for k,v in choices.items():
        cv=np.array(repeats[k])
        score=selected(y[100:],v)
        delta=score-selected(y[100:],choices["fixed10"])
        result[k]=dict(cv5=cv[:,0].mean(),cv_cost=cv[:,1].mean(),pilot5=score.mean(),
                       delta_fixed10=delta.mean(),pilot_cost=cost[v].mean(),
                       settings=dict(Counter(str(grid[i]) for i in v)))
    return dict(results=result,trees=details,choices=choices,development_repeats=repeats)

def main():
    pool_file=ROOT.parent.parent/"pool.json"
    report=json.loads((ROOT/"report.json").read_text())
    rows=json.loads((ROOT/"rankings.json").read_text())
    sample=json.loads((ROOT/"sample.json").read_text())
    check(sha(pool_file)==report["pool_sha256"],"Pool hash mismatch")
    check(len(rows)==200 and len(sample["tune"])==len(sample["pilot"])==100,"Unexpected split")
    check(len({r['id'] for r in rows})==200,"Duplicate question")
    for a,b in zip(rows,sample["tune"]+sample["pilot"]):
        check(all(a[k]==b[k] for k in ("id","q","rel")),"Question order mismatch")
    x=features(rows,json.loads(pool_file.read_text()))
    y=matrix(rows)[:,:,0]
    data=evaluate(x,y)
    old=json.loads((ROOT/"controller-1798629901232044697.json").read_text())
    check(old["source"]==sha(ROOT/"rankings.json") and old["grid"]==[list(g) for g in grid],"Source changed")
    check(np.array_equal(data["choices"]["absolute_0.01"],old["choices"]["joint"]),"Original policy did not reproduce")
    data.update(source=old["source"],grid=grid,scope="Exploratory. 20 repeated five-fold splits on 100 development questions. Previously examined pilot.")
    out=ROOT/f"targets-{time.time_ns()}.json"
    dump(out,data)
    print("Original decisions reproduced. Saved",out)
    print("Model              CV@5  CVcost  Pilot@5  vs fixed10  Cost")
    for k,r in data["results"].items():
        print(f"{k:16} {r['cv5']:.6f} {r['cv_cost']:6.2f}  {r['pilot5']:.6f}  {r['delta_fixed10']:+.6f} {r['pilot_cost']:6.2f}",
              "OVER BUDGET" if r["pilot_cost"]>40 else "",r["settings"])
    print(data["trees"])

if __name__=="__main__":
    main()

