"""Exploratory learning curves on HotpotQA train only. Run beside the P3 scripts."""
from hotpot_nested import ZIP,EXPECTED,scorer,write,check
from p3_controller import features, DecisionTreeRegressor
from core import matrix, cost, best, allowed, grid, choose, selected, paired
from prepare import norm,sha
from pathlib import Path
from collections import Counter
from array import array
import csv,io,json,math,random,re,zipfile,fcntl,shutil
import numpy as np

CACHE=Path("runs/hotpot-nested/43001-3fda2e9ae35e1901")
P3=CACHE/"100000/1798622444802622879"
OUT=Path("runs/c6-learning-v1")
SEED=67042

def split(z,old,n=1500):
    labels={}
    with z.open("hotpotqa/qrels/train.tsv") as h:
        reader=csv.reader(io.TextIOWrapper(h,encoding="utf8"),delimiter="\t")
        next(reader)
        for q,d,v in reader:
            if float(v)>0:
                labels.setdefault(q,{})[d]=float(v)
    qs=[]
    with z.open("hotpotqa/queries.jsonl") as h:
        for line in h:
            a=json.loads(line)
            q=str(a["_id"])
            if q in labels:
                qs.append(dict(id=q,q=a["text"],rel=labels[q]))
    random.Random(SEED).shuffle(qs)
    used={r["id"] for r in old}
    texts={norm(r["q"]) for r in old}
    rows=[]
    for r in qs:
        t=norm(r["q"])
        if not t or t in texts or r["id"] in used:
            continue
        rows.append(r)
        texts.add(t)
        used.add(r["id"])
        if len(rows)==n:
            return rows
    raise ValueError("Insufficient unused training questions")

def rebuild(z,pool,rows):
    required={d for r in rows for d in r["rel"]}
    missing=required-set(dict(pool))
    slots=[i for i in reversed(range(len(pool))) if pool[i][0] not in required][:len(missing)]
    check(len(slots)==len(missing),"Too many positives")
    found={}
    if missing:
        with z.open("hotpotqa/corpus.jsonl") as h:
            for line in h:
                r=json.loads(line)
                d=str(r["_id"])
                if d in missing:
                    found[d]=((r.get("title") or "")+" "+r["text"]).strip()
                    if len(found)==len(missing):
                        break
    check(found.keys()==missing,"Missing labelled documents")
    for i,d in zip(slots,sorted(found)):
        pool[i]=[d,found[d]]
    check(len(dict(pool))==len(pool) and required.issubset(dict(pool)),"Invalid collection")
    return len(slots)

def tokens(s):
    return Counter(re.findall(r"\w+",s.casefold()))

def sparse_scores(texts,queries):
    # Store postings only for terms occurring in the diagnostic questions.
    qs=[tokens(q) for q in queries]
    postings={w:(array('i'),array('i')) for q in qs for w in q}
    lengths=np.empty(len(texts))
    for i,text in enumerate(texts):
        c=tokens(text)
        lengths[i]=c.total()
        for w,f in c.items():
            if w in postings:
                a,b=postings[w]
                a.append(i)
                b.append(f)
    k=1.2*(.25+.75*lengths/lengths.mean())
    for q in qs:
        scores=np.zeros(len(texts))
        for w,f in q.items():
            a,b=postings[w]
            i=np.asarray(a)
            tf=np.asarray(b)
            idf=math.log1p((len(texts)-len(i)+.5)/(len(i)+.5))
            scores[i]+=f*idf*2.2*tf/(tf+k[i])
        yield scores

def top(ids,v,positive=False):
    # ids are sorted, so a stable descending sort breaks ties by ID.
    return [[ids[i],float(v[i])] for i in np.argsort(-v,kind="stable")[:50] if not positive or v[i]>0]

def curve(x,rows):
    train=matrix(rows[:1000])[:,:,0]
    dev=matrix(rows[1000:1200])[:,:,0]
    fixed=best(dev)
    f10=best(dev,allowed(l=10))
    xt=x[1200:]
    actions={k:np.full(len(xt),j) for k,j in
             [('fixed',fixed),('fixed10',f10),('equal10',grid.index((.5,10)))]}
    params={}
    for n in (100,250,500,1000):
        y=train[:n]
        for name,ix,target in [('absolute',allowed(),y),('centred',allowed(),y-y.mean(1,keepdims=True)),
                               ('weight10',allowed(l=10),y),('weight20',allowed(l=20),y)]:
            key=f"{name}_{n}"
            champ=None
            for depth in (2,4,6):
                tree=DecisionTreeRegressor(max_depth=depth,min_samples_leaf=20,random_state=42).fit(x[:n],target[:,ix])
                pred=np.zeros_like(dev)
                pred[:,ix]=tree.predict(x[1000:1200])
                for penalty in (0,.001,.002,.005,.01,.02,.05,.1,.25,1):
                    a=choose(pred,ix,penalty)
                    budget=cost[a].mean()
                    if budget>40:
                        continue
                    val=(selected(dev,a).mean(),-budget,-depth,-penalty)
                    if champ is None or val>champ:
                        champ=val
                        params[key]=dict(dev=val[0],dev_cost=budget,depth=depth,penalty=penalty)
                        p=np.zeros((len(xt),len(grid)))
                        p[:,ix]=tree.predict(xt)
                        actions[key]=choose(p,ix,penalty)
            check(champ is not None,"No affordable policy")
    # Freeze every policy before evaluating the reserved 300 rows.
    z=matrix(rows[1200:])
    values={k:selected(z[:,:,0],a) for k,a in actions.items()}
    result={}
    for k,a in actions.items():
        budget=cost[a].mean()
        result[k]=dict(ndcg5=values[k].mean(),ndcg10=selected(z[:,:,1],a).mean(),
            candidates=budget,within_budget=bool(budget<=40),settings=dict(Counter(str(grid[i]) for i in a)),
            vs_fixed10=values[k].mean()-values["fixed10"].mean())
    comparisons={}
    for k in ("absolute_1000","centred_1000"):
        for ref in ("fixed","fixed10","equal10","weight10_1000","weight20_1000"):
            d=values[k]-values[ref]
            stats=paired(d)
            comparisons[k+" minus "+ref]=dict(delta=stats["delta"],ci95=stats["ci"])
    return dict(results=result,comparisons=comparisons,params=params,grid=grid,choices=actions,ndcg5=values)

def main():
    target=OUT/"report.json"
    if not target.exists():
        check(shutil.disk_usage(OUT).free>20*2**30,"Low disk reserve")
        check(sha(ZIP)==EXPECTED,"Unexpected BEIR archive")
        p=CACHE/"pool.json"
        check(sha(p)==json.loads((P3/"report.json").read_text())["pool_sha256"],"Pool hash mismatch")
        saved=OUT/"rankings.json"
        if not saved.exists():
            pool=json.loads(p.read_text())
            check(len(pool)==100000,"Wrong pool")
            print("Sampling fresh questions and replacing distractors",flush=True)
            with zipfile.ZipFile(ZIP) as z:
                rows=split(z,json.loads((P3/"rankings.json").read_text()))
                count=rebuild(z,pool,rows)
            print("Documents replaced:",count,flush=True)
            write(OUT/"sample.json",dict(seed=SEED,source="hotpotqa/train",replaced=count,
                train=rows[:1000],dev=rows[1000:1200],evaluation=rows[1200:],documents=[d for d,_ in pool]))
            x=features(rows,pool)
            docs=dict(pool)
            ids=sorted(docs)
            texts=[docs[i] for i in ids]
            queries=[r["q"] for r in rows]
            b=scorer(CACHE,pool)(texts,queries)
            print("Scoring BM25 and saving rankings",flush=True)
            for j,a in enumerate(sparse_scores(texts,queries)):
                rows[j].update(a=top(ids,a,True),b=top(ids,b[j]))
            write(saved,dict(rows=rows,x=x))
            del b,pool,docs,texts
        data=json.loads(saved.read_text())
        report=curve(np.array(data["x"]),data["rows"])
        report.update(scope="Exploratory train-only diagnostic, 1000/200/300, one nested sample, conditional paired intervals",
                      archive=EXPECTED,sample_sha256=sha(OUT/"sample.json"),rankings_sha256=sha(saved))
        write(target,report)
    report=json.loads(target.read_text())
    print("Model              @5       @10       Cost     vs fixed10")
    for k,r in report["results"].items():
        print(f"{k:16} {r['ndcg5']:.6f}  {r['ndcg10']:.6f}  {r['candidates']:6.2f}  {r['vs_fixed10']:+.6f}",
              "" if r["within_budget"] else "OVER BUDGET")
    print(json.dumps(report["comparisons"],indent=2))
    print(target)

if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    with (CACHE/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
