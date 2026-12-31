"""E1: English OpenBookQA train-only evidence retrieval diagnostic. Run beside C7."""
from c7_features import probe
from hotpot_nested import load_encoder, PREFIX, REV
from p3_controller import features
from core import allowed,best,choose,cost,grid,matrix,selected, dump
from prepare import norm,sha
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeRegressor
from pathlib import Path
from collections import Counter
import urllib.request,zipfile,json,time,random,math,re
import numpy as np

ROOT=Path('runs/e1-science')
URL='https://s3-us-west-2.amazonaws.com/ai2-website/data/OpenBookQA-V1-Sep2018.zip'

def key(s):
    return norm(s).strip('"').strip().rstrip('.').strip()

def load(z,n=1000):
    def member(tail):
        items=[i for i in z.infolist() if i.filename.lower().endswith(tail) and '__macosx' not in i.filename.lower()]
        if len(items)!=1 or items[0].file_size>30000000:
            raise ValueError('Unexpected archive member: '+tail)
        return z.read(items[0]).decode('utf-8-sig').splitlines()
    facts=sorted({key(s) for s in member('main/openbook.txt') if key(s)})
    ids={t:str(i) for i,t in enumerate(facts)}
    rows=[]; seen=set(); skipped=Counter()
    for line in member('additional/train_complete.jsonl'):
        if not line.strip():continue
        a=json.loads(line)
        q=a['question']['stem'].strip()
        fact=key(a.get('fact1',''))
        if fact not in ids:
            skipped['unmatched_fact']+=1
            continue
        if not q or norm(q) in seen:
            skipped['duplicate_or_empty_stem']+=1
            continue
        seen.add(norm(q))
        rows.append(dict(id=str(a['id']),q=q,rel={ids[fact]:1}))
    print('Core facts',len(facts),'eligible training questions',len(rows),'exclusions',dict(skipped))
    if len(rows)<n or len(facts)<1000:
        raise ValueError('Insufficient matched rows or facts. Check the release.')
    random.Random(42).shuffle(rows)
    return rows[:n],[(ids[t],t) for t in facts],dict(skipped)

def rank(rows,pool,encoder):
    from cpu_pilot import bm25
    ids,texts=zip(*pool)
    questions=[r['q'] for r in rows]
    vec=encoder(list(texts))
    dense=encoder([PREFIX+q for q in questions]) @ vec.T
    if not np.isfinite(dense).all():raise ValueError('Nonfinite scores')
    sparse=bm25(texts,questions)
    for j,row in enumerate(rows):
        for branch,scores in [('a',sparse[j]),('b',dense[j])]:
            row[branch]=sorted([(d,float(s)) for d,s in zip(ids,scores) if branch=='b' or s>0],
                               key=lambda pair:(-pair[1],pair[0]))[:50]

def evaluate(rows,pool):
    x=features(rows,pool)
    xp=np.column_stack([x,np.asarray([probe(r['a'][:10],r['b'][:10]) for r in rows])])
    y=matrix(rows)[:,:,0]
    group=np.array([next(iter(r['rel'])) for r in rows])
    fold=np.zeros(len(rows),int)
    decisions={}
    for f,(tr,va) in enumerate(GroupKFold(5).split(x,groups=group),1):
        if set(group[tr])&set(group[va]):raise ValueError('Group overlap')
        fold[va]=f
        def put(name,a):
            decisions.setdefault(name,np.full(len(rows),-1))[va]=a
        put('fixed',best(y[tr]))
        put('fixed10',best(y[tr],allowed(l=10)))
        put('BM25',grid.index((1,10)))
        put('BGE',grid.index((0,10)))
        for label,X in [('query',x),('combined',xp)]:
            for name,ix,pen in [('weight10',allowed(l=10),0),('joint',allowed(),.02)]:
                tree=DecisionTreeRegressor(max_depth=4,min_samples_leaf=20,random_state=42)
                tree.fit(X[tr],y[tr][:,ix])
                pred=np.zeros((len(va),len(grid)))
                pred[:,ix]=tree.predict(X[va])
                put(label+'_'+name,choose(pred,ix,pen))
    results={};scores={}
    for name,a in decisions.items():
        if min(a)<0:raise ValueError('Missing predictions')
        s=selected(y,a);scores[name]=s
        c=cost[a] if name not in ('BM25','BGE') else np.full(len(a),10)
        extra=20*(c>20) if name=='combined_joint' else 0
        results[name]=dict(ndcg5=s.mean(),hit5=(s>0).mean(),mean_candidates=c.mean(),
            requery_candidates=(c+extra).mean(),depths=dict(Counter(str(grid[i][1]) for i in a)))
    deltas={}
    for ref in ('fixed','fixed10','query_joint','combined_weight10'):
        d=scores['combined_joint']-scores[ref]
        deltas[ref]=dict(mean=d.mean(),folds=[d[fold==f].mean() for f in range(1,6)],
            wtl=[int(sum(d>1e-9)),int(sum(abs(d)<=1e-9)),int(sum(d< -1e-9))])
    return dict(scope='OpenBookQA train only, stem only, grouped by originating fact, one known fact per question. No generation or timing.',
        results=results,joint_minus=deltas,groups=len(set(group)),fold=fold,choices=decisions,
        question_ids=[r['id'] for r in rows],grid=grid,seed=42)

def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    src=ROOT/'OpenBookQA-V1-Sep2018.zip'
    if not src.exists():
        print('Downloading AI2 OpenBookQA')
        with urllib.request.urlopen(URL,timeout=90) as r:
            raw=r.read(30000001)
        if len(raw)>30000000:raise ValueError('Archive exceeds size cap')
        tmp=src.with_suffix('.part')
        tmp.write_bytes(raw)
        if not zipfile.is_zipfile(tmp):raise ValueError('Expected a ZIP archive')
        tmp.replace(src)
    with zipfile.ZipFile(src) as z:rows,pool,skipped=load(z)
    print('Encoding question stems and core facts with cached BGE')
    rank(rows,pool,load_encoder())
    result=evaluate(rows,pool)
    result.update(archive_sha256=sha(src),revision=REV,excluded=skipped)
    out=ROOT/str(time.time_ns());out.mkdir()
    dump(out/'rankings.json',rows)
    dump(out/'report.json',result)
    for name,v in result['results'].items():
        print(name,v)
    print('Combined joint minus comparator',result['joint_minus'])
    print('Saved',out/'report.json')

if __name__=='__main__':main()
