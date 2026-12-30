"""Download BEIR releases, partition without reading target relevance scores into training."""
import csv,json,hashlib,random,unicodedata,zipfile,urllib.request,shutil,sys
from pathlib import Path
from core import dump, read
D=Path('data');R=Path('runs'); R.mkdir(exist_ok=True);D.mkdir(exist_ok=True)
sets=['hotpotqa','msmarco','nq']
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def norm(t):return ' '.join(unicodedata.normalize('NFKC',t).casefold().split())
def download():
    for name in sets:
        dest=D/name;dest.mkdir(exist_ok=True)
        z=D/(name+'.zip')
        if not z.exists():
            url='https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/'+z.name
            tmp=z.with_suffix('.part')
            urllib.request.urlretrieve(url,tmp)
            with zipfile.ZipFile(tmp) as archive:assert archive.testzip() is None
            tmp.rename(z)
        print(name,sha(z),flush=True)
        with zipfile.ZipFile(z) as archive:
            for path in archive.namelist():
                if path.startswith(name+'/') and path.endswith(('.tsv','.jsonl')):
                    out=D/path
                    assert out.resolve().is_relative_to(dest.resolve())
                    out.parent.mkdir(exist_ok=True,parents=True)
                    with archive.open(path) as src,open(out,'wb') as dst:shutil.copyfileobj(src,dst)
def load(name,split):
    labels={}
    with open(D/name/'qrels'/(split+'.tsv')) as h:
        for q,d,v in list_header(h):
            if float(v)>0:labels.setdefault(q,{})[d]=float(v)
    out={}
    for row in read(D/name/'queries.jsonl'):
        q=str(row['_id'])
        if q in labels:
            if q in out:raise ValueError('duplicate question ID')
            out[q]=dict(id=q,q=row['text'],rel=labels[q])
    assert len(out)==len(labels)>0
    return list(out.values())
def list_header(h):
    it=csv.reader(h,delimiter='\t');next(it);return it
def split():
    from datasketch import MinHash,MinHashLSH
    rng=random.Random(42);index=MinHashLSH(threshold=.75,num_perm=128)
    seen={};grams={};log=open(R/'exclusions.jsonl','w')
    def accept(row,key,keep=False):
        text=norm(row['q']);tok=text.split()
        g={' '.join(tok[i:i+3]) for i in range(len(tok)-2)}
        old=seen.get(text)
        if len(tok)>=4 and not old:
            m=MinHash(num_perm=128,seed=42);m.update_batch([s.encode() for s in sorted(g)])
            if not keep:
                old=next((i for i in sorted(index.query(m)) if len(g&grams[i])/len(g|grams[i])>=.9),None)
            if not old:index.insert(key,m);grams[key]=g
        if old and not keep:
            print(json.dumps([key,old,text]),file=log);return False
        seen[text]=key;return True
    def save(n,s,rows):
        with open(R/f'{n}.{s}.jsonl','w') as h:
            for r in rows:print(json.dumps(r),file=h)
    for n,sp,num in zip(sets,['test','dev','test'],[7405,6980,3452]):
        rows=load(n,sp)
        if len(rows)!=num:raise ValueError((n,len(rows),'verify release before proceeding'))
        for r in rows:accept(r,n+':eval:'+r['id'],True)
        save(n,'eval',rows)
    for n in sets[:2]:
        train=load(n,'train');rng.shuffle(train)
        dev=load(n,'dev') if n=='hotpotqa' else train
        if dev is not train:rng.shuffle(dev)
        def pick(rows,num):
            out=[]
            for r in rows:
                if accept(r,n+':source:'+r['id']):out.append(r)
                if len(out)==num:return out
            raise ValueError('insufficient unique questions')
        chosen=pick(dev,1000)
        save(n,'pilot',chosen[:500]);save(n,'tune',chosen[500:])
        save(n,'train',pick(train,5000))
    log.close()
    dump(R/'splits.json',{str(f):sha(f) for f in R.glob('*.jsonl')})
def answers(name,source):
    # Input: original HotpotQA distractor dev JSON or DPR NQ KILT-style question/answers JSON list.
    from collections import defaultdict
    byq=defaultdict(list)
    if source.endswith('.csv'):
        import ast
        with open(source) as h:
            for q,raw in csv.reader(h,delimiter='\t'):
                byq[norm(q)].append(dict(question=q,answers=ast.literal_eval(raw)))
    else:
        for row in json.load(open(source)):byq[norm(row['question'])].append(row)
    pool=list(read(R/f'{name}.eval.jsonl'));random.Random(42).shuffle(pool)
    docs={d for r in pool for d in r['rel']}
    titles=defaultdict(list);body={}
    if name=='hotpotqa':
        for r in read(D/name/'corpus.jsonl'):
            t=norm(r['title']);i=str(r['_id'])
            if i in docs:body[i]=norm(r['text'])
            if i in docs:titles[t].append(i)
    matches={};excluded=[]
    for r in pool:
        m=byq[norm(r['q'])]
        if len(m)!=1:excluded.append(r['id']);continue
        a=m[0];aliases=a.get('answers') or [a.get('answer')]
        if not isinstance(aliases,list) or not all(isinstance(x,str) and x for x in aliases):continue
        support={}
        if name=='hotpotqa':
            context=dict(a['context']);ok=True
            for title,i in a['supporting_facts']:
                ids=[d for d in titles[norm(title)] if d in r['rel']]
                if len(ids)!=1 or title not in context or i>=len(context[title]):ok=False;break
                sentence=norm(context[title][i])
                if not sentence or sentence not in body[ids[0]]:ok=False;break
                support.setdefault(ids[0],[]).append(sentence)
            if not ok or not support:excluded.append(r['id']);continue
        matches[r['id']]=dict(aliases=aliases,support=support,question=r['q'])
    dump(R/f'{name}.answers.json',dict(list(matches.items())[:200]))
    dump(R/f'{name}.mapping.json',dict(source=sha(source),eligible=len(matches),excluded=excluded))
    print(name,len(matches),'eligible;',min(200,len(matches)),'selected')
    if not matches:raise ValueError('check release and mapping')
if __name__=='__main__':
    {'download':download,'split':split,'answers':answers}[sys.argv[1]](*sys.argv[2:])
