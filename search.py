"""Immutable ES index and flat FAISS. Run one dataset per process."""
import os,sys,json,time,sqlite3,itertools,random,resource
from pathlib import Path
import numpy as np
from prepare import R,D,read,dump,sha
from core import predict,grid,fuse,metrics
def batches(it,n):
    it=iter(it)
    while chunk:=list(itertools.islice(it,n)):yield chunk
def windows(tok,text):
    ids=tok.encode(text,add_special_tokens=False)
    if len(ids)<=510:return [text]
    return [tok.decode(ids[i:i+384],skip_special_tokens=True) for i in range(0,len(ids)-64,320)]
class Search:
    def __init__(self,n,build=False):
        import faiss,torch
        from elasticsearch import Elasticsearch
        from sentence_transformers import SentenceTransformer
        self.n=n;self.dir=R/n;self.dir.mkdir(exist_ok=True)
        self.idx='hrf-'+n
        self.es=Elasticsearch(os.getenv('ES_URL','http://127.0.0.1:9200'),request_timeout=120)
        self.model=SentenceTransformer(os.getenv('BGE','data/bge'),device=os.getenv('DEVICE','cuda' if torch.cuda.is_available() else 'cpu'))
        self.model.max_seq_length=512
        self.db=sqlite3.connect(self.dir/'docs.db')
        self.path=str(self.dir/'vectors.faiss')
        if build:
            if self.es.indices.exists(index=self.idx):raise RuntimeError('index exists: use a clean run')
            self.fa=faiss.IndexFlatIP(384)
        else:
            self.fa=faiss.read_index(self.path)
            self.count=self.es.count(index=self.idx)['count']
            assert self.count==self.fa.ntotal==self.db.execute('select count(*) from docs').fetchone()[0]
    def embed(self,txt):
        return self.model.encode(txt,normalize_embeddings=True,convert_to_numpy=True,batch_size=64,show_progress_bar=False)
    def build(self,rows):
        from elasticsearch.helpers import bulk
        self.es.indices.create(index=self.idx,settings={'number_of_shards':1,'number_of_replicas':0,
          'refresh_interval':'-1','similarity':{'mine':{'type':'BM25','k1':1.2,'b':.75}}},
          mappings={'properties':{'txt':{'type':'text','similarity':'mine','analyzer':'standard'},'key':{'type':'keyword'}}})
        self.db.execute('create table docs (num integer primary key,id text unique,txt text)')
        start=time.time();long=0
        for chunk in batches(rows,512):
            docs=[(str(r['_id']),(r.get('title','')+' '+r['text']).strip()) for r in chunk]
            wins=[windows(self.model.tokenizer,s) for _,s in docs]
            arr=self.embed(sum(wins,[]));vec=[];i=0
            for w in wins:
                v=arr[i:i+len(w)].mean(0);i+=len(w);vec.append(v/np.linalg.norm(v));long+=len(w)>1
            self.db.executemany('insert into docs values(?,?,?)',[(self.fa.ntotal+j,d,s) for j,(d,s) in enumerate(docs)])
            self.db.commit()
            bulk(self.es,({'_index':self.idx,'_id':d,'_source':{'txt':s,'key':d}} for d,s in docs))
            self.fa.add(np.asarray(vec,dtype='float32'))
            if self.fa.ntotal%51200==0:print(self.n,self.fa.ntotal,time.time()-start,flush=True)
        import faiss
        self.es.indices.refresh(index=self.idx)
        if self.es.count(index=self.idx)['count']!=self.fa.ntotal:raise ValueError('index count mismatch')
        self.es.indices.put_settings(index=self.idx,settings={'index.blocks.write':True})
        faiss.write_index(self.fa,self.path)
        dump(self.dir/'index.json',dict(count=self.fa.ntotal,long=long,seconds=time.time()-start,
          rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,hash=sha(self.path),
          es_bytes=self.es.indices.stats(index=self.idx)['indices'][self.idx]['total']['store']['size_in_bytes']))
    def doc(self,i):
        return self.db.execute('select txt from docs where id=?',(i,)).fetchone()[0]
    def features(self,q):
        t=[v['token'] for v in self.es.indices.analyze(index=self.idx,field='txt',text=q)['tokens']]
        if not t:return [0]+[0]*7+[1,0.,0.]
        stats=self.es.termvectors(index=self.idx,doc={'txt':q},fields=['txt'],term_statistics=True,
                   field_statistics=False,positions=False,offsets=False).get('term_vectors',{}).get('txt',{}).get('terms',{})
        z=[np.log((self.count+1)/(stats.get(a,{}).get('doc_freq',0)+1)) for a in t]
        one=[int(t[0]==w) for w in 'who what when where which why how'.split()]
        return [len(t),*one,1-sum(one),float(np.mean(z)),float(max(z))]
    def get(self,q,l):
        hits=self.es.search(index=self.idx,query={'match':{'txt':q}},size=l,source=False,
                request_cache=False,sort=[{'_score':'desc'},{'key':'asc'}])['hits']['hits']
        a=[(h['_id'],h['_score']) for h in hits]
        v=self.embed(['Represent this sentence for searching relevant passages: '+q])
        scores,ids=self.fa.search(v,l)
        b=[(self.db.execute('select id from docs where num=?',(int(i),)).fetchone()[0],float(s))
            for s,i in zip(scores[0],ids[0]) if i>=0]
        return dict(a=a,b=b)
    def maxp(self,r):
        ids=list(dict.fromkeys(i for k in ['a','b'] for i,_ in r[k]))
        v=self.embed(['Represent this sentence for searching relevant passages: '+r['q']])[0]
        scores={}
        for chunk in batches(ids,64):
            w=[windows(self.model.tokenizer,self.doc(i)) for i in chunk]
            z=self.embed(sum(w,[]))@v;j=0
            for i,x in zip(chunk,w):scores[i]=float(max(z[j:j+len(x)]));j+=len(x)
        g=sorted(ids,key=lambda i:(-scores[i],i))
        return [metrics(g,r['rel'])[0],metrics([i for i,_ in r['b']],r['rel'])[0]]
def cache(s,split):
    src=R/f'{s.n}.{split}.jsonl';out=s.dir/(split+'.jsonl')
    if out.exists():raise FileExistsError(out)
    with open(out.with_suffix('.tmp'),'w') as h:
        for j,r in enumerate(read(src)):
            for d in r['rel']:
                if not s.db.execute('select 1 from docs where id=?',(d,)).fetchone():raise ValueError(d)
            r.update(s.get(r['q'],50),x=s.features(r['q']))
            if j<100 or split=='pilot':
                for l in [10,20,40]:
                    chk=s.get(r['q'],l)
                    for k in chk:assert [d for d,_ in chk[k]]==[d for d,_ in r[k][:l]],'unstable prefix'
            if split=='pilot':r['maxp']=s.maxp(r)
            print(json.dumps(r),file=h)
    out.with_suffix('.tmp').rename(out)
def timing(s,split):
    import joblib
    from core import main
    rng=random.Random(42);rows=list(read(s.dir/(split+'.jsonl')));rng.shuffle(rows)
    m=joblib.load(R/'models'/f'{s.n}.60.pkl') if split=='eval' else None
    modes=main if m else ['10','20','50']
    def one(r,mode):
        start=time.perf_counter()
        p=grid[predict(m,[s.features(r['q'])],mode)[0]] if m and mode!='fixed' else (grid[m['fixed']] if m else (.5,int(mode)))
        mid=time.perf_counter();hits=s.get(r['q'],p[1]);fuse(hits,p)
        return [(mid-start)*1000,(time.perf_counter()-start)*1000]
    for r in rows[:30]:one(r,modes[0])
    jobs=list(itertools.product(rows[:200],modes));result={m:{} for m in modes}
    for _ in range(3):
        rng.shuffle(jobs)
        for r,mode in jobs:result[mode].setdefault(r['id'],[]).append(one(r,mode))
    dump(s.dir/(split+'.time.json'),result)
    if m:
        ids=sorted(result['joint']);stats={}
        for mode in modes:
            v=np.array([np.median(result[mode][i],0) for i in ids])
            stats[mode]=np.percentile(v,[50,95],axis=0)
            if mode=='joint':base=v;continue
            ix=np.random.default_rng(42).integers(0,len(ids),(2000,len(ids)))
            def q(x):return np.percentile(x[ix,1],[50,95],axis=1)
            stats[mode+'_delta_ci']=np.percentile(q(base)-q(v),[2.5,97.5],axis=1)
        dump(s.dir/'latency.json',stats)
def sample(rows):
    rng=random.Random(42);items=[]
    for j,row in enumerate(rows):
        if j<50000:items.append(row)
        else:
            k=rng.randrange(j+1)
            if k<50000:items[k]=row
    return items
if __name__=='__main__':
    cmd,n,*splits=sys.argv[1:]
    if cmd in ('build','sample'):
        rows=read(D/n/'corpus.jsonl')
        if cmd=='sample':
            s=Search(n+'-sample',True);s.build(sample(rows))
            del s
            s=Search(n+'-sample');start=time.time()
            for r in itertools.islice(read(D/n/'queries.jsonl'),100):s.features(r['text']);s.get(r['text'],50)
            print('100 searches seconds:',time.time()-start)
        else:Search(n,True).build(rows)
    else:
        s=Search(n)
        for split in splits:{'cache':cache,'time':timing}[cmd](s,split)
