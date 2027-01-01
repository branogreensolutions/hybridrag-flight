import os,sys,time,sqlite3,json,random,string,re,joblib
from collections import Counter
from core import *
from prepare import R,D,norm,sha
from flight import plan,fields,valid,options
from experiment import check,M
class Qwen:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        root=os.getenv('QWEN','data/qwen')
        self.t=AutoTokenizer.from_pretrained(root)
        self.model=AutoModelForCausalLM.from_pretrained(root,torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32).to('cuda' if torch.cuda.is_available() else 'cpu').eval()
    def __call__(self,prompt,n):
        ids=self.t.apply_chat_template([dict(role='user',content=prompt)],add_generation_prompt=True,return_tensors='pt').to(self.model.device)
        ans=self.model.generate(ids,attention_mask=ids.new_ones(ids.shape),max_new_tokens=n,do_sample=False,pad_token_id=self.t.eos_token_id)
        return self.t.decode(ans[0,ids.shape[1]:],skip_special_tokens=True).strip()
    def enc(self,s):return self.t.encode(s,add_special_tokens=False)
def score(a,aliases):
    def words(s):return re.sub(r'\b(a|an|the)\b',' ',s.lower().translate(str.maketrans('','',string.punctuation))).split()
    if not a.strip() or a.lower().rstrip('.')=='insufficient evidence':return [0,0,1]
    x=words(a);ys=list(map(words,aliases))
    def f(y):return 2*sum((Counter(x)&Counter(y)).values())/(len(x)+len(y)) if x and y else float(x==y)
    return [int(x in ys),max(map(f,ys)),0]
def qa(n,pilot=False):
    dest=R/'precision' if pilot else R/n
    methods=main[:2] if pilot else main
    model=Qwen();aliases=json.load(open(dest/'labels.json' if pilot else R/f'{n}.answers.json'))
    if not aliases:raise ValueError('no verified questions')
    db=sqlite3.connect(R/n/'docs.db')
    ids=list(aliases);random.Random(42).shuffle(ids)
    data={r['id']:r for r in read(dest/'ranked.jsonl') if r['id'] in aliases}
    assert set(ids)==set(data)
    stats={b:[] for b in methods}
    with open(dest/'answers.jsonl','x') as h:
        for i in ids:
            r=data[i];gold=aliases[i]
            for b in methods:
                start=time.perf_counter()
                ctx={};lost=[];evidence=''
                for j,d in enumerate(r['methods'][b]['ids'][:5],1):
                    txt=db.execute('select txt from docs where id=?',(d,)).fetchone()[0]
                    tokens=model.enc(f'[{j}] '+txt+'\n');limit=min(200,1000-len(model.enc(evidence)))
                    piece=model.t.decode(tokens[:limit])
                    while len(model.enc(evidence+piece))>1000:piece=piece[:-1]
                    ctx[d]=piece;evidence+=piece;lost.append(max(0,len(tokens)-len(model.enc(piece))))
                prompt=evidence+'\nQuestion: '+r['q']+'\nAnswer the question briefly using only the passages provided. If the passages do not contain enough information, reply exactly: Insufficient evidence.'
                a=model(prompt,96);values=score(a,gold['aliases'])
                support=gold['support']
                survived=all(s in norm(ctx.get(d,'')) for d,v in support.items() for s in v) if support else None
                stats[b].append(values)
                print(json.dumps(dict(id=i,q=r['q'],method=b,answer=a,contexts=ctx,lost=lost,tokens=len(model.enc(evidence)),diagnostic=i in ids[:50],support=survived,score=values,seconds=time.perf_counter()-start)),file=h,flush=True)
    summary={}
    for b,v in stats.items():
        a=np.array(v);count=int(sum(a[:,2]==0))
        summary[b]=dict(n=len(a),em_f1_refusal=a.mean(0),attempted=count,conditional_em=float(a[:,0].sum()/count) if count else None)
    dump(dest/'qa.json',summary)
instruction="""Extract origin, destination, date, earliest departure, latest arrival, maximum fare, stop limit and priority from the final request. Return JSON only. Use null for absent values. Flag ambiguous fields by setting them to null. Never copy values from the examples.
Keys: origin, destination, date (YYYY-MM-DD), earliest and latest (HH:MM), budget (integer naira), stops (0 for direct only), priority ("fare" or "time"). Use exact city names. All times are local."""
def travel(split):
    from search import Search
    check()
    for p,v in json.load(open(R/'flight.lock')).items():assert sha(p)==v
    model=Qwen();s=Search('travel')
    m=joblib.load(M/'nq.60.pkl')
    f=json.load(open(D/'flights.json'));ex={r['_id']:r for r in json.load(open(D/'examples.json'))}
    rows=json.load(open(D/(split+'.json')))
    rng=random.Random(42)
    with open(R/(split+'.outputs.jsonl'),'x') as h:
        for r in rows:
            modes=['joint','fixed','none'];rng.shuffle(modes)
            for b in modes:
                start=time.perf_counter();q=r['text'];examples='';used=[];p=None
                if b!='none':
                    p=grid[predict(m,[s.features(q)],b)[0]] if b=='joint' else grid[m['fixed']]
                    for i in fuse(s.get(q,p[1]),p)[:5]:
                        e=ex[i];piece=e['text']+'\n'+json.dumps(e['fields'])+'\n'
                        if len(model.enc(examples+piece))<=1000:examples+=piece;used.append(i)
                a=model(instruction+'\nExamples:\n'+examples+'\nFinal request: '+q,192)
                try:obj=json.loads(a)
                except ValueError:obj=None
                res=plan(obj,f);elapsed=time.perf_counter()-start
                ok=valid(obj);given=obj if ok else {}
                acc=[int(ok and given[k]==r['fields'][k]) for k in fields]
                answer=r['expected'];got=res.get('trips',[])
                all_trips={i:[i,c,v-u] for i,u,v,c,t in options(r['fields'],f)
                   if (not r['fields']['earliest'] or u>=to_min(r['fields']['earliest'])) and
                   (not r['fields']['latest'] or v<=to_min(r['fields']['latest'])) and
                   (r['fields']['budget'] is None or c<=r['fields']['budget']) and
                   (r['fields']['stops'] is None or t<=r['fields']['stops'])}
                feasible=bool(got) and all(all_trips.get(x[0])==x for x in got)
                j={'fare':1,'time':2}.get(r['group'])
                excess=got[0][j]-answer['trips'][0][j] if feasible and j else None
                print(json.dumps(dict(id=r['_id'],group=r['group'],method=b,pair=p,examples=used,raw=a,answer=res,
                    success=res==answer,feasible=feasible,excess=excess,fields=acc,seconds=elapsed)),file=h,flush=True)
    report(split)
def to_min(t):return int(t[:2])*60+int(t[3:])
def report(split):
    rows=list(read(R/(split+'.outputs.jsonl')))
    groups=['fare','time','both','none','missing'];out={};arr={}
    for b in ['joint','fixed','none']:
        data=sorted([r for r in rows if r['method']==b],key=lambda r:r['id'])
        v=[r for r in data if r['group'] in groups[:3]]
        if split=='test':assert len(v)==80 and len(data)==120
        arr[b]=np.array([r['success'] for r in v],int)
        out[b]=dict(success=arr[b].mean(),feasible=np.mean([r['feasible'] for r in v]),
                    seconds=np.percentile([r['seconds'] for r in data],[50,95]),
                    fields=np.mean([r['fields'] for r in data],0),exact=np.mean([all(r['fields']) for r in data]))
        for g in groups:
            a=[r for r in data if r['group']==g];e=[r['excess'] for r in a if r['excess']!=None]
            out[b][g]=dict(n=len(a),correct=sum(r['success'] for r in a),excess_n=len(e),mean_excess=np.mean(e) if e else None)
    diff=arr['joint']-arr['fixed'];rng=np.random.default_rng(42)
    draws=sum(rng.choice(diff[ix],(2000,len(ix))).sum(1) for ix in [np.where([r['group']==g for r in v])[0] for g in groups[:3]])
    out['comparison']=dict(wins=int(sum(diff>0)),losses=int(sum(diff<0)),delta_pp=100*diff.mean(),ci_pp=np.percentile(100*draws/len(diff),[2.5,97.5]))
    dump(R/(split+'.report.json'),out)
if __name__=='__main__':{'qa':qa,'travel':travel,'report':report}[sys.argv[1]](sys.argv[2])
