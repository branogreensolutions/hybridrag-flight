"""Single synthetic request, no booking."""
import sys,json,joblib
from generate import Qwen,instruction
from experiment import check,M
from search import Search
from prepare import D
from core import grid,predict,fuse
from flight import clock,plan
def show(q):
    check()
    s=Search('travel');model=Qwen()
    m=joblib.load(M/'nq.60.pkl')
    p=grid[predict(m,[s.features(q)],'joint')[0]]
    ex={r['_id']:r for r in json.load(open(D/'examples.json'))}
    ctx=''
    for i in fuse(s.get(q,p[1]),p)[:5]:
        e=ex[i];piece=e['text']+'\n'+json.dumps(e['fields'])+'\n'
        if len(model.enc(ctx+piece))<=1000:ctx+=piece
    raw=model(instruction+'\nExamples:\n'+ctx+'\nFinal request: '+q,192)
    print('SIMULATION ONLY | BM25 weight and depth:',p,'\nInterpreted:',raw)
    try:obj=json.loads(raw)
    except ValueError:return print('Model returned invalid JSON.')
    f=json.load(open(D/'flights.json'));byid={r[0]:r for r in f}
    result=plan(obj,f)
    if 'trips' not in result:return print(result)
    for ids,c,t in result['trips']:
        print(f'₦{c:,} | {t//60}h {t%60}m')
        for i in ids.split('+'):
            _,day,o,d,a,b,_=byid[i]
            print(i,day,o,clock(a),'→',d,clock(b),'WAT')
if __name__=='__main__':show(' '.join(sys.argv[1:]) or input('Travel request: '))
