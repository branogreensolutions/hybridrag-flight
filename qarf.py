"""QARF alpha=1, eqs 2-5, explicit Unicode word tokenizer adaptation."""
import re,sys,math,statistics
from collections import Counter
from prepare import D,R,read,dump
def tokens(s):return re.findall(r'\w+',s.casefold())
def weights(name):
    df=Counter();n=0
    for r in read(D/name/'corpus.jsonl'):
        df.update(set(tokens(r.get('title','')+' '+r['text'])));n+=1
    freq=Counter(df.values())
    mu=sum(math.log(n/d)*c for d,c in freq.items())/len(df)
    sd=math.sqrt(sum(c*(math.log(n/d)-mu)**2 for d,c in freq.items())/len(df))
    def w(q):
        t=tokens(q)
        if not t or sd==0:return .5
        z=(statistics.mean(math.log(n/(df[a] or min(freq))) for a in t)-mu)/sd
        return 1/(1+math.exp(-z))
    dump(R/name/'qarf.json',{r['id']:w(r['q']) for r in read(R/f'{name}.eval.jsonl')})
if __name__=='__main__':weights(sys.argv[1])
