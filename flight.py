"""Synthetic flight benchmark. No real services or passengers."""
import random,sqlite3,datetime as dt,itertools,json,sys,re
from prepare import R,D,sha
from core import dump
cities=['Kano','Abuja','Lagos','Yola','Port Harcourt']
fields='origin destination date earliest latest budget stops priority'.split()
def clock(m):return f'{m//60:02}:{m%60:02}'
def minutes(s):return int(s[:2])*60+int(s[3:])
def valid(q):
    if not isinstance(q,dict) or set(q)!=set(fields):return False
    for k,v in q.items():
        if v is None:continue
        if k in fields[:2] and v not in cities:return False
        if k=='date':
            try:dt.date.fromisoformat(v)
            except (TypeError,ValueError):return False
        if k in ('earliest','latest') and not re.fullmatch(r'(?:[01]\d|2[0-3]):[0-5]\d',str(v)):return False
        if k in ('budget','stops') and (type(v)!=int or v<0):return False
    return q['stops'] in [None,0,1] and q['priority'] in [None,'fare','time']
def options(q,flights):
    first=[f for f in flights if f[1]==q['date'] and f[2]==q['origin']]
    last=[f for f in flights if f[1]==q['date'] and f[3]==q['destination']]
    for a in first:
        if a[3]==q['destination']:yield (a[0],a[4],a[5],a[6],0)
        elif a[3]!=q['origin']:
            for b in last:
                if a[3]==b[2] and 60<=b[4]-a[5]<=240:
                    yield (a[0]+'+'+b[0],a[4],b[5],a[6]+b[6],1)
def plan(q,f):
    if not valid(q):return {'error':'invalid'}
    missing=[k for k in fields[:3] if q[k] is None]
    if missing:return {'ask':missing}
    v=[];fails=[]
    for i,a,b,c,s in options(q,f):
        bad=[k for k,x in [('earliest',a<minutes(q['earliest'] or '00:00')),('latest',b>minutes(q['latest'] or '23:59')),
                ('budget',q['budget'] is not None and c>q['budget']),('stops',q['stops'] is not None and s>q['stops'])] if x]
        if bad:fails.append(bad)
        else:v.append([i,c,b-a])
    if not v:return {'conflict':min(fails,key=lambda x:(len(x),x)) if fails else ['route']}
    cheap=min(v,key=lambda x:(x[1],x[2],x[0]));fast=min(v,key=lambda x:(x[2],x[1],x[0]))
    return {'trips':[cheap] if q['priority']=='fare' or cheap==fast else [fast] if q['priority']=='time' else [cheap,fast]}
def database(f):
    db=sqlite3.connect(':memory:')
    db.execute('create table f(id text primary key,day,src,dst,a,b,c)')
    db.executemany('insert into f values(?,?,?,?,?,?,?)',f)
    db.execute("""create table routes as select *,0 stops from f union all
        select x.id||'+'||y.id,x.day,x.src,y.dst,x.a,y.b,x.c+y.c,1 from f x join f y
        on x.day=y.day and x.dst=y.src and y.a-x.b between 60 and 240 where x.src<>y.dst""")
    return db
def gold(q,db):
    missing=[k for k in ('origin','destination','date') if not q[k]]
    if missing:return {'ask':missing}
    query='select id,c,b-a from routes where day=? and src=? and dst=?'
    params=[q['date'],q['origin'],q['destination']]
    clauses={'earliest':('a>=?',minutes(q['earliest'] or '00:00')),'latest':('b<=?',minutes(q['latest'] or '23:59')),
         'budget':('c<=?',q['budget']),'stops':('stops<=?',q['stops'])}
    def get(skip,order='c,b-a,id'):
        cond=[v for k,v in clauses.items() if k not in skip and q[k]!=None]
        return db.execute(query+''.join(' and '+u for u,_ in cond)+' order by '+order+' limit 1',params+[v for _,v in cond]).fetchone()
    low=get([])
    if not low:
        for n in range(1,5):
            hits=[list(k) for k in itertools.combinations(clauses,n) if get(k)]
            if hits:return {'conflict':min(hits)}
        return {'conflict':['route']}
    fast=get([],'b-a,c,id')
    result=[low,fast] if not q['priority'] and fast!=low else [fast if q['priority']=='time' else low]
    return {'trips':[list(x) for x in result]}
def describe(q,split,j):
    o,d,date,e,l,b,s,p=q.values()
    day=dt.date.fromisoformat(date).strftime('%d %B %Y') if date else ''
    route=(o or 'an unspecified city')+' to '+(d or 'an unspecified destination')
    base={'examples':['Fly from {} {}.','Find a ticket from {} {}.','I need a flight from {} {}.'],
          'pilot':['Show me {} departures {}.','Can I travel {} {}?'],
          'test':['My trip is {} {}.','Which service covers {} {}?','Work out a route from {} {}.','Schedule: {} {}.','How can I get from {} {}?','I am travelling {} {}.']}[split]
    items=[base[j%len(base)].format(route,day)]
    alt=split=='test'
    if e:items.append(('I cannot leave before ' if alt else 'Depart no earlier than ')+e+'.')
    if l:items.append(('I must be there by ' if alt else 'Arrive by ')+l+'.')
    if b:items.append(('I can spend up to ' if alt else 'Budget: ')+f'₦{b:,}.')
    if s==0:items.append('No connections.' if alt else 'Direct only.')
    if p:items.append(({'fare':'Minimise my spending.','time':'Get me the shortest journey.'} if alt else {'fare':'Cheapest please.','time':'Fastest please.'})[p])
    if j%2:items=items[:1]+items[1:][::-1]
    return ' '.join(items)
def make():
    rng=random.Random(42);f=[];days=[f'2027-01-{i:02}' for i in range(10,24)]
    for day in days:
        for o,d in itertools.permutations(cities,2):
            for h in (6,10,14,18):
                if rng.random()<.3:continue
                a=h*60+rng.choice([0,15,30,45])
                f.append([f'S{len(f):04}',day,o,d,a,a+rng.choice([60,75,105,120]),rng.randrange(45,181,5)*1000])
    db=database(f);seen=set();texts=set()
    dump(D/'flights.json',f)
    for split,counts in [('examples',[75,75,60,45,45]),('pilot',[7,7,6,5,5]),('test',[30,30,20,20,20])]:
        rows=[]
        for typ,num in zip(['fare','time','both','none','missing'],counts):
            for i in range(num):
                for _ in range(10000):
                    o,d=rng.sample(cities,2)
                    q=dict(zip(fields,[o,d,rng.choice(days),rng.choice([None,'06:30','08:00','10:30','13:00']),
                      rng.choice([None,'11:30','14:30','18:00','21:00']),rng.choice([None,80000,120000,160000,200000]),
                      rng.choice([0,None,None]),typ if typ in ['fare','time'] else None]))
                    if typ=='missing':q[fields[i%3]]=None
                    if q['earliest'] and q['latest'] and q['earliest']>=q['latest']:continue
                    if tuple(q.values()) in seen:continue
                    ref=gold(q,db)
                    if (typ=='none')!=('conflict' in ref):continue
                    if typ in ('fare','time','both') and i%2==0:
                        other=gold(dict(q,priority=None),db)
                        if len(other['trips'])<2:continue
                    if typ=='none' and i%2:q['priority']=rng.choice(['fare','time'])
                    if tuple(q.values()) in seen:continue
                    t=describe(q,split,len(rows))
                    if t in texts:continue
                    assert plan(q,f)==ref,(q,ref,plan(q,f))
                    rows.append(dict(_id=split+str(len(rows)),text=t,fields=q,group=typ,expected=ref))
                    seen.add(tuple(q.values()));texts.add(t);break
                else:raise RuntimeError('could not construct requested case')
        rng.shuffle(rows);dump(D/(split+'.json'),rows)
    dump(R/'flight.lock',{str(p):sha(p) for p in [D/(s+'.json') for s in ['flights','examples','pilot','test']]})
if __name__=='__main__':
    if sys.argv[1]=='make':make()
    elif sys.argv[1]=='index':
        from search import Search
        Search('travel',True).build(json.load(open(D/'examples.json')))
