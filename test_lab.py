import tempfile,os,unittest,json,itertools
from pathlib import Path
from core import *
from flight import plan,gold,database,fields,make,valid
from generate import score
import experiment as ex
class Tests(unittest.TestCase):
    def test_ranks(self):
        r={'a':[(str(i),10-i) for i in range(50)],'b':[('b'+str(i),1) for i in range(12)]+[('9',0)]}
        self.assertNotIn('9',fuse(r,(.5,10))[:5])
        self.assertEqual(fuse(r,(.5,20))[0],'9')
        self.assertEqual(fuse(r,(1,50)),fuse(r,(1,10)))
        self.assertAlmostEqual(metrics(['x','z'],{'z':1})[0],1/math.log2(3))
        self.assertEqual(score('The Abuja.',['Abuja']),[1,1,0])
        self.assertEqual(score('Insufficient evidence.',['insufficient evidence']),[0,0,1])
    def test_budget(self):
        y=np.zeros((4,15));y[:,2]=[.5,.6,.7,.8];y[:,1]=.1
        ans=oracle(y,allowed())
        brute=max(selected(y,i).mean() for i in itertools.product(range(3),repeat=4) if cost[list(i)].sum()<=160)
        self.assertAlmostEqual(ans['matched'][0],brute)
        self.assertLessEqual(ans['matched'][1],40)
        self.assertGreater(ans['raw'][0],brute)
    def test_times(self):
        q=dict(zip(fields,['Kano','Lagos','2027-01-15','07:00','12:00',150000,None,'fare']))
        f=[['A',q['date'],'Kano','Abuja',420,480,50000],['B',q['date'],'Abuja','Lagos',555,630,60000],
           ['C',q['date'],'Kano','Lagos',540,615,140000],['D',q['date'],'Kano','Lagos',675,750,90000]]
        self.assertEqual(plan(q,f),{'trips':[['A+B',110000,210]]})
        self.assertEqual(plan(dict(q,priority='time'),f),{'trips':[['C',140000,75]]})
        f=f[:2]  # isolate connection limits from the later cheap direct service
        for gap in [59,60,240,241]:
            f[1][4]=480+gap;f[1][5]=540+gap
            x=dict(q,budget=110000,latest='13:00')
            self.assertEqual(plan(x,f),gold(x,database(f)))
            self.assertEqual('trips' in plan(x,f),gap in [60,240])
        self.assertFalse(valid({}))
        a=['B',q['date'],'Kano','Lagos',420,720,150000]
        b=['A',*a[1:]]
        self.assertEqual(plan(q,[a,b]),{'trips':[['A',150000,300]]})
        self.assertEqual(plan(q,[]),{'conflict':['route']})
        self.assertEqual(plan(dict(q,date=None),[b]),{'ask':['date']})
    def test_stats(self):
        self.assertEqual(paired(np.zeros(10))['p'],1)
        self.assertEqual([r['adjusted'] for r in holm([dict(p=x,delta=.03) for x in [.01,.012,.07]])],[.03,.03,.07])
    def test_pipeline(self):
        from prepare import R,D,sets
        cwd=os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp);D.mkdir();R.mkdir();ex.M.mkdir()
                make();dump(R/'splits.json',{})
                self.assertEqual(len(json.load(open(D/'test.json'))),120)
                rng=np.random.default_rng(42)
                for n in sets:
                    folder=R/n;folder.mkdir()
                    for split,num in [('pilot',12),('train',100),('tune',40),('eval',25)]:
                        with open(folder/(split+'.jsonl'),'w') as h:
                            for i in range(num):
                                ids=[str(j) for j in range(55)]
                                a=[[k,55-j] for j,k in enumerate(rng.permutation(ids)[:50])]
                                b=[[k,55-j] for j,k in enumerate(rng.permutation(ids)[:50])]
                                print(json.dumps(dict(q='toy',id=str(i),x=[i%2]+[0]*10,a=a,b=b,
                                    rel={(a if i%2 else b)[0][0]:1},maxp=[0,0])),file=h)
                    dump(folder/'qarf.json',{str(i):.5 for i in range(25)})
                ex.runpilot();ex.train();ex.lock();ex.analyse()
                self.assertEqual(len(json.loads((R/'holm.json').read_text())),9)
                with open(ex.M/'nq.json','a') as h:h.write(' ')
                with self.assertRaises(RuntimeError):ex.check()
            finally:os.chdir(cwd)
if __name__=='__main__':unittest.main()
