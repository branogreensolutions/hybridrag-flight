"""Run in a separate environment. No hosted inference."""
import asyncio,json,sys,os,math
os.environ['RAGAS_DO_NOT_TRACK']='true'
from ragas import SingleTurnSample
from ragas.metrics import Faithfulness
from ragas.llms import LangchainLLMWrapper
from langchain_core.language_models.llms import LLM
from generate import Qwen,R,read
os.environ['QWEN']='data/judge'
model=Qwen()
calls=[]
class Local(LLM):
    @property
    def _llm_type(self):return 'local-qwen'
    def _call(self,prompt,stop=None,run_manager=None,**kwargs):
        ans=model(prompt,1024)
        calls.append(dict(prompt=prompt,answer=ans))
        return ans
async def run(n):
    metric=Faithfulness(llm=LangchainLLMWrapper(Local()))
    with open(R/n/'judge.jsonl','x') as h:
        for r in read(R/n/'answers.jsonl'):
            if not r['diagnostic']:continue
            calls.clear();value=None;error=None
            if not r['score'][2]:
                item=SingleTurnSample(user_input=r['q'],response=r['answer'],retrieved_contexts=list(r['contexts'].values()))
                try:
                    v=float(await metric.single_turn_ascore(item))
                    if math.isfinite(v):value=v
                    else:error='unscorable'
                except Exception as e:error=str(e)
            else:error='abstained'
            print(json.dumps(dict(id=r['id'],method=r['method'],score=value,error=error,calls=calls)),file=h,flush=True)
asyncio.run(run(sys.argv[1]))
