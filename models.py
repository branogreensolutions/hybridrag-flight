from huggingface_hub import HfApi,snapshot_download
from prepare import D,R,dump
import sys
pins={}
for path,name,rev in [('bge','BAAI/bge-small-en-v1.5','5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'),
                      ('qwen','Qwen/Qwen2.5-3B-Instruct','aa8e72537993ba99e69dfaafa59ed015b17504d1'),
                      ('judge','Qwen/Qwen2.5-7B-Instruct','a09a354')]:
    if path=='judge' and '--judge' not in sys.argv:continue
    info=HfApi().model_info(name,revision=rev)
    assert info.sha.startswith(rev)
    pins[name]=info.sha
    snapshot_download(name,revision=info.sha,local_dir=D/path,ignore_patterns=['onnx/*','*.bin','*.h5','*.msgpack','*.onnx'])
dump(R/'revisions.json',pins)
