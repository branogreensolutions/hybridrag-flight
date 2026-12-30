"""CPU-only flight retrieval diagnostic; not the BEIR pilot or an accuracy test."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from collections import Counter
import json
import math
from pathlib import Path
import re
import shutil
import time

import numpy as np
from core import fuse, grid, dump
from prepare import D, R, sha

REV = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
PREFIX = "Represent this sentence for searching relevant passages: "


def bm25(texts, queries):
    def counts(t):
        return Counter(re.findall(r"\w+", t.casefold()))
    docs = [counts(t) for t in texts]
    df = Counter(w for d in docs for w in d)
    avg = sum(d.total() for d in docs) / len(docs)
    def score(d, q):
        k = 1.2 * (.25 + .75 * d.total() / avg)
        return sum(freq * math.log1p((len(docs)-df[w]+.5)/(df[w]+.5))
                   * 2.2*d[w]/(d[w]+k) for w, freq in q.items() if w in d)
    return [[score(d, q) for d in docs] for q in map(counts, queries)]


def encode(texts, queries):
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(2)
    location = snapshot_download("BAAI/bge-small-en-v1.5", revision=REV,
        allow_patterns=["*.json", "*.txt", "model.safetensors"],
        ignore_patterns=["onnx/*", "openvino/*"], max_workers=2)
    if not (Path(location)/"model.safetensors").is_file():
        raise RuntimeError("Missing pinned model weights; check the BGE snapshot")
    model = SentenceTransformer(location, device="cpu", local_files_only=True)
    def vectors(items):
        return model.encode(items, batch_size=8, normalize_embeddings=True,
                            show_progress_bar=False, convert_to_numpy=True)
    return vectors([PREFIX+q for q in queries]) @ vectors(texts).T


def diagnostic(examples, requests, dense=encode):
    texts = [e["text"] for e in examples]
    queries = [q["text"] for q in requests]
    ids = [e["_id"] for e in examples]
    if len(set(ids)) != len(ids) or set(texts) & set(queries):
        raise ValueError("Duplicate example ID or overlapping input text")
    a = bm25(texts, queries)
    b = dense(texts, queries)
    assert b.shape == (len(requests), len(examples)) and np.isfinite(b).all()
    results = []
    for q, sparse, semantic in zip(requests, a, b):
        def top(scores, positive):
            pairs = [(i,float(v)) for i,v in zip(ids,scores) if not positive or v>0]
            return sorted(pairs,key=lambda t:(-t[1],t[0]))[:50]
        hits = dict(a=top(sparse,True), b=top(semantic,False))
        ranks = {(w,l):fuse(hits,(w,l))[:5] for w,l in grid}
        results.append({"id":q["_id"], "top5":{f"{w}:{l}":v for (w,l),v in ranks.items()}})
    changes = {}
    for w in (0,.25,.5,.75,1):
        for l,h in ((10,20),(20,50),(10,50)):
            pairs = [(r["top5"][f"{w}:{l}"],r["top5"][f"{w}:{h}"]) for r in results]
            order = sum(x!=y for x,y in pairs)
            if w in (0,1) and order:
                raise ValueError("Unexpected single-retriever change")
            changes[f"{w}:{l}-{h}"] = dict(ordered=order, membership=sum(set(x)!=set(y) for x,y in pairs))
    return results, changes


if __name__ == "__main__":
    if shutil.disk_usage(".").free < 5*1024**3:
        raise SystemExit("Insufficient disk reserve")
    lock = json.loads((R/"flight.lock").read_text())
    def load(name,n):
        p = D/(name+".json")
        if sha(p)!=lock[str(p)]:
            raise ValueError(f"Unexpected input change: {p}")
        rows = json.loads(p.read_text())
        if len(rows)!=n:
            raise ValueError(f"Wrong number of rows: {p}")
        return rows
    examples = load("examples",300)
    requests = load("pilot",30)
    start = time.monotonic()
    results, changes = diagnostic(examples,requests)
    report = dict(scope="CPU diagnostic only; Unicode-word BM25 and exact BGE dot product",
                  revision=REV, requests=len(requests), examples=len(examples),
                  settings=len(grid), elapsed_including_load_s=time.monotonic()-start,
                  changes=changes)
    dump(R/"cpu-pilot-ranks.json",results)
    dump(R/"cpu-pilot.json",report)
    print(json.dumps(report,indent=2))
