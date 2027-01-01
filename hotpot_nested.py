
"""Nested HotpotQA diagnostic. Run beside hotpot_cpu.py with --size 50000 or 100000."""
import argparse, fcntl, hashlib, json, random, shutil, time, zipfile
from pathlib import Path
from cpu_pilot import REV, PREFIX
from hotpot_cpu import evaluate
from prepare import sha, norm
from core import dump, matrix, allowed
import numpy as np

BASE = Path("runs/hotpot-cpu/1798610937368156469")
ZIP = BASE.parent / "hotpotqa.zip"
EXPECTED = "c62459dbc91d31329584507b1fa564b3b1abcee58800967113054ee0f5a15c62"
SEED = 43001  # independent of original reservoir
BLOCK = 1000

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def write(p, data):
    tmp = p.with_suffix(".tmp")
    dump(tmp, data)
    tmp.replace(p)

def corpus(path, original, capacity=90000):
    initial = set(original)
    fixed, extra = {}, []
    rng = random.Random(SEED)
    count = 0
    with zipfile.ZipFile(path) as archive, archive.open("hotpotqa/corpus.jsonl") as src:
        for line in src:
            r = json.loads(line)
            d = str(r["_id"])
            if d not in initial:
                count += 1
                j = count-1 if count <= capacity else rng.randrange(count)
                if j >= capacity:
                    continue
            text = ((r.get("title") or "") + " " + r["text"]).strip()
            if d in initial:
                check(d not in fixed, "Repeated original document")
                fixed[d] = text
            elif j == len(extra):
                extra.append((d, text))
            else:
                extra[j] = (d, text)
    check(fixed.keys() == initial and len(extra) == capacity, "Incomplete corpus")
    rng.shuffle(extra)
    return sorted(fixed.items()) + extra

def load_encoder():
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer
    import torch
    torch.set_num_threads(2)
    folder = snapshot_download("BAAI/bge-small-en-v1.5", revision=REV, local_files_only=True)
    model = SentenceTransformer(folder, device="cpu", local_files_only=True)
    return lambda texts: model.encode(texts, batch_size=8, normalize_embeddings=True,
                                      show_progress_bar=False, convert_to_numpy=True)

def scorer(root, entries, factory=load_encoder):
    encoder = None
    def block(label, items):
        nonlocal encoder
        digest = hashlib.sha256(json.dumps([REV, items], ensure_ascii=False).encode()).hexdigest()
        p = root / (label+"-"+digest+".npy")
        if not p.exists():
            if encoder is None:
                encoder = factory()
            a = encoder(items)
            tmp = p.with_suffix(".tmp")
            with tmp.open("wb") as h:
                np.save(h, a, allow_pickle=False)
            tmp.replace(p)
        a = np.load(p, allow_pickle=False)
        check(a.shape == (len(items),384) and np.isfinite(a).all() and
              np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-4), "Invalid vectors "+str(p))
        return a
    def score(texts, queries):
        order = sorted(range(len(entries)),key=lambda i:entries[i][0])
        check(texts == [entries[i][1] for i in order], "Document order mismatch")
        q = block("questions",[PREFIX+x for x in queries])
        scores = np.empty((len(q),len(entries)),dtype=np.float32)
        for i in range(0,len(entries),BLOCK):
            items = [t for _,t in entries[i:i+BLOCK]]
            vectors = block(str(i),items)
            scores[:,i:i+BLOCK] = q @ vectors.T
            print("Cached or encoded",i+len(items),"of",len(entries),flush=True)
        return scores[:,order]
    return score

def analyse(rows, entries, root, factory=load_encoder):
    docs = dict(entries)
    check(len(docs)==len(entries),"Duplicate document IDs")
    report = evaluate(rows, docs, dense=scorer(root,entries,factory))
    y = matrix(rows[len(rows)//2:])
    for j,k in enumerate((5,10)):
        best = np.stack([y[:,allowed(l=d),j].max(1) for d in (10,20,50)],axis=1)
        gains = best.max(1)-best[:,0]
        minimum = (best >= best.max(1,keepdims=True)-1e-9).argmax(1)
        report["depth_at_"+str(k)] = dict(weight_oracle_by_depth=best.mean(0).tolist(),
            minimum_depth_counts=np.bincount(minimum,minlength=3).tolist(),
            raw_gain_over_10=float(gains.mean()), benefiting=int((gains>1e-9).sum()))
    return report

def run(size,root):
    start = time.monotonic()
    check(shutil.disk_usage(root).free > 20*2**30,"Low disk reserve")
    old = json.loads((BASE/"report.json").read_text())
    check(sha(ZIP)==EXPECTED==old["archive_sha256"] and old["revision"]==REV,"Archive or model mismatch")
    sample = json.loads((BASE/"sample.json").read_text())
    original = set(sample["documents"])
    rows = sample["tune"]+sample["pilot"]
    check(len(sample["tune"])==len(sample["pilot"])==100 and
          len(original)==len(sample["documents"])==10000 and
          len({r["id"] for r in rows})==len({norm(r["q"]) for r in rows})==200 and
          all(r["rel"] and original.issuperset(r["rel"]) for r in rows),"Invalid P1 sample")
    cache = root/"pool.json"
    if not cache.exists():
        print("Sampling nested document pool from local archive",flush=True)
        write(cache,corpus(ZIP,original))
    pool = json.loads(cache.read_text())
    check(len(pool)==len({d for d,_ in pool})==100000 and
          {d for d,_ in pool[:10000]}==original,"Invalid nested pool")
    entries = pool[:size]
    out = root/str(size)/str(time.time_ns())
    out.mkdir(parents=True)
    write(out/"sample.json",dict(sample,documents=[d for d,_ in entries]))
    report = analyse(rows,entries,root)
    report.update(scope="Nested HotpotQA dev diagnostic, Unicode BM25, exact BGE, cached top 50, no latency claims",
                  documents=size, revision=REV, archive_sha256=EXPECTED, pool_sha256=sha(cache),
                  seed=SEED, source_sample_sha256=sha(BASE/"sample.json"), elapsed_seconds=time.monotonic()-start)
    write(out/"rankings.json",rows)
    write(out/"report.json",report)
    print("Saved",out/"report.json")
    print(json.dumps({k:report[k] for k in ("documents","fixed","fixed_metrics","flat","5",
        "room_vs_tuned","room_vs_weight","depth_at_5","depth_at_10","elapsed_seconds")},
        default=lambda x:x.tolist(),indent=2))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size",type=int,choices=[10000,50000,100000],default=50000)
    args=parser.parse_args()
    root=Path("runs/hotpot-nested")/(str(SEED)+"-"+sha(BASE/"sample.json")[:16])
    root.mkdir(parents=True,exist_ok=True)
    with (root/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.size,root)
