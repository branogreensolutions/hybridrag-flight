"""Reduced-corpus diagnostic for hybridrag-flight d242e20. Run from project root."""
import csv
import io
import json
import random
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

from cpu_pilot import bm25, encode, REV
from prepare import norm, sha
from core import dump, fuse, metrics, grid, pilot
import numpy as np

ROOT = Path("runs/hotpot-cpu")
URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/hotpotqa.zip"


def archive():
    src = Path("data/hotpotqa.zip")
    if src.exists():
        return src
    src = ROOT / "hotpotqa.zip"
    if not src.exists():
        print("Downloading only the HotpotQA archive", flush=True)
        tmp = src.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=120) as response, tmp.open("wb") as dst:
            while chunk := response.read(2**20):
                if tmp.stat().st_size > 8*2**30 or shutil.disk_usage(ROOT).free < 20*2**30:
                    raise RuntimeError("Download cap or disk reserve reached")
                dst.write(chunk)
        with zipfile.ZipFile(tmp) as z:
            z.getinfo("hotpotqa/qrels/dev.tsv")
        tmp.replace(src)
    return src


def sample(z, n=100, size=10000):
    rng = random.Random(42)
    labels = {}
    with z.open("hotpotqa/qrels/dev.tsv") as h:
        reader = csv.reader(io.TextIOWrapper(h, encoding="utf8"), delimiter="\t")
        next(reader)
        for q, d, v in reader:
            if float(v) > 0:
                labels.setdefault(q, {})[d] = float(v)
    queries = {}
    with z.open("hotpotqa/queries.jsonl") as h:
        for line in h:
            r = json.loads(line)
            q = str(r["_id"])
            if q in labels:
                if q in queries:
                    raise ValueError("Duplicate question ID")
                queries[q] = r["text"]
    if queries.keys() != labels.keys():
        raise ValueError("Missing development questions")
    ids = sorted(queries)
    rng.shuffle(ids)
    seen, rows = set(), []
    for q in ids:
        text = norm(queries[q])
        if text and text not in seen:
            rows.append(dict(id=q, q=queries[q], rel=labels[q]))
            seen.add(text)
        if len(rows) == 2*n:
            break
    if len(rows) != 2*n:
        raise ValueError("Too few unique questions")
    required = {d for row in rows for d in row["rel"]}
    capacity = size - len(required)
    if capacity < 0:
        raise ValueError("Positive documents exceed requested corpus size")
    positives, pool = {}, []
    others = 0
    print("Streaming corpus for positives and a uniform reservoir of distractors", flush=True)
    with z.open("hotpotqa/corpus.jsonl") as h:
        for line in h:
            r = json.loads(line)
            d = str(r["_id"])
            if d not in required:
                others += 1
                j = others - 1 if others <= capacity else rng.randrange(others)
                if j >= capacity:
                    continue
            text = ((r.get("title") or "") + " " + r["text"]).strip()
            if d in required:
                if d in positives:
                    raise ValueError("Duplicate positive document ID")
                positives[d] = text
            elif j == len(pool):
                pool.append((d, text))
            else:
                pool[j] = (d, text)
    docs = dict(pool)
    docs.update(positives)
    if required != positives.keys() or len(docs) != size:
        raise ValueError("Missing positives or incorrect corpus size")
    return rows, docs


def evaluate(rows, docs, dense=encode):
    ids = sorted(docs)
    texts = [docs[d] for d in ids]
    questions = [r["q"] for r in rows]
    print("Encoding", len(ids), "documents and", len(rows), "questions", flush=True)
    b = dense(texts, questions)
    if b.shape != (len(rows), len(ids)) or not np.isfinite(b).all():
        raise ValueError("Invalid BGE scores")
    print("Scoring BM25 and fusion settings", flush=True)
    a = bm25(texts, questions)
    for i, row in enumerate(rows):
        for key, scores in (("a", a[i]), ("b", b[i])):
            hits = [(d, float(v)) for d, v in zip(ids, scores) if key == "b" or v > 0]
            row[key] = sorted(hits, key=lambda p: (-p[1], p[0]))[:50]
    n = len(rows)//2
    test, tune = rows[n:], rows[:n]
    report = pilot(test, tune)
    names = ["ndcg5", "ndcg10", "recall5", "recall10", "mrr10", "all_relevant5"]
    scores = {}
    for pair in grid:
        values = [metrics(fuse(r, pair), r["rel"]) for r in test]
        scores[str(pair)] = dict(zip(names, np.mean(values, axis=0)))
    report["fixed_metrics"] = scores[str(report["fixed"])]
    report["by_setting"] = scores
    report["change_columns"] = ["ordered", "membership", "added_shared_ids", "wins", "ties", "losses"]
    return report


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(ROOT).free < 30*2**30:
        raise SystemExit("Less than 30 GiB free")
    start = time.monotonic()
    source = archive()
    digest = sha(source)
    out = ROOT / str(time.time_ns())
    out.mkdir()
    with zipfile.ZipFile(source) as z:
        rows, docs = sample(z)
    dump(out/"sample.json", dict(tune=rows[:100], pilot=rows[100:], documents=sorted(docs)))
    report = evaluate(rows, docs)
    dump(out/"rankings.json", rows)
    report.update(scope="Reduced HotpotQA dev only, positives included, Unicode BM25, exact BGE, cached top 50. No independent latency measurement.",
                  seed=42, documents=len(docs), tune=100, revision=REV, archive_sha256=digest,
                  elapsed_seconds=time.monotonic()-start)
    dump(out/"report.json", report)
    print("Saved", out/"report.json")
    print(json.dumps({k: report[k] for k in ("scope","fixed","fixed_metrics","flat","5","room_vs_tuned","room_vs_weight","elapsed_seconds")}, indent=2, default=lambda x:x.tolist()))
