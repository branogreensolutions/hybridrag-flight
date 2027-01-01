# Adaptive hybrid retrieval | experiment runbook

Start with [the examiner review](REVIEW.md). This is experiment code, not a live airline service. All flight data are fictional. Do not put datasets, outputs, credentials, passenger records or thesis files on the public branch. Run commands from the repository root in one Bash session. A local test pass is not a model result.

## 1. Isolated Ubuntu 24.04 guest on Proxmox

Do not install these services on the hypervisor. Plan for 16 vCPU, 64 GiB RAM, 500 GB free SSD, NVIDIA GPU passed through to this VM (16 GiB or more; check judge headroom). Install a compatible NVIDIA driver and Docker Engine in the guest first. Stop if the device is missing. Do not share an Elasticsearch data volume with another service.

```bash
git clone --branch research/experiments https://github.com/branogreensolutions/hybridrag-flight.git
cd hybridrag-flight
sudo apt-get update
sudo apt-get install -y python3-venv git curl time jq tmux
mkdir -p runs data
git rev-parse HEAD | tee runs/commit.txt
nvidia-smi | tee runs/gpu.txt
free -h
df -h .
lscpu > runs/cpu.txt
docker version
python3 -m venv .venv-tools
.venv-tools/bin/pip install uv
.venv-tools/bin/uv python install 3.11.9
.venv-tools/bin/uv venv --seed --python 3.11.9 .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pip freeze > runs/environment.txt
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python -c 'import torch,faiss; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(),faiss.__version__)'
python -W ignore::ResourceWarning -m unittest -v test_lab
```

The tests use fabricated rankings in a temporary directory. Printed gains are fixtures only. To resume in a new shell, enter the checkout, activate .venv and repeat the export line. Use tmux for long stages. Avoid concurrent jobs. For each stage retain stdout, stderr, elapsed time, disk and GPU observations. Do not run with Python -O: validation uses assertions.

## 2. Flight data and search service

```bash
python flight.py make
jq 'length' data/{examples,pilot,test}.json
jq '.[0]' data/pilot.json
sudo sysctl -w vm.max_map_count=262144
docker volume create hrf-es-data
docker run -d --name hrf-es --restart unless-stopped -p 127.0.0.1:9200:9200 -v hrf-es-data:/usr/share/elasticsearch/data -e discovery.type=single-node -e xpack.security.enabled=false -e 'ES_JAVA_OPTS=-Xms6g -Xmx6g' docker.elastic.co/elasticsearch/elasticsearch:8.17.0
curl --retry 30 --retry-delay 5 --retry-connrefused -fsS 'http://127.0.0.1:9200/_cluster/health?wait_for_status=yellow'
python models.py --judge
python flight.py index
```

Expected counts 300, 30, 120. The generator checks each reference with an independent SQL join. The test file is reserved. Keep ES local to a dedicated VM, never expose port 9200. Reuse the running container after a pause; do not repeat creation. Model downloads require access to Hugging Face; verify revisions in runs/revisions.json. If a revision fails, verify the full published hash before changing the protocol. No silent fallback to latest.

## 3. Verify BEIR and original answer sources

Check [BEIR releases](https://github.com/beir-cellar/beir), [HotpotQA](https://hotpotqa.github.io/) and [DPR](https://github.com/facebookresearch/DPR) terms first. Use only authorised research data. Check the printed archive digests against release records where provided. A self-computed digest records identity, not authenticity.

```bash
set -o pipefail
python prepare.py download | tee runs/download.log
md5sum data/*.zip | tee runs/archive-md5.txt
python prepare.py split
wc -l runs/*.jsonl
curl -fL --retry 3 https://dl.fbaipublicfiles.com/dpr/data/retriever/nq-test.qa.csv -o data/nq-test.qa.csv
```

Download **Training set** and **Distractor setting dev set** from the HotpotQA homepage into data/hotpot_train_v1.1.json and data/hotpot_dev_distractor_v1.json. If a link moves, use the original release or a verified identical copy. DPR input is tab-delimited question and Python list of aliases; a JSON list of question/answers objects is also supported. Inspect mappings before generation.

```bash
python prepare.py answers hotpotqa data/hotpot_dev_distractor_v1.json
python prepare.py answers nq data/nq-test.qa.csv
jq 'length' runs/*.answers.json
sha256sum data/*json data/*csv runs/*.answers.json > runs/inputs.sha256
```

Expected evaluation sizes: HotpotQA 7,405; MS MARCO passage dev 6,980; NQ 3,452. Do not silently substitute another split. The source-only partitions are 5,000 train, 500 pilot and 500 tune per source. Review runs/exclusions.jsonl for near matches, numbers and negation. The script conservatively removes flagged source duplicates and refills. Match QA by unique normalised text; HotpotQA requires supporting sentences under relevant IDs. Verify ambiguous aliases manually against the released data and document exclusions, sample coverage and any changes before freezing. If a supplied release lacks a required split, stop and resolve it.

## 4. Hardware gate, then full indexing

```bash
for n in hotpotqa msmarco nq; do
  /usr/bin/time -v -o runs/$n-sample.time python search.py sample "$n" || break
  cat runs/$n-sample/index.json
  du -sh runs/$n-sample
done
docker stats --no-stream hrf-es
nvidia-smi
df -h .
```

Each sample uses 50,000 reservoir-sampled documents and 100 searches. Project seconds and storage as sample × actual corpus lines / 50000 × 1.25. Include model files, input archives, index, ES storage, temporary copies, SQLite and query caches. Measure combined guest peak including the ES container. Do not proceed above 80% memory or disk allocation, or beyond ten projected indexing days without revised resources/scope. Test generation on pilot text before committing to the schedule.

```bash
for n in hotpotqa msmarco nq; do
  /usr/bin/time -v -o runs/$n-index.time python search.py build "$n" || break
  python qarf.py "$n" || break
done
for n in hotpotqa msmarco; do
  python search.py cache "$n" pilot tune || break
  python search.py time "$n" pilot || break
done
python experiment.py pilot
jq '{n,room_vs_tuned,room_vs_pilot_best,room_vs_weight,maxp_vs_dense}' runs/{hotpotqa,msmarco}/pilot.json
```

Stop at this decision point. See REVIEW.md. Pilot arrays give ordered change, membership change, additional shared IDs, gains, ties, losses (sum and mean). For MaxP compare mean top-five nDCG from best windows within the retrieved pool against original dense ranks. Timing is in ms: [selection, selection plus retrieval and fusion]. Flat FAISS scans are expensive. Prefixes are checked on pilot and the first 100 per other split. Any failure requires investigation. Never mix partial indexes with another run.

## 5. Fit and freeze BEFORE test scoring

```bash
for n in hotpotqa msmarco; do python search.py cache "$n" train || break; done
python precision.py power data/hotpot_train_v1.1.json
cat runs/power.json
python experiment.py train
python generate.py travel pilot
cat runs/pilot.report.json
sha256sum -c runs/inputs.sha256
for n in hotpotqa msmarco nq; do python search.py cache "$n" eval || break; done
python experiment.py lock
python experiment.py score
cat runs/holm.json
```

Power uses five-fold source development predictions and 50 separate HotpotQA matches. The travel pilot is for formatting and time only. All three models and sensitivity refits freeze together. Never change code, model, features, templates, or sample after inspecting test output. Keep target files inaccessible for tuning. The locks detect changes; they do not enforce access control. Use a fresh checkout and dedicated empty ES volume for a new experiment. The long build is not resumable mid-index. A failed cache may be regenerated from its immutable completed index. For failed generation archive partial output before retrying under the same protocol.

## 6. Timing, QA and flight test

```bash
for n in hotpotqa msmarco nq; do
  python search.py time "$n" eval || break
  jq '.averages' runs/$n/analysis.json
done
for n in hotpotqa nq; do
  python generate.py qa "$n" || break
  python precision.py answers "$n" || break
done
python generate.py travel test
cat runs/test.report.json
```

For the optional support diagnostic use a separate environment. If it cannot score an answer, preserve the missing reason. Never replace it with a zero. No hosted API is intended.

```bash
.venv-tools/bin/uv venv --seed --python 3.11.9 .venv-judge
.venv-judge/bin/pip install -r requirements.txt ragas==0.2.15 langchain==0.3.19 langchain-community==0.3.18 datasets==3.2.0
.venv-judge/bin/pip check
.venv-judge/bin/pip freeze > runs/judge-environment.txt
for n in hotpotqa nq; do
  .venv-judge/bin/python judge.py "$n" || break
  jq -s 'group_by(.method)[] | {method:.[0].method,total:length,scored:map(.score|numbers)|length,mean:(map(.score|numbers)|if length>0 then add/length else null end)}' runs/$n/judge.jsonl
done
```

## 7. Read and archive the results

- runs/models/*.json: tuning choices, curves and features. Negative cost, depth and penalty in the optimisation tuple are tie-breaks.
- runs/<dataset>/analysis.json: averages in order nDCG@5, nDCG@10, recall@5, recall@10, reciprocal rank@10, all positive IDs@5, requested count, returned count and unique candidates. “target” and ceilings are retrospective only. QARF uses log(N/df), vocabulary mean and population SD, maximum observed IDF for unknowns and sigmoid at alpha=1, with Unicode word tokens instead of the ES analyser. Other methods use ES features. Linear fusion assigns zero to missing or constant scores.
- runs/holm.json: nine tests. Report effects and uncertainty per target, not a pooled win rate. Latency files contain median and p95 and paired intervals for the total search path. QA seconds are post-retrieval generation path only. Do not add marginal percentiles to claim end-to-end QA latency.
- runs/<dataset>/paired-qa.json: paired answer effects, clipping and support survival. Inspect raw rankings and clipped evidence for largest losses. Report verified coverage and diagnostic failures.
- runs/test.report.json: preference success and feasibility on 80, separate group counts, field accuracy in flight.fields order, excess naira/minutes among feasible outputs, and joint minus fixed percentage points. For case analysis join test.outputs.jsonl to data/test.json by id/_id. Trip triples are [flight IDs joined by +, naira, elapsed minutes]. Look up each ID in flights.json [id,date,from,to,departure minute,arrival minute,fare]. Do not publish these as bookable services.
- Archive the commit, approved protocol, environment, split IDs, hashes, runtime logs, raw per-query rows and aggregate reports privately. Report negative results. Never upload the raw runs folder to public GitHub.

## 8. Demonstrate a new request after the evaluation

```bash
python demo.py 'Fly from Kano to Lagos on 15 January 2027. Leave no earlier than 07:00 and land by 15:00. My budget is 170000 naira. Show the cheapest option.'
```

The synthetic inventory spans 10–23 January 2027. A no-match result is possible. Verify the extracted fields before interpreting a recommendation. The example prices in the proposal are hand-worked, not promised outputs from the random inventory.
