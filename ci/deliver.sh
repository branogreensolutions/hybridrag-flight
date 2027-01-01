#!/usr/bin/env bash
set -euo pipefail
case "$EXPERIMENT" in preflight|E1) ;; *) exit 2 ;; esac
revision=$(git rev-parse HEAD)
name=hybridrag-flight-$revision
bundle="validated/dist/$name.tar.gz"
digest=$(sha256sum "$bundle" | cut -d' ' -f1)
mkdir results
out="results/$EXPERIMENT-report.json"
ssh -T -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes \
    -o UserKnownHostsFile="$HOSTS" -o GlobalKnownHostsFile=/dev/null \
    -o ConnectTimeout=20 -o ServerAliveInterval=30 -i "$KEY" \
    hybridrag@pension-dms-remote-01 "$EXPERIMENT $revision $digest" \
    < "$bundle" > "$out.part"
python3.11 - "$out.part" "$revision" "$digest" "$EXPERIMENT" "$VALIDATION_BUILD" <<'PY'
import json, sys
path, revision, digest, mode, build = sys.argv[1:]
with open(path) as f:
    report = json.load(f)
meta = report['execution']
if (meta['commit'], meta['bundle_sha256'], meta['mode']) != (revision, digest, mode):
    raise ValueError('Wrong experiment receipt')
if mode == 'E1' and (len(report['question_ids']) != 1000 or len(report['results']) != 8):
    raise ValueError('Incomplete E1 report')
meta['validation_build'] = int(build)
with open(path, 'w') as f:
    json.dump(report, f, indent=2, allow_nan=False)
PY
mv "$out.part" "$out"
(cd results && sha256sum *.json > reports.sha256)
