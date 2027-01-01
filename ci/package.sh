#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
revision=$(git rev-parse --verify HEAD)
name="hybridrag-flight-$revision"
mkdir -p dist
# Limit the bundle to reviewed research sources, even if data are tracked.
files=(README.md REVIEW.md requirements.txt core.py cpu_pilot.py demo.py
       experiment.py flight.py generate.py judge.py models.py precision.py
       prepare.py qarf.py search.py test_lab.py test_e1.py
       c6_learning.py c7_features.py hotpot_cpu.py hotpot_nested.py
       p3_controller.py p3_targets.py e1_science.py)
git archive --prefix="$name/" --format=tar.gz -o "dist/$name.tar.gz" "$revision" -- "${files[@]}"
cd dist
sha256sum "$name.tar.gz" > "$name.sha256"
cat "$name.sha256"
sha256sum -c "$name.sha256"
