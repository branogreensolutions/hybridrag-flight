# HybridRAG-Validation

Use a trusted Linux agent with the label `hybridrag-python`, one executor, Bash, Git, coreutils, Python 3.11 with venv and access to PyPI and GitHub. On a Debian 12 worker, install missing packages with `sudo apt-get install git python3.11-venv`. Check that the Jenkins Git and Declarative Pipeline plugins are installed. Keep production credentials and the Docker socket off this worker.

## Create the job once

From the repository root, set JENKINS_URL to your HTTPS controller URL and JENKINS_USER to your Jenkins username. Run the commands below, entering your Jenkins API token at each password prompt. The create request fails if the name is already in use. Inspect the existing job before running it in that case.

```bash
(
  set -eu
  base=${JENKINS_URL%/}
  curl --proto '=https' -fsS -u "${JENKINS_USER:?}" -H 'Content-Type: application/xml' \
    --data-binary @ci/job.xml "$base/createItem?name=HybridRAG-Validation"
  curl --proto '=https' -fsS -u "$JENKINS_USER" -X POST "$base/job/HybridRAG-Validation/build"
)
```

Alternatively, create a Pipeline named **HybridRAG-Validation** using **Pipeline script from SCM**, Git, the public HTTPS URL in job.xml, branch `*/research/experiments` and script path `Jenkinsfile`. Save and select **Build Now**.

## Verify and maintain

Check the console for the expected Git SHA, five passing offline tests and a successful checksum. Download both artifacts from the same successful build and run `sha256sum -c hybridrag-flight-*.sha256` in a clean directory. The package contains the listed research sources and requirements. Follow the root runbook for separate model experiments. Add new distributable modules to the allowlist in package.sh.

The first build registers polling every ten minutes. The job follows only the trusted research branch. After PR #1 lands, change the job branch and XML to `*/main` and run once. Disable the job to stop automatic builds. This pipeline does not deploy a service, publish GitHub releases, or run external pull requests.

## Manual CPU experiment delivery

Keep the six untracked scripts in the original checkout and use a fresh clone for setup. A pull into the old tree can collide with those files. The six archived scripts retain the server bytes, including blank lines. Do not commit runs, model files, credentials or the upload archive.

1. Run HybridRAG-Validation on the reviewed research branch. Save its build number and the SHA-256 from the package stage. The package contains the six historical scripts and E1. Only E1 and a model preflight are exposed remotely.
2. On the Linux experiment server, provision a dedicated hybridrag account with home /home/hybridrag, a shell for sshd, no sudo, and no access to production secrets. Use a dedicated SSH key. Install the reviewed runner as root with `sudo install -m 0755 -o root -g root ci/remote.py /usr/local/bin/hybridrag-remote`. Put only the following restricted public key line in its authorized_keys, substituting the public key. Keep the private key in Jenkins. Use 0700 for .ssh and 0600 for authorized_keys.

```
restrict,command="/usr/bin/timeout -k 30s 80m /opt/experiments/hybridrag-flight/.venv/bin/python -I /usr/local/bin/hybridrag-remote" ssh-ed25519 REPLACE_WITH_PUBLIC_KEY
```

3. Verify the account can execute the existing read-only venv. If its interpreter links into a private root directory, provision a separate Python 3.11 environment with the same CPU dependencies and adjust the forced command. Never open up /root. Copy only the pinned BGE model snapshot into the account cache. From the original research directory, as the original cache owner, use the following for a fresh account.

```bash
(
set -eu
src=$(.venv/bin/python -c 'from cpu_pilot import REV; from huggingface_hub import snapshot_download; print(snapshot_download("BAAI/bge-small-en-v1.5",revision=REV,local_files_only=True))')
dest=/home/hybridrag/.cache/huggingface/hub/models--BAAI--bge-small-en-v1.5/snapshots/$(basename "$src")
sudo -u hybridrag -H mkdir -p "$dest"
sudo cp -RL "$src/." "$dest/"
sudo chown -R hybridrag:hybridrag "$dest"
sudo -u hybridrag -H .venv/bin/python -I -c 'import sentence_transformers, sklearn, torch'
)
```

4. Allow only the reviewed bundle by writing its 64-character SHA-256 alone to /etc/hybridrag-allowed (root owned, mode 0644). Replace it when approving another build. This file authorizes code execution. Do not populate it automatically from Jenkins. Removing the digest blocks future launches.
5. Equip the agent with OpenSSH client, DNS for pension-dms-remote-01, network access to port 22 and Jenkins Copy Artifact, SSH Credentials and Credentials Binding plugins. Permit HybridRAG-Experiments to copy artifacts from HybridRAG-Validation in the source job permissions. Add scoped credentials hybridrag-experiment-key (SSH private key usable noninteractively) and hybridrag-known-hosts (secret file with the hostname and independently verified host public key). Keep this job on a trusted single-executor agent. No Docker is needed on the experiment host.
6. Create HybridRAG-Experiments as Pipeline from SCM using the same trusted repository and branch, script path ci/experiment.Jenkinsfile, without triggers. Select Build with Parameters, supply a successful validation build for the current commit and run preflight first. If parameters are absent, the first build registers them and stops on the empty build number. The job compares the exact archive bytes, so use the same Git version and archive settings on both jobs.
7. After preflight passes, select E1 explicitly. Each run has an isolated directory in ~/jobs on the experiment account. E1 downloads the AI2 OpenBookQA archive there, uses cached BGE and records seed 42, 1000 training stems, five fact-grouped folds, eight policies and candidate counts. The output is exploratory, with no generation or latency benchmark. Jenkins archives results/E1-report.json and reports.sha256. Keep the private rankings and source in the corresponding server directory. Monitor disk usage and remove old job directories only after preserving required results. Jenkins retention applies only to Jenkins artifacts.

If SSH fails, check the restricted key, host key, approved digest and cache permissions. The runner rejects concurrent requests. A failed or interrupted run may leave a directory for diagnosis. Do not restart until the remote process exits.
