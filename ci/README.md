# HybridRAG-CI

Use a trusted Linux agent with the label `hybridrag-python`, one executor, Bash, Git, coreutils, Python 3.11 with venv and access to PyPI and GitHub. On a Debian 12 worker, install missing packages with `sudo apt-get install git python3.11-venv`. Check that the Jenkins Git and Declarative Pipeline plugins are installed. Keep production credentials and the Docker socket off this worker.

## Create the job once

From the repository root, set JENKINS_URL to your HTTPS controller URL and JENKINS_USER to your Jenkins username. Run the commands below, entering your Jenkins API token at each password prompt. The create request fails if the name is already in use. Inspect the existing job before running it in that case.

```bash
(
  set -eu
  base=${JENKINS_URL%/}
  curl --proto '=https' -fsS -u "${JENKINS_USER:?}" -H 'Content-Type: application/xml' \
    --data-binary @ci/job.xml "$base/createItem?name=HybridRAG-CI"
  curl --proto '=https' -fsS -u "$JENKINS_USER" -X POST "$base/job/HybridRAG-CI/build"
)
```

Alternatively, create a Pipeline named **HybridRAG-CI** using **Pipeline script from SCM**, Git, the public HTTPS URL in job.xml, branch `*/research/experiments` and script path `Jenkinsfile`. Save and select **Build Now**.

## Verify and maintain

Check the console for the expected Git SHA, five passing offline tests and a successful checksum. Download both artifacts from the same successful build and run `sha256sum -c hybridrag-flight-*.sha256` in a clean directory. The package contains the listed research sources and requirements. Follow the root runbook for separate model experiments. Add new distributable modules to the allowlist in package.sh.

The first build registers polling every ten minutes. The job follows only the trusted research branch. After PR #1 lands, change the job branch and XML to `*/main` and run once. Disable the job to stop automatic builds. This pipeline does not deploy a service, publish GitHub releases, or run external pull requests.
