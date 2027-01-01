"""Install outside the checkout as a forced SSH command for a dedicated account."""
import datetime
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tarfile
import tempfile

HOME = Path.home()
ROOT = HOME / 'jobs'
LIMIT = 2_000_000


def unpack(bundle, work, revision):
    prefix = 'hybridrag-flight-' + revision
    remaining = LIMIT
    with tarfile.open(bundle, 'r:gz') as archive:
        for entry in archive:
            if entry.isdir() and entry.name == prefix:
                continue
            name = entry.name.removeprefix(prefix + '/')
            remaining -= entry.size
            if (name == entry.name or not entry.isfile() or remaining < 0
                    or not re.fullmatch(r'[A-Za-z0-9_]+\.(py|md|txt)', name)):
                raise ValueError('Unexpected source archive entry')
            with (work / name).open('xb') as dest:
                dest.write(archive.extractfile(entry).read())


def main():
    mode, revision, digest = os.environ['SSH_ORIGINAL_COMMAND'].split()
    if mode not in ('E1', 'preflight') or not re.fullmatch('[0-9a-f]{40}', revision) or not re.fullmatch('[0-9a-f]{64}', digest):
        raise ValueError('Bad request')
    os.umask(0o077)
    ROOT.mkdir(exist_ok=True)
    lock = (ROOT / '.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    payload = sys.stdin.buffer.read(LIMIT + 1)
    if len(payload) > LIMIT or hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError('Bundle integrity failure')
    if digest not in Path('/etc/hybridrag-allowed').read_text().split():
        raise ValueError('Bundle has not been approved on the experiment host')
    work = Path(tempfile.mkdtemp(dir=ROOT, prefix=mode + '-'))
    print('Working directory', work, file=sys.stderr)
    bundle = work / 'source.tar.gz'
    bundle.write_bytes(payload)
    unpack(bundle, work, revision)
    os.chdir(work)
    os.environ.update(HF_HUB_OFFLINE='1', PYTHONNOUSERSITE='1', OMP_NUM_THREADS='2',
                      OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false')
    meta = dict(commit=revision, bundle_sha256=digest, mode=mode, directory=work.name,
                started=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                python=platform.python_version(),
                packages={p.metadata['Name']: p.version for p in importlib.metadata.distributions()})
    def run(*args):
        subprocess.run([sys.executable, '-u', *args], stdout=sys.stderr, check=True, timeout=4500)

    if mode == 'preflight':
        run('-m', 'unittest', 'test_lab', 'test_e1')
        run('-c', "import e1_science as e; x=e.load_encoder()(['test']); "
            "print(e.REV, x.shape); raise SystemExit(0 if x.shape == (1,384) else 1)")
        report = dict(embedding_shape=[1, 384])
    else:
        run('e1_science.py')
        path, = Path('runs/e1-science').glob('*/report.json')
        report = json.loads(path.read_text())
        meta['rankings_sha256'] = hashlib.sha256(path.with_name('rankings.json').read_bytes()).hexdigest()
    meta['finished'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    report['execution'] = meta
    result = json.dumps(report, allow_nan=False)
    (work / 'receipt.json').write_text(result)
    print(result)


if __name__ == '__main__':
    main()
