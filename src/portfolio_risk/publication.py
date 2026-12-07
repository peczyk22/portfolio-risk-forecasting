"""Versioned result bundles with atomic completion pointers and verified projections.

A current.json pointer is the publication authority. Conventional output paths are
compatibility projections, never proof of completion on their own. Consumers verify
both the immutable bundle and projections before using them.
"""
from contextlib import contextmanager
from datetime import datetime,timezone
from pathlib import Path
import hashlib,json,os,shutil,tempfile,uuid
import csv
from PIL import Image


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_identity() -> dict:
    root=Path(__file__).resolve().parents[2]
    files=list((root/'src/portfolio_risk').glob('*.py'))
    files += [root/name for name in ['requirements.txt','requirements-lock.txt','pyproject.toml'] if (root/name).exists()]
    hashes={str(p.relative_to(root)):sha256(p) for p in sorted(files)}
    return dict(sha256=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),files=hashes)


def atomic_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    handle,name=tempfile.mkstemp(prefix='.publish-',dir=path.parent)
    try:
        with os.fdopen(handle,'wb') as stream:
            stream.write(content);stream.flush();os.fsync(stream.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def replace_projection(source: Path,target: Path) -> None:
    """Separate seam for failure-injection testing."""
    atomic_bytes(target,source.read_bytes())


@contextmanager
def staged_run(root: Path,pipeline: str):
    """Generate privately. Failure before publication leaves existing files alone."""
    folder=root/'reports/runs'/pipeline
    folder.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.staging-',dir=folder) as name:
        yield Path(name)


def publish_run(root: Path,stage: Path,pipeline: str,required: list[str],
                manifests: tuple[str,...]=()) -> Path:
    """Commit a coherent immutable bundle; update completion pointer LAST.

    Handled exceptions/KeyboardInterrupt roll back compatibility projections. A hard
    kill may leave projections inconsistent; the old pointer/bundle remains intact
    and verify_run rejects inconsistent projections rather than accepting a mix.
    """
    if not required or len(required)!=len(set(required)):
        raise ValueError('Expected artifact inventory must be unique and nonempty.')
    for relative in required:
        path=Path(relative)
        if path.is_absolute() or '..' in path.parts or not (stage/path).is_file() or (stage/path).stat().st_size==0:
            raise ValueError(f'Missing or unsafe staged artifact: {relative}')
        artifact=stage/path
        if artifact.suffix=='.png':
            with Image.open(artifact) as picture:picture.verify()
        elif artifact.suffix=='.json':
            json.loads(artifact.read_text())
        elif artifact.suffix=='.csv':
            with artifact.open(newline='') as stream:
                reader=csv.reader(stream)
                header=next(reader,None);first=next(reader,None)
                if not header or first is None:
                    raise ValueError(f'Empty CSV artifact: {relative}')
    source=source_identity()
    finished=datetime.now(timezone.utc).isoformat()
    digests={name:sha256(stage/name) for name in required if name not in manifests}
    for name in manifests:
        if name not in required:raise ValueError('Manifest must be in expected artifacts.')
        document=json.loads((stage/name).read_text())
        document.update(completed_at_utc=finished,status='completed',source_identity=source,
                        output_sha256=digests)
        (stage/name).write_text(json.dumps(document,indent=2)+'\n')
    inventory={name:sha256(stage/name) for name in required}
    completion=dict(status='completed',pipeline=pipeline,completed_at_utc=finished,
                    artifacts=inventory,source_identity=source)
    (stage/'completion.json').write_text(json.dumps(completion,indent=2)+'\n')
    folder=root/'reports/runs'/pipeline
    folder.mkdir(parents=True,exist_ok=True)
    lock=folder/'.publish.lock'
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError as exc:
        raise ValueError(f'Publication locked: {lock}; investigate a running/interrupted publisher before retrying.') from exc
    os.close(fd)
    bundle=folder/uuid.uuid4().hex
    backup={};changed=[]
    try:
        os.replace(stage,bundle)
        # Inventory/manifests last among projections; current.json is the sole commit.
        order=[x for x in required if x not in manifests]+list(manifests)
        for name in order:
            target=root/name
            backup[name]=target.read_bytes() if target.exists() else None
            changed.append(name)
            replace_projection(bundle/name,target)
        pointer=dict(bundle=bundle.name,completion_sha256=sha256(bundle/'completion.json'))
        atomic_bytes(folder/'current.json',(json.dumps(pointer,indent=2)+'\n').encode())
    except BaseException:
        for name in reversed(changed):
            if backup[name] is None:
                (root/name).unlink(missing_ok=True)
            else:
                atomic_bytes(root/name,backup[name])
        if bundle.exists():shutil.rmtree(bundle)
        raise
    finally:
        lock.unlink(missing_ok=True)
    return bundle


def verify_run(root: Path,pipeline: str,projections: bool=True) -> tuple[Path,dict]:
    """Reject absent, incomplete, tampered or mixed-generation published artifacts."""
    folder=root/'reports/runs'/pipeline
    try:
        pointer=json.loads((folder/'current.json').read_text())
        name=pointer['bundle']
        if not isinstance(name,str) or Path(name).name!=name or name.startswith('.'):
            raise ValueError('Invalid bundle identifier.')
        bundle=folder/name
        if sha256(bundle/'completion.json')!=pointer['completion_sha256']:
            raise ValueError('Completion checksum mismatch.')
        record=json.loads((bundle/'completion.json').read_text())
        if record['status']!='completed' or record['pipeline']!=pipeline or not record['artifacts']:
            raise ValueError('Incomplete bundle.')
        for relative,digest in record['artifacts'].items():
            path=Path(relative)
            if path.is_absolute() or '..' in path.parts or sha256(bundle/path)!=digest:
                raise ValueError(f'Bundle artifact checksum mismatch: {relative}')
            if projections and sha256(root/path)!=digest:
                raise ValueError(f'Published projection checksum mismatch: {relative}; explicitly regenerate the pipeline.')
    except (OSError,KeyError,TypeError,ValueError) as exc:
        raise ValueError(f'Cannot verify completed {pipeline} run: {exc}') from exc
    return bundle,record
