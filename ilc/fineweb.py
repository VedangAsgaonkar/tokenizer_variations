import dataclasses
import hashlib
import json
import os
import time
import zlib
from pathlib import Path

import requests

from ilc.retokenize import git_commit
from ilc.submit import CPU_RAMBO, ROOT, submit_target

URL = "https://huggingface.co/datasets/willdepueoai/parameter-golf/resolve/main/datasets/docs_selected.jsonl"
NUM_DOCS = 5_000_000
OUT_DIR = f"{ROOT}/fineweb"
FILENAME = "fineweb_5m_docs.txt.gz"


def stream_lines(url, timeout=(30, 120), max_retries=20):
    offset = 0
    buf = b""
    retries = 0
    while True:
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as r:
                if offset and r.status_code != 206:
                    raise RuntimeError(f"range resume failed with status {r.status_code} at offset {offset}")
                r.raise_for_status()
                retries = 0
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if not chunk:
                        continue
                    offset += len(chunk)
                    lines = (buf + chunk).split(b"\n")
                    buf = lines.pop()
                    for line in lines:
                        yield line
                if buf:
                    yield buf
                return
        except (requests.RequestException, OSError) as e:
            retries += 1
            if retries > max_retries:
                raise
            print(dict(retry=retries, offset=offset, error=repr(e)), flush=True)
            time.sleep(min(30, 2 * retries))


def download(out_dir: str = OUT_DIR, num_docs: int = NUM_DOCS, url: str = URL, compress_level: int = 1,
             run_id: str = "") -> None:
    t0 = time.time()
    out = Path(out_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    target = out / FILENAME
    tmp = out / (FILENAME + ".tmp")
    print(dict(run_id=run_id, node=os.uname().nodename, out=str(target), num_docs=num_docs), flush=True)
    comp = zlib.compressobj(level=compress_level, method=zlib.DEFLATED, wbits=31)
    h = hashlib.sha256()
    seen = kept = raw_bytes = 0
    with open(tmp, "wb") as f:
        for line in stream_lines(url):
            if seen >= num_docs:
                break
            seen += 1
            text = json.loads(line)["text"].replace("\x00", " ").strip()
            if text:
                payload = text.encode("utf-8") + b"\x00"
                h.update(payload)
                raw_bytes += len(payload)
                kept += 1
                data = comp.compress(payload)
                if data:
                    f.write(data)
            if seen % 250_000 == 0 or seen == num_docs:
                print(dict(docs=seen, kept=kept, raw_gb=round(raw_bytes / 1e9, 3),
                           gz_gb=round(f.tell() / 1e9, 3), elapsed=round(time.time() - t0, 1)), flush=True)
        tail = comp.flush()
        if tail:
            f.write(tail)
    if seen != num_docs:
        raise RuntimeError(f"expected {num_docs} docs, got {seen}")
    os.replace(tmp, target)
    meta = dict(
        source_url=url,
        docs_requested=num_docs,
        docs_nonempty=kept,
        delimiter="\\x00",
        raw_bytes=raw_bytes,
        raw_sha256=h.hexdigest(),
        compressed_bytes=target.stat().st_size,
        compress_level=compress_level,
        git_commit=git_commit(),
        created_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        run_id=run_id,
        node=os.uname().nodename,
    )
    (out / "metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(dict(done=str(target), **{k: meta[k] for k in ("docs_nonempty", "raw_bytes", "compressed_bytes")},
               elapsed=round(time.time() - t0, 1)), flush=True)


CPU_EXCLUDE = "trinity,hyperion1,hyperion3,hyperturing1,hyperturing2,turing1,turing2,turing3,madmax1,madmax3,madmax4,madmax6,madmax7"


def submit(dry_run=True):
    cpu = dataclasses.replace(CPU_RAMBO, nodelist=None, exclude=CPU_EXCLUDE, time="06:00:00", mem="16G", cpus_per_task=4)
    return submit_target("byteit", "fineweb-5m", "ilc.fineweb:download", dict(out_dir=OUT_DIR, num_docs=NUM_DOCS),
                         cpu, dry_run=dry_run)


if __name__ == "__main__":
    import sys
    dry = sys.argv[1:2] != ["submit"]
    job = submit(dry_run=dry)
    if job is not None:
        print("fineweb-5m", job.id, job.run_id, job.log, flush=True)
