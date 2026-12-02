import contextlib
import gc
import importlib
import json
import os
import signal
import socket
import time
import traceback
from pathlib import Path

import torch


STATES = ('pending', 'running', 'done', 'failed')
PARKED = ('marlowe',)


def queue_dirs(queue):
    queue = Path(queue).expanduser()
    for state in STATES:
        (queue / state).mkdir(parents=True, exist_ok=True)
    return queue


def ticket_name(priority, name):
    return f'{priority:04d}-{name}.json'


def where(queue, name):
    queue = Path(queue).expanduser()
    for state in STATES + PARKED:
        hits = sorted((queue / state).glob(f'[0-9][0-9][0-9][0-9]-{name}.json'))
        if hits:
            return state, hits[0]
    return None, None


def enqueue(queue, priority, name, target, args):
    queue = queue_dirs(queue)
    state, _ = where(queue, name)
    if state is not None:
        return False
    path = queue / 'pending' / ticket_name(priority, name)
    tmp = queue / f'.{path.name}.{os.getpid()}.tmp'
    tmp.write_text(json.dumps(dict(name=name, target=target, args=args), indent=1, sort_keys=True) + '\n')
    os.replace(tmp, path)
    return True


def claim(queue, worker):
    for path in sorted((queue / 'pending').glob('*.json')):
        target = queue / 'running' / path.name
        try:
            os.rename(path, target)
        except FileNotFoundError:
            continue
        with open(queue / 'claims.jsonl', 'a') as f:
            f.write(json.dumps(dict(ticket=path.name, worker=worker, time=time.time())) + '\n')
        return target
    return None


def move(path, state, note=None):
    target = path.parent.parent / state / path.name
    if note is not None:
        args = json.loads(path.read_text())
        args['_note'] = note
        path.write_text(json.dumps(args, indent=1, sort_keys=True) + '\n')
    os.replace(path, target)
    return target


@contextlib.contextmanager
def locked(path, stale_secs=600):
    path = Path(path).expanduser()
    with contextlib.suppress(FileNotFoundError):
        if time.time() - path.stat().st_mtime > stale_secs:
            path.unlink()
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        yield False
        return
    try:
        os.write(fd, f'{socket.gethostname()} {os.getpid()}'.encode())
        os.close(fd)
        yield True
    finally:
        path.unlink(missing_ok=True)


def call_planner(queue, planner):
    if not planner:
        return
    try:
        with locked(queue / 'plan.lock') as ok:
            if ok:
                added = resolve(planner)()
                if added:
                    print(dict(planner_added=added), flush=True)
    except Exception as e:
        print(dict(planner_error=repr(e), traceback=traceback.format_exc()), flush=True)


def resolve(target):
    module, _, attr = target.partition(':')
    return getattr(importlib.import_module(module), attr)


def diverged(error):
    return isinstance(error, FloatingPointError) or 'non-finite' in str(error) or 'Nonfinite' in str(error)


def pin_gpu():
    local = os.environ.get('LOCAL_RANK')
    if local is None or int(os.environ.get('WORLD_SIZE', '1')) <= 1:
        return os.environ.get('CUDA_VISIBLE_DEVICES')
    visible = [v for v in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if v]
    chosen = visible[int(local) % len(visible)] if visible else str(local)
    os.environ['CUDA_VISIBLE_DEVICES'] = chosen
    return chosen


def work(
    queue: str,
    idle_secs: int = 1800,
    poll_secs: int = 60,
    max_consecutive_failures: int = 3,
    planner: str = '',
    run_id: str = '',
) -> None:
    gpu = pin_gpu()
    queue = queue_dirs(queue)
    stop = []
    signal.signal(signal.SIGTERM, lambda signum, frame: stop.append(signum))
    worker = dict(
        run_id=run_id,
        rank=os.environ.get('RANK'),
        gpu=gpu,
        job_id=os.environ.get('SLURM_JOB_ID'),
        step_id=os.environ.get('SLURM_STEP_ID'),
        node=socket.gethostname(),
    )
    print(dict(worker_start=worker, queue=str(queue)), flush=True)
    idle_since = time.time()
    failures = 0
    while not stop:
        ticket = claim(queue, worker)
        if ticket is None:
            call_planner(queue, planner)
            ticket = claim(queue, worker)
        if ticket is None:
            if time.time() - idle_since >= idle_secs:
                print(dict(worker_idle_exit=idle_secs), flush=True)
                return
            for _ in range(poll_secs):
                if stop:
                    break
                time.sleep(1)
            continue
        spec = json.loads(ticket.read_text())
        print(dict(ticket=ticket.name, **worker), flush=True)
        try:
            status = resolve(spec['target'])(**spec['args'], run_id=run_id)
        except Exception as e:
            move(ticket, 'failed', dict(error=repr(e), traceback=traceback.format_exc(), **worker))
            print(dict(ticket_failed=ticket.name, error=repr(e)), flush=True)
            failures = 0 if diverged(e) else failures + 1
            if failures >= max_consecutive_failures:
                print(dict(worker_exit_after_failures=failures), flush=True)
                return
        else:
            failures = 0
            move(ticket, 'done' if status == 'complete' else 'pending')
            print(dict(ticket_status=status, ticket=ticket.name), flush=True)
            if status != 'complete':
                stop.append('run-stopped')
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        call_planner(queue, planner)
        idle_since = time.time()
    print(dict(worker_stopped=worker), flush=True)


def status(queue):
    queue = Path(queue).expanduser()
    return {state: sorted(p.name for p in (queue / state).glob('*.json')) for state in STATES}
