import dataclasses
from pathlib import Path

from roach.slurm import Resources, submit
from roach.slurm._submit import check_args
from roach.slurm.clusters.ilc import ILC
from roach.slurm.clusters.marlowe import H100, H100_PREEMPT, MARLOWE

A100_LO = Resources(
    partition="il",
    account="infolab",
    qos="il-lo",
    time="04:00:00",
    gpus="a100:1",
    cpus_per_task=14,
    ntasks=None,
    exclusive=False,
    mem=None,
    mem_per_gpu=None,
    constraint="ampere",
    nodelist=None,
    reservation=None,
    dependency=None,
    exclude="ampere4",
)

A100_IL = dataclasses.replace(A100_LO, qos="il", time="7-00:00:00")
A100_HOLD8 = dataclasses.replace(A100_IL, gpus="a100:8", cpus_per_task=16)
CPU_RAMBO = dataclasses.replace(A100_LO, partition="il-cpu", qos="il-cpu", time="1-00:00:00", gpus="0",
                                  cpus_per_task=32, mem="192G", constraint=None, nodelist="rambo", exclude=None)
MARLOWE_1GPU = dataclasses.replace(H100_PREEMPT, gpus="1", exclusive=False)
MARLOWE_8GPU = H100

ROOT = "~/scratch/assignments/tokenizer_variations"
DATA = f"{ROOT}/data"
TOKENIZERS = f"{ROOT}/tokenizers"
BASE = "~/scratch/assignments/a5_capacity/data/dclm_9p6m_ctx1024"
DS42 = "~/scratch/assignments/a5_capacity/data/dclm_9p6m_ctx1024_ds42/train"
REPO = Path(__file__).resolve().parents[1]
TARGET = "ilc.native:run"
COMMON = dict(clone_root="~/roach_clones", secrets_dir="~/scratch/.secrets", job_env="ilc/job_env.sh")


def data_dir(tok):
    return f"{DATA}/{tok}" if isinstance(tok, str) else f"{DATA}/sp{tok}"


def run_args(expt, overrides, norms_every=100, data_dir=data_dir(4096)):
    return dict(overrides=dict(overrides), out_root=f"{ROOT}/{expt}/runs", data_dir=data_dir,
                norms_every=norms_every)


def submit_target(expt, name, target, args, resources, dry_run=True, inside=None, run_id=None, cluster=ILC, setup=()):
    if dry_run:
        check_args(target, {**args, "run_id": "dry-run"})
        print(f"{expt}-{name}", target, " ".join(resources.sbatch_flags()), "inside", inside, "ranks", resources.ranks)
        return None
    return submit(target, args=args, resources=resources, cluster=cluster, name=f"{expt}-{name}", repo_root=REPO,
                  log_root=f"{ROOT}/{expt}/slurm-logs", inside=inside, run_id=run_id, setup=tuple(setup), **COMMON)


def submit_worker(expt, resources, *, label, inside=None, idle_secs=300, planner="", dry_run=True, cluster=ILC,
                  setup=()):
    args = dict(queue=f"{ROOT}/{expt}/queue", idle_secs=idle_secs, planner=planner)
    return submit_target(expt, f"worker-{label}", "ilc.queue:work", args, resources, dry_run, inside, cluster=cluster,
                         setup=setup)


def submit_run(expt, name, args, resources=A100_LO, dry_run=True, run_id=None):
    return submit_target(expt, name, TARGET, args, resources, dry_run, run_id=run_id)
