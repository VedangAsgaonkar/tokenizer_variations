import json
import pickle
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath

import modal

from modal_utils import (
    MODAL_DATA_DIR,
    MODAL_ENVIRONMENT,
    MODAL_MODEL_DIR,
    MODAL_USER_DATASETS_DIR,
    USER_VOLUME_MOUNTS,
    VOLUME_NAME,
    app,
    build_image,
    timestamped_modal_app_name,
    user_volume,
)
from model_config import depth_model_config

DEFAULT_GPU = "A100"
PM_DATASETS_SUBDIR = "pm1024"
PM_CKPTS_SUBDIR = "pm1024"


def remote_dataset_dir(ds_name: str) -> str:
    return str(MODAL_USER_DATASETS_DIR / PM_DATASETS_SUBDIR / ds_name)


def remote_expt_dir(expt: str) -> str:
    return str(MODAL_MODEL_DIR / PM_CKPTS_SUBDIR / expt)


def volume_expt_relpath(expt: str) -> str:
    rel = PurePosixPath(MODAL_MODEL_DIR).relative_to(PurePosixPath(MODAL_DATA_DIR))
    return str(PurePosixPath("/") / rel / PM_CKPTS_SUBDIR / expt)


def completed_runs(expt: str) -> set[str]:
    done = set()
    base = volume_expt_relpath(expt)
    try:
        entries = user_volume.listdir(base, recursive=True)
    except Exception:
        return done
    for entry in entries:
        p = PurePosixPath(entry.path)
        if p.name == "result.pkl":
            done.add(p.parent.name)
    return done


@app.function(
    image=build_image(),
    volumes=USER_VOLUME_MOUNTS,
    gpu=DEFAULT_GPU,
    max_containers=1,
    scaledown_window=2,
    retries=modal.Retries(initial_delay=0.0, max_retries=10),
    timeout=6 * 60 * 60,
)
def _run_native(
    overrides: dict,
    expt: str,
    ds_name: str,
    keep_weights: bool = False,
    run_id: str = "",
):
    import torch
    from ilc.native import execute

    user_volume.reload()
    out_root = remote_expt_dir(expt)
    data_dir = remote_dataset_dir(ds_name)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    try:
        status = execute(
            overrides=overrides,
            out_root=out_root,
            data_dir=data_dir,
            keep_weights=keep_weights,
            run_id=run_id,
        )
        run_name = overrides["run_name"]
        res_path = Path(out_root) / run_name / "result.pkl"
        val_loss = None
        val_bpb = None
        gpu_name = None
        history = []
        if res_path.exists():
            obj = pickle.loads(res_path.read_bytes())
            val_loss = obj.get("val_loss")
            val_bpb = obj.get("val_bpb")
            gpu_name = (obj.get("provenance") or {}).get("gpu")
            history = obj.get("history") or []
        peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0
        return dict(
            run_name=run_name,
            ds_name=ds_name,
            expt=expt,
            status=status,
            gpu_name=gpu_name,
            peak_vram_gb=peak_gb,
            val_loss=val_loss,
            val_bpb=val_bpb,
            eval_points=[(h.get("step"), h.get("elapsed")) for h in history],
            elapsed_s=round(time.perf_counter() - t0, 2),
        )
    finally:
        user_volume.commit()


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, check=False,
        ).stdout.strip()
    except FileNotFoundError:
        return ""


def launch_batch(
    items: list[tuple[dict, str]],
    expt: str,
    *,
    gpu: str = DEFAULT_GPU,
    environment_name: str = MODAL_ENVIRONMENT,
    max_parallel: int = 16,
    keep_weights: bool = False,
    detach: bool = True,
):
    done = completed_runs(expt)
    pending = [(ov, ds) for ov, ds in items if ov["run_name"] not in done]
    skipped = [ov["run_name"] for ov, _ in items if ov["run_name"] in done]
    print(dict(expt=expt, total=len(items), skipped=len(skipped), pending=len(pending),
               gpu=gpu, max_parallel=max_parallel, env=environment_name), flush=True)
    if not pending:
        return dict(app_name=None, skipped=skipped, launched=[])
    app_name = timestamped_modal_app_name(f"pm1024-{expt}")
    commit = _git_head()
    launched = []
    with modal.enable_output():
        with app.run(name=app_name, detach=detach, environment_name=environment_name):
            fn = _run_native.with_options(
                gpu=gpu,
                max_containers=max_parallel,
                env={
                    "DL_ALCHEMY_MODAL_ENVIRONMENT": environment_name,
                    "MODAL_ENVIRONMENT": environment_name,
                    "DL_ALCHEMY_GIT_COMMIT": commit,
                    "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
                    "TORCHINDUCTOR_CACHE_DIR": "/tmp/torchinductor_cache",
                },
            )
            if detach:
                for ov, ds in pending:
                    call = fn.spawn(ov, expt, ds, keep_weights=keep_weights, run_id=app_name)
                    launched.append(dict(run_name=ov["run_name"], ds_name=ds, call_id=call.object_id))
            else:
                calls = [fn.spawn(ov, expt, ds, keep_weights=keep_weights, run_id=app_name) for ov, ds in pending]
                for call in calls:
                    launched.append(call.get())
    return dict(app_name=app_name, skipped=skipped, launched=launched)


@app.function(
    image=build_image(),
    volumes=USER_VOLUME_MOUNTS,
    gpu=DEFAULT_GPU,
    max_containers=1,
    scaledown_window=2,
    retries=modal.Retries(initial_delay=0.0, max_retries=10),
    timeout=12 * 60 * 60,
)
def _run_group(
    items: list[tuple[dict, str]],
    expt: str,
    keep_weights: bool = False,
    run_id: str = "",
):
    import gc
    import torch
    from ilc.native import execute

    out_root = remote_expt_dir(expt)
    results = []
    for overrides, ds_name in items:
        user_volume.reload()
        data_dir = remote_dataset_dir(ds_name)
        t0 = time.perf_counter()
        try:
            status = execute(
                overrides=overrides,
                out_root=out_root,
                data_dir=data_dir,
                keep_weights=keep_weights,
                run_id=run_id,
            )
            run_name = overrides["run_name"]
            res_path = Path(out_root) / run_name / "result.pkl"
            val_loss = None
            val_bpb = None
            gpu_name = None
            history = []
            if res_path.exists():
                obj = pickle.loads(res_path.read_bytes())
                val_loss = obj.get("val_loss")
                val_bpb = obj.get("val_bpb")
                gpu_name = (obj.get("provenance") or {}).get("gpu")
                history = obj.get("history") or []
            results.append(dict(
                run_name=run_name,
                ds_name=ds_name,
                expt=expt,
                status=status,
                gpu_name=gpu_name,
                val_loss=val_loss,
                val_bpb=val_bpb,
                eval_points=[(h.get("step"), h.get("elapsed")) for h in history],
                elapsed_s=round(time.perf_counter() - t0, 2),
            ))
        finally:
            user_volume.commit()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return results


def launch_grouped(
    groups: list[list[tuple[dict, str]]],
    expt: str,
    *,
    gpu: str = DEFAULT_GPU,
    environment_name: str = MODAL_ENVIRONMENT,
    max_parallel: int = 16,
    keep_weights: bool = False,
    detach: bool = True,
):
    done = completed_runs(expt)
    pending_groups = []
    skipped = []
    for grp in groups:
        p = [(ov, ds) for ov, ds in grp if ov["run_name"] not in done]
        skipped.extend(ov["run_name"] for ov, _ in grp if ov["run_name"] in done)
        if p:
            pending_groups.append(p)
    n_pending = sum(len(g) for g in pending_groups)
    print(dict(expt=expt, groups=len(pending_groups), pending=n_pending, skipped=len(skipped),
               gpu=gpu, max_parallel=max_parallel, env=environment_name), flush=True)
    if not pending_groups:
        return dict(app_name=None, skipped=skipped, launched=[])
    app_name = timestamped_modal_app_name(f"pm1024-{expt}")
    commit = _git_head()
    launched = []
    with modal.enable_output():
        with app.run(name=app_name, detach=detach, environment_name=environment_name):
            fn = _run_group.with_options(
                gpu=gpu,
                max_containers=max_parallel,
                env={
                    "DL_ALCHEMY_MODAL_ENVIRONMENT": environment_name,
                    "MODAL_ENVIRONMENT": environment_name,
                    "DL_ALCHEMY_GIT_COMMIT": commit,
                    "TORCHINDUCTOR_FX_GRAPH_CACHE": "1",
                    "TORCHINDUCTOR_CACHE_DIR": "/tmp/torchinductor_cache",
                },
            )
            if detach:
                for idx, grp in enumerate(pending_groups):
                    call = fn.spawn(grp, expt, keep_weights=keep_weights, run_id=app_name)
                    launched.append(dict(group=idx, runs=[ov["run_name"] for ov, _ in grp], call_id=call.object_id))
            else:
                calls = [fn.spawn(grp, expt, keep_weights=keep_weights, run_id=app_name) for grp in pending_groups]
                for call in calls:
                    launched.extend(call.get())
    return dict(app_name=app_name, skipped=skipped, launched=launched)


def pull_expt(expt: str, local_dir: str, environment_name: str = MODAL_ENVIRONMENT):
    dst = Path(local_dir)
    dst.mkdir(parents=True, exist_ok=True)
    remote = volume_expt_relpath(expt)
    cmd = [
        sys.executable, "-m", "modal", "volume", "get",
        "--env", environment_name, "--force",
        VOLUME_NAME, remote, str(dst),
    ]
    subprocess.run(cmd, check=True)
    return dst


def smoke(gpu: str = DEFAULT_GPU):
    ds_name = "pm1024-bpe_ctx1024"
    cfg = dict(depth_model_config(4, vocab_size=1024, context_length=1024).to_dict(), name="d4-pm1024-bpe")
    ov = dict(
        model_config=cfg,
        batch_size=64,
        eval_batch_size=64,
        num_train_sequences=1024,
        num_epochs=1.0,
        stop_at_step=10,
        num_evals=2,
        learning_rate=3e-3,
        weight_decay=0.1,
        pad_token_id=0,
        num_micro_batches=1,
        torch_compile_mode="default",
        run_name="smoke-d4-pm1024-bpe-10steps",
        model_seed=1001,
        batch_order_seed=1,
        latest_checkpoint_frequency=None,
    )
    out = launch_batch([(ov, ds_name)], expt="smoke", gpu=gpu, max_parallel=1, detach=False)
    print(json.dumps(out, indent=2), flush=True)
    return out


def bench(gpus=("A100-40GB", "A100-80GB", "H100"), depth=6, steps=1200,
          datasets=("pm1024-bpe_ctx1024", "pm1024-h1lo_ctx1024")):
    expt = "bench-gpu-v2"
    commit = _git_head()
    app_name = timestamped_modal_app_name(f"pm1024-{expt}")
    results = []
    with modal.enable_output():
        with app.run(name=app_name, detach=False, environment_name=MODAL_ENVIRONMENT):
            calls = []
            for gpu in gpus:
                fn = _run_native.with_options(
                    gpu=gpu,
                    max_containers=len(datasets),
                    env={
                        "DL_ALCHEMY_MODAL_ENVIRONMENT": MODAL_ENVIRONMENT,
                        "MODAL_ENVIRONMENT": MODAL_ENVIRONMENT,
                        "DL_ALCHEMY_GIT_COMMIT": commit,
                    },
                )
                for ds_name in datasets:
                    tag = ds_name.split("_")[0]
                    cfg = dict(depth_model_config(depth, vocab_size=1024, context_length=1024).to_dict(),
                               name=f"d{depth}-{tag}")
                    ov = dict(
                        model_config=cfg,
                        batch_size=64,
                        eval_batch_size=64,
                        num_train_sequences=64 * (steps + 10),
                        num_epochs=1.0,
                        stop_at_step=steps,
                        num_evals=6,
                        learning_rate=3e-3,
                        weight_decay=0.1,
                        pad_token_id=0,
                        num_micro_batches=1,
                        torch_compile_mode="default",
                        run_name=f"bench-{gpu.lower()}-d{depth}-{tag}-{steps}s",
                        model_seed=1001,
                        batch_order_seed=1,
                        latest_checkpoint_frequency=1000,
                    )
                    calls.append((gpu, ds_name, fn.spawn(ov, expt, ds_name, keep_weights=False, run_id=app_name)))
            for gpu, ds_name, call in calls:
                res = call.get()
                res["requested_gpu"] = gpu
                results.append(res)
    print(json.dumps(results, indent=2), flush=True)
    return results


def bench_d8(gpus=("A100-40GB", "H100"), steps=600, batch_size=192, micro=2,
             expt="bench-d8", datasets=("pm1024-bpe_ctx1024", "pm1024-h1lo_ctx1024"),
             extra_specs=()):
    commit = _git_head()
    app_name = timestamped_modal_app_name(f"pm1024-{expt}")
    results = []
    specs = [(gpu, ds_name, micro) for gpu in gpus for ds_name in datasets] + list(extra_specs)
    with modal.enable_output():
        with app.run(name=app_name, detach=False, environment_name=MODAL_ENVIRONMENT):
            fn_by_gpu = {}
            for gpu in {g for g, _, _ in specs}:
                fn_by_gpu[gpu] = _run_native.with_options(
                    gpu=gpu,
                    max_containers=sum(1 for g, _, _ in specs if g == gpu),
                    env={
                        "DL_ALCHEMY_MODAL_ENVIRONMENT": MODAL_ENVIRONMENT,
                        "MODAL_ENVIRONMENT": MODAL_ENVIRONMENT,
                        "DL_ALCHEMY_GIT_COMMIT": commit,
                    },
                )
            calls = []
            for gpu, ds_name, m in specs:
                fn = fn_by_gpu[gpu]
                tag = ds_name.split("_")[0]
                cfg = dict(depth_model_config(8, vocab_size=1024, context_length=1024).to_dict(),
                           name=f"d8-{tag}")
                ov = dict(
                    model_config=cfg,
                    batch_size=batch_size,
                    eval_batch_size=64,
                    num_train_sequences=batch_size * (steps + 10),
                    num_epochs=1.0,
                    stop_at_step=steps,
                    num_evals=6,
                    learning_rate=3e-3,
                    weight_decay=0.1,
                    pad_token_id=0,
                    num_micro_batches=m,
                    torch_compile_mode="default",
                    run_name=f"bench-{gpu.lower()}-d8-b{batch_size}m{m}-{tag}-{steps}s",
                    model_seed=1001,
                    batch_order_seed=1,
                    latest_checkpoint_frequency=1000,
                )
                calls.append((gpu, ds_name, m, fn.spawn(ov, expt, ds_name, keep_weights=False, run_id=app_name)))
            for gpu, ds_name, m, call in calls:
                res = call.get()
                res["requested_gpu"] = gpu
                res["micro"] = m
                results.append(res)
    print(json.dumps(results, indent=2), flush=True)
    return results


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "smoke"
    if cmd == "smoke":
        gpu = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_GPU
        smoke(gpu=gpu)
    elif cmd == "bench":
        depth = int(sys.argv[2]) if len(sys.argv) > 2 else 6
        steps = int(sys.argv[3]) if len(sys.argv) > 3 else 300
        bench(depth=depth, steps=steps)
    elif cmd == "bench_d8":
        steps = int(sys.argv[2]) if len(sys.argv) > 2 else 600
        bench_d8(steps=steps)
    elif cmd == "bench_d8_compiled":
        steps = int(sys.argv[2]) if len(sys.argv) > 2 else 600
        bench_d8(
            steps=steps,
            expt="bench-d8-compiled",
            extra_specs=[("H100", "pm1024-h1lo_ctx1024", 1)],
        )
    elif cmd == "pull":
        pull_expt(sys.argv[2], sys.argv[3])
    elif cmd == "status":
        expt = sys.argv[2]
        done = sorted(completed_runs(expt))
        print(dict(expt=expt, completed=len(done), runs=done))
    else:
        raise SystemExit(f"unknown command: {cmd}")
