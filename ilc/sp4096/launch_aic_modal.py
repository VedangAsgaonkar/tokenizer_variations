import json
import subprocess
import sys
from pathlib import Path

from ilc.modal_pm import launch_batch
from modal_utils import MODAL_ENVIRONMENT, VOLUME_NAME
from model_config import depth_model_config

TASK_DIR = Path("/lfs/furiosa/0/vedanga/ctui-tasks/furiosa.stanford.edu/TASK_20261120_224206")
DATA_ROOT = TASK_DIR / "data/sp4096_aic"
EXPT = "sp4096-dir-d8"


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "aic-BPE-D3p2e5"
    tag = f"sp4096-{name}-5m"
    ds_name = f"{tag}_r30k"
    local_ds = DATA_ROOT / ds_name
    if not (local_ds / "train/metadata.json").exists():
        raise SystemExit(f"missing dataset: {local_ds}")

    tr_meta = json.loads((local_ds / "train/metadata.json").read_text())
    va_meta = json.loads((local_ds / "val/metadata.json").read_text())
    vocab = int(tr_meta["vocab_size"])
    ctx = max(int(tr_meta["seq_len"]), int(va_meta["seq_len"]))
    remote_path = f"/datasets/pm1024/{ds_name}"

    subprocess.run(
        [sys.executable, "-m", "modal", "volume", "put", "--env", MODAL_ENVIRONMENT, "--force",
         VOLUME_NAME, str(local_ds), remote_path],
        check=True,
    )

    cfg = dict(depth_model_config(8, vocab_size=vocab, context_length=ctx).to_dict(), name=f"d8-{tag}")
    ov = dict(
        model_config=cfg,
        batch_size=64,
        eval_batch_size=64,
        num_train_sequences=30_000,
        num_epochs=32.0,
        num_evals=20,
        learning_rate=3e-3,
        weight_decay=3.0,
        pad_token_id=0,
        num_micro_batches=2,
        torch_compile_mode="default",
        run_name=f"{tag}-d8-b64-e32-lr0.003-wd3",
        latest_checkpoint_frequency=50_000,
    )
    out = launch_batch([(ov, ds_name)], EXPT, gpu="A100-40GB", max_parallel=1, detach=True)
    print(json.dumps(dict(vocab=vocab, ctx=ctx, ds_name=ds_name, out=out), indent=2), flush=True)


if __name__ == "__main__":
    main()
