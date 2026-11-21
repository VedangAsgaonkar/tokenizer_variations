export PYTHONFAULTHANDLER=1
unset SLURM_CPU_BIND SLURM_CPU_BIND_LIST SLURM_CPU_BIND_TYPE SLURM_CPU_BIND_VERBOSE
if command -v nvidia-smi >/dev/null; then
    echo "job-env: gpus $(nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv,noheader | paste -sd';')"
fi
