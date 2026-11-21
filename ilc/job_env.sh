export PYTHONFAULTHANDLER=1
unset SLURM_CPU_BIND SLURM_CPU_BIND_LIST SLURM_CPU_BIND_TYPE SLURM_CPU_BIND_VERBOSE
command -v nvidia-smi >/dev/null &&
    echo "job-env: gpus $(nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv,noheader | paste -sd';')"
