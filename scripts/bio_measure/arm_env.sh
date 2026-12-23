export ARM="$X/$1" BENCHMARK_SCIENTIST_ROOT="$X/$1/scientist"
export PYTHONNOUSERSITE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=1 PYTHONHASHSEED=0
export PYTHONPATH="$M/src:$ARM/scientist:$ARM/scientist/frameworks/bio-compose:$ARM/scientist/tests/parity:$ARM/core:$ARM/plugin:/usr/local/Ascend/cann-9.1.0/python/site-packages"
export VLLM_PLUGINS=ascend VLLM_WORKER_MULTIPROC_METHOD=spawn TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export XDG_CACHE_HOME="$ARM/cache" HF_HOME="$ARM/cache/huggingface" HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export ASCEND_RT_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 TMPDIR="$X/temp" OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR"
cd "$ARM/scientist"
export PY="$X/device/bin/python" ASCEND_WORK_PATH="$X/$1/logs"
mkdir -p "$ASCEND_WORK_PATH"
