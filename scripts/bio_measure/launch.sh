#!/usr/bin/env bash
set -eu
source "$Q/arm_env.sh" "$1"
exec "$PY" -m vllm_hust_benchmark.bio_measure_worker "$2"
