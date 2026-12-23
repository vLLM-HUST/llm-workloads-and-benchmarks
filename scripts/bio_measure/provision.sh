#!/usr/bin/env bash
# Use an empty scratch workspace on the pinned Ascend developer image.
set -euo pipefail
: "${X:?new workspace}" "${S:?Scientist data root}" "${L:?verified R2 package}"
SC=${SC:-"$S"}
export X S L SC
Q=$(cd "$(dirname "$0")" && pwd)
M=$(git -C "$Q" rev-parse --show-toplevel)
export Q M PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 GIT_NO_LAZY_FETCH=1
unset PYTHONPATH
for path in "$X" "$S" "$SC" "$L"; do
    [[ "$path" = /* && -d "$path" ]] || { echo "Use absolute directory paths" >&2; exit 1; }
done
for dest in "$X"/{device,A,B,ref}; do
    [[ ! -e "$dest" ]] || { echo "Already exists: $dest" >&2; exit 1; }
done
test -s "$L/legacy/kit/bootstrap/plugin.sha256"
for f in reference.json reference.safetensors; do test -s "$L/run/oracle/$f"; done
test -s "$S/.local/acceptance/data/P0A8V2.fasta"
npu-smi info | grep 'No running processes found'
objects=$(git -C "$SC" rev-parse --path-format=absolute --git-path objects)
(cd "$X/wheels" && sha256sum --check "$Q/device.sha256")
python3 -I "$Q/device_env.py" "$X"
export PY="$X/device/bin/python"
for label in A B; do
    arm="$X/$label"
    git init -q "$arm/scientist"
    echo "$objects" > "$arm/scientist/.git/objects/info/alternates"
    rev=fdefe91ff45806a55eefb71a109b80726cc1e556
    if [[ "$label" == B ]]; then rev=eefc9d81c7d05b23143599c67f1553a97bf1c9b0; fi
    git -C "$arm/scientist" checkout -q --detach "$rev"
    mkdir -p "$arm/scientist/.local"
    for sub in models upstream acceptance; do
        ln -s "$S/.local/$sub" "$arm/scientist/.local/$sub"
    done
    cd "$arm"
    git clone -q --shared --no-checkout /vllm-workspace/vllm core
    git -C core sparse-checkout set vllm
    git -C core checkout -q --detach 0fc695fc6d1d82e9a5ac6835ac8e4e1c83703665
    cp /vllm-workspace/vllm/vllm/_version.py core/vllm/
    git clone -q --shared --no-checkout /vllm-workspace/vllm-ascend plugin
    git -C plugin sparse-checkout set vllm_ascend
    git -C plugin checkout -q --detach 5cb98caaadeff42b5b62b996e34bb2aaa29d20fd
    (
        cd /vllm-workspace/vllm-ascend
        git ls-files --others --ignored --exclude-standard -z vllm_ascend |
            grep -zvE '(__pycache__|[.]pyc$)' | tar -cf - --null -T -
    ) | tar -C plugin -xf -
    (cd plugin && sha256sum --check --quiet "$L/legacy/kit/bootstrap/plugin.sha256")
    cd scientist
    PYTHONPATH="$arm/core:$arm/plugin:$PWD" "$PY" platform/vllm_hust/install.py "$arm/core" > "$arm/install.log" 2>&1
done
(
    source "$Q/arm_env.sh" A
    "$PY" -m vllm_hust_benchmark.bio_measure_inputs "$X/ref"
)
cp "$L/run/oracle/"reference.{json,safetensors} "$X/ref/"
