# R4p code verification evidence

This directory covers the Manager implementation and independent checks.
It contains no server binaries, installation paths, credentials or request
data. Performance replay belongs to the accompanying measurement evidence.
All results below are nonformal. No registration, approval or CI result is
implied by the local tests.

## Public replay

Use a clean unbound checkout of the delivery commit with ordinary LF source
files. Set EVIDENCE to this directory. The SHA256SUMS file is relative to it.

```sh
(cd "$EVIDENCE" && sha256sum -c SHA256SUMS)
python -I -S -B "$EVIDENCE/replay.py" "$CHECKOUT"
```

The replay checks the files in this evidence directory, the 11 delivered
files and all 45 unbound Manager Python module digests. It verifies the
saved regression summaries, without claiming to rerun the tests. Get the
approved SHA256SUMS digest or commit identity from an independent channel.
A co-located digest alone cannot authenticate an archive.

* delivery.json identifies the base, delivery patch, source bytes and local
  Linux test build. The patch digest refers to the pre-integration diff,
  which can be replaced by direct file verification on a checkout.
* archive-audit.json records the private original audit. Its commit and
  patch fields identify the offline measured build and original historical
  implementation diff. Its wheel and scanner hashes refer to ARM, not the
  separate Linux x86 test build in delivery.json.
* regression.log and bound.log contain the Linux CPU regression logs.
  ruff.log and mypy.log contain the static check results. The tests use a
  local fixture and do not load a serving model or require an accelerator.

## Restricted archive replay

Authorized reviewers can point ARCHIVE to the original compressed 32,630,403
byte input with the SHA-256 in archive-audit.json. Run with unoptimized
CPython 3.12. The recorded independent replay used 3.12.16. The script
operates in memory, never extracts members, never imports the measured
package, never runs its library and never deserializes its bytecode.

```sh
python3.12 -I -S -B "$EVIDENCE/replay.py" "$CHECKOUT" --archive "$ARCHIVE"
```

The archive check reconstructs the 864-file Git tree and commit from
recorded modes, contents and the original commit object. It checks the
base parent, configuration and closure digests, archived wheel RECORD,
all 178 private site members, and all 82 cache headers and recompiled
bodies. The 45 Manager modules have 44 direct byte matches. The remaining
module matches exactly after applying the recorded path and scanner hash
to the single binding assignment. The scanner C file and pinning script
also match. The new preflight, documentation and regression tests are
outside the product execution path.

Eight external library digests are recorded without their bytes. The
original ARM compiler, dynamic loader and environment cannot be independently
recreated from the public files or that archive alone. The original scan
library is present and hashed, but its binary was not rebuilt on ARM in this
audit. Independent native compilation was tested on Linux x86. Private
archive consistency is distinct from a separate deployment signoff. See
tools/h4_native_scan/README.md in the checkout for the new preflight, source
binding, rebuild requirements and remaining trust assumptions.

## Rerunning checks

The Linux CPU scope used Python 3.14.4, pytest 9.2.0, Ruff 0.17.3,
packaging 26.4, platformdirs 4.14.10, jcs 0.2.1, cryptography 51.0.1 and
GCC 15.2.0 with OpenSSL 3. Use project test dependencies and Bash. In a
clean unbound checkout run

```sh
export PYTHONPATH="$PWD/src:$PWD"
ruff check .
uv run --isolated --no-project --python 3.12 --with mypy --with "packaging>=24" --with platformdirs --with cryptography --with jcs==0.2.1 python -m mypy --platform linux src/vllm_hust_ext
python3 -m pytest -q -rs --tb=short tests/test_{launch_optimization,config,discovery,providers,stateaxis_provider,cli,capability_build,capability_declaration,runtime_phase_handoff,runtime_activation,activation_profile,h4_*,r4p_preflight}.py
```

The scope returned 514 passed, 5 subtests passed and one skip requiring
external refreeze materials. It includes the native rebuild and negative
tests. To reproduce the bound smoke scope, prepare an isolated trusted
build as documented in tools/h4_native_scan/README.md, then use its SITE
first on the search path. The recorded CPU check used a temporary bound
wheel built with uv 0.13.9 and unpacked its 50 entries into a clean site,
compiled the 45 modules at their final absolute paths, and checked all
95 files. Test approvals were simulated locally for verifier mechanics only.
A new absolute path changes the generated source and wheel hash.

```sh
export PYTHONPATH="$SITE:$PWD"
export PYTHONDONTWRITEBYTECODE=1
python3 -c 'from vllm_hust_ext import capability_declaration as c; assert c._NATIVE_SCAN'
python3 -m pytest -q -rs --tb=short tests/test_{launch_optimization,config,discovery,providers,cli,capability_build,capability_declaration}.py
```

This second, overlapping scope returned 204 passed. It must not be added to
the first count. In earlier diagnostics an os.read injection did not
intercept C library reads. The test now explicitly selects the Python path
for that injection. Native negative tests independently cover links,
directories, FIFOs, missing files, partial result suppression and descriptor
cleanup. An early verifier prototype also rejected a locally built cache
when compiled inside the verifier process. The final check rebuilds in a
fresh interpreter with original filenames and requires byte-for-byte equality.
The negative suite covers modified cache bodies, untracked files, forged
wheel contents, wrong approvals, writable or changed libraries, wrong
compilers and incomplete dependency lists.
