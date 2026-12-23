# Exact Chunk 0.2.1rc1 trajectory replay (2026-12-23)

This is a research observation, not an official leaderboard submission, project acceptance,
task-quality evaluation, or website publication. The sealed private source contains request streams
and diagnostics; this directory contains the sanitized aggregate export, not the raw records.
Recovery of the protected originals is not established by this report. No new device run was
performed for this report.

## Setup and provenance

On two Ascend 910B2 devices, Qwen3.5-35B-A3B BF16 used TP2/EP, stock MTP4 + AIV, MRV2, 16 slots, a
4,096-token scheduling budget, 20,480 context and disabled prefix caching. Core `5df63a72`, Ascend
`24487f4f`, CANN 9.2.1, Exact Chunk at `7f8e58005cf7f026f4b067b8ee8d52212af7ee57`, wheel 0.2.1rc1
and Manager 0.3.0 were used. The wheel SHA-256 is
`e2149b6eb3f365118181ad01c0b260d5767ab5975194f3f41ade30efb70bf9a7`. The [aggregate](summary.json)
includes installation checks, worker evidence and per-window seals. Model weight digest, same-spec
hash, full run parameters, timestamp and protected original streams are not published here; this is
not eligible for a formal submission.

Two independent services ran sequentially, Exact Chunk first and a research zero-padding selector
second. Both used the same target capture sizes and draft guard. The control reproduces zero-padding
selection semantics, not the complete upstream PR branch. Each service ran one on and one off window
for each frozen public trajectory: SWE-bench Pro 32 tasks/64 requests and Terminal-Bench 32 tasks/48
requests. The second service reversed window order. The off switch disables target PIECEWISE while
preserving decode FULL and the same capture configuration; it is not a cold start without the
plugin. All 448 requests succeeded. Neither task tools nor judges ran.

## Observations

Each cell is off → on. TTFT and TPOT are request means; the final column is the median scheduler
consumption interval for full-budget mixed steps, not graph execution time. Windows are single
observations, not matched execution schedules.

| Selector / trajectory |    Wall seconds |   Output tokens |  Mean TTFT ms |  Mean TPOT ms | Mixed interval ms |
| --------------------- | --------------: | --------------: | ------------: | ------------: | ----------------: |
| Exact / SWE           | 68.946 → 53.958 |   8,186 → 8,199 | 2,285 → 1,646 | 59.99 → 44.64 |     402.0 → 267.5 |
| Zero / SWE            | 69.594 → 50.308 |   8,168 → 6,295 | 2,208 → 1,778 | 61.71 → 46.50 |     394.5 → 264.8 |
| Exact / Terminal      | 72.214 → 53.382 | 14,815 → 12,782 | 2,321 → 1,714 | 37.16 → 27.79 |     397.7 → 263.6 |
| Zero / Terminal       | 69.012 → 56.177 | 13,965 → 13,555 | 2,308 → 1,702 | 35.00 → 28.82 |     398.7 → 263.9 |

Exact SWE elapsed time fell 21.74%. Output throughput rose 27.98% (118.731 → 151.951 tokens/s) and
mean TTFT fell 27.96%. With 13 more output tokens, the full-budget mixed consumption intervals
summed to 45.43 → 29.80 seconds. Exact Terminal elapsed time fell 26.08%, but generated 2,033 fewer
tokens, so that difference cannot all be attributed to execution. Zero SWE output fell by 1,873
tokens. Independent arrivals, changed output and one window per state preclude a causal ranking or
accuracy claim. Even the two off windows had identical text for only 53/64 SWE and 25/48 Terminal
requests.

Each rank observed 212 Exact on-window 4,096-row PIECEWISE steps, and 210 under zero; zero also had
one valid configured 48-row unpadded PIECEWISE step. The first audit rejected that step under an
Exact-only rule. The retained seals were rechecked against the corrected control-specific rule; the
failed audit remains protected. Per-request cache counters were missing, while aggregate zero-KV
checks passed; stale delivery rows were explicitly accounted for in the seals.

In a separate controlled diagnostic, eight new synthetic concatenations spanning 4,095–16,383 input
tokens, capped at 96 outputs, matched 8/8 outputs in each service across the off/on switch,
including checked inputs, proposals and rejection continuation. This is neither natural-task quality
nor timed performance evidence. Two-rank installation, dispatch and fallback were observed; Manager
lifecycle was CPU checked. The switch-off test does not establish device-side uninstall or restored
graph configuration.

## Evidence and limitations

The aggregate was regenerated from the private seals and verified against the original sanitized
export before replacing local module paths with an unordered list of hashes and renaming the
extension revision field. It preserves window counts, graph coverage, diagnostics and source
checksums. Full raw streams, prompts, responses, identifiers, private deployment details and logs
are intentionally excluded. They remain protected locally and are not independently recoverable from
this public report; archival custody and public release of original bytes require a separate
authorized workflow. To recompute the changes, run `sha256sum -c SHA256SUMS` and
`python recompute.py` in this directory. The script checks window completeness and independently
derives throughput from output counts and wall time. It does not reconstruct individual requests.
See also the [earlier prototype and 0.2.0 study](../exact-chunk-20261220/README.md).
