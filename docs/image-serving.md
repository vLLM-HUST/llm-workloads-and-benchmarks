# Image serving diagnostics

Use one UTF-8 JSONL file in the same order on each service. Each line needs a nonempty `prompt`
string. Keep results private. This diagnostic writes prompts, endpoint settings and generated images
to disk. Never pass secrets in the URL or request body.

## Prepare the workload

Install with `python -m pip install -e '.[image-serve]'`. For
[GenEval 2](https://github.com/facebookresearch/GenEval2), follow its CC BY-NC 4.0 license. The
following selects ten prompts per atomicity level in deterministic interleaved order. Use 100 per
level for all 800. Report the smaller run as a subset.

```bash
git clone https://github.com/facebookresearch/GenEval2.git
git -C GenEval2 checkout a6e82d2289e8d418f27f0adee77908b07060eea3
python -m vllm_hust_benchmark.image_serve.geneval2 GenEval2/geneval2_data.jsonl workload
sha256sum workload/prompts.jsonl
```

The default subset has SHA-256 `20e7bb414c28b31112e2d2ea920dde73aae2c19dd1bc78aa56e24ae65aa9e3a5`.

## Measure each endpoint

Follow the warmup, maximum concurrency and request rate conventions in the
[vLLM-Omni serving guide](https://docs.vllm.ai/projects/vllm-omni/en/stable/cli/bench/serve/). This
standalone client adapts two HTTP schemas to the same timing and validation code. Set the two full
endpoint URLs and the model name for your deployment.

```bash
export IMAGES_URL=http://127.0.0.1:8000/v1/images/generations
export TASKS_URL=http://127.0.0.1:8001/v1/tasks
export MODEL=example
for backend in images tasks; do
    url="$IMAGES_URL"
    if [ "$backend" = tasks ]; then url="$TASKS_URL"; fi
    image-serve-bench --backend "$backend" --endpoint "$url" --model "$MODEL" \
        --dataset-path workload/prompts.jsonl --size 512 --num-warmups 2 \
        --request-rate inf --max-concurrency 1 --output "results/$backend-c1"
done
```

- `images` sends size and n=1 and expects one data item containing b64_json. `tasks` sends task=t2i,
  image_width and image_height and checks the returned model, task and b64_json. Use PNG outputs.
- Set sampler settings with server configuration or `--extra-body` JSON where supported. Confirm
  effective model digest, precision, steps, guidance, seed, sampling and hardware before comparing.
  Record deployment revisions and active replicas alongside each run. The client seed controls
  arrivals only.
- Increase the concurrency cap separately. Infinite rate fills free slots immediately. Finite rates
  generate seeded exponential interarrival times in seconds. Record the offered rate and the
  observed rate separately. The semaphore can queue work at the client.
- Use a fresh directory for every repetition. Keep the dataset digest and planned count fixed.
  Exclude warmups, use paired prompts and repeat in alternating order. A busy response counts as a
  failure. There are no application retries. A failed warmup stops the run. Any failed sample yields
  a nonzero exit and disqualifies the run from speedup claims.

## Read the evidence

`config.json` preserves the invocation and input hash. `requests.jsonl` records phase, zero-based
index, monotonic queue, start and end times in seconds, HTTP status when received, validation
outcome and RGB SHA-256 for successful samples. The index maps back to input order even if requests
finish out of order.

`summary.json` reports valid images per minute over the interval from first timed HTTP submission
through the last timed HTTP completion, including failures. Successful latency includes server
queueing and response transfer. It excludes the client semaphore wait, local PNG validation and file
writing. P50 uses the median. P95 and P99 use nearest rank. Report failures and sample count with
percentiles. A complete run alone establishes neither quality nor configuration parity.

For complete runs with unique prompts, `image_paths.json` maps prompts to relative PNG paths. Run
the [official scorer](https://github.com/facebookresearch/GenEval2#evaluation) from that result
directory with the generated `questions.jsonl` and this mapping. Keep scoring off the timed path.
RGB equality measures exact reproduction, while Soft-TIFA evaluates prompt alignment. Do not submit
diagnostic runs to the official leaderboard.

## Replay fixed bursts with client queueing

For a paired scheduling diagnostic, add a positive integer `prefix_length` to every JSONL row.
Compute it using the target tokenizer and template, including padding. Use the same file in both
runs. Preprocessing is outside the timer. The server receives the original prompt without the key.

```bash
for policy in fifo length; do
  flags=()
  if [ "$policy" = length ]; then flags+=(--group-by-length); fi
  image-serve-bench --endpoint "$URL" --backend tasks --model "$MODEL" \
    --dataset-path lengths.jsonl --output "$policy" --num-warmups 2 \
    --max-concurrency 4 --burst-size 8 --burst-interval 16 \
    --dispatch-window 8 --fifo-after 9 "${flags[@]}"
done
```

The first burst arrives immediately after warmup. Each subsequent burst is scheduled at a fixed
interval in seconds. Omit `--request-rate`. At each available HTTP slot the grouped policy looks at
the first window of pending arrivals. It continues the last selected length if present, otherwise it
chooses the most frequent length with ties resolved in arrival order. When the oldest request has
waited at least `--fifo-after` seconds it takes the next slot and resets the preference. This limits
reordering, without guaranteeing a maximum queue time or a particular server batch size. The client
never waits to fill a group. Remove `--group-by-length` to use FIFO.

For burst runs, `queued` is scheduled arrival and `overtaken` counts later requests dispatched ahead
of this request. Compare the nested `arrival` summary, which includes client scheduling delay and
queueing. The wall clock starts at the first scheduled arrival and ends at the last HTTP completion.
`within_10s_per_minute` counts validated images returned within ten seconds of arrival per wall
minute. Ten seconds is a diagnostic threshold. Keep the top-level HTTP timings for attribution.
Alternate run order and report every pair. Saturated bursts can build backlog across intervals.
