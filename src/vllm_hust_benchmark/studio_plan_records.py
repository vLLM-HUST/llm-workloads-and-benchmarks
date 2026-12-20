"""Read pinned Studio plan records without assuming a line is an executed request."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from .studio_plan import canonical, decode, read, require, LIMIT


def ordered(*values):
    require(
        all(type(x) is int and x >= 0 for x in values)
        and list(values) == sorted(values)
    )


def intervals(spans):
    """Busy time of the union of half-open intervals on one clock."""
    end = busy = 0
    for a, b in sorted(spans):
        ordered(a, b)
        busy += max(0, b - max(a, end))
        end = max(b, end)
    return busy


def agent(rows):
    ends = {}
    spans = []
    edges = work = 0
    waits = []
    for r in sorted(rows, key=lambda r: r["start_ms"]):
        key = r["task_id"], r["call_id"]
        start, finish = r["start_ms"], r["end_ms"]
        ordered(start, finish)
        require(finish > start)
        deps = [(r["task_id"], x) for x in r["predecessors"]]
        require(
            key not in ends
            and len(deps) == len(set(deps))
            and all(x in ends and ends[x] <= start for x in deps)
        )
        if deps:
            waits.append(start - max(ends[x] for x in deps))
        ends[key] = finish
        edges += len(deps)
        work += finish - start
        spans.append((start, finish))
    return dict(
        after_dependencies_ms=waits,
        calls=len(ends),
        edges=edges,
        tasks=len({r["task_id"] for r in rows}),
        call_sum_ms=work,
        active_union_ms=intervals(spans),
        kinds=dict(Counter(r["kind"] for r in rows)),
    )


def placement(rows):
    sizes, caps, deadlines, jobs = [], [], [], set()
    for row in rows:
        members = [row]
        if row["kind"] == "offline_job":
            members = row["requests"]
            j = row["job"]
            ordered(j["submitted_ms"], j["deadline_ms"])
            require(j["id"] not in jobs and j["roster_complete"] is True)
            jobs.add(j["id"])
            require(
                len(set(j["required_request_ids"])) == len(members)
                and sorted(j["required_request_ids"])
                == sorted(x["request_id"] for x in members)
            )
            deadlines.append(j["deadline_ms"] - j["submitted_ms"])
        else:
            require(row["kind"] in ("online_request", "adapter_request_plan"))
        for item in members:
            req = item["request"]
            require(
                type(req["max_tokens"]) is int
                and req["max_tokens"] > 0
                and req["prompt_token_ids"]
            )
            sizes.append(len(req["prompt_token_ids"]))
            caps.append(req["max_tokens"])
    return dict(
        requests=len(sizes),
        jobs=len(jobs),
        deadline_ms=deadlines,
        input_tokens=sum(sizes),
        reserved_output=sum(caps),
        max_context=max(a + b for a, b in zip(sizes, caps)),
    )


def queue(rows):
    rejected = gateway = waiting = 0
    latencies = []
    for r in rows:
        a, submit, start, end = (
            r[k] for k in ("arrival_ms", "submit_ms", "start_ms", "end_ms")
        )
        if submit is None:
            require(
                r["reason"] == "full_rejected"
                and start is end is r["queue_ms"] is r["gateway_ms"] is None
            )
            rejected += 1
            continue
        ordered(a, submit, start, end)
        require(submit - a == r["gateway_ms"] and start - submit == r["queue_ms"])
        require(
            r["reason"]
            == (
                "gateway_wait"
                if submit > a
                else "replica_wait"
                if start > a
                else "immediate"
            )
        )
        gateway += submit - a
        waiting += start - submit
        latencies.append(end - a)
    return dict(
        offered=len(rows),
        sent=len(latencies),
        rejected=rejected,
        gateway_ms=gateway,
        replica_queue_ms=waiting,
        total_wait_ms=gateway + waiting,
        completion_sum_ms=sum(latencies),
    )


def stages(rows, spec):
    cpu = []
    link = []
    tail = []
    totals = Counter()
    for r in rows:
        a, p, q, ready, d, end = (
            r[k]
            for k in (
                "arrival_us",
                "p_start_us",
                "p_end_us",
                "ready_us",
                "d_start_us",
                "end_us",
            )
        )
        ordered(a, p, q, ready, d, end)
        require(
            (p - a, ready - q, d - ready)
            == (r["p_wait_us"], r["handoff_us"], r["d_wait_us"])
        )
        cpu.append((p, q))
        pos = 0
        done = q
        for part in r["parts"]:
            lo, hi = part["lo"], part["hi"]
            require(
                lo == pos
                and lo < hi
                and part["logical_bytes"] == (hi - lo) * spec["kv_kib"] * 1024
            )
            ordered(p, part["produced_us"], q)
            ordered(part["produced_us"], part["send_us"], part["end_us"], ready)
            pos, done = hi, part["end_us"]
            link.append((part["send_us"], done))
            totals["logical_bytes"] += part["logical_bytes"]
        require((not r["parts"] or pos == r["input_tokens"]) and done == ready)
        tail.append(end - a)
        totals.update(p_wait_us=p - a, handoff_us=ready - q, d_wait_us=d - ready)
    busy = intervals(link)
    require(busy == sum(y - x for x, y in link))
    return dict(
        requests=len(rows),
        transfers=len(link),
        link_busy_us=busy,
        overlap_with_prefill_us=busy + intervals(cpu) - intervals(cpu + link),
        p95_us=sorted(tail)[(95 * len(tail) - 1) // 100],
        last_us=max(r["end_us"] for r in rows),
        **totals,
    )


def allocation(rows, capacity):
    events = []
    area = 0
    for i, r in enumerate(rows):
        state = r["status"]
        changes = r["changes"]
        ordered(r["arrival_ms"], r["end_ms"], r["planned_end_ms"])
        require(state in ("complete", "denied", "growth_failed"))
        if state == "denied":
            require(not changes and r["arrival_ms"] == r["end_ms"])
            continue
        require(changes[0][0] == r["arrival_ms"] and changes[-1] == [r["end_ms"], 0])
        require((state == "complete") == (r["end_ms"] == r["planned_end_ms"]))
        prev = 0
        for j, (t, slots) in enumerate(changes):
            if j:
                ordered(changes[j - 1][0], t)
                area += prev * (t - changes[j - 1][0])
            require(
                type(slots) is int
                and (slots > prev if j < len(changes) - 1 else slots == 0)
            )
            priority = 2 if j == 0 else 0 if slots == 0 and state == "complete" else 1
            events.append((t, priority, i, slots - prev))
            prev = slots
    used = peak = 0
    for _, _, _, change in sorted(events):
        used += change
        require(0 <= used <= capacity)
        peak = max(peak, used)
    require(used == 0)
    return dict(
        Counter(r["status"] for r in rows),
        peak_slots=peak,
        slot_ms=area,
        lost_steps=sum(r["steps"] for r in rows if r["status"] == "growth_failed"),
    )


def host(rows):
    spans = defaultdict(list)
    buffers = {}
    feed = gap = previous = 0
    for r in rows:
        a, b, c, d, e, f, g = (
            r[k]
            for k in (
                "arrival_us",
                "cpu_start_us",
                "cpu_end_us",
                "copy_start_us",
                "copy_end_us",
                "device_start_us",
                "end_us",
            )
        )
        ordered(a, b, c, d, e, f, g)
        require(b >= buffers.get(r["buffer"], 0) and f >= previous)
        buffers[r["buffer"]] = g
        gap += max(0, a - previous)
        feed += f - max(a, previous)
        previous = g
        for label, interval in (("host", (b, c)), ("link", (d, e)), ("device", (f, g))):
            spans[label].append(interval)
    for group in spans.values():
        require(intervals(group) == sum(y - x for x, y in group))
    require(previous == gap + feed + intervals(spans["device"]))
    return dict(
        host_us=intervals(spans["host"]),
        link_us=intervals(spans["link"]),
        arrival_gap_us=gap,
        feed_gap_us=feed,
        finish_us=previous,
    )


def elastic(rows, rate):
    backlog = area = 0
    for second, r in enumerate(rows):
        require(
            r["second"] == second and r["processed"] == min(backlog, r["ready"] * rate)
        )
        backlog += r["incoming"] - r["processed"]
        require(backlog >= 0 and backlog == r["backlog"])
        area += backlog
    return dict(tail=backlog, area=area, peak=max(r["backlog"] for r in rows))


def exchange(rows):
    remote = 0
    for row in rows:
        if "experts" in row:
            require(len(row["experts"]) == len(row["weights"]))
            continue
        splits = [[0] * 4 for _ in range(4)]
        count = [0] * 4
        n = 0
        for _, origin, dest, positions in row["routes"]:
            require(0 <= origin < 4 and 0 <= dest < 4 and positions)
            count[dest] += len(positions)
            if origin != dest:
                splits[origin][dest] += 1
                n += len(positions)
        require(
            row["rank_load"] == count
            and row["dispatch_counts"] == splits
            and row["combine_counts"] == list(map(list, zip(*splits)))
            and row["remote_assignments"] == n
        )
        remote += n
    return (
        dict(remote_assignments=remote)
        if "routes" in rows[0]
        else dict(route_inputs=len(rows))
    )


def secondary(mode, rows):
    if mode == "speech_pair":
        for r in rows:
            cursor = 0
            for i, b in enumerate(r["blocks"]):
                require(b["index"] == i and b["begin"] == cursor and b["end"] > cursor)
                ordered(b["capture_tick"], b["offer_tick"])
                cursor = b["end"]
            require(
                cursor == r["delivered_samples"]
                and cursor + r["omitted_samples"] == r["original_samples"]
            )
        return dict(delivered_samples=sum(r["delivered_samples"] for r in rows))
    if mode == "acoustic_pair":
        require(
            all(r["release_ms"] - r["arrival_ms"] == r["wait_ms"] >= 0 for r in rows)
        )
        return dict(wait_ms=sum(r["wait_ms"] for r in rows))
    if mode == "shape_pair":
        return dict(
            batches=len(rows), requests=sum(len(r["plan"]["items"]) for r in rows)
        )
    if mode == "serving_pair":
        submitted = set()
        for r in rows:
            if r["kind"] == "submit":
                require(r["attempt_id"] not in submitted)
                submitted.add(r["attempt_id"])
            else:
                require(r["kind"] == "cancel" and r["attempt_id"] in submitted)
        return dict(
            attempts=len(submitted),
            logical_requests=len({r["logical_id"] for r in rows}),
        )
    if mode == "answer_pair":
        for i, r in enumerate(rows):
            require(
                r["index"] == i
                and (r["reuse_index"] is None or 0 <= r["reuse_index"] < i)
            )
        return dict(reused=sum(r["reuse_index"] is not None for r in rows))
    if mode == "resume_pair":
        require(
            all(
                0 <= r["resume_position"] <= r["available_kv_prefix"]
                and r["suffix_length"] > 0
                for r in rows
            )
        )
        return dict(recompute_tokens=sum(r["suffix_length"] for r in rows))
    if mode == "marco_pair":
        for r in rows:
            n = r["full_count"]
            if "original_positions" in r:
                require(
                    sorted(r["original_positions"]) == list(range(n))
                    and 0 <= r["selected_count"] <= n
                )
            else:
                require(len(r["by_original_position"]) == n)
        return dict(candidates=sum(r["full_count"] for r in rows))
    return {}


def analyze(mode, rows, spec):
    require(rows)
    if mode in ("dag_pair", "team_pair"):
        return agent(rows)
    if mode == "placement_pair":
        return placement(rows)
    if mode == "stage_pair":
        return stages(rows, spec)
    if mode == "queue_pair":
        return queue(rows)
    if mode == "allocation_pair":
        return allocation(rows, spec["capacity"])
    if mode == "host_pair":
        return host(rows)
    if mode == "elastic_pair":
        return elastic(rows, spec["rate"])
    if mode == "exchange_pair":
        return exchange(rows)
    if mode == "cold_pair":
        require(all(len(r) == len(rows[0]) in (4, 5) for r in rows))
        ordered(*(r[0] for r in rows))
        if len(rows[0]) == 4:
            return dict(input_tokens=sum(r[2] for r in rows))
        return dict(
            page_reads=sum(len(r[1]) for r in rows),
            page_writes=sum(len(r[2]) for r in rows),
        )
    if mode == "active_pair":
        if "append" in rows[0]:
            for r in rows:
                n, steps = r["prefill_positions"], len(r["append"])
                require(
                    n + steps == r["live_positions"]
                    and sum(range(n + 1, n + steps + 1)) == r["logical_read_positions"]
                )
            return dict(logical_reads=sum(r["logical_read_positions"] for r in rows))
        for r in rows:
            ordered(r["begin_byte"], r["end_byte"])
            require(r["reserved"] <= r["slots"])
        return dict(
            slots=sum(r["slots"] for r in rows),
            logical_payload_bytes=sum(r["payload_bytes"] for r in rows),
        )
    if mode == "pause_pair":
        require(all(r["pause_ms"] >= 0 and r["read_wait_us"] >= 0 for r in rows))
        return dict(read_wait_us=sum(r["read_wait_us"] for r in rows))
    if mode in ("case", "image_burst", "prefix_revisit", "pro_pair"):
        known = [r["input_tokens"] for r in rows if r["input_tokens"] is not None]
        require(all(type(n) is int and n > 0 for n in known))
        return dict(
            declared_input_tokens=sum(known) if known else None,
            known=len(known),
            missing=len(rows) - len(known),
        )
    if mode in (
        "context_pair",
        "parallel_pair",
        "numeric_pair",
        "lifecycle_pair",
        "moon_pair",
        "revisit_pair",
        "segment_pair",
    ):
        lengths = []
        for r in rows:
            ids = r["prompt_token_ids"]
            require(
                isinstance(ids, list)
                and ids
                and all(type(i) is int and 0 <= i < 2**32 for i in ids)
            )
            lengths.append(len(ids))
        return dict(
            token_rows=len(rows), input_tokens=sum(lengths), max_input=max(lengths)
        )
    result = secondary(mode, rows)
    require(result)
    return result


def inspect(root, manifest_sha256, groups):
    """Only read named local records pinned in both the manifest and the caller's roster."""
    root = Path(root).absolute()
    raw = read(root / "manifest.json", 131072)
    require(sha256(raw).hexdigest() == manifest_sha256)
    manifest = decode(raw)
    spec = manifest["spec"]
    mode = spec["mode"]
    files = manifest["files_sha256"]
    require(
        groups
        and groups.keys()
        == {
            k
            for k in files
            if k.endswith((".agent.json", ".jsonl"))
            and not k.endswith(".requests.jsonl")
        }
    )
    output = {}
    for file, pin in groups.items():
        require(Path(file).name == file and files[file] == pin)
        body = read(root / file, LIMIT)
        require(sha256(body).hexdigest() == pin)
        rows = (
            decode(body)["calls"]
            if file.endswith(".agent.json")
            else [decode(line) for line in body.splitlines()]
        )
        fields = analyze(mode, rows, spec)
        item = dict(rows=len(rows), sha256=pin, fields=fields)
        if mode in ("queue_pair", "stage_pair", "allocation_pair", "host_pair"):
            require([r["index"] for r in rows] == list(range(len(rows))))
            arrival = (
                "arrival_ms"
                if mode in ("queue_pair", "allocation_pair")
                else "arrival_us"
            )
            item["offered"] = sha256(
                canonical(
                    [
                        [r[arrival], r.get("input_tokens", r.get("payload_bytes"))]
                        for r in rows
                    ]
                )
            ).hexdigest()
        if mode == "queue_pair":
            item["accepted_clock"] = sha256(
                canonical(
                    [
                        [r["index"], r["replica"], r["start_ms"], r["end_ms"]]
                        for r in rows
                        if r["start_ms"] is not None
                    ]
                )
            ).hexdigest()
        output[file] = item
    if any("offered" in item for item in output.values()):
        require(len({item["offered"] for item in output.values()}) == 1)
    return output
