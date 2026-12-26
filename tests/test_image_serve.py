import asyncio
import base64
import io
import json
from collections import Counter
from types import SimpleNamespace

import pytest
from aiohttp import web
from PIL import Image

from vllm_hust_benchmark.image_serve.adapters import payload, validate
from vllm_hust_benchmark.image_serve.geneval2 import select
from vllm_hust_benchmark.image_serve.metrics import summary
from vllm_hust_benchmark.image_serve.runner import benchmark


def png():
    image = Image.new("RGB", (2, 2))
    image.putpixel((0, 0), (255, 255, 255))
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def test_balanced_subset(tmp_path):
    source = tmp_path / "source"
    rows = [
        {"atom_count": i // 100 + 3, "prompt": str(i), "vqa_list": [i]}
        for i in range(800)
    ]
    source.write_text("".join(json.dumps(row) + "\n" for row in rows))
    chosen = list(select(source, 10))
    assert chosen == list(select(source, 100))[:80]
    assert Counter(row["atom_count"] for _, row in chosen) == dict.fromkeys(
        range(3, 11), 10
    )
    assert all(rows[n - 1] == row for n, row in chosen)
    source.write_text(source.read_text().splitlines()[0])
    with pytest.raises(ValueError):
        list(select(source, 10))


def test_no_override_or_wrong_image(tmp_path):
    args = SimpleNamespace(
        model="sample", size=2, backend="images", extra_body={"prompt": "changed"}
    )
    with pytest.raises(ValueError):
        payload(args, "original")
    for data in ([], [{"b64_json": "!"}], [{"b64_json": png()}] * 2):
        with pytest.raises(ValueError):
            validate(json.dumps({"data": data}), args, tmp_path / "invalid.png")
    assert not (tmp_path / "invalid.png").exists()


def test_denominator_and_tail():
    failure = {"start": 0, "end": 10, "ok": False, "status": 429}
    assert summary([failure])["images_per_minute"] == 0
    rows = [{"start": 1, "end": i, "status": 200, "ok": True} for i in (2, 4)]
    result = summary([failure, *rows])
    assert result["p50_s"] == 2 and result["p95_s"] == 3
    assert result["images_per_minute"] == 12 and not result["comparable"]


@pytest.mark.parametrize("backend", ["images", "tasks"])
@pytest.mark.parametrize("reject", [False, True])
def test_http_run(tmp_path, backend, reject):
    async def run():
        seen = []

        async def serve(request):
            body = await request.json()
            seen.append(body["prompt"])
            if reject and body["prompt"] == "second":
                return web.Response(status=429)
            item = {"b64_json": png()}
            if backend == "images":
                assert body["size"] == "2x2" and body["n"] == 1
                return web.json_response({"data": [item]})
            assert body["image_width"] == body["image_height"] == 2
            return web.json_response(
                {**item, "model": body["model"], "task": body["task"]}
            )

        app = web.Application()
        app.router.add_post("/generate", serve)
        server = web.AppRunner(app)
        await server.setup()
        try:
            await web.TCPSite(server, "127.0.0.1", 0).start()
            port = server.addresses[0][1]
            output = tmp_path / "out"
            source = tmp_path / "prompts"
            source.write_text('{"prompt":"first"}\n{"prompt":"second"}\n')
            args = SimpleNamespace(
                endpoint=f"http://127.0.0.1:{port}/generate",
                output=output,
                dataset_path=source,
                model="example",
                backend=backend,
                extra_body={},
                size=2,
                max_concurrency=1,
                num_warmups=1,
                request_rate=float("inf"),
                seed=1,
                timeout=5,
            )
            result = await benchmark(args)
            assert seen == ["first", "first", "second"]
            assert result["requests"] == 2 and result["failed"] == int(reject)
            assert len((output / "requests.jsonl").read_text().splitlines()) == 3
            assert (output / "image_paths.json").exists() == (not reject)
            if reject:
                assert result["http_status"]["429"] == 1
            with pytest.raises(FileExistsError):
                await benchmark(args)
        finally:
            await server.cleanup()

    asyncio.run(run())


def test_dispatch_window_age_and_fairness():
    from vllm_hust_benchmark.image_serve.dispatch import Dispatch

    queue = Dispatch([1, 2, 2, 3, 3, 3], 3, 9)
    for i in range(6):
        queue.add(i, 0)
    assert queue.take(0) == (1, 0, 0)
    assert queue.take(8) == (2, 0, 0)
    assert queue.take(9) == (0, 0, 2)
    assert [queue.take(10)[0] for _ in range(3)] == [3, 4, 5]


def test_arrival_metrics_include_wait_and_failures():
    from vllm_hust_benchmark.image_serve.metrics import arrival_summary

    rows = [
        {"queued": 0, "start": 4, "end": 10, "ok": True, "overtaken": 1},
        {"queued": 0, "start": 0, "end": 11, "ok": True, "overtaken": 0},
        {"queued": 1, "start": 11, "end": 12, "ok": False, "overtaken": 0},
    ]
    stats = arrival_summary(rows)
    assert stats["within_10s_per_minute"] == 5
    assert stats["max_wait_s"] == 10 and stats["max_overtaken"] == 1
    assert stats["p95_s"] == 11 and not stats["comparable"]


@pytest.mark.parametrize("group", [False, True])
def test_burst_order_and_identity(tmp_path, group):
    async def run():
        seen = []

        async def serve(request):
            seen.append((await request.json())["prompt"])
            return web.json_response({"data": [{"b64_json": png()}]})

        app = web.Application()
        app.router.add_post("/", serve)
        server = web.AppRunner(app)
        await server.setup()
        try:
            await web.TCPSite(server, "127.0.0.1", 0).start()
            port = server.addresses[0][1]
            output = tmp_path / "out"
            source = tmp_path / "data"
            args = SimpleNamespace(
                dataset_path=source,
                endpoint=f"http://127.0.0.1:{port}/",
                output=output,
                backend="images",
                model="test",
                size=2,
                extra_body={},
                max_concurrency=1,
                num_warmups=1,
                request_rate=float("inf"),
                seed=42,
                timeout=5,
                burst_interval=0.05,
                burst_size=3,
                dispatch_window=3,
                fifo_after=9,
                group_by_length=group,
            )
            if group:
                source.write_text('{"prompt":"bad"}\n')
                with pytest.raises(ValueError, match="prefix_length"):
                    await benchmark(args)
            source.write_text(
                "".join(
                    json.dumps({"prompt": str(i), "prefix_length": k}) + "\n"
                    for i, k in enumerate([1, 2, 2, 2])
                )
            )
            stats = await benchmark(args)
            assert seen == (
                ["0", "1", "2", "0", "3"] if group else ["0", "0", "1", "2", "3"]
            )
            rows = [
                json.loads(line)
                for line in (output / "requests.jsonl").read_text().splitlines()
            ][1:]
            assert rows[-1]["queued"] - rows[0]["queued"] == pytest.approx(0.05)
            assert stats["arrival"]["max_overtaken"] == (2 if group else 0)
            assert (
                json.loads((output / "image_paths.json").read_text())["0"]
                == "sample-00000.png"
            )
        finally:
            await server.cleanup()

    asyncio.run(run())
