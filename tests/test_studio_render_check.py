import asyncio
from types import SimpleNamespace as NS

import pytest

from vllm_hust_benchmark import studio_plan as plan, studio_transport as send


class Encoder:
    def encode(self, text, **kwargs):
        if "<|image_pad|>" in text:
            return NS(ids=[151655] * 16 + [42])
        return NS(
            ids=[151644, 872, 198] + [42] * 16 + [151645, 198, 151644, 77091, 198]
        )


def test_prefix_key_includes_media_and_checks_every_position():
    row = dict(
        id="x",
        image="one",
        question="q",
        visual_tokens=16,
        prompt_token_ids=[151655] * 16 + [42],
    )

    def summarize(last):
        payload = b"\n".join(plan.canonical(x) for x in (row, dict(row, id="y"), last))
        return plan.verify_rendering(payload, Encoder())

    assert summarize(dict(row, id="z"))["sharing_pairs"]["16"] == 3
    assert summarize(dict(row, id="z", image="two"))["sharing_pairs"]["16"] == 1
    with pytest.raises(ValueError):
        summarize(dict(row, id="z", prompt_token_ids=[151655] * 16 + [43]))
    with pytest.raises(ValueError):
        summarize(dict(row, id="z", question="<|im_start|>user"))


def test_unapproved_route_never_dispatches(tmp_path):
    header = dict(
        schema="studio-transport/v3",
        cache_usage=False,
        endpoint=["/v1/completions", "https://invalid.invalid"],
    )
    with pytest.raises(send.InvalidResponse):
        asyncio.run(
            send.run(
                header, [None, None], None, tmp_path / "attempt", send.digest(header)
            )
        )
    assert not (tmp_path / "attempt").exists()
