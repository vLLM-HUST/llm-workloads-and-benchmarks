from pathlib import Path
import runpy

import pytest

tool = runpy.run_path(
    str(Path(__file__).parents[1] / "scripts/check_studio_offer_templates.py")
)


class Codec:
    def __init__(self, text, ids):
        self.text, self.ids = text, ids

    def decode(self, value, *, skip_special_tokens):
        assert not skip_special_tokens
        return self.text

    def encode(self, text, *, add_special_tokens):
        assert text == self.text and not add_special_tokens
        return self


def test_merged_newlines_and_invalid_controls():
    prefix, suffix = tool["TEMPLATE"]
    ids = [151644, 872, 271, 64, 151645, 198, 151644, 77091, 198]
    normal = prefix + "\nA" + suffix
    assert tool["validate_tokens"](ids, Codec(normal, ids))
    for text in (
        "bad" + normal,
        normal + "bad",
        prefix + suffix,
        prefix + "<|im_start|>x" + suffix,
        prefix + "<|endoftext|>" + suffix,
    ):
        with pytest.raises(ValueError):
            tool["validate_tokens"](ids, Codec(text, ids))
    with pytest.raises(ValueError):
        tool["validate_tokens"](ids, Codec(normal, ids[:-1]))
