"""Select a deterministic, balanced workload while preserving official VQA fields."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path


def select(source, per_level):
    data = [
        json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()
    ]
    groups = defaultdict(list)
    for line, item in enumerate(data, 1):
        groups[item["atom_count"]].append((line, item))
    if (
        sorted(groups) != list(range(3, 11))
        or any(len(v) != 100 for v in groups.values())
        or len({x["prompt"] for x in data}) != 800
        or not 1 <= per_level <= 100
    ):
        raise ValueError(
            "expected 800 unique prompts with 100 per level and 1..100 selections"
        )

    def key(prefix, entry):
        return hashlib.sha256((prefix + entry[1]["prompt"]).encode()).digest()

    for group in groups.values():
        group.sort(key=lambda row: key("u3-v1:", row))
    for i in range(per_level):
        yield from sorted(
            (group[i] for group in groups.values()), key=lambda row: key("order:", row)
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-level", type=int, default=10)
    args = parser.parse_args()
    rows = list(select(args.source, args.per_level))
    args.output.mkdir(parents=True, exist_ok=False)
    with (
        (args.output / "prompts.jsonl").open("w", encoding="utf-8") as prompts,
        (args.output / "questions.jsonl").open("w", encoding="utf-8") as questions,
    ):
        for line, item in rows:
            print(
                json.dumps(
                    {
                        "source_line": line,
                        "atom_count": item["atom_count"],
                        "prompt": item["prompt"],
                    },
                    ensure_ascii=False,
                ),
                file=prompts,
            )
            print(json.dumps(item, ensure_ascii=False), file=questions)


if __name__ == "__main__":
    main()
