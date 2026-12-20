"""Export classification and reader declarations separately, without acquiring data."""

import json

from .workload_data import load_provider


def declarations(provider):
    plans = provider.delivery_assets()
    readers = provider.list_sources()
    delivery = {
        p["source_id"]: dict(
            group=p["asset_group"], roles=sorted({e["role"] for e in p["entrypoints"]})
        )
        for p in plans
    }
    registry = {
        r["source_id"]: dict(
            kind=r["kind"], revision=r["revision"], adapter=r["adapter_definition"]
        )
        for r in readers
    }
    if len(delivery) != len(plans) or len(registry) != len(readers):
        raise ValueError("Duplicate provider source")
    return dict(
        schema="studio-provider-declarations/v1",
        delivery=delivery,
        readers=registry,
        availability="not_checked",
    )


if __name__ == "__main__":
    print(json.dumps(declarations(load_provider()), sort_keys=True, ensure_ascii=False))
