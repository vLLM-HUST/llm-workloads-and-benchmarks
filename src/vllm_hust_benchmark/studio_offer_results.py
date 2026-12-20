"""Bind an operator-pinned MMLU-Pro transport run to a registered plan and closed journal."""

from hashlib import sha256
from pathlib import Path

from .studio_plan import decode, read, require
from .studio_run_status import inspect_run
from .studio_transport import Budget, digest, prepare_offer


def bind(
    root,
    config_id,
    group,
    folder,
    alias,
    result_sha256,
    journal_sha256,
    *,
    trial_binding=None,
):
    folder = Path(folder).absolute()
    require(folder.resolve() == folder and isinstance(journal_sha256, str))
    status = inspect_run(folder, journal_sha256=journal_sha256)
    require(
        status["state"] == "recorded"
        and status["unresolved"] == 0
        and not status["torn"]
        and not status["dispatch_without_result"]
        and status["sha256"] == result_sha256
    )
    raw = read(folder / "result.json", 64 << 20)
    require(sha256(raw).hexdigest() == result_sha256)
    doc = decode(raw)
    h = doc["header"]
    trial = None
    if "offer_trial" in h:
        from .studio_trial_binding import receipt_trial

        trial = receipt_trial(h)
        require(trial[3] == trial_binding == status["trial_binding_sha256"])
    else:
        require(trial_binding is None)
    from .studio_trial_binding import check_pair

    pair = check_pair(h)
    budget = Budget(**dict(h["budget"], model=alias))
    rebuilt, _ = prepare_offer(
        root,
        config_id,
        group,
        budget,
        event_times=h["schema"] == "studio-transport/v4",
        cache_usage=h.get("cache_usage", h["schema"] == "studio-transport/v2"),
        journal_batch=h.get("journal_batch"),
        trial=trial,
        pair=(pair["id"], pair["arm"]) if pair else None,
    )
    require(digest(rebuilt) == digest(h) == doc["approval"])
    return doc
