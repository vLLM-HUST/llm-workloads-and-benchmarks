"""Optional diagnostic extension, only loaded for the traced cohort."""

import time
from experiments.benchmark.representative.scgpt_tasks import ExtendedCellWorker


class TimedCellWorker(ExtendedCellWorker):
    def bio_scgpt(self, *args, **kwargs):
        begin = time.perf_counter_ns()
        result = super().bio_scgpt(*args, **kwargs)
        result["_measure_clock_ns"] = (begin, time.perf_counter_ns())
        return result
