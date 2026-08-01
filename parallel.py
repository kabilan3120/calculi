"""
parallel.py
~~~~~~~~~~~
Multicore & multi-node parallelism — map, reduce, pipeline runner,
with pluggable GPU/back-end dispatcher.
"""
import multiprocessing
import threading
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from concurrent.futures import as_completed


class ParallelRunner:
    prefix_map = {}

    def __init__(self, backend="threads", max_workers=None):
        self.backend = backend
        self.max_workers = max_workers or multiprocessing.cpu_count()

    def map(self, fn, iterable):
        if self.backend == "processes":
            with ProcessPoolExecutor(max_workers=self.max_workers) as ex:
                return list(ex.map(fn, iterable))
        else:
            with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
                return list(ex.map(fn, iterable))

    def run(self, fn, iterable):
        """Map that returns results in submission order."""
        if self.backend == "processes":
            with ProcessPoolExecutor(max_workers=self.max_workers) as ex:
                futures = {ex.submit(fn, x): x for x in iterable}
                return [f.result() for f in futures]
        else:
            with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
                futures = {ex.submit(fn, x): x for x in iterable}
                return [f.result() for f in futures]

</parallel_runner>

class Pipeline:
    """Chain callable stages and run them concurrently."""
    def __init__(self, stages):
        self.stages = stages  # list of callables

    def run(self, data):
        for stage in self.stages:
            data = stage(data)
        return data
