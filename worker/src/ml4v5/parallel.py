"""Run a per-item function on a thread pool, results in input order."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import TypeVar

T = TypeVar("T")
R = TypeVar("R")


def ordered(fn: Callable[[T], R], items: Iterable[T], workers: int, ahead: int | None = None) -> Iterator[tuple[T, R]]:
    """Yield (item, fn(item)) in the order of items. `items` is consumed on the calling thread (so it may be
    stateful: a video reader), at most `ahead` items beyond the one being yielded. workers <= 1: no threads."""
    if workers <= 1:
        for x in items:
            yield x, fn(x)
        return
    ahead = workers * 3 if ahead is None else ahead
    it = iter(items)
    with ThreadPoolExecutor(workers) as ex:
        pending: deque = deque()
        try:
            for x in it:
                pending.append((x, ex.submit(fn, x)))
                if len(pending) > ahead:
                    y, f = pending.popleft()
                    yield y, f.result()
            while pending:
                y, f = pending.popleft()
                yield y, f.result()
        finally:
            for _, f in pending:          # the caller stopped early or a worker failed: drop what hasn't started
                f.cancel()
