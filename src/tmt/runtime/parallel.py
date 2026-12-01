from __future__ import annotations

import json
import multiprocessing
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from multiprocessing.connection import Connection, wait
from typing import Any


@dataclass(frozen=True)
class Outcome:
    result: dict[str, Any] | None
    error: dict[str, str] | None
    elapsed: float


def _run_worker(send: Connection, run: Callable, item: Any, args: tuple) -> None:
    start = time.perf_counter()
    with send:
        try:
            result = run(item, *args)
            json.dumps(result, allow_nan=False)
        except Exception as error:
            outcome = Outcome(None, {'type': type(error).__name__, 'msg': str(error)}, time.perf_counter() - start)
        else:
            outcome = Outcome(result, None, time.perf_counter() - start)
        send.send(outcome)


def spawn_runs[T](
    run: Callable[..., dict[str, Any]], items: Iterable[T], args: tuple, workers: int
) -> Iterator[tuple[T, Outcome]]:
    """Run at most workers candidates at a time, each in a fresh process."""
    ctx = multiprocessing.get_context('spawn')
    pending = iter(items)
    active = {}

    try:
        while True:
            while len(active) < workers:
                try:
                    item = next(pending)
                except StopIteration:
                    break

                receive, send = ctx.Pipe(duplex=False)
                process = ctx.Process(target=_run_worker, args=(send, run, item, args))
                start = time.perf_counter()
                try:
                    with send:
                        process.start()
                except BaseException:
                    receive.close()
                    raise
                active[receive] = (process, item, start)

            if not active:
                return

            for receive in wait(active):
                process, item, start = active[receive]
                try:
                    outcome = receive.recv()
                except (EOFError, OSError):
                    # An abrupt exit closes the pipe even if no result was sent.
                    outcome = None

                process.join()
                if outcome is None:
                    error = {'type': 'WorkerExit', 'msg': f'worker exited with code {process.exitcode} before reporting a result'}
                    outcome = Outcome(None, error, time.perf_counter() - start)

                receive.close()
                process.close()
                del active[receive]
                yield item, outcome

    finally:
        for receive, (process, _, _) in active.items():
            receive.close()
            if process.is_alive():
                process.kill()
        for process, _, _ in active.values():
            process.join()
            process.close()
