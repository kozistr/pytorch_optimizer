from collections.abc import Callable
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _run_worker(rank: int, rendezvous: str, worker: Callable, args: tuple) -> None:
    num_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        dist.init_process_group('gloo', init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30))
        try:
            worker(rank, *args)
        finally:
            dist.destroy_process_group()
    finally:
        torch.set_num_threads(num_threads)


@contextmanager
def distributed_runner():
    """Reuse the spawned interpreter while each case creates its own process group."""
    with mp.get_context('spawn').Pool(1) as pool:
        def run(worker: Callable, rendezvous: Path, *args) -> None:
            uri = rendezvous.resolve().as_uri()
            result = pool.apply_async(_run_worker, (1, uri, worker, args))
            _run_worker(0, uri, worker, args)
            result.get(timeout=45)

        yield run


def run_distributed(worker: Callable, rendezvous: Path, *args) -> None:
    with distributed_runner() as run:
        run(worker, rendezvous, *args)
