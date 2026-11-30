"""Run notebook jobs in isolated Python processes with per-job logs."""

import multiprocessing
import os
import traceback
from collections import deque
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module
from numbers import Integral
from time import sleep


def configure_worker():
    """Set CPU and thread defaults before a worker imports the experiment."""
    os.environ.update(
        JAX_PLATFORMS="cpu", JAX_ENABLE_X64="True",
        XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
    )


def _run_job(module, name, args, log):
    configure_worker()
    with log.open("w", encoding="utf-8", buffering=1) as stream:
        with redirect_stdout(stream), redirect_stderr(stream):
            try:
                getattr(import_module(module), name)(*args)
            except BaseException:
                traceback.print_exc(file=stream)
                raise SystemExit(1) from None


def run_jobs(function, jobs, workers):
    """Run (label, positional arguments, log path) jobs and return failed labels."""
    if isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 1:
        raise ValueError("The worker count must be a positive integer.")

    context = multiprocessing.get_context("spawn")
    pending = deque(jobs)
    active = {}
    failed = []
    try:
        while pending or active:
            while pending and len(active) < workers:
                label, args, log = pending.popleft()
                log.parent.mkdir(parents=True, exist_ok=True)
                process = context.Process(
                    target=_run_job, args=(function.__module__, function.__name__, args, log),
                )
                process.start()
                active[process] = (label, log)

            for process, (label, log) in list(active.items()):
                status = process.exitcode
                if status is None:
                    continue
                del active[process]
                process.close()
                if status:
                    failed.append(label)
                    print(f"Failed {label}. See {log}", flush=True)
                else:
                    print(f"Finished {label}", flush=True)
            if active:
                sleep(0.2)
    finally:
        for process in active:
            process.terminate()
        for process in active:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
    return failed
